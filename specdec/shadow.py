"""Tier 2 shadow check: compares the rolled-back KV cache with a clean forward pass.

The Mac runs it on the dev pair (fp32). Colab runs it on the Qwen pair (fp16), which
tests the benchmark's own cache and dtype.

The tolerance tau is measured on the loaded target in every call and never saved for
reuse. A tau from gpt2/fp32 (~5e-4) isn't valid for Qwen/fp16, where normal drift is
much larger (fp16 relative epsilon ~1e-3 vs fp32's ~1e-7). :func:`shadow_check`
therefore:

  * measures the clean chunk-order difference (the floor) on the loaded target in every run;
  * saves device, dtype, floor and tau in the returned dict;
  * asserts that calibration and test ran on the same device and dtype.
"""

from __future__ import annotations

from typing import Any

import torch

from .baseline import DecodeConfig
from .seeding import make_generator
from .speculative import generate_speculative

CALIBRATION_PROMPT = "The history of the Roman Empire began"
TAU_MULTIPLE = 20.0


def _device_dtype(model) -> tuple[str, str]:
    p = next(model.parameters())
    return str(p.device), str(p.dtype)


def _single_pass_logits(target, seq: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode():
        return target(input_ids=seq).logits[0].float()


def _chunked_pass_logits(target, seq: torch.Tensor, chunk: int) -> torch.Tensor:
    """Clean incremental logits in ``chunk``-sized pieces, with no rollback.

    The difference between this and a single pass is only numerical drift, the same
    drift a correct rolled-back cache has. A rollback bug can't change it, so it is a
    valid base for the tolerance.
    """
    from transformers import DynamicCache

    cache = DynamicCache()
    rows = []
    with torch.inference_mode():
        pos = 0
        while pos < seq.shape[1]:
            out = target(input_ids=seq[:, pos : pos + chunk], past_key_values=cache, use_cache=True)
            rows.append(out.logits[0].float())
            pos += chunk
    return torch.cat(rows, dim=0)


def calibrate_tau(target, tokenizer, mask_id_floor: int, draft, calib_tokens: int = 64) -> dict[str, Any]:
    """Measure the clean chunk-order floor on the loaded target. tau = 20x it.

    Runs one speculative generation to get a committed sequence, then compares
    token-by-token logits with a single pass. Returns the floor, tau, and the device and
    dtype they were measured on.
    """
    device = next(target.parameters()).device
    ids = tokenizer(CALIBRATION_PROMPT, return_tensors="pt").input_ids.to(device)
    seq = generate_speculative(
        draft, target, ids,
        DecodeConfig(max_new_tokens=calib_tokens, temperature=1.0, strict=True,
                     mask_id_floor=mask_id_floor),
        gamma=4, generator=make_generator(4242, device=device), eos_token_id=None,
    ).sequences

    single = _single_pass_logits(target, seq).softmax(-1)
    chunked = _chunked_pass_logits(target, seq, chunk=1).softmax(-1)
    floor = (single - chunked).abs().max().item()
    dev, dt = _device_dtype(target)
    return {
        "clean_chunk_order_floor": floor,
        "tau_multiple": TAU_MULTIPLE,
        "tau": TAU_MULTIPLE * max(floor, 1e-7),
        "calibration_device": dev,
        "calibration_dtype": dt,
        "calibration_tokens": calib_tokens,
    }


def shadow_check(
    draft, target, tokenizer, prompts: list[str], gamma: int, mask_id_floor: int,
    max_new_tokens: int = 256, seed_base: int = 0,
) -> dict[str, Any]:
    """Run the per-position shadow check on ``prompts``. Returns a dict of results.

    For each prompt: generate while recording the target's logits at each committed
    position, run one fresh pass over the final sequence, and compare them position by
    position in probability space. Every position must be below tau. The worst one is
    reported.

    The returned dict has the device, dtype, floor and tau. Save it to a results JSON to
    show which machine tau was measured on.
    """
    test_dev, test_dt = _device_dtype(target)
    device = next(target.parameters()).device

    calib = calibrate_tau(target, tokenizer, mask_id_floor, draft)
    tau = calib["tau"]

    # Calibration and test must use the same device and dtype.
    assert calib["calibration_device"] == test_dev and calib["calibration_dtype"] == test_dt, (
        f"tau was calibrated on {calib['calibration_device']}/{calib['calibration_dtype']} "
        f"but the generation runs on {test_dev}/{test_dt}. A tau from one device/dtype "
        "must never gate another."
    )

    per_prompt = []
    worst = 0.0
    for i, prompt in enumerate(prompts):
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        result = generate_speculative(
            draft, target, ids,
            DecodeConfig(max_new_tokens=max_new_tokens, temperature=1.0, strict=True,
                         mask_id_floor=mask_id_floor, record_logits=True),
            gamma=gamma, generator=make_generator(seed_base + i, device=device), eos_token_id=None,
        )
        recorded = result.committed_logits
        L, E = ids.shape[1], recorded.shape[0]
        fresh_slice = _single_pass_logits(target, result.sequences)[L - 1 : L - 1 + E]
        per_pos = (recorded.float().softmax(-1) - fresh_slice.softmax(-1)).abs().amax(dim=-1)
        pmax = per_pos.max().item()
        n_bad = int((per_pos >= tau).sum().item())
        worst = max(worst, pmax)
        per_prompt.append({"prompt": prompt[:40], "emitted": E, "worst_diff": pmax, "n_over_tau": n_bad})

    return {
        **calib,
        "test_device": test_dev,
        "test_dtype": test_dt,
        "gamma": gamma,
        "max_new_tokens": max_new_tokens,
        "worst_softmax_diff": worst,
        "passed": worst < tau,
        "per_prompt": per_prompt,
    }


def batched_shadow_check(
    draft, target, tokenizer, prompts: list[str], gamma: int, mask_id_floor: int,
    max_new_tokens: int = 128, inject_fault_row: int | None = None,
) -> dict[str, Any]:
    """Shadow check per row for the batched decoder, to rule out leakage between rows.

    Runs the batched decoder over ``prompts`` and records each row's target logits.
    Then, for each row, runs a clean single-sequence pass over its committed tokens and
    compares position by position. If a masking or cache bug mixed rows, that row's
    logits would differ from its clean pass.

    ``inject_fault_row`` is a control. For that row, the clean pass uses a sequence with
    one token corrupted at an interior rejection boundary. The check must show that row
    breaking at the boundary and every other row staying clean.
    """
    from .baseline import DecodeConfig
    from .seeding import make_generator
    from .speculative_batched import generate_speculative_batched

    device = next(target.parameters()).device
    test_dev, test_dt = _device_dtype(target)
    calib = calibrate_tau(target, tokenizer, mask_id_floor, draft)
    tau = calib["tau"]
    assert calib["calibration_device"] == test_dev and calib["calibration_dtype"] == test_dt

    enc = tokenizer(prompts, return_tensors="pt", padding=True, padding_side="left")
    ids, mask = enc.input_ids.to(device), enc.attention_mask.to(device)
    prompt_lens = mask.sum(1).tolist()
    result = generate_speculative_batched(
        draft, target, ids, mask,
        DecodeConfig(max_new_tokens=max_new_tokens, temperature=1.0, strict=False,
                     mask_id_floor=mask_id_floor),
        gamma=gamma, generator=make_generator(1234, device=device),
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id,
        record_logits=True,
    )

    per_row = []
    worst_clean = 0.0
    fault_localised = None
    with torch.inference_mode():
        for b in range(len(prompts)):
            recorded = result.committed_logits[b]
            E = recorded.shape[0]
            if E == 0:
                per_row.append({"row": b, "emitted": 0, "worst": 0.0, "clean": True})
                continue
            Lp = int(prompt_lens[b])
            committed = ids[b, ids.shape[1] - Lp:].tolist() + result.new_tokens[b, :E].tolist()
            seq = torch.tensor([committed], device=device)

            if inject_fault_row == b:
                m = E // 2                          # interior boundary
                seq[0, Lp + m] = (seq[0, Lp + m] + 1000) % mask_id_floor
            fresh = target(input_ids=seq).logits[0].float()
            fresh_slice = fresh[Lp - 1: Lp - 1 + E]
            per_pos = (recorded.float().softmax(-1) - fresh_slice.softmax(-1)).abs().amax(-1)

            if inject_fault_row == b:
                m = E // 2
                # The corrupted token is at emitted index m, so the fault shows at m+1.
                fault_localised = {
                    "row": b, "clean_before_fault": per_pos[:m + 1].max().item() < tau,
                    "breaks_after_fault": (m + 1 < E and per_pos[m + 1].item() > tau),
                }
            else:
                w = per_pos.max().item()
                worst_clean = max(worst_clean, w)
                per_row.append({"row": b, "emitted": E, "worst": w, "clean": w < tau})

    out = {**calib, "test_device": test_dev, "test_dtype": test_dt, "gamma": gamma,
           "batch_size": len(prompts), "worst_softmax_diff": worst_clean,
           "passed": worst_clean < tau, "per_row": per_row}
    if fault_localised is not None:
        out["localisation_control"] = fault_localised
    return out
