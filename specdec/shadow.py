"""Tier 2 shadow check: prove the rolled-back KV cache is never contaminated.

Reusable across machines on purpose. The Mac runs it on the dev pair (fp32); Colab
runs it on the Qwen pair (fp16) to validate the *real* benchmark cache under the
*real* dtype. That cross-machine use is exactly why the tolerance must be handled
carefully.

The tolerance tau is calibrated LIVE from the loaded target on every call and is
never persisted. A tau measured on gpt2/fp32 (~5e-4) must never gate a Qwen/fp16 run,
where clean per-position drift is far larger (fp16 relative epsilon ~1e-3 vs fp32's
~1e-7). :func:`shadow_check` therefore:

  * measures the clean chunk-order floor on the loaded target, every run;
  * records device, dtype, floor and tau into the returned provenance dict; and
  * asserts the calibration and the tested generation ran on the same device and
    dtype -- so a future refactor that calibrated on one model and tested on another
    would fail loudly rather than silently reintroduce the frozen-tau trap.

The self-calibration only holds if the floor is genuinely live. This module is what
makes that checkable.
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
    """Clean incremental logits in ``chunk``-sized pieces -- no rollback involved.

    The gap between this and a single pass is pure kernel-accumulation-order drift,
    the same numerics a correct rolled-back cache incurs. A rollback bug cannot
    inflate it, which is what makes it a valid tolerance floor.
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
    """Measure the live clean chunk-order floor on the loaded target; tau = 20x it.

    Runs one real speculative generation to get a representative committed sequence,
    then compares token-by-token incremental logits (maximal chunking, conservative)
    against a single pass. Returns floor, tau, and the device/dtype they were measured
    on -- everything needed to prove the calibration was live and matched.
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
    """Run the per-position shadow check on ``prompts``. Returns a provenance dict.

    For each prompt: generate with the target recording its committed-position logits
    (from the incremental, rolled-back cache), run one fresh single pass over the
    final sequence, and compare per position in probability space. Every committed
    position must sit under the live-calibrated tau; the worst is reported.

    The returned dict carries device, dtype, floor and tau -- write it to a results
    JSON so a Colab run leaves proof it recalibrated live rather than reusing a
    Mac number.
    """
    test_dev, test_dt = _device_dtype(target)
    device = next(target.parameters()).device

    calib = calibrate_tau(target, tokenizer, mask_id_floor, draft)
    tau = calib["tau"]

    # The frozen-tau trap, guarded: calibration and test MUST be the same regime.
    assert calib["calibration_device"] == test_dev and calib["calibration_dtype"] == test_dt, (
        f"tau was calibrated on {calib['calibration_device']}/{calib['calibration_dtype']} "
        f"but the generation runs on {test_dev}/{test_dt}. A tau from one device/dtype "
        "must never gate another -- this is the fp16-on-Colab trap under a new name."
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
    """Per-row shadow check for the batched decoder -- proves no cross-row leakage.

    Runs the batched decoder over ``prompts`` recording each row's committed-position
    target logits (from the batched, left-padded, rolled-back cache), then for EACH
    row runs a clean single-sequence pass over that row's committed tokens and compares
    per position at the live-calibrated tau. If the batch dimension leaked state (bad
    attention masking, a cache gather that mixed rows), a row's batched-recorded logits
    would differ from its clean single-pass and the check fires.

    ``inject_fault_row``: the localisation control. For that one row, the clean pass is
    run over a sequence with one committed token corrupted at an interior rejection
    boundary; the check must show that row breaking at the boundary while every OTHER
    row stays clean -- proving the per-row resolution and that no state smears across
    the batch.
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
                # the corrupted token is at emitted index m; the fault surfaces at m+1.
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
