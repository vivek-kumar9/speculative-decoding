"""One Colab script for everything that needs a lot of generation, selected with --stage.

  python scripts/colab_run_all.py --stage env       # versions, GPU, runtime tag
  python scripts/colab_run_all.py --stage padding   # vocab-padding mass + KV/token
  python scripts/colab_run_all.py --stage shadow    # Tier 2 shadow check on Qwen fp16
  python scripts/colab_run_all.py --stage surprisal # memorisation probe per domain
  python scripts/colab_run_all.py --stage hazard    # dispersion study, ~200 prompts
  python scripts/colab_run_all.py --stage all

The shadow stage measures tau on Qwen/fp16 and saves the device and dtype it was
measured on. The Mac's fp32 value isn't valid here.

Every stage records COLAB_RELEASE_TAG and writes JSON under results/. Distribution
studies run in fp32, so their numbers can be compared with the Mac. They are tagged
{"kind": "distribution_study", "timing": false}, because "publishable" is only about
timing.

Timing numbers come from benchmarks/run_bench.py and not from this script.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"


def _env() -> dict:
    import torch

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": __import__("transformers").__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
        "colab_release_tag": os.environ.get("COLAB_RELEASE_TAG"),
    }


def stage_env() -> dict:
    e = _env()
    print(json.dumps(e, indent=2))
    if e["transformers"] != "4.57.6":
        print(f"\n!! transformers is {e['transformers']}, expected 4.57.6. Restart the "
              "runtime after installing (see colab_bootstrap.py). sys.modules keeps "
              "the preinstalled version otherwise.")
    if e["capability"] and tuple(e["capability"]) != (7, 5):
        print(f"!! capability {e['capability']} != (7,5): not the T4 the README records.")
    return e


def stage_padding() -> dict:
    """Softmax mass on untrained padding rows, and KV-cache bytes/token from configs."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    PAIR = {"draft": "Qwen/Qwen2.5-0.5B-Instruct", "target": "Qwen/Qwen2.5-3B-Instruct"}
    PREFIXES = [
        "The capital of France is",
        "def fibonacci(n):\n    ",
        "Q: What is 17 times 4?\nA:",
        "User: Explain gravity simply.\nAssistant:",
        "Once upon a time, in a village at the edge of",
    ]
    tok = AutoTokenizer.from_pretrained(PAIR["target"])
    n_real = len(tok.get_vocab())
    out = {"kind": "distribution_study", "timing": False, "tokenizer_vocab_size": n_real,
           "colab_release_tag": os.environ.get("COLAB_RELEASE_TAG"), **_env()}

    for role, name in PAIR.items():
        m = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.float32, attn_implementation="sdpa").to("cuda").eval()
        cfg = m.config
        pad = cfg.vocab_size - n_real
        masses, argmax_pad = [], 0
        with torch.inference_mode():
            for p in PREFIXES:
                ids = tok(p, return_tensors="pt").input_ids.to("cuda")
                logits = m(input_ids=ids).logits[0, -1, :].float()
                masses.append(logits.softmax(-1)[n_real:].sum().item())
                if int(logits.argmax()) >= n_real:
                    argmax_pad += 1
        nh, nkv = cfg.num_attention_heads, getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
        head_dim = getattr(cfg, "head_dim", cfg.hidden_size // nh)
        out[role] = {
            "model": name, "model_vocab_size": cfg.vocab_size, "padding_rows": pad,
            "padding_mass_mean": sum(masses) / len(masses), "padding_mass_max": max(masses),
            "prefixes_argmax_in_padding": argmax_pad,
            "num_attention_heads": nh, "num_key_value_heads": nkv,
            "head_dim": head_dim, "layers": cfg.num_hidden_layers,
            "kv_kb_per_token_fp16": 2 * nkv * head_dim * cfg.num_hidden_layers * 2 / 1024,
        }
        print(f"{role}: padding mass mean {out[role]['padding_mass_mean']:.2e} "
              f"max {out[role]['padding_mass_max']:.2e} | argmax-in-padding "
              f"{argmax_pad}/{len(PREFIXES)} | KV {out[role]['kv_kb_per_token_fp16']:.1f} KB/tok")
        del m
        torch.cuda.empty_cache()

    (RESULTS / "qwen_padding_vram_colab.json").write_text(json.dumps(out, indent=2))
    return out


def stage_hazard(n_prompts: int = 200, gammas=(4, 6)) -> dict:
    """Hazard / dispersion study on the benchmark pair, ~200 prompt clusters.

    fp32, to compare with the dev-pair study on the Mac. Uses max_iterations, so no
    iteration is clamped by the token budget. This replaces the preliminary Mac run with
    12 prompts.
    """
    import torch

    sys.path.insert(0, str(RESULTS.parent))
    from specdec.baseline import DecodeConfig
    from specdec.dispersion import decompose, full_accept_excess, split_clamped, stratified_alpha
    from specdec.models import load_pair
    from specdec.seeding import derive_seed, make_generator
    from specdec.speculative import generate_speculative

    prompts = _load_prompts(n_prompts)
    pair = load_pair("bench-t4")            # loads on cuda per the config
    # fp32 override for the distribution study.
    pair.draft = pair.draft.float()
    pair.target = pair.target.float()
    floor = pair.mask_id_floor
    hdev = next(pair.target.parameters()).device

    out = {"kind": "distribution_study", "timing": False, "n_prompt_clusters": len(prompts),
           "colab_release_tag": os.environ.get("COLAB_RELEASE_TAG"), **_env(), "by_gamma": {}}

    for g in gammas:
        clusters = []
        for pi, text in enumerate(prompts):
            ids = pair.tokenizer(text, return_tensors="pt").input_ids.to("cuda")
            recs = []
            r = generate_speculative(
                pair.draft, pair.target, ids,
                DecodeConfig(temperature=1.0, mask_id_floor=floor, trace=True,
                             max_iterations=64),
                gamma=g, generator=make_generator(derive_seed(1234, pi), device=hdev),
                eos_token_id=pair.eos_token_id,
            )
            recs.extend(r.trace)
            clusters.append(recs)
        flat = [x for c in clusters for x in c]
        _, clamped = split_clamped(flat, g)
        exc = full_accept_excess(flat, g)
        dec = decompose(clusters, gamma=g, n_boot=2000)
        out["by_gamma"][str(g)] = {
            "excess": exc,
            "n_clamped": len(clamped),
            "decomposition": dec.to_dict(),
            "hazard_within_prompt": [
                {"k": b.k, "alpha_k": stratified_alpha(b)} for b in dec.hazard_stratified
            ],
        }
        print(f"gamma={g}: alpha={exc['alpha_hat']:.4f} excess={100*(exc['excess_ratio']-1):+.1f}% "
              f"| within-trend {dec.trend:+.4f} [{dec.trend_lo:+.4f},{dec.trend_hi:+.4f}] "
              f"| pooled {dec.trend_pooled:+.4f} | between-SD {dec.between_prompt_sd:.4f} "
              f"| G={len(clusters)}")

    (RESULTS / "hazard_qwen_colab.json").write_text(json.dumps(out, indent=2))
    return out


def stage_shadow(gammas=(1, 4)) -> dict:
    """Tier 2 shadow check on the benchmark pair (Qwen, fp16, T4).

    The Mac runs this check on gpt2/fp32. This tests the benchmark's own cache and
    dtype. tau is measured here, and the JSON records the device and dtype.
    """
    sys.path.insert(0, str(RESULTS.parent))
    from specdec.models import load_pair
    from specdec.shadow import batched_shadow_check, shadow_check

    pair = load_pair("bench-t4")            # Qwen, fp16, cuda
    if pair.tokenizer.pad_token_id is None:
        pair.tokenizer.pad_token = pair.tokenizer.eos_token
    prompts = [
        "The history of the Roman Empire began",
        "def fibonacci(n):",
        "Q: What is 17 times 4?\nA:",
    ]
    out = {"colab_release_tag": os.environ.get("COLAB_RELEASE_TAG"), **_env(),
           "by_gamma": {}, "batched_by_gamma": {}}
    for g in gammas:
        prov = shadow_check(pair.draft, pair.target, pair.tokenizer, prompts,
                            gamma=g, mask_id_floor=pair.mask_id_floor, max_new_tokens=256)
        out["by_gamma"][str(g)] = prov
        print(f"[single] gamma={g}: tau={prov['tau']:.2e} worst={prov['worst_softmax_diff']:.2e} "
              f"passed={prov['passed']} on {prov['test_device']}/{prov['test_dtype']}")
        if not prov["passed"]:
            raise AssertionError(f"Qwen single-row shadow FAILED at gamma={g}: "
                                 f"worst {prov['worst_softmax_diff']:.2e} >= tau {prov['tau']:.2e}")

        # Batched shadow check per row, with the fault control: checks that the batched
        # decoder doesn't mix rows on Qwen fp16.
        bprov = batched_shadow_check(pair.draft, pair.target, pair.tokenizer, prompts,
                                     gamma=g, mask_id_floor=pair.mask_id_floor,
                                     max_new_tokens=128, inject_fault_row=1)
        out["batched_by_gamma"][str(g)] = bprov
        loc = bprov.get("localisation_control", {})
        print(f"[batched] gamma={g}: worst={bprov['worst_softmax_diff']:.2e} "
              f"passed={bprov['passed']} localise={loc.get('clean_before_fault')}/"
              f"{loc.get('breaks_after_fault')}")
        if not (bprov["passed"] and loc.get("clean_before_fault") and loc.get("breaks_after_fault")):
            raise AssertionError(f"Qwen BATCHED shadow/localisation FAILED at gamma={g}: "
                                 "cross-row leakage on fp16, so the batch ablation would not be valid.")
    (RESULTS / "shadow_check_qwen_colab.json").write_text(json.dumps(out, indent=2))
    return out


def stage_surprisal() -> dict:
    """Contamination probe on the Qwen target: memorisation per domain.

    These numbers show whether memorisation affects the alpha vs domain comparison. They
    need the Qwen 3B target, which doesn't fit on the 8GB dev machine. This only scores
    text (one forward pass per prompt) and gives no alpha or speedup numbers.
    """
    import torch

    sys.path.insert(0, str(RESULTS.parent))
    from specdec.models import load_pair
    from specdec.surprisal import probe_all

    pair = load_pair("bench-t4")
    pair.target = pair.target.float()  # fp32, to compare with the Mac
    out = {"kind": "contamination_probe", "timing": False, "model": "Qwen2.5-3B-Instruct",
           "colab_release_tag": os.environ.get("COLAB_RELEASE_TAG"), **_env(),
           **probe_all(pair.target, pair.tokenizer, RESULTS.parent / "benchmarks" / "prompts")}

    # The main metric is vs_matched_unseen_delta (prompts vs post-release text of the
    # same domain). << 0 means the source is memorised. math and code are post-release
    # already, so they only have within_source_delta. Read probe_strength before using a
    # delta: the prose reference is only weakly guaranteed to be unseen, so it can only
    # detect heavy memorisation.
    print("per-domain contamination probe (same-domain post-release anchor):")
    for d, v in out["by_domain"].items():
        delta = v["vs_matched_unseen_delta_nats"]
        has_anchor = delta == delta   # not NaN -> a post-release reference exists
        line = f"{d:6s} prompt={v['prompt_mean_surprisal_nats']:.2f}"
        if has_anchor:
            flag = " <- FLAG: well below unseen text of the same domain (memorisation)" if delta < -0.5 else ""
            line += (f" matched_unseen={v['matched_unseen_mean_surprisal_nats']:.2f} "
                     f"vs_matched_delta={delta:+.2f}{flag}")
        else:
            line += (f" within_source_delta={v['within_source_delta_nats']:+.2f} "
                     "(no post-release anchor; prompts already unseen)")
        print(line)
        print(f"        strength: {v['probe_strength']}")

    (RESULTS / "surprisal_qwen_colab.json").write_text(json.dumps(out, indent=2))
    return out


def _load_prompts(n: int) -> list[str]:
    """~n prompts pooled across the four domain files in benchmarks/prompts/."""
    base = RESULTS.parent / "benchmarks" / "prompts"
    prompts: list[str] = []
    for domain in ("prose", "code", "math", "chat"):
        f = base / f"{domain}.jsonl"
        if f.exists():
            for line in f.read_text().splitlines():
                if line.strip():
                    prompts.append(json.loads(line)["text"])
    if not prompts:
        raise FileNotFoundError(
            f"no prompts under {base}. benchmarks/prompts/*.jsonl must exist. "
            "The hazard study needs ~200 clusters, and 12 is not enough (the Mac run "
            "was preliminary for this reason)."
        )
    return prompts[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["env", "padding", "shadow", "surprisal", "hazard", "all"], default="env")
    ap.add_argument("--n-prompts", type=int, default=200)
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    if args.stage in ("env", "all"):
        stage_env()
    if args.stage in ("padding", "all"):
        stage_padding()
    if args.stage in ("shadow", "all"):
        stage_shadow()
    if args.stage in ("surprisal", "all"):
        stage_surprisal()
    if args.stage in ("hazard", "all"):
        stage_hazard(n_prompts=args.n_prompts)
    print(f"\ndone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
