"""Phase 5 benchmark harness -- the ONLY source of timing numbers (Colab T4).

Runs on CUDA for publishable numbers; on CPU/MPS it still runs but every JSON is
stamped ``"publishable": false`` with a loud banner (dev-machine timings are not
valid -- fanless throttling / not the target regime).

Order of operations is deliberate:
  1. Full provenance block (GPU, driver, torch, cuda, dtype, attn impl, commit SHA,
     Colab runtime tag, mask floor) -- so the first number is publishable the moment
     it exists.
  2. Measure c (draft/target forward-pass cost ratio) -- a property of the loaded
     pair, needed by the Phase 6 theory plot, measured not assumed.
  3. Chat-template common-mode ablation FIRST, before the sweep. If the template's
     alpha effect is not common-mode across domains, that changes how every
     subsequent cross-domain number is interpreted -- so fail fast on the assumption
     everything downstream rests on.
  4. The sweeps (gamma, temperature, domain; batch is a follow-on that needs the
     ragged-acceptance batched decoder).

Timing discipline (specdec/metrics.py enforces it): sync(device) around every timed
region, >=5 warmup discarded, >=20 timed repeats reported as median + IQR, baseline
and speculative INTERLEAVED within a config so Colab clock drift is common-mode.
Checkpoint after every config; --resume skips configs already on disk.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

# Running `python benchmarks/run_bench.py` puts benchmarks/ on the path, not the repo
# root, so make the package importable regardless of how the script is invoked.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from specdec.baseline import DecodeConfig, generate_baseline
from specdec.device import device_report, gpu_clocks, peak_memory_bytes, reset_peak_memory, warn_if_not_publishable
from specdec.metrics import Timing, measure_cost_ratio, time_region
from specdec.models import load_pair
from specdec.seeding import derive_seed, make_generator, set_global_seed
from specdec.speculative import generate_speculative

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
PROMPTS = REPO / "benchmarks" / "prompts"

WARMUP = 5
REPEATS = 20
MAX_NEW = 128

# Smoke mode shrinks the loop so the harness LOGIC can be exercised on the Mac dev
# pair in seconds. Real runs use the full values above; smoke numbers are never
# publishable (and the dev pair is non-publishable anyway).
SMOKE = {"warmup": 1, "repeats": 2, "max_new": 16}


def commit_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                              capture_output=True, text=True).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def provenance(pair, device) -> dict:
    """Everything needed to make a timing number publishable from the moment it exists."""
    import os
    import platform

    rep = device_report(device).to_dict()
    rep.update({
        "commit_sha": commit_sha(),
        "colab_release_tag": os.environ.get("COLAB_RELEASE_TAG"),
        "python": platform.python_version(),
        "attn_implementation": pair.compat.get("attn_implementation_target"),
        "mask_id_floor": pair.mask_id_floor,
        "draft_model": pair.config.draft_model,
        "target_model": pair.config.target_model,
        "dtype": str(pair.dtype),
        "gpu_clocks_at_start": gpu_clocks(),
        "warmup": WARMUP, "repeats": REPEATS, "max_new_tokens": MAX_NEW,
    })
    return rep


def has_chat_template(tokenizer) -> bool:
    return getattr(tokenizer, "chat_template", None) is not None


def render(text: str, tokenizer, chat_template: bool):
    # Base models (the gpt2 dev pair) have no chat template; fall back to raw so the
    # harness LOGIC is testable on the Mac. The real chat-template ablation only means
    # anything on the instruct Qwen pair, which has one.
    if chat_template and has_chat_template(tokenizer):
        s = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                          tokenize=False, add_generation_prompt=True)
    else:
        s = text
    return tokenizer(s, return_tensors="pt").input_ids


def load_prompts(domain: str, n: int) -> list[str]:
    path = PROMPTS / f"{domain}.jsonl"
    rows = [json.loads(l)["text"] for l in path.read_text().splitlines() if l.strip()]
    return rows[:n]


# --------------------------------------------------------------------------
# chat-template common-mode ablation -- runs FIRST (fail fast)
# --------------------------------------------------------------------------


def ablation_chat_template_common_mode(pair, device, gamma=4, n_per_domain=12, max_new=MAX_NEW) -> dict:
    """alpha WITH vs WITHOUT the chat template, per domain. Gates the domain ablation.

    If (alpha_templated - alpha_raw) is roughly constant across domains, the uniform
    template is common-mode and the cross-domain alpha comparison is licensed. If it
    varies, that template x domain interaction is a finding and cross-domain numbers
    must be qualified. No timing here -- only alpha, which is deterministic given the
    seed, so a handful of prompts suffices.
    """
    out = {}
    for domain in ("prose", "code", "math", "chat"):
        row = {}
        for mode in ("raw", "templated"):
            acc = prop = 0
            for i, text in enumerate(load_prompts(domain, n_per_domain)):
                ids = render(text, pair.tokenizer, chat_template=(mode == "templated")).to(device)
                r = generate_speculative(
                    pair.draft, pair.target, ids,
                    pair.decode_config(max_new_tokens=max_new, temperature=1.0),
                    gamma=gamma, generator=make_generator(derive_seed(1234, domain, i), device=device),
                    eos_token_id=pair.eos_token_id)
                acc += r.stats["accepted_draft_tokens"]
                prop += r.stats["evaluated_draft_tokens"]
            row[f"alpha_{mode}"] = acc / prop if prop else float("nan")
        row["template_effect"] = row["alpha_templated"] - row["alpha_raw"]
        out[domain] = row
    effects = [v["template_effect"] for v in out.values()]
    spread = max(effects) - min(effects)
    out["_common_mode"] = {
        "template_effect_spread_across_domains": spread,
        "verdict": ("common-mode (spread small; cross-domain alpha licensed)" if spread < 0.05
                    else "NOT common-mode (template x domain interaction; qualify cross-domain alpha)"),
    }
    return out


# --------------------------------------------------------------------------
# one timed config: interleaved baseline vs speculative
# --------------------------------------------------------------------------


def run_config(pair, device, domain, gamma, temperature, n_prompts=12, chat_template=True,
               warmup=WARMUP, repeats=REPEATS, max_new=MAX_NEW) -> dict:
    prompts = load_prompts(domain, n_prompts)
    base_tok_s, spec_tok_s = Timing(), Timing()
    base_lat, spec_lat = Timing(), Timing()
    spec_ttft = Timing()
    alpha_acc = alpha_eval = 0
    accepted_lengths: dict[str, int] = {}
    reset_peak_memory(device)

    for i, text in enumerate(prompts):
        ids = render(text, pair.tokenizer, chat_template).to(device)
        cfg = pair.decode_config(max_new_tokens=max_new, temperature=temperature)
        gseed = derive_seed(1234, domain, gamma, i)

        # Warmup (discarded), then interleave baseline/spec so drift is common-mode.
        for rep in range(warmup + repeats):
            _, bt = time_region(device, lambda: generate_baseline(
                pair.target, ids, cfg, generator=make_generator(gseed, device=device), eos_token_id=pair.eos_token_id))
            r_spec, st = time_region(device, lambda: generate_speculative(
                pair.draft, pair.target, ids, cfg, gamma=gamma,
                generator=make_generator(gseed, device=device), eos_token_id=pair.eos_token_id))
            if rep >= warmup:
                n_new = max(r_spec.new_tokens.shape[1], 1)
                base_tok_s.add(n_new / bt)
                spec_tok_s.add(n_new / st)
                base_lat.add(bt)
                spec_lat.add(st)

        # alpha + accepted-length histogram (deterministic; measured once per prompt).
        r = generate_speculative(pair.draft, pair.target, ids,
                                 pair.decode_config(max_new_tokens=max_new, temperature=temperature),
                                 gamma=gamma, generator=make_generator(gseed, device=device), eos_token_id=pair.eos_token_id)
        alpha_acc += r.stats["accepted_draft_tokens"]
        alpha_eval += r.stats["evaluated_draft_tokens"]
        for k, v in r.stats["accepted_length_histogram"].items():
            accepted_lengths[k] = accepted_lengths.get(k, 0) + v

        # time-to-first-token: cost of emitting a single token.
        ttft_cfg = pair.decode_config(max_new_tokens=1, temperature=temperature)
        _, tt = time_region(device, lambda: generate_speculative(
            pair.draft, pair.target, ids, ttft_cfg, gamma=gamma,
            generator=make_generator(gseed, device=device), eos_token_id=pair.eos_token_id))
        spec_ttft.add(tt)

    speedup = spec_tok_s.median / base_tok_s.median if base_tok_s.median else float("nan")
    return {
        "domain": domain, "gamma": gamma, "temperature": temperature,
        "chat_template": chat_template, "n_prompts": len(prompts),
        "baseline_tokens_per_s": base_tok_s.to_dict(),
        "speculative_tokens_per_s": spec_tok_s.to_dict(),
        "speedup_median": speedup,
        "baseline_latency": base_lat.to_dict(),
        "speculative_latency": spec_lat.to_dict(),
        "speculative_ttft": spec_ttft.to_dict(),
        "acceptance_rate_alpha": alpha_acc / alpha_eval if alpha_eval else float("nan"),
        "accepted_length_histogram": dict(sorted(accepted_lengths.items(), key=lambda kv: int(kv[0]))),
        "peak_memory_bytes": peak_memory_bytes(device),
        "gpu_clocks": gpu_clocks(),
    }


def run_batch_ablation(pair, device, domain="prose", gamma=4,
                       batch_sizes=(1, 2, 4, 8, 16, 32),
                       warmup=WARMUP, repeats=REPEATS, max_new=MAX_NEW) -> dict:
    """Speedup vs batch size -- the ablation that separates this from a reimplementation.

    Speculative decoding's advantage shrinks as B grows: at B=1 the target forward is
    memory-bandwidth-bound and the extra draft tokens are nearly free; as B grows the
    forward becomes compute-bound and rejected draft work (ragged across the batch)
    starts to cost. Times the batched speculative decoder against the batched baseline
    at each B, both interleaved. Uses the correct ragged-acceptance batched decoder.
    """
    from specdec.speculative_batched import generate_baseline_batched, generate_speculative_batched

    all_prompts = load_prompts(domain, max(batch_sizes))
    eos, pad = pair.eos_token_id, pair.eos_token_id
    out = {}
    for B in batch_sizes:
        prompts = (all_prompts * ((B // len(all_prompts)) + 1))[:B]
        enc = pair.tokenizer([render_text(t, pair.tokenizer) for t in prompts],
                             return_tensors="pt", padding=True, padding_side="left")
        ids, mask = enc.input_ids.to(device), enc.attention_mask.to(device)
        cfg = pair.decode_config(max_new_tokens=max_new, temperature=1.0)
        base_tps, spec_tps = Timing(), Timing()
        reset_peak_memory(device)
        for rep in range(warmup + repeats):
            rb, bt = time_region(device, lambda: generate_baseline_batched(
                pair.target, ids, mask, cfg, generator=make_generator(1234, device=device),
                eos_token_id=eos, pad_token_id=pad))
            rs, st = time_region(device, lambda: generate_speculative_batched(
                pair.draft, pair.target, ids, mask, cfg, gamma=gamma,
                generator=make_generator(1234, device=device), eos_token_id=eos, pad_token_id=pad))
            if rep >= warmup:
                # total emitted tokens across the batch / wall time
                base_tps.add((rb.new_tokens != pad).sum().item() / bt)
                spec_tps.add((rs.new_tokens != pad).sum().item() / st)

        # Separate profiling pass (syncs perturb absolute timing): what fraction of
        # per-iteration wall-clock is the hole-free cache gather? The gather scales with
        # B and length -- the SAME direction as the compute-bound decay -- so the decay
        # curve is only interpretable with this fraction visible and separable.
        rp = generate_speculative_batched(pair.draft, pair.target, ids, mask, cfg, gamma=gamma,
                                          generator=make_generator(1234, device=device), eos_token_id=eos,
                                          pad_token_id=pad, profile=True)
        out[f"B{B}"] = {
            "batch_size": B,
            "baseline_tokens_per_s": base_tps.to_dict(),
            "speculative_tokens_per_s": spec_tps.to_dict(),
            "speedup_median": spec_tps.median / base_tps.median if base_tps.median else float("nan"),
            "gather_fraction_of_iteration": rp.stats["gather_fraction"],
            "peak_memory_bytes": peak_memory_bytes(device),
        }
        print(f"  B={B}: speedup={out[f'B{B}']['speedup_median']:.2f} "
              f"gather_frac={rp.stats['gather_fraction']:.1%}")
    return out


def render_text(text: str, tokenizer) -> str:
    if has_chat_template(tokenizer):
        return tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                             tokenize=False, add_generation_prompt=True)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="bench-t4")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny run to test the harness logic")
    args = ap.parse_args()

    set_global_seed(1234, deterministic=False)   # benchmarks measure the fast path
    pair = load_pair(args.config)
    publishable = warn_if_not_publishable(pair.device)
    RESULTS.mkdir(exist_ok=True)
    out_path = Path(args.out) if args.out else RESULTS / f"bench_{args.config}.json"

    if args.resume and out_path.exists():
        result = json.loads(out_path.read_text())
    else:
        result = {"provenance": provenance(pair, pair.device), "publishable": publishable,
                  "configs": {}}

    warmup = SMOKE["warmup"] if args.smoke else WARMUP
    repeats = SMOKE["repeats"] if args.smoke else REPEATS
    max_new = SMOKE["max_new"] if args.smoke else MAX_NEW

    # A calibration prompt for c.
    calib = render(load_prompts("prose", 1)[0], pair.tokenizer, chat_template=False).to(pair.device)
    result["c"] = measure_cost_ratio(pair.draft, pair.target, calib, pair.device,
                                     warmup=warmup, repeats=repeats)
    _c = result["c"]
    print(f"c (draft/target forward cost) = {_c['c_measured']:.4f} "
          f"(IQR {_c['c_iqr']:.4f}, p90 {_c['c_p90']:.4f})")
    if _c["c_measured"] > 0.3:
        print(f"!! c={_c['c_measured']:.3f} is HIGH -- expected ~0.1 for Qwen 0.5B/3B. "
              "A near-equal-size artifact would change the speedup story; check the pair.")

    # Chat-template common-mode FIRST -- fail fast on the assumption downstream rests on.
    if "chat_template_common_mode" not in result:
        result["chat_template_common_mode"] = ablation_chat_template_common_mode(pair, pair.device, max_new=max_new)
        print("chat-template:", result["chat_template_common_mode"]["_common_mode"]["verdict"])
        out_path.write_text(json.dumps(result, indent=2))

    gammas = [4] if args.smoke else [1, 2, 3, 4, 5, 6, 8]
    temps = [1.0] if args.smoke else [0.0, 0.7, 1.0]
    domains = ["prose"] if args.smoke else ["prose", "code", "math", "chat"]
    n_prompts = 2 if args.smoke else 12

    for domain in domains:
        for gamma in gammas:
            for temp in temps:
                key = f"{domain}_g{gamma}_t{temp}"
                if args.resume and key in result["configs"]:
                    continue
                result["configs"][key] = run_config(pair, pair.device, domain, gamma, temp,
                                                     n_prompts=n_prompts, warmup=warmup,
                                                     repeats=repeats, max_new=max_new)
                out_path.write_text(json.dumps(result, indent=2))   # checkpoint every config
                print(f"  {key}: speedup={result['configs'][key]['speedup_median']:.2f} "
                      f"alpha={result['configs'][key]['acceptance_rate_alpha']:.3f}")

    # Batch-size ablation (uses the ragged-acceptance batched decoder).
    if "batch_ablation" not in result:
        bs = [1, 2, 4] if args.smoke else [1, 2, 4, 8, 16, 32]
        result["batch_ablation"] = run_batch_ablation(
            pair, pair.device, batch_sizes=bs, warmup=warmup, repeats=repeats, max_new=max_new)
        out_path.write_text(json.dumps(result, indent=2))

    print(f"\nwrote {out_path} (publishable={publishable})")


if __name__ == "__main__":
    main()
