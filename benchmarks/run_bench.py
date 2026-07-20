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
import time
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
REPEATS = 20      # --full only
MAX_NEW = 128     # --full only

# Default (star-ablation) timing knobs: right-sized for one clean free-tier T4 session.
# n_prompts stays 12 -- per-domain alpha is a headline result and its CI must not widen.
# repeats is the safe lever: alpha is measured once per prompt OUTSIDE the timing loop
# (see run_config), so cutting repeats leaves alpha untouched and only widens the
# timing-median IQR slightly. max_new, by contrast, sets how many accept/reject
# decisions each prompt contributes to alpha, so trimming it WOULD thin alpha -- hence
# it is dropped only modestly (128 -> 96), and repeats carries the rest via --repeats.
STAR_REPEATS = 12
STAR_MAX_NEW = 96

# Star ablation about an anchor: vary ONE axis at a time instead of the full
# cross-product. Every curve the write-up needs -- speedup-vs-gamma, cross-domain alpha,
# temperature -- is still traced, at ~1/7 the config count (12 vs 84). The three axes
# intersect at the anchor, which is run exactly once (dedup below).
STAR_ANCHOR = ("prose", 4, 1.0)          # (domain, gamma, temperature)
STAR_GAMMAS = [1, 2, 3, 4, 5, 6, 8]
STAR_DOMAINS = ["prose", "code", "math", "chat"]
STAR_TEMPS = [0.0, 0.7, 1.0]

# --full: the dense cross-product (the original 84-config grid).
FULL_GAMMAS = [1, 2, 3, 4, 5, 6, 8]
FULL_TEMPS = [0.0, 0.7, 1.0]
FULL_DOMAINS = ["prose", "code", "math", "chat"]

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
               warmup=WARMUP, repeats=REPEATS, max_new=MAX_NEW, tag="", verbose=False) -> dict:
    prompts = load_prompts(domain, n_prompts)
    base_tok_s, spec_tok_s = Timing(), Timing()
    base_lat, spec_lat = Timing(), Timing()
    spec_ttft = Timing()
    alpha_acc = alpha_eval = 0
    accepted_lengths: dict[str, int] = {}
    reset_peak_memory(device)

    for i, text in enumerate(prompts):
        if verbose:
            # Per-prompt heartbeat: at ~1-2 min/prompt this is what tells a live run
            # apart from a hang. flush=True because Colab block-buffers a long cell.
            print(f"    {tag} prompt {i + 1}/{len(prompts)} ({time.strftime('%H:%M:%S')})", flush=True)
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
        # c(B): the decode-step cost ratio AT THIS BATCH SIZE, co-located with the
        # speedup at this B. This is the whole point of measuring c(B) -- if it falls
        # toward the ~0.17 FLOP ratio as B grows (draft amortises launch overhead, both
        # forwards go compute-bound), that shows the B=1 headline c was launch-bound and
        # the batched speedup story must be read against c(B), not a single scalar.
        c_b = measure_cost_ratio(pair.draft, pair.target, ids, device,
                                 warmup=warmup, repeats=repeats, prime_len=64, batch_size=B)
        out[f"B{B}"] = {
            "batch_size": B,
            "baseline_tokens_per_s": base_tps.to_dict(),
            "speculative_tokens_per_s": spec_tps.to_dict(),
            "speedup_median": spec_tps.median / base_tps.median if base_tps.median else float("nan"),
            "gather_fraction_of_iteration": rp.stats["gather_fraction"],
            "c_at_batch": c_b,
            "peak_memory_bytes": peak_memory_bytes(device),
        }
        print(f"  B={B}: speedup={out[f'B{B}']['speedup_median']:.2f} "
              f"gather_frac={rp.stats['gather_fraction']:.1%} "
              f"c(B={B})={c_b['c_measured']:.3f} "
              f"(draft={c_b['draft_forward_median_s'] * 1e3:.1f}ms "
              f"target={c_b['target_forward_median_s'] * 1e3:.1f}ms)", flush=True)
    return out


def render_text(text: str, tokenizer) -> str:
    if has_chat_template(tokenizer):
        return tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                             tokenize=False, add_generation_prompt=True)
    return text


def build_sweep(smoke: bool, full: bool) -> tuple[list[tuple], str]:
    """The ordered, deduped list of (domain, gamma, temp) configs to time.

    Default is a STAR ablation about STAR_ANCHOR (vary one axis at a time); --full is the
    dense cross-product. The anchor is shared by all three star axes, so it is emitted
    once -- giving 7 (gamma) + 3 (the non-anchor domains) + 2 (the non-anchor temps) = 12.
    """
    if smoke:
        return [("prose", 4, 1.0)], "smoke (1 config)"
    if full:
        sweep = [(d, g, t) for d in FULL_DOMAINS for g in FULL_GAMMAS for t in FULL_TEMPS]
        return sweep, f"FULL cross-product {len(FULL_DOMAINS)}x{len(FULL_GAMMAS)}x{len(FULL_TEMPS)}"

    anchor_d, anchor_g, anchor_t = STAR_ANCHOR
    seen: dict = {}
    sweep: list[tuple] = []

    def add(d, g, t) -> None:
        if (d, g, t) not in seen:
            seen[(d, g, t)] = True
            sweep.append((d, g, t))

    for g in STAR_GAMMAS:            # gamma curve   (anchor domain + temp)
        add(anchor_d, g, anchor_t)
    for d in STAR_DOMAINS:           # cross-domain  (anchor gamma + temp)
        add(d, anchor_g, anchor_t)
    for t in STAR_TEMPS:             # temperature   (anchor domain + gamma)
        add(anchor_d, anchor_g, t)
    return sweep, f"STAR ablation (anchor {anchor_d}/g{anchor_g}/T{anchor_t})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="bench-t4")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny run to test the harness logic")
    ap.add_argument("--full", action="store_true",
                    help="the full 84-config cross-product at 20 repeats / 128 tok "
                         "(hours; NOT free-tier). Default is the 18-config star ablation.")
    ap.add_argument("--repeats", type=int, default=None,
                    help="override timed repeats (alpha is unaffected -- it is measured "
                         "once per prompt outside the timing loop). Lower this to fit a "
                         "slow/contended T4 under budget.")
    ap.add_argument("--max-new", type=int, default=None, dest="max_new",
                    help="override max_new_tokens (note: this thins per-prompt alpha).")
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

    if args.smoke:
        warmup, repeats, max_new = SMOKE["warmup"], SMOKE["repeats"], SMOKE["max_new"]
    elif args.full:
        warmup, repeats, max_new = WARMUP, REPEATS, MAX_NEW
    else:
        warmup, repeats, max_new = WARMUP, STAR_REPEATS, STAR_MAX_NEW
    # Explicit CLI overrides win over the mode defaults (tune for the T4's contention).
    if args.repeats is not None:
        repeats = args.repeats
    if args.max_new is not None:
        max_new = args.max_new

    # Headline c: the DECODE-regime cached single-token cost ratio at B=1, cache primed
    # to 64 tokens (metrics.measure_cost_ratio). This is the launch-bound-regime value;
    # the compute-bound story is c(B), measured per batch size in the ablation below.
    print(f"[c] measuring decode-step cost ratio at B=1 (cache primed to 64 tok, "
          f"{warmup}+{repeats} reps)...", flush=True)
    _t0 = time.perf_counter()
    calib = render(load_prompts("prose", 1)[0], pair.tokenizer, chat_template=False).to(pair.device)
    result["c"] = measure_cost_ratio(pair.draft, pair.target, calib, pair.device,
                                     warmup=warmup, repeats=repeats, prime_len=64, batch_size=1)
    _c = result["c"]
    print(f"[c] done in {time.perf_counter() - _t0:.0f}s: "
          f"c(B=1, launch-bound regime) = {_c['c_measured']:.4f} "
          f"(IQR {_c['c_iqr']:.4f}, p90 {_c['c_p90']:.4f}); "
          f"draft={_c['draft_forward_median_s'] * 1e3:.1f}ms target={_c['target_forward_median_s'] * 1e3:.1f}ms",
          flush=True)
    if _c["c_measured"] > 0.3:
        print(f"!! c={_c['c_measured']:.3f} at B=1 -- this is the LAUNCH-BOUND regime "
              "(both forwards bounded by per-call overhead, not FLOPs; the 0.5B/3B FLOP "
              "ratio ~0.17 is the compute-bound floor). NOT necessarily a pair artifact. "
              "Read c(B) in the batch ablation: if it falls toward ~0.17 as B grows, the "
              "B=1 value was launch-bound and the batched speedup must be read against c(B).",
              flush=True)

    # Chat-template common-mode FIRST -- fail fast on the assumption downstream rests on.
    if "chat_template_common_mode" not in result:
        print("[chat-template] common-mode ablation (4 domains x 2 modes)...", flush=True)
        _t0 = time.perf_counter()
        result["chat_template_common_mode"] = ablation_chat_template_common_mode(pair, pair.device, max_new=max_new)
        print(f"[chat-template] done in {time.perf_counter() - _t0:.0f}s -- "
              f"{result['chat_template_common_mode']['_common_mode']['verdict']}", flush=True)
        out_path.write_text(json.dumps(result, indent=2))

    n_prompts = 2 if args.smoke else 12
    sweep, grid_desc = build_sweep(args.smoke, args.full)
    total = len(sweep)
    print(f"\nsweep: {grid_desc} = {total} configs; each = {n_prompts} prompts x "
          f"({warmup} warmup + {repeats} timed) reps x {max_new} tok, baseline+spec interleaved",
          flush=True)
    sweep_t0 = time.perf_counter()
    for idx, (domain, gamma, temp) in enumerate(sweep, start=1):
        key = f"{domain}_g{gamma}_t{temp}"
        if args.resume and key in result["configs"]:
            print(f"[{idx}/{total}] {key} SKIP (already on disk)", flush=True)
            continue
        print(f"[{idx}/{total}] {key} START {time.strftime('%H:%M:%S')}", flush=True)
        cfg_t0 = time.perf_counter()
        result["configs"][key] = run_config(pair, pair.device, domain, gamma, temp,
                                             n_prompts=n_prompts, warmup=warmup,
                                             repeats=repeats, max_new=max_new,
                                             tag=f"[{idx}/{total}] {key}", verbose=True)
        dt = time.perf_counter() - cfg_t0
        out_path.write_text(json.dumps(result, indent=2))   # checkpoint every config
        print(f"[{idx}/{total}] {key} DONE in {dt:.0f}s "
              f"(sweep elapsed {(time.perf_counter() - sweep_t0) / 60:.1f}min): "
              f"speedup={result['configs'][key]['speedup_median']:.2f} "
              f"alpha={result['configs'][key]['acceptance_rate_alpha']:.3f}", flush=True)

    # Batch-size ablation (uses the ragged-acceptance batched decoder).
    if "batch_ablation" not in result:
        bs = [1, 2, 4] if args.smoke else [1, 2, 4, 8, 16, 32]
        print(f"\n[batch] ablation + c(B) over B={bs} {time.strftime('%H:%M:%S')}", flush=True)
        _t0 = time.perf_counter()
        result["batch_ablation"] = run_batch_ablation(
            pair, pair.device, batch_sizes=bs, warmup=warmup, repeats=repeats, max_new=max_new)
        print(f"[batch] done in {(time.perf_counter() - _t0) / 60:.1f}min", flush=True)
        out_path.write_text(json.dumps(result, indent=2))

    print(f"\nwrote {out_path} (publishable={publishable})")


if __name__ == "__main__":
    main()
