"""Phase 5 benchmark harness — the ONLY source of timing numbers (Colab T4).

Status: SCAFFOLD. The timing loop and ablations are being built; nothing here has
produced a committed number yet. Every metric is TODO until a real T4 run writes it
to results/ with publishable/provenance stamped.

Design commitments carried in from earlier phases (do not silently drop):

* Timing correctness. `specdec.device.sync(device)` before AND after every timed
  region (CUDA launches are async), `torch.inference_mode()` everywhere, >=5 warmup
  iterations discarded, >=20 timed repeats reported as median + IQR (never mean).
  Non-CUDA runs are tagged "publishable": false and print a loud banner.

* Interleave baseline and speculative within a config (Colab clocks drift across a
  session; interleaving makes the drift common-mode so the speedup ratio stays valid).

* Checkpoint after every config; `--resume` skips configs already on disk (free
  sessions get preempted without warning).

* Log GPU name, driver, torch version, dtype, attn impl, commit SHA, Colab runtime
  tag, and the vocab mask floor into every results JSON.

* The vocab mask (mask_id_floor from the loaded pair) is applied on every generation
  -- Qwen has untrained padding rows AND specials in the len(tokenizer) gap.

Ablations (Phase 5): gamma sweep, temperature sweep, draft-size, domain, batch size
{1,2,4,8,16,32}. Prompts come from benchmarks/prompts/{domain}.jsonl.
"""

from __future__ import annotations

import argparse


# --------------------------------------------------------------------------
# FIRST-CLASS LINE ITEM: chat-template common-mode verification
# --------------------------------------------------------------------------
#
# Qwen2.5 is an instruct model; the benchmark applies its chat template UNIFORMLY
# across all four domains. "Uniform => common-mode => does not confound the
# cross-domain alpha comparison" is a CLAIM, and it licenses every cross-domain alpha
# number, so it is verified here rather than assumed -- the same move as calibrating
# the shadow-check tau instead of hardcoding it.
#
# This has a dedicated function and a dedicated results file so it cannot quietly
# fall off when the sweep gets busy. It MUST run (and pass, or be reported as a
# finding) before any cross-domain alpha comparison in the README is trusted.


def ablation_chat_template_common_mode(pair, prompts_by_domain, gamma: int = 4,
                                       n_per_domain: int = 12) -> dict:
    """Measure alpha WITH and WITHOUT the chat template, per domain.

    If the template's effect on alpha (alpha_templated - alpha_raw) is roughly
    constant across domains, the common-mode assumption holds and the cross-domain
    comparison is licensed -- cite this check. If it VARIES across domains, that
    template x domain interaction is itself a finding and the cross-domain alpha
    numbers must be qualified.

    Writes results/chat_template_common_mode.json. Cheap (a small subset), so it is
    not an excuse to skip -- it is the gate on the domain ablation's validity.

    TODO(phase5): implement once the timing/generation loop below exists. It reuses
    the same generate_speculative path with two prompt renderings:
        raw:       the prompt text as-is
        templated: tokenizer.apply_chat_template([{role:'user', content:text}], ...)
    and reports per-domain alpha for each, plus the per-domain delta and its spread.
    """
    raise NotImplementedError("phase5: chat-template common-mode ablation")


# --------------------------------------------------------------------------
# Core timing loop + ablations -- TODO(phase5)
# --------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="bench-t4")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--ablation", choices=[
        "gamma", "temperature", "draft-size", "domain", "batch", "chat-template", "all"],
        default="all")
    ap.parse_args()
    raise SystemExit(
        "run_bench.py is a Phase 5 scaffold; the timing loop is not implemented yet. "
        "No timing number exists until a real T4 run writes it to results/."
    )


if __name__ == "__main__":
    main()
