"""Build benchmarks/prompts/{prose,code,math,chat}.jsonl from real, sourced text.

Runs on the Mac (data-prep only -- no model generation, no alpha/speedup numbers).
Each builder returns candidate Prompts with full provenance; the shared pipeline in
prompts_lib.finalize_set tokenizes with the Qwen tokenizer, filters to a common
length band, dedupes and samples.

    python benchmarks/build_prompts.py            # build all four
    python benchmarks/build_prompts.py --domain math

See prompts_lib for the contamination and length rationale. Sources:
  prose : obscure public-domain Project Gutenberg texts (less-canonical => shallow memorisation)
  code  : MIT/Apache Python repos CREATED AFTER 2024-09-19 (guaranteed unseen)
  math  : self-generated templated arithmetic (freshly randomised => definitionally unseen)
  chat  : OpenAssistant OASST1 human prompter turns (Apache-2.0; human-written, not model output)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import time

from prompts_lib import (
    PROMPTS_DIR,
    QWEN_RELEASE,
    Prompt,
    finalize_set,
    get_tokenizer,
    length_stats,
    write_set,
)


def _curl(url: str, timeout: int = 40, headers: list[str] | None = None) -> str:
    cmd = ["curl", "-sSL", "--max-time", str(timeout)]
    for h in headers or []:
        cmd += ["-H", h]
    cmd.append(url)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 10).stdout


# --------------------------------------------------------------------------
# math: templated arithmetic word problems -- self-generated, guaranteed unseen
# --------------------------------------------------------------------------
#
# Templates are HUMAN-STRUCTURED (the wording is authored here, once), and the
# NUMBERS are freshly randomised, so no specific instance can have been memorised.
# This dodges both traps at once: not LLM-prose (templates are hand-written), and
# not contaminated (random instances are new). The user endorsed exactly this.

# A mix of terse and longer templates so the math set spans -- rather than clusters
# at -- the common length band, letting length-matched sampling converge its median
# to the other domains'.
_MATH_TEMPLATES = [
    "What is {a} times {b}?",
    "Divide {a} by {b} and round to the nearest whole number.",
    "A shelf holds {b} rows of {a} books. How many books in total?",
    "Add {a} and {b}, then subtract 17.",
    "Tickets cost {a} dollars each. What do {b} tickets cost?",
    "A store has {a} boxes with {b} items in each box. How many items are there in total?",
    "A train travels {a} miles in {b} hours. What is its average speed in miles per hour?",
    "There are {a} students split evenly into {b} groups. How many students in each group?",
    "A recipe needs {a} grams of flour per loaf. How much flour is needed for {b} loaves?",
    "A garden is {a} metres long and {b} metres wide. What is its area in square metres?",
    "A factory makes {a} parts per hour. How many parts does it make in {b} hours?",
    "You have {a} sweets to share equally among {b} friends. How many does each friend get?",
]


def build_math(n: int = 240) -> list[Prompt]:
    rng = random.Random(20240919)
    out = []
    for i in range(n):
        tmpl = _MATH_TEMPLATES[i % len(_MATH_TEMPLATES)]
        a = rng.randint(12, 999)
        b = rng.randint(2, 99)
        text = tmpl.format(a=a, b=b)
        out.append(Prompt(
            text=text, domain="math", source="templated-arithmetic",
            license="CC0 (self-generated)",
            provenance=f"template#{i % len(_MATH_TEMPLATES)} a={a} b={b} seed=20240919",
            post_release=True,   # freshly generated now, after the release
        ))
    return out


# --------------------------------------------------------------------------
# code: MIT/Apache Python repos created AFTER the Qwen release -> surely unseen
# --------------------------------------------------------------------------


def build_code(n_repos: int = 25) -> list[Prompt]:
    q = "language:python+license:mit+created:>2024-10-01"
    api = f"https://api.github.com/search/repositories?q={q}&sort=updated&order=desc&per_page={n_repos}"
    data = json.loads(_curl(api, headers=["Accept: application/vnd.github+json"]) or "{}")
    repos = data.get("items", [])
    out: list[Prompt] = []
    for repo in repos:
        full = repo["full_name"]
        created = repo.get("created_at", "")
        # Pull the repo tree, find a python file, take function/class signature lines
        # as realistic "continue this" prefixes.
        tree = json.loads(_curl(
            f"https://api.github.com/repos/{full}/git/trees/HEAD?recursive=1",
            headers=["Accept: application/vnd.github+json"]) or "{}")
        pyfiles = [t["path"] for t in tree.get("tree", [])
                   if t.get("path", "").endswith(".py") and t.get("size", 0) < 40000][:3]
        for path in pyfiles:
            raw = _curl(f"https://raw.githubusercontent.com/{full}/HEAD/{path}")
            lines = raw.splitlines()
            for idx, line in enumerate(lines):
                m = re.match(r"^(?:    )?(def |class |async def )([^\n]{4,90})", line)
                if not m:
                    continue
                sig = line.strip()
                if not sig.endswith(":") or "test" in sig.lower():
                    continue
                # A bare signature is often only ~12 tokens; append the first body
                # line (indented) so the prompt is a realistic multi-line "continue
                # this" prefix in the common length band, not an outlier-short stub.
                text = sig
                if idx + 1 < len(lines):
                    nxt = lines[idx + 1].rstrip()
                    if nxt.strip() and (nxt.startswith("    ") or nxt.startswith("\t")):
                        text = sig + "\n" + nxt
                out.append(Prompt(
                    text=text, domain="code", source="github",
                    license=repo.get("license", {}).get("spdx_id", "MIT"),
                    provenance=f"{full}@HEAD:{path} created={created}",
                    post_release=created > QWEN_RELEASE,
                ))
            time.sleep(0.3)
        if len(out) > 200:
            break
    return out


# --------------------------------------------------------------------------
# prose: obscure public-domain Project Gutenberg texts
# --------------------------------------------------------------------------


def build_prose(gutenberg_ids: list[int] | None = None) -> list[Prompt]:
    # Deliberately not the most-downloaded classics: less-canonical texts are less
    # heavily duplicated in web crawl, so shallower memorisation. These are older
    # public-domain works (pre-release), but their obscurity keeps memorisation low
    # and, crucially, comparable to the other domains rather than an outlier.
    ids = gutenberg_ids or [4217, 8710, 13529, 20748, 27681, 33283, 41267, 50133,
           7841, 11921, 16389, 22120, 28054, 35688, 43936, 51293]
    out: list[Prompt] = []
    for gid in ids:
        raw = _curl(f"https://www.gutenberg.org/files/{gid}/{gid}-0.txt") or \
              _curl(f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt")
        if not raw:
            continue
        body = re.split(r"\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG", raw)
        body = body[-1] if len(body) > 1 else raw
        body = re.split(r"\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG", body)[0]
        # Sentence-ish prefixes: take the first clause of substantial sentences.
        for sent in re.split(r"(?<=[.!?])\s+", body):
            sent = re.sub(r"\s+", " ", sent).strip()
            words = sent.split()
            if 8 <= len(words) <= 30 and sent[:1].isupper() and '"' not in sent[:2]:
                prefix = " ".join(words[: min(len(words), 22)])
                out.append(Prompt(
                    text=prefix, domain="prose", source="project-gutenberg",
                    license="Public Domain (US)",
                    provenance=f"gutenberg#{gid}",
                    post_release=False,
                ))
    return out


# --------------------------------------------------------------------------
# chat: OpenAssistant OASST1 human prompter turns (Apache-2.0, human-written)
# --------------------------------------------------------------------------


def build_chat(limit: int = 8000) -> list[Prompt]:
    import gzip
    import io

    url = ("https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/"
           "2023-04-12_oasst_ready.trees.jsonl.gz")
    raw = subprocess.run(["curl", "-sSL", "--max-time", "120", url],
                         capture_output=True, timeout=140).stdout
    out: list[Prompt] = []
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
        for i, line in enumerate(gz):
            if i > limit or len(out) > 400:
                break
            try:
                tree = json.loads(line)
            except Exception:
                continue
            prompt_node = tree.get("prompt", {})
            # The root prompter message is the human's opening turn.
            if prompt_node.get("role") == "prompter" and prompt_node.get("lang") == "en":
                text = re.sub(r"\s+", " ", prompt_node.get("text", "")).strip()
                mid = prompt_node.get("message_id", "?")
                if text:
                    out.append(Prompt(
                        text=text, domain="chat", source="oasst1",
                        license="Apache-2.0",
                        provenance=f"oasst1:{mid}",
                        post_release=False,
                    ))
    return out


# --------------------------------------------------------------------------
# post-release, same-domain references for the contamination probe
# --------------------------------------------------------------------------
#
# The within-source held-out set (built above) is BLIND to whole-source
# memorization: for a pre-release source, if Qwen memorised the source it memorised
# the held-out items too, so both are depressed and the delta reads ~0 -- a false
# "clean". The fix is a SAME-DOMAIN, GUARANTEED-UNSEEN reference: text created after
# the 2024-09-19 release. If a pre-release prompt set sits well below its matched
# post-release reference at similar length, that is whole-source memorization the
# delta cannot see. Only the two PRE-RELEASE domains (prose, chat) need this;
# math/code prompts are already post-release.
#
# Both references come from Wikipedia (the reliable post-release permissive source).
# Register caveats, documented in PROVENANCE:
#   prose : modern EXPOSITORY prose (new article leads) vs the OLD LITERARY prompts
#           -- a real era/register gap, so the prose probe is the weakest; a LARGE
#           gap is suggestive, a small one inconclusive.
#   chat  : recent human questions (Teahouse) vs OASST human questions -- close
#           register (informal Q&A), minimal era gap; the cleaner of the two.


def _wiki_api(params: str) -> dict:
    url = f"https://en.wikipedia.org/w/api.php?{params}&format=json"
    try:
        return json.loads(_curl(url, headers=["User-Agent: specdec-benchmark/1.0"]) or "{}")
    except Exception:
        return {}


def build_prose_ref() -> list[Prompt]:
    """REGISTER-MATCHED post-release prose: Gutenberg books POSTED after 2024-09-19.

    The prose PROMPTS are obscure Gutenberg literary prose. A modern-expository
    reference (Wikipedia) would confound register with memorization -- worse, in the
    WRONG direction: expository prose is intrinsically lower-surprisal than literary,
    so the register gap RAISES prompt surprisal while memorization LOWERS it, and the
    two cancel, letting a memorised set read as clean. So the reference must be the
    SAME register: obscure Gutenberg literary prose, differing from the prompts only
    in that it was POSTED after the release and so is far less likely to be in the
    crawl.

    Caveat (documented, and attached to the number): Gutenberg's "posted" date is the
    DIGITISATION date, not authorship -- the works are old. The unseen guarantee rests
    on the book being absent from Gutenberg (the canonical source for these texts) at
    pretraining-crawl time; recently-digitised obscure books are often their first
    online appearance. Weaker than the "created-after" guarantee the code/math sets
    have, but the register now matches, which is the failure this fixes.
    """
    recent = _curl("https://www.gutenberg.org/browse/recent/last30")
    ids = [int(m) for m in re.findall(r'href="/ebooks/(\d+)"', recent)]
    ids = [g for g in dict.fromkeys(ids) if g > 78000][:30]   # 78000+ = posted well post-cutoff
    out: list[Prompt] = []
    for gid in ids:
        raw = _curl(f"https://www.gutenberg.org/files/{gid}/{gid}-0.txt") or \
              _curl(f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt")
        if not raw:
            continue
        body = re.split(r"\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG", raw)
        body = body[-1] if len(body) > 1 else raw
        body = re.split(r"\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG", body)[0]
        for sent in re.split(r"(?<=[.!?])\s+", body):
            sent = re.sub(r"\s+", " ", sent).strip()
            words = sent.split()
            if 8 <= len(words) <= 30 and sent[:1].isupper() and '"' not in sent[:2]:
                out.append(Prompt(
                    text=" ".join(words[: min(len(words), 22)]), domain="prose",
                    source="gutenberg-post-release", license="Public Domain (US)",
                    provenance=f"gutenberg#{gid} (posted post-2024-09-19; digitisation date)",
                    post_release=True))
        if len(out) > 200:
            break
    return out


def build_chat_ref() -> list[Prompt]:
    """Post-release human questions: first lines of recent Wikipedia Teahouse/Help-desk threads."""
    out: list[Prompt] = []
    for page in ("Wikipedia:Teahouse", "Wikipedia:Help_desk",
                 "Wikipedia:Reference_desk/Miscellaneous",
                 "Wikipedia:Reference_desk/Language"):
        data = _wiki_api(f"action=parse&page={page}&prop=wikitext")
        wt = data.get("parse", {}).get("wikitext", {}).get("*", "")
        # Each == Heading == starts a thread; the following prose lines are the human
        # question. Take the first substantial sentence of each thread.
        for block in re.split(r"\n==[^=].*?==\n", wt)[1:]:
            block = re.sub(r"\{\{[^}]*\}\}", "", block)
            block = re.sub(r"\[\[([^\]|]*\|)?([^\]]*)\]\]", r"\2", block)
            block = re.sub(r"'''?|<[^>]+>|~~~~|\[https?://\S+ ?", "", block)
            for sent in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", block).strip()):
                words = sent.split()
                if 8 <= len(words) <= 26 and any(c.isalpha() for c in sent):
                    out.append(Prompt(
                        text=sent.strip(), domain="chat", source="wikipedia-refdesk",
                        license="CC BY-SA 4.0",
                        provenance=f"{page} thread (current, post-2024-09-19)",
                        post_release=True))
                    break
    return out


BUILDERS = {"math": build_math, "code": build_code, "prose": build_prose, "chat": build_chat}
REF_BUILDERS = {"prose": build_prose_ref, "chat": build_chat_ref}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=list(BUILDERS) + ["all"], default="all")
    ap.add_argument("--target", type=int, default=50)
    args = ap.parse_args()

    tok = get_tokenizer()
    domains = list(BUILDERS) if args.domain == "all" else [args.domain]
    summary = {}
    for d in domains:
        print(f"building {d} ...", flush=True)
        cands = BUILDERS[d]()
        kept, held = finalize_set(d, cands, tok, target=args.target)
        write_set(d, kept)
        if held:
            write_set(f"{d}_holdout", held)
        stats = length_stats(kept)
        post = sum(1 for p in kept if p.post_release)
        summary[d] = {**stats, "post_release": post, "source": kept[0].source,
                      "license": kept[0].license, "holdout_n": len(held)}
        print(f"  {d}: n={stats['n']} tokens[min={stats['min']} med={stats['median']} "
              f"max={stats['max']}] post_release={post}/{stats['n']} holdout={len(held)}",
              flush=True)

    # Same-domain post-release references for the pre-release domains (prose, chat).
    # These give the probe a guaranteed-unseen, register-matched anchor that the
    # within-source held-out cannot -- see REF_BUILDERS above.
    if args.domain in ("all",) + tuple(REF_BUILDERS):
        for d, builder in REF_BUILDERS.items():
            if args.domain not in ("all", d):
                continue
            print(f"building {d} post-release reference ...", flush=True)
            kept, _ = finalize_set(f"{d}_ref", builder(), tok, target=min(args.target, 30), holdout=0)
            write_set(f"{d}_ref_post", kept)
            st = length_stats(kept)
            summary.setdefault(d, {})["ref_post"] = {
                "n": st["n"], "median": st["median"], "source": kept[0].source,
                "post_release": sum(1 for p in kept if p.post_release)}
            print(f"  {d}_ref_post: n={st['n']} med={st['median']} src={kept[0].source}",
                  flush=True)

    (PROMPTS_DIR / "_length_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nwrote", PROMPTS_DIR)


if __name__ == "__main__":
    main()
