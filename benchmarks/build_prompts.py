"""Builds benchmarks/prompts/{prose,code,math,chat}.jsonl from real text with known
sources.

Runs on the Mac and only prepares data. Each builder returns candidate Prompts with
their source and license. prompts_lib.finalize_set tokenizes them with the Qwen
tokenizer, filters to a common length range, removes duplicates and samples.

  python benchmarks/build_prompts.py            # build all four
  python benchmarks/build_prompts.py --domain math

prompts_lib explains the contamination and length rules. Sources:
  prose : lesser-known public-domain Project Gutenberg texts (less likely to be memorised)
  code  : MIT/Apache Python repos created after 2024-09-19 (can't have been seen)
  math  : arithmetic from templates with fresh random numbers (can't have been seen)
  chat  : OpenAssistant OASST1 human prompter turns (Apache-2.0, not model output)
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
# math: arithmetic word problems from templates
# --------------------------------------------------------------------------
#
# The wording is fixed below and the numbers are random, so no prompt can have been
# memorised and none is written by a language model.

# Short and longer templates, so the set covers the common length range and its median
# can match the other domains.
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
            post_release=True,  # generated now, after the release
        ))
    return out


# --------------------------------------------------------------------------
# code: MIT/Apache Python repos created after the Qwen release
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
        # Pull the repo tree, find a Python file and take function/class signatures as
        # "continue this" prefixes.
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
                # A signature alone is often only ~12 tokens. Add the first line of the
                # body so the prompt is multi-line and falls in the common length range.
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
    # Not the most-downloaded classics. Lesser-known texts are copied less often on the
    # web, so they should be memorised less. They are all from before the release.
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
        # Take the first clause of longer sentences.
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
# post-release references from the same domain, for the contamination probe
# --------------------------------------------------------------------------
#
# The held-out set comes from the same source as the prompts. If Qwen memorised a
# pre-release source as a whole, it memorised the held-out items too, and the delta is
# ~0 even though the set isn't clean. So prose and chat also get a reference made of
# text from after the 2024-09-19 release. If the prompts score well below it at a
# similar length, the source was memorised. math and code prompts are post-release
# already.
#
#   prose : Gutenberg books posted after the release, in the same literary style
#   chat  : recent Wikipedia help-page questions, close in style to the OASST questions
#
# See PROVENANCE.md for the limits of each.


def _wiki_api(params: str) -> dict:
    url = f"https://en.wikipedia.org/w/api.php?{params}&format=json"
    try:
        return json.loads(_curl(url, headers=["User-Agent: specdec-benchmark/1.0"]) or "{}")
    except Exception:
        return {}


def build_prose_ref() -> list[Prompt]:
    """Post-release prose: Gutenberg books posted after 2024-09-19.

    The prose prompts are literary, so the reference has to be literary too. Modern
    expository text such as Wikipedia has lower surprisal than literary text. That
    raises the prompts' relative surprisal while memorisation lowers it, and the two can
    cancel, so a memorised set could look clean.

    Limitation, also saved with the results: the "posted" date is when Gutenberg
    digitised the book, not when it was written. The text counts as unseen only if it
    wasn't on Gutenberg when the training data was collected. This is weaker than for
    the code and math sets.
    """
    recent = _curl("https://www.gutenberg.org/browse/recent/last30")
    ids = [int(m) for m in re.findall(r'href="/ebooks/(\d+)"', recent)]
    ids = [g for g in dict.fromkeys(ids) if g > 78000][:30]  # 78000+ = posted well after the release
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
        # Each == Heading == starts a thread, followed by the human question. Take the
        # first long sentence of each thread.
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

    # Post-release references for prose and chat. See REF_BUILDERS above.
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
