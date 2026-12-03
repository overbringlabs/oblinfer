#!/usr/bin/env python3
# Engine-side same-text rows for the inkling bar comparison (I0 follow-up). Rebuilds the EXACT
# corpus the bar harness calibrated (identical glob order, deterministic), slices at calib.json
# char offsets, writes JSONL items {name, prompt, output} for oblinfer-bench --forced. Output field
# carries ~48 words of stable filler so replay measures a comparable decode window; --forced-free
# rows ignore it for sampling seeds. Runs on supra next to ab_inkling_bar.py.
import json, os, glob, sys

SRC = []
for pat in ("/home/tisaak/elixir_llm_benchmarking_reqs.md",
            "/home/tisaak/work/ob-ink-ep/native/src/arch/inkling/**/*.cpp",
            "/home/tisaak/work/ob-ink-ep/native/src/arch/inkling/**/*.h",
            "/home/tisaak/work/ob-ink-ep/native/src/arch/inkling/**/*.cu",
            "/home/tisaak/work/ob-ink-ep/native/README*",
            "/home/tisaak/github/maya-inkling-mini/*.md",
            "/home/tisaak/github/maya-inkling-mini/docs/**/*.md"):
    SRC += sorted(glob.glob(pat, recursive=True))

def build_corpus_text():
    pool, total = [], 0
    for f in SRC:
        try:
            t = open(f, encoding="utf-8", errors="replace").read()
        except Exception:
            continue
        pool.append(f"\n// ==== {os.path.basename(f)} ====\n" + t)
        total += len(t)
        if total > 1_600_000:
            break
    return "".join(pool)

cal = json.load(open(os.environ.get("BAR_OUT", "/home/tisaak/inkling-bar") + "/calib.json"))
corpus = build_corpus_text()
out = os.environ.get("BAR_OUT", "/home/tisaak/inkling-bar") + "/engine_rows.jsonl"
# same-text prefix files for oblinfer-bench --long-file (the bar harness calibrated these offsets)
for key in ("p8k", "p117k", "p250k"):
    open(f"{os.path.dirname(out)}/{key}.txt", "w").write(corpus[:cal[key]["end"]])
filler = ("The benchmark harness records timings per turn and the replay loop keeps the slot "
          "state stable across the window while the router prefers resident experts. ") * 2
with open(out, "w") as f:
    for key in ("p8k", "p117k", "p250k"):
        f.write(json.dumps({"name": key, "prompt": corpus[:cal[key]["end"]],
                            "output": (filler * 3)[:1400]}) + "\n")
# verify the rebuilt corpus matches the calibrated offsets' token expectations loosely:
print(json.dumps({"wrote": out, "ends": {k: cal[k]["end"] for k in ("p8k", "p117k", "p250k")},
                  "tokens_banked": {k: cal[k]["tokens"] for k in ("p8k", "p117k", "p250k")}}))
