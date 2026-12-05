#!/usr/bin/env python3
"""Summarise a NEMOTRON_H_SPEC_TRACE JSONL file (one line per DFlash round).

The question it answers in one line: is the acceptance short because the drafter's tokens are still one position
off, or because they are unrelated to the trunk? A correctly aligned round accepts where drafts[i] == targets[i];
a drafter one position late shows drafts[i] == targets[i + 1] with no same-index hits at all.
"""
import argparse
import collections
import json
import sys


def load(path):
    rounds = []
    with open(path) as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rounds.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{lineno}: {exc}")
    return rounds


def summarise(rounds):
    same = ahead = behind = first_hit = 0
    rejected = collections.Counter()
    accepted = drafted = 0
    for r in rounds:
        drafts, targets = r["drafts"], r["targets"]
        accepted += r["accepted"]
        drafted += len(drafts)
        if r["rejected_at"] >= 0:
            rejected[r["rejected_at"]] += 1
        if drafts and targets and drafts[0] == targets[0]:
            first_hit += 1
        for i, d in enumerate(drafts):
            same += i < len(targets) and d == targets[i]
            ahead += i + 1 < len(targets) and d == targets[i + 1]
            behind += i > 0 and i - 1 < len(targets) and d == targets[i - 1]
    return {
        "rounds": len(rounds),
        "drafted": drafted,
        "accepted": accepted,
        "acceptance": round(accepted / drafted, 4) if drafted else None,
        "first_draft_hits": first_hit,
        "draft_eq_target_same_index": same,
        "draft_eq_target_one_ahead": ahead,
        "draft_eq_target_one_behind": behind,
        "rejected_at": dict(sorted(rejected.items())),
    }


def verdict(s):
    if not s["rounds"]:
        return "no rounds recorded"
    if s["accepted"]:
        return "aligned: the trunk accepted drafts at the same index"
    if s["draft_eq_target_one_ahead"] and not s["draft_eq_target_same_index"]:
        return "OFFSET: drafts match the target one position ahead - the drafter's rows are still one position late"
    if not s["draft_eq_target_same_index"] and not s["draft_eq_target_one_ahead"]:
        return "no match at any offset - the drafter's tokens are unrelated to the trunk; suspect the checkpoint or the feature path, not position"
    return "no acceptance, but drafts do match at the same index somewhere - read rejected_at"


def selftest():
    def rnd(pos, drafts, targets, accepted, rejected_at):
        return {"pos": pos, "width": len(drafts), "bonus": 7, "drafts": drafts, "targets": targets,
                "accepted": accepted, "rejected_at": rejected_at, "stepped": [pos], "next": 7}

    aligned = [rnd(10, [8, 9], [8, 9, 10], 2, -1)]
    shifted = [rnd(10, [9, 10], [8, 9, 10], 0, 0)]
    unrelated = [rnd(10, [5, 6], [8, 9, 10], 0, 0)]
    # The engine stops at the first mismatch, so an early rejection leaves targets shorter than drafts.
    early = [rnd(10, [5, 6], [8], 0, 0)]
    a, s, u, e = (summarise(x) for x in (aligned, shifted, unrelated, early))
    assert a["accepted"] == 2 and a["first_draft_hits"] == 1 and verdict(a).startswith("aligned"), a
    assert s["accepted"] == 0 and s["draft_eq_target_one_ahead"] == 2 and verdict(s).startswith("OFFSET"), s
    assert u["draft_eq_target_same_index"] == 0 and "unrelated" in verdict(u), u
    assert e["accepted"] == 0 and "unrelated" in verdict(e), e
    assert summarise([])["acceptance"] is None
    print("spec_trace selftest: ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("trace", nargs="?", help="JSONL written by NEMOTRON_H_SPEC_TRACE")
    ap.add_argument("--json", action="store_true", help="print the summary as one JSON object")
    ap.add_argument("--selftest", action="store_true", help="check the analyser on synthetic traces")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.trace:
        ap.error("trace is required unless --selftest")
    s = summarise(load(args.trace))
    if args.json:
        print(json.dumps(s))
        return
    print(f"rounds {s['rounds']}  drafted {s['drafted']}  accepted {s['accepted']}  "
          f"acceptance {s['acceptance']}  first-draft hits {s['first_draft_hits']}")
    print(f"draft==target: same index {s['draft_eq_target_same_index']}  "
          f"one ahead {s['draft_eq_target_one_ahead']}  one behind {s['draft_eq_target_one_behind']}")
    print(f"rejected at: {s['rejected_at'] or '-'}")
    print(verdict(s))


if __name__ == "__main__":
    main()
