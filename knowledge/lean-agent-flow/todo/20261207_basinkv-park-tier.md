---
id: T-20261207-10
date: 2026-12-07
status: parked
trigger: seal wave W2 merged (park spans exist as sealed blocks), or an agent-workflow product ask
  makes multi-conversation restore load-bearing.
areas: [inkling, serving, capacity, scope]
question: Port BasinKV's host/NVMe conversation-tier formats (Apache-2.0) as oblinfer's park store?
---

# BasinKV tier-as-park (not tier-as-paging)

Per-step sparse residency is NOT the plan for B=1 on 13/6 GB/s links (analysis: R-20261207-04 §7;
if this is ever rejected outright it moves to wontdo/). What IS valuable once seal2 lands:

- Parked conversation = sealed blocks + aux + sink/ring + recurrent states. Inkling @1M = ~1.23 GiB
  -> multiple parks fit supra's 16 GB host (today `--park-mb 0`: one fp8 park at 262k = 2.1 GiB,
  and the 250k re-prefill alternative costs 49.9 s).
- BasinKV formats are directly liftable (Apache-2.0, cite in NOTICE): OKVP1/OKVS1 block-chained
  content-addressed store (`ssd_tier.py` + `prefix_cache.py`), cross-conversation prefix dedup,
  hybrid recurrent-state snapshots at exact token boundaries (`MambaSpec` idea — our GDN/conv states
  need exactly this), `streaming_prefill`'s O(1)-VRAM tile idea for cold 1M prompts.
- Restore cost: sealed bytes / PCIe = ~1-2 s @1M vs 50 s re-prefill; follow-up turns then only
  prefill the new tail (generator already has the parked/prefill-rest branch).

Effort: host-side only (~800-1.2k LOC C++), no kernels; decide `--park-dir` semantics + eviction.
