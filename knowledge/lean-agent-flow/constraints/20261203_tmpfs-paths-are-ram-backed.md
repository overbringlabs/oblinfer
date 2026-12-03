---
id: C-20261203-01
date: 2026-12-03
status: standing
areas: [fleet, infra]
question: Which host paths are RAM-backed and must never receive downloads or big artifacts?
---

# tmpfs trap: turbo AND supra /tmp are RAM-backed — downloads go to disk only

Isaak's standing rule (2026-12-03, after a past OOM): on **turbo** (this workstation) `~/.cache` and
`/tmp` are tmpfs. Measured same day: **supra's `/tmp` is tmpfs too** (`mount | grep /tmp`), while
`/DATA/llm` is a 4 GB-class+ btrfs NVMe mount with ~177 G free on root. Consequences:

- HuggingFace downloads: set `HF_HOME` to a `/DATA/...` path on any remote run; never let a cache
  land in `~/.cache` on turbo or `/tmp` anywhere — the bytes count against 16 GB of RAM and the box
  OOMs mid-download.
- Gate artifacts (logs, markers, dumps): the house pattern `/home/tisaak/<name>/` on supra is
  disk-backed — keep using it (`/home/tisaak/qwen38-par/`, `/home/tisaak/work/...`).
- Scratch scripts via ssh here-docs into /tmp are fine (kilobytes); anything ≥100 MB is not.
