# Pinned-env validation hides the shipped default

2026-12-02, qwen38 route B.

Every prefill row for two days pinned `QWEN38_PREFILL_CHUNK=64` (and later 128) in its run
environment — battery, gate rows, margins, k-grid, all green. The engine's ACTUAL default in
`prefill.cu` was `chunk_rows = kBatchMax` (8-row step_batch chain), and no serving launcher injects
any env. First zero-pin run at 117k (w-ses4, 2026-12-02): spec-vs-plain identity diverges at index 5
— the ids contract the whole gate exists to protect was violated on the production path while the
test path was green. The legacy mid row confirmed it too (diverge@35).

Rules extracted:

1. A config flag with a code default and an env override is TWO configurations. Validate the default,
   not the override; or make the test read the default (zero-pin run) at least once per milestone.
2. When flipping defaults (mma/flash/width), re-run at least one deep row with NO env pins —
   that run is the product.
3. Launcher audit: grep the deploy surface (manifests, units, scripts) for what actually sets env —
   "the battery pins it" is not "the server sets it".

Cost: one broken shipped path that days of green gates did not see. Fixed by 3293a42 (wide chunk
becomes the default; 8-row pinned stays as the bisection escape hatch).
