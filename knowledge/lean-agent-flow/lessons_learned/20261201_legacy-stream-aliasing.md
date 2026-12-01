---
id: L-20261201-02
date: 2026-12-01
status: standing
areas: [qwen35moe, gpu, multi-gpu, streams]
rule: The legacy default stream is a per-device alias, not a program-wide order. In a two-card mode where the roles swap cards mid-step, anchoring any part of the pipeline on `nullptr`/legacy while another part rides a non-blocking stream silently loses ordering. Give each card a private stream and use it consistently — half a migration (stream created, some paths still on legacy) is worse than none.
---

# Layer mode's nondeterminism was legacy-stream aliasing

## Symptom

`model_qwen35moe_decoder` SPLIT_MODE=layer: two instances in one process disagreed on greedy ids
(idx4 flip), the same binary across processes produced different logits hashes from **step 0**, and
per-layer dumps localized the first divergence to layers 20-21 — card 1's territory. memcheck: no
invalid accesses. All bindings printed on the right cards. Any per-stage synchronization (probe
memcpys, `QWEN35MOE_DRAIN` device-syncs at step entry) made pairs agree; LAUNCH_BLOCKING alone
sometimes did not.

## Cause

`ensure_layer_roles` captured `streams_[0] = s_` = **NULL** — the legacy default stream — and every
card-0 stage rode it while card 1 rode the non-blocking `s1_`. The legacy stream's implicit-sync
property exists per device and only against blocking streams; as the roles swapped `dev0_`/`s_`
mid-step, "the current device's legacy stream" meant different things at different moments, and the
handoff syncs (`cudaStreamSynchronize(streams_[prev])`) could not order what was never on that
stream. ep mode never hit it because its card-0 stream is process-wide-stable.

## Fix (commit this change)

Per-card private non-blocking streams (`layer_streams_[2]`) created at role-arming, and **all**
layer-mode launches moved onto them: `reseed_span0` sets `s_ = streams_[0]` on both the no-switch
and switch paths (step() resets `s_ = nullptr` every call, which must be re-asserted, not trusted).
Teardown destroys them on their own devices. The first attempt kept `streams_[0] = s_` for span 0
with a private stream only for span 1, and the batch-vs-step tolerance blew up (1.3e-1 drift) —
that failed experiment is what names the rule: partial migration is worse than none.

## Gate

decoder LAYER eager x2: determinism PASS, ids equal ep exactly (`1879 314 3377 13 271 71093 3237 198`);
step_batch LAYER: n=1 logits byte-identical, worst rel 3.1e-07, ALL PASS; decoder/step_batch EP: ALL PASS.

## Related

Supersedes the pre-probe theory "uninitialized read": the ep-vs-layer first-token difference (2468
vs 1879, and the 2026-11-30 anchor's 2468) was this race's output, not a reduction-order effect —
with the fix, layer reproduces ep bitwise, which is the right acceptance bar for the layout.
