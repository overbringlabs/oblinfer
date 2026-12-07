# L-20261207-02: a synchronous cross-device cudaMemcpy is ordered against the SOURCE device only

Context: qwen4 pack, eager decode step (PR-5c-i), turbo 2026-12-07.

Symptom: the greedy pass was deterministic within a pass but differed between passes of the same
process (and between processes under CUDA_LAUNCH_BLOCKING=1) — the ids diverged at the FIRST token
and mixed patterns across runs, so neither a stale-state bug (init-zeroed everything, unchanged)
nor a within-kernel race (launch-blocking changed the result further).

Cause: the MoE hop fed the peer card with synchronous `cudaMemcpy(dst_on_dev1, src_on_dev0, D2D)`
and then launched the peer kernel on `s1_`, a NON-BLOCKING stream on dev1. A cross-device synchronous
copy orders against the current (source) device's work and the host — the destination device's
non-blocking streams are NOT ordered behind it. The peer's fused kernel could therefore read the
PREVIOUS layer's peer_x_/peer_ids_ while the copy engine was still writing.

Fix: the qwen35moe pattern, which existed precisely for this: bounce through pinned host slots
(2-deep by layer parity) — D2H on the source side (host-synchronous, ordered behind the source
stream), then `cudaMemcpyAsync(..., s1_)` enqueued ON the peer stream, then the peer launch on the
same stream. The result path mirrors it (D2H from the peer after a stream sync, H2D enqueued on the
consumer stream). All accesses to the pinned slot are host-ordered, so the parity slots need no
events in the eager path.

Rule: any buffer consumed by a kernel on a non-blocking stream must be written by work ENQUEUED on
that same stream (or ordered into it with an event), never by a host-synchronous copy from the other
device. Cross-device `cudaMemcpy` is for the host's convenience, not a stream edge.

Verification: model_qwen4_decoder on supra — three passes (two resets + one fresh Decoder over the
same arena) agree on all 24 greedy ids and the logits fingerprint, bit-identical.
