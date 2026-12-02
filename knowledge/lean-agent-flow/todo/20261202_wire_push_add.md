# T-20261202-01: push-add wire — KILLED pre-build; strike becomes GDN-per-card

status: closed-rejected (the design), open (the successor) 2026-12-02
refs: reviews/20261201_gap-collation-adversarial-ranking.md (L11/L13 reframed), b-m3/m3b lines, collective.cu

## Why push-add died on analysis

"Consumer reads the pushed staging locally" is false for host-mapped memory: a GPU read of pinned
host RAM crosses PCIe regardless of who wrote it. Push saves one flag hop while paying the identical
payload read latency. What IS removable per round: protocol (membar.sys quads + flag round-trips,
measured ~5-11% of a lockstep round by v4b) — but the model's rounds run ~26 us vs the bench's
9.76 us: the majority is PEER-COMPUTE SKEW at sync points that have zero slack (all five round
sites feed their next phase directly). Fewer rounds is the only big lever.

## The successor strike: GDN heads per card (qwen38's kv-head-split analog)

Three rounds/layer today: qkvz (GDN plane), out-y, down-y. The qkvz round exists ONLY because GDN
runs full head-width per card while its gemv is row-split. GDN heads are independent (conv window +
recurrence per channel group) — exactly like attention KV heads, which ARE already per-card (2/4).
Splitting GDN heads 3072/card (value dim 6144 total):

1. gdn_qkv_card: no round at :528 — each card consumes ITS head slice of qkvz directly from its own
   gemv rows (verify the conv/recurrent buffers and the gate norm at :525 group the same way).
2. gdn out_proj: rows stay row-split over the card's heads -> the existing out-y round already
   carries the summed contribution — unchanged.
3. Net: 3 rounds -> 2 per GDN layer (48 of 64 layers are GDN in Shape27 3:1 hybrid) => ~-33%
   sync points, est +8-15% tg; prefill stages shed the same.
4. Bitwise claim: per-head independence means NO cross-head reduction changes — ids-exact must stay
   BITWISE; the gate is the full battery, not margins. If a line moves, a hidden cross-head op
   (gate norm? conv overlap?) violated the assumption — bisection via QWEN38_MTP_* knobs + unify.

## Work list

1. Audit gdn_body/gate-norm for cross-head coupling (the :525 "one summed block feeds conv and gate
   norm" comment must die with the round).
2. Buffer sizing: lin-state/gsnaps/csnaps already per-card? (conv_state per head-group).
3. Implement: head_begin/head_count slicing into the GDN path mirroring attention's per-card heads;
   drop the :528 round; env-gated QWEN38_GDN_SPLIT=1 for A/B.
4. Battery + h-rows (ids-exact BITWISE expected) + tg/margin rows; ship default if bitwise holds.
