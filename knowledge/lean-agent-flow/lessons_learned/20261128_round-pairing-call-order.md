---
id: L-20261128-02
date: 2026-11-28
status: standing
areas: [gpu, qwen38]
rule: "Every caller of the qwen38 exchange round must issue the two cards' calls of one logical round CONSECUTIVELY (phase-then-pair order). Any module that runs a card's whole body before the peer's deadlocks the ring silently: GPU spins forever, host shows nothing."
---

# Round slot pairing is a call-order contract, not a ring detail

`Decoder::round(d, ...)` keys the slot on `(rounds_/2) % slots` — the PAIR index of its own call
sequence. The invariant holds only while calls arrive as (d=0, d=1, d=0, d=1, ...). The Phase-4-A
drafter first ran `for d { whole card forward }` per chain row: card 0's five rounds took pair indices
0-4, card 1's took 5-9, so each card published/consumed different slots and the post_sum consumer
waited for a fill that never came. The host enqueues everything and returns; the GPU spins; timeout
KILL is the only signal (600 s, EXIT=137, no error text — the two crash reports from 2026-11-28 were
this, not the earlier BF16-scale issue).

The step never hits it because its drivers alternate cards between phases. Any new module (drafter,
prefill, verify batch) must keep the same discipline: run phase P for both cards, then the round pair,
then phase P+1 for both cards — AND pin the device around each round call (`dec.use(d); dec.round(d,
…)`): `post_sum`'s `check_target` fails with "invalid device ordinal" when the host thread's current
device is not the card's, and paired phases end each card's work on the last-switched device. The
device half of the trap fired first (mtp4 run), the ordering half caused the original hang. Encoded as
six phase methods in `mtp.{h,cu}` with the rule in the header comment; a debug-time guard on call
alternation in round() is worth it when the next module appears.
