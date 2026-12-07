---
id: P-20261207-03
date: 2026-12-07
status: DEMOTED by D-20261208-01 — TP is banned on the turbo-class topology, which was the only
  place this plan's wire tax lived (supra-class x8/x8 waits ~4 ms/block, worth ~1%). All measured
  steps landed and stay (ring fixes, trunk split, role-based slots - they are correct and reusable);
  PR-2b-4 (deferred consume) and PR-2c are UNFUNDED unless a future x8/x8 machine shows a wire tax.
  The turbo performance work moved to layer mode: T-20261208-01.
areas: [qwen35moe, serving, gpu]
question: How to recover the 103.6 ms of rounds per 1024-row chunk block (31.5% of wall) given that
  the GDN/conv state carry and the KV window make chunk blocks strictly sequential?
---

# Chunk pipelining: the half-overlap schedule

## The measured ground (R-20261207-02 §2, ssh-turbo-32)

@105k, chunk 1024, tile default, turbo: 329.23 ms/block with rounds, 225.63 without (NOCOLL) —
rounds cost 103.6 ms (31.5%). The rounds are bf16 zero-copy: pack+publish+wait+add in one kernel,
per card, on the card's own stream. The wire bytes are real work; what is wasted is the SM sitting
in the spin while the link carries.

## PR-2a VERDICT: measured NEGATIVE standalone, kept as infrastructure (default OFF)

The staged form (pack kernel -> D2H memcpyAsync -> publish aux; wait aux -> H2D -> staged add)
was built, gated bitwise-clean, and A/B'd at depth: **-2% @105k / -4% @258k** vs the poked form.
Mechanism: the poked kernel already overlaps the two cards' wire and spin optimally — its pack
runs while the peer's wire is in flight; the staged form serializes pack->D2H->publish->wait->H2D->add
into six stream-ordered ops on the COMPUTE stream, losing exactly that overlap. It stays compiled
as PR-2b's prerequisite (a schedule that moves the wire off the compute streams needs these halves)
and as the A/B column; `QWEN35MOE_TP_BF16_STAGED=1` opts in, default is poked.

## PR-0 skew probe: the 55 ms is ONE-SIDED and lives in the stage-closing rounds

`QWEN35MOE_TP_SPIN=1` (+ CHUNK_PROF) times the `exchange_wait_peer` of every poked bf16 round
(%globaltimer ns, block 0 thread 0, atomicAdd into a per-card histogram bucketed by round type;
the bf16 form is chunk-only, so this is exactly the round-wait share). @105k, per 1024-row block:

| round type          | card0 wait | card1 wait |
|---------------------|-----------:|-----------:|
| mixer-y (40 rounds) | 1.9 ms     | **25.9 ms** |
| moe-out (40)        | 2.0 ms     | **23.8 ms** |
| gdn-in/attn-qkv/shared/gate-up | 0.0 | 0.0 |

Of the 103.6 ms round cost, ~50 ms is peer wait and it is 90% one-sided: card1 spins ~0.6 ms per
stage-closing round waiting for card0's post, every layer, both stages. The skew is NOT round-type
specific — it is a constant per-half-layer lag: card0's stream is ~0.6 ms behind card1's through
the whole block. The MoE-internal rounds (gather path under the output-axis expert layout) show
zero wait, so the lag accumulates in the stage-open work and is paid at the stage close.

Consequences for PR-2b:
1. The prize ceiling is the ~50 ms wait, not the 103.6 ms round total — pp@105k 3,407 -> ~4,000
   (+17%) if ALL of it hides, matching the plan's 8-13% band (the A-window caps the realizable part).
2. A two-stream schedule hides card1's idle behind A(k+1) — the schedule design stands.
3. But the one-sidedness says a cheaper fix may exist first: find what makes card0's half-layer
   work ~1.2 ms longer than card1's (PR-0b). Candidates: stage-open placement asymmetry (router
   replicated, embedding vocab-split, head split), or card0's stream absorbing an extra glue pass.
   If it is static placement, rebalancing wins the same 50 ms at S cost; if it is data-dependent
   expert load (fp8 layers' grouped QMMA), only the schedule can hide it.

## PR-0b VERDICT: the hunt found a PROTOCOL BUG, not placement — fixed (split arrived counters)

Per-card stage event marks (`[tp-chunk] ms/blocks c0/c1`) show the stage WALLS are EQUAL
(mixer 283.5/284.2, moe 127.2/127.1, glue 1.5/1.5) - but that is a SYNC ARTIFACT: the closing
round rendezvouses the interval ends, so equal walls are structurally forced and carry no
information about the work split. The spin decomposition stands: card0's mixer WORK is ~0.6 ms
and its moe work ~0.6 ms longer per layer than card1's. Deep-prefill runs additionally deadlocked
~1/26 with a distinct signature (card0 idle, card1 spinning in wait_peer, host spinning in the
final sync); the rows-gate near-tie flips (~2/26) are the same race's silent-corruption variant.

Root cause: the fused poked rounds count the publish and release phases into ONE shared `arrived`
counter. With inter-card start skew, a fast block's release increment can steal the publish branch's
`done == gridDim.x` firing - the fill is never posted. At a phase end the lagging card finishes its
stream and goes idle while the peer spins forever on the lost count; mid-stream the slot is
overwritten before it is read (corruption, not hang). qwen38's collective already carries the fix
(arrived_pub/arrived_rel, collective.cu:67/91) - qwen35moe's copy never received it.

Fix: ExchangeSlot gains arrived_pub/arrived_rel; publish and release count their own blocks.
Protocol-only: gate margins bitwise-identical (2.7e-07/5.3e-02/7.9e-02), 20/20 hunt runs clean
(0 hangs, 0 flips) vs 2 hangs + 1 flip in ~26 pre-fix.

Open: whether the ~50 ms/block wait survives the fix unchanged (re-probe below), and whether the
0.6 ms/round start skew is block-scheduled rather than stage-placed. PR-2b's design question is
untouched; its prerequisite (a correct ring) is now actually correct.

RE-PROBE POST-FIX (measured): the wait profile is UNCHANGED (mixer-y 1.9/25.5, moe-out 1.9/23.8
vs pre-fix 1.9/25.9/2.0/23.8) - the protocol bug was real but was NOT the skew's source. The
~50 ms/block one-sided wait stands; PR-2b's ceiling (+17% pp, A-window caps 8-13%) holds. The
cause of card0's ~0.6 ms/layer longer WORK in both stages is still open: stage-level marks are
blind to it (the round syncs the ends); localizing it needs SUB-STAGE marks inside the mixer
(GDN: conv / recurrence / gated-norm / o_proj; attn: qkv / flash / o_proj) on both streams.

NOTE for qwen4-slice5-engine: qwen4/model/collective.h was ported from the VULNERABLE qwen35moe
form (shared `s.arrived`, :189/:214) - same latent deadlock; split the counters before slice-5
GPU gates.

## PR-0c sub-stage marks: the cards' WORK is balanced - rebalancing is dead, only the schedule remains

Codes 7>0>1>2>3 per mixer and 4>5>6 per MoE, recorded on the current card's stream inside the
megatron d loops (`QWEN35MOE_CHUNK_PROF=1`, `[tp-sub]`). @105k per 1024-row block, card0/card1 ms:

| interval | c0 | c1 | | interval | c0 | c1 |
|---|---|---|---|---|---|---|
| gdn in_proj | 18.6 | 18.4 | | attn qkv | 4.7 | 4.7 |
| gdn conv+gather | 14.1 | 13.8 | | attn rope | 0.7 | 0.7 |
| gdn recurrence | 9.3 | 9.2 | | attn flash | 178.9 | 178.2 |
| gdn norm+out | 7.2 | 7.1 | | attn gate+out | 2.0 | 2.0 |
| moe experts | 54.0 | 53.7 | | moe shared | 8.8 | 8.7 |

Every section matches within 0.3-0.7 ms over a ~330 ms block. The mixer intervals END before the
y round and the moe intervals before the moe round, so the round kernels' time is OUTSIDE what the
marks measured - and the work inside them is equal. The spin probe's "card0's work is ~0.6 ms
longer" was therefore a misreading: card1's round kernel finishes its pack ~0.65 ms before card0's
publish lands, and the two cards' section starts stagger by exactly that at every close. Whether
the stagger is born in the previous rendezvous' asymmetric add/wire phase or in launch order is
NOT settled - but rebalancing is dead as an option: there is nothing to rebalance, the work is
equal. PR-2b (staged rounds on the copy engine + A(k+1) overlap) is the only lever that touches
the ~50 ms/block wait, and its ceiling stands.

## PR-2b design probe (post-PR-0c): the wait is a PHYSICAL x4-slot wire asymmetry

The upgraded phase probe (`QWEN35MOE_TP_SPIN=1`, per round type, per card: pack | wait | total,
%globaltimer ns, block 0) @105k per 1024-row block, mixer-y (40 rounds) and moe-out (40):

| phase (ms/block) | card0 | card1 |
|---|---:|---:|
| pack = acquire + own 4 MB write-through | **27.9 (0.70/round)** | 13.3 (0.33) |
| wait = peer's fill visible | 1.9 | 25.5 |
| total = wait + peer-fill read | 21.4+wait | 38.2 |

Card0's WRITES are 2.1x slower and card1's READS of card0's fill are correspondingly slow - the
mirror pattern of unequal PCIe paths. Cause, measured: `nvidia-smi pcie.link.width.current` shows
**GPU0 trained at x4, GPU1 at x8** (both cards x16-capable; the board slots differ - AGENTS.md's
"x8/x8" describes supra, not turbo). The wait is card1 blocked on card0's slow writes: the
critical path is card0's pack, and card1's SM sits idle behind it. Reproduced identical on an
idle machine and with a foreign llama-swap seat loading (pack 27.77/27.91).

Consequences for PR-2b (RE-MOTIVATED by D-20261207-03 - this is a PRODUCT FEATURE, not a
workaround: consumer AM4 boards essentially never bifurcate x8/x8, so the turbo class IS the
mainstream dual-GPU topology; supra's symmetric Gen5 x8/x8 is the other required class):
1. The schedule's job is to overlap card0's slow wire with the NEXT stage's compute on BOTH cards
   (the staged copy-engine path). On the asymmetric class it captures the ~50 ms; on the symmetric
   class the wait is already small and the schedule must not REGRESS it - both hosts gate.
2. There is no physical fix to wait for: identical cards per box, swapping is moot, the topology
   is the machine (Isaak, 2026-12-07).
3. Wire budget per round-pair: writes 4 MB over x4 (~8 GB/s) = 0.5 ms; the measured 0.70 includes
   the write-through + fence + flag RTT. Reads of the peer fill: card1 reads card0's fill over
   ITS x8 link from host RAM - fast; card0 reads card1's fill over x4 - slow (21.4 vs 38.2-25.5).
   Staging the READS through the copy engine with larger, async transfers is where the staged
   path (PR-2a, kept compiled) finally pays.
4. VERIFY FIRST: the same phase probe on supra (symmetric expectation: pack ~equal, wait small).
   If supra shows asymmetry, the x8/x8 bifurcation claim on that board gets re-checked.

## PR-2b-5 VERDICT: the deadlock mechanism is CONVICTED and fixed - role-based slots

Derivation from the counter state (a slot's publish count consumed while its own round was still
in flight elsewhere): the seq%3 rotation put the A-side embed round (stream s2_/s3_) and every
third B round (stream s_/s1_, y/moe at seq ≡ embed mod 3) on the SAME slot at the same time. Two
in-flight rounds sharing scratch, host slot region, flags, and arrived counters is a protocol
violation regardless of form - poked survived it only because its atomic acquire..release kernel
self-balances the counts and the overlap window is narrow; staged's six-op sequence made the
interleave fatal and near-deterministic. The fix is structural, not timing:

- B-side pair-granular rounds alternate slots 0/1 (they are stream-sequential on s_/s1_ - never
  concurrent with each other).
- The chunk embed round owns slot 2 (the only A-side round).
- Per direction, at most one in-flight round per slot - provable from stream topology, not luck.
- `QWEN35MOE_CHUNK_OVERLAP=force` keeps the split on with staged rounds for testing; the shipped
  guard (staged -> sequential) stays until the deferred-consume schedule gives staging a reason
  to exist at default.

Gates: poked x split control RC=0, rows bitwise-identical (2.7e-07/5.3e-02/7.9e-02), cache PASS,
3,125 pp. Staged x split x force: **5/5 attempts RC=0, rows bitwise PASS each** (pre-fix rate: 2/2
hangs). The six-op form is deadlock-free on disjoint role-slots; 2b-4's deferred-consume schedule
is buildable. Staged remains -3.5% standalone - its value is the schedule it enables, not itself;
the shipped guard stays until that schedule exists.

## PR-2b-4 VERDICT: staged x split is a HARD protocol deadlock - guarded to sequential, audit open

Measured 2026-12-08, three-arm matrix at 105k turbo (all other flags equal):

| staged | split | probe | result |
|---|---|---|---|
| 1 | 0 | 0 | PASS (2,990 pp - the known -3.5%) |
| 1 | 1 | 0 | HANG 2/2 attempts (both cards 100% util, host spinning) |
| 1 | 1 | 1 | PASS (probe timing hides the race - a Heisenbug) |

Forensics from the hung process (`/proc/PID/mem` at the QWEN35MOE_TP_FLAGS base - the working channel,
cuda-gdb stays blind under driver spin): slot counters [dir0.s0 6626/6626, dir0.s1 148/148, dir0.s2
147/146, dir1.s0 6626/6626, dir1.s1 148/148, dir1.s2 146/146] - slot 2 has a published, unconsumed
fill while other slots advanced past it, which reads as a one-outstanding-fill-per-slot violation
whose exact interleaving is NOT yet derived (the naive skip-ahead and stream-order arguments both
come out consistent for staged - the counters say otherwise, and the counters are the ground truth).
The cooperative-launch theory (SM starvation of the 1-block aux spin) was tried and REVERTED the
same day: a 1-block grid has no residency constraint to exploit, and the counter state is not
starvation-shaped.

Shipped safety (this commit): `staged_bf16` forces the sequential trunk path - staged x split can
no longer deadlock; poked x split (the default) is unaffected (control arm RC=0, rows bitwise).

2b-5 (the protocol audit, before ANY deferred-consume schedule is built): reproduce with
`QWEN35MOE_TP_FLAGS=1 QWEN35MOE_TP_BF16_STAGED=1` at 105k, dump all 12 counters at the hang, and
derive the exact interleaving that lets a same-slot publish outrun its consume in the six-op form.
The fix shape is known (release writes the exact consumed count, not the read-ahead posted) but it
must be derived from the counters, not from argument - the poked form's discipline is atomic and
provably holds; do not "fix" what the evidence does not yet convict.

Economics note: staged x split was the vehicle for deferred consume; with the guard, staged is
sequential-only and measured -3.5% - there is currently NO shipped configuration where staged
rounds win. The audit either unlocks 2b-4's schedule or kills staging for good; the poked split
(+0.6% neutral) stays as structure.

## The constraint that shapes the design

Blocks are sequential through: (a) the GDN WY state (registers-per-launch, carried by stream order),
(b) the conv1d history window, (c) the KV cache window (block k+1's attention reads k's rows),
(d) the residual stream x. So block k+1 cannot START its recurrence stages early. What it CAN do
before block k finishes: embedding, input norm, and the in_proj qkv/z GEMMs (they consume only
k+1's own ids and k+1's input-normed rows — no cross-block dependency). That is the overlap window:

```
block k:   [A: embed+norm+in_proj] [round A] [B: conv+GDN+out_proj+attn] [round B] [C: MoE] [round C]
block k+1:                          ^^^^^^^^^ can issue during k's B/C rounds ^^^^^^^^^
```

Stage A is ~15-20% of the 225 ms compute (embed + 2 norms + 2 GEMMs over 1024 rows) — the overlap
window is bounded by A's cost, not by the 103.6 ms. Realistic recovery: min(A, rounds-idle) ≈
25-40 ms/block → +8-13% pp. The map's "+20-30%" assumed full pipelining; the state carry caps it.

## The schedule

Two streams per card already exist (s_, s1_). Add a third role per card: the ROUND wire moves to
the copy engine via the staged path (pack kernel -> D2H memcpyAsync -> publish aux; wait aux ->
H2D memcpyAsync -> staged add). Then:

1. Host loop over blocks issues: A(k+1) on (s_, s1_) AFTER posting k's round-C partials and BEFORE
   consuming them — the staged H2D runs on the copy engine while A(k+1)'s GEMMs run on the SMs.
2. The state carry (gdn_state, conv_hist, kv window) stays stream-ordered: B(k+1) is enqueued only
   after k's chain completes on the same stream — no event games, CUDA's stream order IS the carry.
3. The pinned slot ring widens from parity-2 to depth-3 (A/B/C partials in flight at once).

## PRs

- **PR-2a (S, LANDED default-OFF, see verdict above):** staged bf16 rounds — pack/unpack kernels +
  memcpyAsync halves. Bitwise-clean; measured -2%/-4% standalone; kept compiled as 2b's
  copy-engine prerequisite and the A/B column.
- **PR-2b-1 (S, LANDED this commit): ring depth 3 + pair-granularity slot rotation.** Chunk-side
  rounds (tp_batch_round, tp_embed_round, tp_expert_gather, tp_broadcast, tp_batch_broadcast) take
  `slot = tp_round_seq_++ % slots` once per PAIR (both cards' posts inside one host call - the slot
  is trivially identical across cards). Per-card decode posts (tp_mm/tp_sum_round/tp_gather_rows)
  stay slot 0 (stream-sequential). Graph-capture rounds bake slot 0 (both cards capture the same
  literal sequence; replay pairs by order; monotonic per-slot counters make mixing baked-slot
  replays and rotating eager rounds safe). Gate: rows bitwise-identical, cache block PASS, RC=0.
- **PR-2b-2 (L, split into verifiable steps): the overlap.**
  SCOPING FINDINGS (design pass 2026-12-07, before building):
  1. The act set is 199 MiB/card at 1024 rows (the allocation site's own byte counter, measured at
     arm time: "chunk overlap: armed, second act set 199 MiB/card (headroom 1511 MiB)" @105k turbo).
     The earlier 450 MB guess and the 150-200 MB range are both superseded by this number.
  2. The driver (prefill.cu) cudaDeviceSynchronize()s EVERY block for the drafter feed - the host
     is NOT ahead of the GPU today. Removing that sync is part of the win, and the feed reads the
     block's residual rows, so the reuse hazard for set k%2 is the FEED, not just B(k): A(k+2)
     must wait cev_feed_[set], and the feed itself waits cev_b_[set]. Three event classes.
  3. The megatron A section is only {ids H2D, embedding, embed round, vision inject}: in_proj
     qkv/z/a/b are column-split local_x (no round, cheap) and stay in B. Overlap window = the
     embed's random-row HBM reads + the embed round's wire - small but real (probe: embed round
     waits are in bucket 0's 25.9 ms... no: embed round is tp_embed_round f32 - unprobed; measure
     the gain directly).
  4. Vision (chunk_mrope_) + overlap: the pos_t/pos_h/pos_w buffers exist only in set 0 -> the
     trunk keeps the sequential path when chunk_mrope_ is armed. Text prefill gets the overlap.
  5. cm_ (grouped-expert scratch) and chunk_partial_ stay SINGLE-buffered: only B touches them and
     B is stream-sequential on s_/s1_.
  Steps: **2b-2-i (this commit): second set + headroom gate + streams + events, dormant** - the
  arm allocates and logs, nothing reads it; ids bitwise-identical by construction. **2b-2-ii
  (next): split tp_chunk_trunk into A (s2_/s3_, set=parity) and B (s_/s1_), wire the three event
  classes, replace the driver's device sync with feed-waits-cev_b / record-cev_feed, partial and
  vision blocks keep the sequential path.** Gate: ids bitwise vs the OFF arm at 105k x2, pp x3
  turbo (expect embed+round hidden) and supra (no-regress), capacity boot 262144 (must report
  overlap off).
- **PR-2b-3a (LANDED this commit): A extended to norm+in_proj (phase-split linear layer) - measured
  NEUTRAL (+0.6% @105k turbo, within noise).** Verdict from the two clean arms: stream-level overlap
  of the A section cannot win, because A's GEMMs compete with B's GEMMs for the same SMs - total work
  is conserved. The win requires the WIRE to flow during compute, not the compute to be reordered:
  the rounds must go STAGED (PR-2a's pack/D2H/publish/wait/H2D/add on the copy engine) with the
  consume deferred across the A/B boundary the trunk split now provides.
- **PR-2b-4 (next, the real lever): staged rounds with deferred consume.** Use the staged path
  (kept compiled, STAGED=1) as the round form in the chunk engine, and move each round's consume
  (wait+H2D+add) to after the next stage's independent work is enqueued - the trunk split is the
  structure that makes this expressible: block k's closing moe round's consume runs after block
  k+1's A is enqueued on s2_/s3_, so the peer's x4 wire flows while BOTH cards compute. Gate: ids
  bitwise vs the poked arm (the staged form is bitwise-clean by construction), pp x3 both hosts,
  expect the +8-13% on turbo and ~0 on supra (no-regress), 262144 boot unaffected (staged needs no
  extra VRAM - it uses the ring's own scratch).
- **PR-2c (S, after 2b-4):** widen the deferred-consume window with the shared-expert GEMMs (they
  read the post-norm h2, independent of the moe round's result until the finish kernel).

## The honest ask

+8-13% pp for an L-scale refactor of the chunk engine plus a new stream topology — after the
session that measured the map. This is the biggest remaining pp item and the most invasive.
Alternative uses of the same effort (from the map): NVFP4 drafter KV (S, tg-side), PDL probe (S,
decode-side). Recommendation: fund PR-2a only if 2b is going to be funded — 2a alone is a
measurable no-op; decide on the 8-13% number, not the 31.5% ceiling.
