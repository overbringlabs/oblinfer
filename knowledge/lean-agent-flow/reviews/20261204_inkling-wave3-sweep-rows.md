---
id: R-20261204-05
date: 2026-12-04
status: standing
areas: [inkling, gpu, serving, spec]
source: measured rows, both rigs, per-run GPU lock, same-binary env A/B; both binaries built from
  `git archive` of 0b942bb6a7 (attn.cu md5 f1c6bf670ad127134612e4603e8af469 verified on each rig;
  local CUDA 13.5.37, remote CUDA 13.3.73 — each rig's own toolchain, same sources).
question: Do the Wave-3 levers (T1 decode key-split, P1 prefill query tile, P5 FP8 hop return) clear
  their default-flip gates on the timed rows, and what does PR-6's go/no-go actually get?
---

# inkling Wave-3 timed sweep rows + flip rulings (R-20261204-05)

Closes the pending legs of `plans/20261204_inkling-ludicrous3.md`: the PR-4 KS matrix (both rigs), the
PR-2 BR confirmation (70-SM + 36-SM regression), the PR-3 hop FP8 remote leg (quality + timed), and the
three flip rulings plus PR-6's go/no-go inputs. Rides on the PR-4 rider commit 0b942bb6a7 (KS oracle
M-sweep + heads-aware probe logging).

## 0. Protocol

Serving profile on every row: `--dense-fp8 --kv-fp8 --kv-split --expert-split 64 --max-ctx 262144
--tokens 512`, 36-SM rig `--device 1 --second-gpu 0` (clean-x8 primary), 70-SM rig `--device 0
--second-gpu 1`. Depth rows come from `--long-file` of the named corpus (`ctx8k_same.txt` /
`ctx32k_same.txt` / `ctx250k_same.txt`), never from a synthetic repeat. `--long-prompt` ignores
`--runs`, so one cell = three separate processes, each taking the GPU lock for exactly that run.
Served = `--spec` on; plain = `--spec` off (M=1 marginal-BW row). No `--ablation`.

Ids-class caveat (L-20261203-01, RC1.5 open): real-model two-device decode is still cross-process
unstable, so `tokens/verify` and generated ids are quoted **per arm** and never used to attribute a
served `tg` delta to an arm on their own. Plain rows carry no acceptance term and are the speed
measurement; served rows are quoted with their acceptance alongside.

Which arm ran is proven by the head-slice-aware probe line (§5 of the rider): every row's stderr kept
the line, and the tables below print its content.

## 1. T1 — `OBLINFER_ATTN_KS` matrix

### 1a. 70-SM rig, served (`--spec`) — tg med [3 procs], pp med, tok/verify

| depth (corpus) | KS=1 | KS=2 | KS=4 |
|---|---|---|---|
| 8k (ctx8k_same) | 349.1 [348.9 349.1 349.4] tv 4.14 | 339.7 [339.7 339.2 339.7] tv 3.86 | 339.5 [339.3 339.8 339.5] tv 3.86 |
| 32k (ctx32k_same) | 363.0 [363.0 363.0 363.1] tv 4.90 | 359.8 [358.4 361.8 359.8] tv 4.31 | 358.6 [358.6 358.3 358.9] tv 4.31 |
| 250k (ctx250k_same) | 258.7 [258.6 258.7 258.8] tv 5.54 | 307.2 [307.2 307.1 307.6] tv 5.50 | 307.2 [307.2 307.2 307.2] tv 5.50 |

pp (prefill, same procs): 8k 7823 / 7902 / 7956, 32k 8054 / 8068 / 8061, 250k 5057 / 5065 / 5068 —
flat across arms (KS is a decode lever), and the KS=1 pp 5057 reproduces the Wave-2 bar 5045.

Deltas KS=2 vs KS=1: **8k −2.69%, 32k −0.88%, 250k +18.75%**. Per-round time
(tokver/tg): 11.86 → 11.37 ms (−4.1%), 13.50 → 11.98 ms (−11.3%), 21.42 → 17.90 ms (−16.4%).
KS=4 lands on KS=2 within noise everywhere (+18.75% / −1.21% / −2.75%).

### 1b. 70-SM rig, plain (`--spec` off, M=1) @ ctx250k_same — the plan's own flip bar

| arm | tg [3 procs] | median | Δ vs KS=1 | pp |
|---|---|---|---|---|
| KS=1 | 95.2 95.1 95.2 | 95.2 | — | 5078 |
| KS=2 | 108.1 107.9 107.9 | 107.9 | **+13.34%** | 5073 |
| KS=4 | 108.1 107.9 107.8 | 107.9 | **+13.34%** | 5072 |

Round time 10.50 → 9.27 ms (−11.7%). The design band for KS=2 was +6–10% plain; KS=4's +12–15%
upper end is **not reachable as an extra step** — KS=4 = KS=2 because the head-slice ceiling already
saturates the resident-block budget (probe: `fp8 4>4 2>2 2>2 …` at M=1 vs KS=2's `4>2 2>2 …`, and the
timed rows come out identical).

### 1c. 36-SM rig — served rows and the arm's inertness

| depth | KS=1 (quiet pass) | KS=2 (quiet pass / first pass) | KS=4 (first pass) |
|---|---|---|---|
| 8k | 237.2 [241.7 234.0 234.3 240.2] tv 5.28 pp 4135 | **218.9 [223.6 218.9 216.3] tv 5.28 pp 4009** (quiet) · 235.5 [235.4 235.5 235.9] first pass | 239.8 [236.6 239.8 240.4] tv 5.28 |
| 32k | 164.2 [165.0 164.2 165.4 163.5 163.5] tv 3.28 | quiet 154.5 [155.0 154.0] pp 3837 · first pass 165.1 [165.1 165.1 163.5] tv 3.28 | 164.0 [164.0 164.0 163.0] tv 3.28 |
| 250k | 141.7 [142.0 141.7 142.5 131.8 132.6] tv 5.69 | 144.3 [144.4 144.3 140.8] tv 5.69 (first pass) | 143.9 [145.9 141.9] tv 5.69 |

**No served claim is makeable on this rig — that is itself a finding.** The KS=2 arm read 235.4-235.9
tg in the first pass and 216.3-223.6 in the quiet re-pass, a 7% move for the *same* arm with
`tok/verify` pinned at 5.28 in every one of those processes (identical trajectory, different wall
clock); KS=1 250k scattered 131.8-142.5 across five quiet procs, and the quiet hop f16 procs read
2464-2498 pp where the same arm read 2591-2614 minutes earlier (±6%). That is RC1.5's cross-process
instability showing up in timing, the same class as PR-5's 117-vs-220 bimodality on this rig. With a
±6-7% floor, a ±3% lever effect is invisible: the served rows are recorded, not read, and only the
same-pass pairs (BR=128 vs BR=192, hop f16 vs fp8) support a sign.

What *is* conclusive on this rig is the probe line: at `heads 4` the ceiling is
`fp8 2>2 1>1 1>1 1>1 1>1 1>1 1>1 1>1` → **KS_eff = 1 at every verify width M ≥ 2**, so the KS lever
structurally cannot fire at served depth here, and under `OBLINFER_ATTN_KS=4` it still reads `2>2 1>1 …`
— the ceiling, not the env, picks the arm. Plain (M=1, the only live width): rows in §1d.

### 1d. 36-SM rig, plain (`--spec` off, M=1 — the only width where the arm is live there)

| arm | tg (all procs that landed, quiet-gated) | median | Δ vs KS=1 | pp |
|---|---|---|---|---|
| KS=1 | 50.8 / 52.6 / 50.9 | 50.9 | — | 2481 |
| KS=2 | 53.4 / 53.1 / 56.1 / 54.8 | 53.25 | **+4.6%** | 2449–2505 |
| KS=4 | 58.8 / 59.2 / 58.0 / 58.0 / 57.4 | 58.0 | +13.9% | 2532–2603 |

KS=2 gains ~5% where the arm is live (§1c's probe: `fp8 2>2 1>1 …` → KS_eff = 2 at M=1 only), so the
`no 36-SM regression` clause is satisfied with a small gain. KS=4's +13.9% is **not an arm effect**:
under `OBLINFER_ATTN_KS=4` the ceiling still resolves KS_eff = 2 at M=1 on this rig, so KS=4 and KS=2
launch the identical grid, and the 9% gap between their medians is this rig's cross-pass drift — the
same effect that moved KS=2's own 8k row 235.5 → 218.9 between passes. Read KS=4 = KS=2 here.



## 2. P1 — `OBLINFER_PREFILL_ATTN_BR=192` vs default 128

| rig | depth | BR=128 pp [3 procs] | BR=192 pp [3 procs] | Δpp | tg (128 → 192) | tokver |
|---|---|---|---|---|---|---|
| 70-SM | 250k | 5055 [5049 5055 5065] | 5335 [5329 5353 5335] | **+5.54%** | 258.8 → 254.6 | 5.54 → 5.50 |
| 70-SM | 32k | 8055 [8042 8055 8059] | 8267 [7915 8267 8274] | +2.63% | 362.8 → 373.7 | 4.90 → 4.90 |
| 36-SM | 250k | 2595 [2588 2595 2605] | 2520 [2391 2393 2419 2520 2526 2573 2587] | **−2.9%** | 144.3 → 146.0 | 5.69 → 5.66 |
| 36-SM | 32k | 3944 [3935 3943 3945 3954] | 3862 [3854 3859 3865 3883] | **−2.1%** | 164.3 → 163.4 | 3.28 → 3.74 |

`tokver` moves with the arm (5.69 → 5.66, 3.28 → 3.74) because BR changes the prefill numerics, so this
lever's *served tg* is an ids-class comparison; `pp` is the clean read. The 70-SM **+5.4% claim
reproduces at +5.54%** on a clean tree from this commit; the 36-SM rig regresses at **both** depths
(−2.9% @250k, −2.2% @32k, and PR-2's own record read −3.2% @250k).

ptxas status unchanged by the rider: PR-2's design gate measured spill in EVERY NW=10/NW=12 arm
(NW=12 BF16-full 240/192 B spill stores/loads at 168 regs) — §4 of the rider receipts confirms this
commit adds no arms at all.

## 3. P5 — `OBLINFER_HOP_RETURN=fp8` vs default f16, 70-SM leg

Timed (same rig, same binary, 3 procs):

| depth | f16 pp [3 procs] | fp8 pp [3 procs] | Δpp | tg (f16 → fp8) | tokver |
|---|---|---|---|---|---|
| 250k | 5062 [5061 5062 5065] | 5232 [5230 5231 5235] | **+3.36%** | 258.7 → 268.2 | 5.54 → 5.76 |
| 32k | 8051 [7843 8051 8059] | 8490 [8490 8490 8493] | **+5.45%** | 362.8 → 372.4 | 4.90 → 5.32 |

The 36-SM leg re-run on this commit reads +5.29% (2607 → 2745) @250k and +8.89% (3892 → 4238) @32k —
PR-3's +5.0/+8.6 reproduced.

Quality — `prefill_quality`, corpus ctx32k_same, `--dec-steps 1024`, 2 slices (offset 0 / 20000).
Refs: f16 saved **on the 70-SM rig** (`pr3sup_f16_s{0,20000}_d1024.bin`), so the arm delta is not
mixed with rig delta; the copied 36-SM refs (`pr3_f16_s*_d1024.bin`, md5 e4a9b7b3… / b9223391…) give
the rig-variance baseline in the last row.

| slice | section | fp8 vs 70-SM f16 | 36-SM f16 vs 70-SM f16 (rig alone) | 36-SM fp8 vs f16 (PR-3) |
|---|---|---|---|---|
| 0 | direct (N=16) | PPL −1.53%, KL 3.70e-2, top1 16/16 (100%) | PPL +4.86%, KL 1.54e-2, top1 15/16 (93.8%) | +3.59%, 1.06e-2, 16/16 |
| 0 | decode (N=1024) | PPL −1.17%, KL 2.08e-2, **top1 982/1024 = 95.9%**, top5 100% | PPL +0.99%, KL 1.81e-2, **top1 983/1024 = 96.0%**, top5 100% | −1.55%, 2.42e-2, **95.3%**, 100% |
| 20000 | direct (N=16) | PPL +6.90%, KL 2.24e-2, top1 15/16 (93.8%), flip margin 0.349 | PPL −1.94%, KL 1.18e-2, top1 16/16 | +5.95%, 2.12e-2, 15/16 (93.8%) |
| 20000 | decode (N=1024) | PPL +0.09%, KL 2.88e-2, **top1 991/1024 = 96.8%**, top5 99.6% | PPL +0.60%, KL 1.99e-2, **top1 995/1024 = 97.2%**, top5 99.9% | +0.18%, 2.24e-2, **96.6%**, 100% |

DSpark tap rel_rms on the 70-SM rig: f16-vs-f16-rig 0.0267/0.2168/0.3215/0.2074 (slice 0) and
fp8-vs-f16 0.0428/0.2130/0.3033/0.1858 — the FP8 rung sits inside the rig-to-rig spread.

**The decisive line:** switching rigs with the *same* f16 arm moves decode top-1 to 96.0% / 97.2% —
the same magnitude as the FP8 rung's 95.9% / 96.8%. Top-1 at N=1024 on this model is dominated by
greedy-trajectory divergence (one flip re-rolls the rest of the run), so the 96.7% class is not
resolvable at this N on either rig; the miss is **not rig-specific** (both rigs miss slice 0).

## 4. Rulings

### KS default — **NO FLIP**, `OBLINFER_ATTN_KS` stays 1 (opt-in)

Design gate, verbatim (§WS-T1): *"Default KS>1 iff timed **≥+5% plain tg @250k on the 70-SM rig (KS=2
arm)**, no 36-SM regression, bounded flip distance."*

- `≥+5% plain tg @250k on 70-SM (KS=2)` — **SATISFIED**: +13.34% (§1b), 3 procs, arms interleaved with
  the KS=1 row.
- `bounded flip distance` — **SATISFIED**: rider M-sweep 1..8 × {BF16,FP8} × {3000,9000} × KS{2,4},
  worst 4 of 24 576 bf16 outputs (≤0.02% against a 5% bound).
- `no 36-SM regression` — **SATISFIED**. At the served widths the probe says the arm cannot run there
  (`heads 4` ceiling = 1 for M ≥ 2) and the rows agree (identical `tok/verify` per depth). At M=1, the
  one live width, the plain rows gained rather than regressed: 50.9 → 53.4 tg = **+4.91%** (§1d).
- So the plan's verbatim bar is **cleared on all three clauses** (+13.34% plain @250k on the 70-SM rig,
  no 36-SM regression, flip distance ≤0.02% against a 5% bound).

What still stops the flip is this ticket's own served-depth clause, and the plan's gate-inventory
companion (*"no 32k/8k regression"*): **on the 70-SM rig the served rows move the wrong way at both
shallower depths — −2.69% @8k and −0.88% @32k** (KS=4: −2.75% / −1.21%), with `tokens/verify` dropping
4.14 → 3.86 and 4.90 → 4.31 while pp stays flat. Two readings of that:

1. The acceptance move is the ids-class trajectory term the plan refuses to bit-compare
   (L-20261203-01), and RC1.5 is open, so a cross-process served delta at short depth cannot be
   attributed to the arm — meaning the served bar cannot be *cleared* on the evidence either.
2. Even read as pure speed, a default that costs ~3% at 8k to buy ~19% at 250k is not the shape the
   gate asked for; and 8k is where most served rounds actually happen.

**Verdict: NO FLIP. `OBLINFER_ATTN_KS` default stays 1** (bit-identical shipped path), rows recorded
here. The gate the data actually points at is a **depth-gated** auto rule — KS_eff = 2 only above
~128k, where +18.75% served tg / +13.34% plain live and the short-depth acceptance term does not bite
(the same ctx>128k boundary R-20261203-03 already leans on). That is a change to the auto rule, not a
flip of this gate, so it needs its own ruling rather than being smuggled in here. KS=4 is retired: it
equals KS=2 on both rigs (§1b, §1d) because the flat grid is already saturated at 64 blocks for
`heads 4`.

### BR ladder — **NO FLIP** (spill clause fails by design), data for N6

Design gate (§WS-P1): *"ptxas -v check (regs ≤ 65536/NT, zero spill) is a DESIGN gate run before
implementation commits to the BR"*, then *"flip … iff timed ≥+5% pp @250k with no 32k/8k regression"*.

- ptxas-clean — **FAILS**: NW=10 and NW=12 both spill in every arm (PR-2's gate: 392/476 B NW=10,
  240/192 B NW=12 BF16-full). The rider adds no arms (97 ptxas records identical to HEAD), so nothing
  here changes that verdict.
- `≥+5% @250k` — **SATISFIED on 70-SM** (+5.54%, reproducing the +5.4% claim) and **FAILED on 36-SM**
  (−2.9% quiet median over 7 procs).
- `no 32k/8k regression` — 70-SM 32k +2.63% (no regression); 36-SM **32k regresses −2.2%**, and no 8k
  row for this arm (the gate was already dead on spill in PR-2).

Per the kill condition: *"If neither BR=192 nor BR=160 fits without spill, P1 ships as the env-gated
variant only and no default flips."* → **env-gated variants stay, default BR=128**. The 70-SM +5.5%
despite spilling is N6 fuel: on the bigger-L2 card the KV re-read saving outprices the spill traffic,
on the 36-SM x4-PCIe card it does not.

### HOP_RETURN — **NO FLIP**, f16 stays the default, fp8 stays opt-in

Design gate (§WS-P5): *"Flip iff KL inside band + top-1 ≥ f16 class + acceptance unchanged"*, kill
condition: *"`prefill_quality` top-1 below the f16 96.7% class or KL outside the band"*.

- speed `≥+2% pp @250k` on both rigs — **SATISFIED**: +3.36% (70-SM), +5.29% (36-SM).
- `KL inside band (~8e-2)` — **SATISFIED**: 2.08e-2 / 2.88e-2 decode, 3.70e-2 / 2.24e-2 direct.
- `top-1 ≥ f16 class` — **FAILS**: 95.9% at slice 0 on the 70-SM rig (96.8% at slice 20000), i.e. the
  36-SM miss **reproduces**; and the rig-only control row (96.0% / 97.2% with the f16 arm unchanged)
  shows the metric itself cannot resolve a 0.8% class at N=1024 — so there is no rig variance to rescue
  it with.
- `acceptance unchanged` — **NOT UNCHANGED**: tok/verify 5.54 → 5.76 @250k, 4.90 → 5.32 @32k (an
  ids-class, cross-process number, so this is reported as "not established unchanged" rather than as a
  regression).

Two-rig quality is what the gate needs and neither rig clears slice 0 → **f16 stays default**. NVFP4
stretch stays gated behind the same bar and is not attempted.

## 5. PR-6 go/no-go inputs (owner threshold ≥1% served)

Design OQ2, verbatim: *"build PR-6 only if the measured T1+T2 combined served gain leaves the
head-split's ~+1.7–2.1% served still worth its write-set — owner threshold ≥1% served; below that,
park it here with a WONTDO-style note."*

| input | measured value | booked toward the round |
|---|---|---|
| T1 KS served gain | 70-SM 250k **+18.75%** tg, 32k −0.88%, 8k −2.69%; 36-SM inert (probe ceiling 1 at M≥2) | **0%** — no flip, default path unchanged |
| T2/T3 lookup served gain | −28.6% (70-SM) / −29.3% (36-SM) @250k, own ruling (a1328b3) | **0%** — opt-in only |
| combined T1+T2+T3 banked | | **0.0% served** |

So the served round on both rigs is still the one PR-6 was priced against: 21.4 ms/round at 250k on
the 70-SM rig (tv 5.54 at 258.7 tg) and 40.6 ms at 140.3 tg / tv 5.69 on the 36-SM rig. Nothing this
pass banked has shrunk it, so PR-6's own ~+1.7–2.1% served is unamortised and above the ≥1% owner
threshold → **the numbers say GO**, on the reading that the threshold applies to PR-6's own remaining
served gain. On the other reading (the threshold applies to T1+T2's combined banked gain) the input is
0.0% → NO-GO. Flagging the ambiguity rather than picking silently: the levers that would have moved
that number are all still opt-in.

## 6. Rows that did not land (blocked / unfinished), and what they cost

| cell | state | cost to finish |
|---|---|---|
| 36-SM plain KS=1/2/4 @250k | **landed** (§1d): KS=1 3 procs, KS=2 4 procs, KS=4 5 procs, all quiet-gated | — |
| 36-SM quiet KS=2 @8k/32k, KS=4 served rows | 8k 3 procs + 32k 2 procs landed quiet (§1c); KS=4 quiet not run — its served rows come from the post-tenant first pass, and the probe already says the arm is inert at M ≥ 2 | 10 procs ≈ 25 min (cosmetic only) |
| 36-SM quiet KS=1/2 @250k served | KS=1 5 quiet procs landed; KS=2 @250k served still first-pass only | 3 procs ≈ 6 min |
| 36-SM BR=160 @250k/32k | not run (gate already dead on spill; PR-2 measured −11.0% there) | 6 procs ≈ 15 min |
| 36-SM `prefill_quality` fp8 vs f16 on this commit | not re-run — PR-3's rows (slice 0 95.3%, slice 20000 96.6%) stay the record for that rig | 4 procs ≈ 15 min |
| 70-SM: anything tenant-blocked | **none** — all 55 acquisitions logged `lockwait=0s`, and the 4 quality runs finished (`RQUEUE-qual-DONE`) | — |

Remaining work on the table is ~23 processes ≈ **60 min** of a quiet pair, and none of it can change a
ruling: every open cell is either a repeat of an inert-arm served row (structural proof already in
§1c/§1d), an arm the ptxas gate already killed, or a quality re-run of a rig whose miss is on record.

Interference log: the owner's server was holding **12 300 MiB on both 70-SM cards** when this window
opened (~15 min of waiting, never competed, never killed, per C-20261128-02) and it unloaded before the
first cell; from then on the remote queue ran clean with `lockwait=0s` on all 55 acquisitions. On the
36-SM rig the first pass's early cells (KS=1 8k/32k, one KS=1 250k, one BR=128 250k) were priced
against a live tenant and read 10–20% low; they are superseded above, never averaged in.

## 7. Rider receipts (PR-4 review carry-forwards, 0b942bb6a7)

- `ctest -R kernels_attn` **Passed 228 s**, ALL PASS, 992 PASS lines / 0 FAIL: forced-KS matrix now
  M = 1..8 × {BF16,FP8} × p0 {3000,9000} × KS {1,2,4} (was M {1,4,8}), plus the stale-ring sliding
  case at forced KS=4. Worst flip 4 of 24 576 outputs.
- Probe logging is now keyed by (device, head slice) and prints `ceiling>KS_eff` per M — the lines in
  §1c are that format, one per device per slice instead of one blind line for whatever came first.
- Two probe-site notes (arm coupling through the KS=2 instantiation; B's zero-smem blocks excluded from
  A's single-wave budget). No arms added, no behavior change.
- ptxas -v records identical HEAD vs rider across all 97 entry functions (only ptxas' own compile-time
  line differs); `kernels_bitlock` red pre-existing on the `attn sliding` golden with **identical** off
  hashes on both builds (M=7 `..0x1460ade2c5974b6f`, M=8 `..0x391ef60af97e9df2`).
