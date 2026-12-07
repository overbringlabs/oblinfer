# B0 — cross-card round price on supra and turbo (2026-12-07)

Plan task B0 of P-20261207-04 (§1c). Question: can a two-card exchange live on the decode critical
path on either host? The ruling in the plan needs a measured 32 KB round, not the in-tree hops from
other shapes.

Probe: `tools/nemotron_h/fabric_probe.cu` (drive with `fabric_probe.sh`), 2000 rounds idle / 500
rounds under load, per-round event pairs, p50/p99, both cards idle (2 MiB used) and with a
register-busy neighbour kernel on card 1. Neither host reports P2P (`cudaDeviceCanAccessPeer` = 0),
so every round below is host-staged: D2H into pinned memory, then H2D, the second leg ordered after
the first by a cross-device event, and the next round ordered after the round (serialized rounds —
the shape a per-layer exchange has).

CSV (p50/p99 µs, GB/s of the payload per round):

## supra (2x RTX 5070 Ti, PCIe 5.0 x8/x8, no P2P)

| leg | 4 KB | 16 KB | 32 KB | 64 KB |
|---|---|---|---|---|
| d2h | 1.09 / 1.28 | 1.34 / 1.54 | 1.73 / 2.21 | 2.59 / 3.58 |
| h2d | 1.44 / 1.66 | 1.82 / 2.08 | 2.18 / 2.62 | 3.36 / 4.19 |
| **round** | 6.88 / 12.06 | 6.40 / 7.07 | **10.91 / 13.98** | 12.61 / 20.54 |
| round, neighbour busy | 6.50 / 11.62 | 7.14 / 13.28 | **9.76 / 15.94** | 12.90 / 25.22 |

## turbo (2x RTX 5060 Ti, Gen4 x8 + x4 chipset slot, no P2P)

| leg | 4 KB | 16 KB | 32 KB | 64 KB |
|---|---|---|---|---|
| d2h | 1.95 / 2.30 | 2.40 / 2.75 | 3.74 / 4.70 | 9.50 / 13.70 |
| h2d | 1.63 / 2.82 | 2.46 / 3.17 | 3.58 / 4.22 | 5.89 / 7.07 |
| **round** | 9.22 / 12.42 | 15.74 / 21.98 | **20.67 / 33.25** | 27.46 / 36.86 |
| round, neighbour busy | 9.28 / 12.19 | 16.83 / 22.40 | **20.26 / 33.73** | 27.14 / 35.87 |

## What the numbers say

1. **The 32 KB round misses the plan's 10 µs gate on both hosts**: 10.9 µs supra idle (9.8 under a
   busy neighbour), 20.7 µs turbo. The gate was set before anyone priced this link; it is not met.
2. **Even at the measured 10.9 µs, EP does not fit.** Expert-parallel MoE is 23 exchanges per token
   on the critical path: 23 x 10.9 = **251 µs**, i.e. **+31 %** on supra's 0.81 ms depth floor and
   +16 % on turbo's 1.61 ms. The floor is what the topology is for, so a lever that raises it cannot
   be the lever.
3. **Round cost is flat against a busy neighbour** (9.8 vs 10.9 µs, p99 15.9 vs 14.0). The copy
   engine is not the SM budget, so a loaded card does not make the exchange more expensive — useful
   for prefill pipelining, irrelevant for the decode decision.
4. **The staged round is not the only option.** The engine's zero-copy ring (`ExchangeRing`, mapped
   host memory + device-side tags, no per-round host operation) measured **5.4 µs at 8 KB** on
   lancer, roughly 2-3x cheaper than the staged path measured here. B0 prices the staged arm
   because that is what a per-layer hop costs today; a ring-based EP would need its own measurement
   on these two hosts before the ruling changes. That is a follow-up, not a licence to assume it.

## Ruling applied

EP stays **off the decode critical path** on both hosts; the span split (`placement.cpp: one cut`)
stays the serving profile. EP remains available as a *prefill-only* placement where the per-token
budget is milliseconds, and TP remains prefill-only. Any future EP-on-decode proposal must first
price a ring round on the target host and show 23 rounds leaving the floor intact.

Reproduce:

```
cd tools/nemotron_h && ./fabric_probe.sh 2000          # idle
cd tools/nemotron_h && ./fabric_probe.sh 500 --load    # busy neighbour
```

Both builds are `nvcc -O2 -arch=sm_120`; the probe exits 77 on hosts without two CC 12.x cards.
