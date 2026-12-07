---
id: L-20261207-05
date: 2026-12-07
status: standing
areas: [nemotron_h, measurement, topology, planning]
rule: Price a new topology against the design that ships today, not against the idealized floor of
  the new design. The floor contains none of the costs the new design adds.
---

# B0 read EP's 251 us of rounds as a regression because it compared against the round-free floor

## Symptom

B0 measured a 10.9 us mirrored 32 KB round on supra and concluded "EP is +31 % on the 0.81 ms depth
floor, so EP is cancelled". The number was right and the comparison was wrong: 0.81 ms is EP's floor
*without* its rounds. The design EP has to beat is what ships today, the span split, whose floor is
1.17 ms on supra (the weight stream billed at one card's bandwidth). EP + rounds = 1.06 ms, i.e. EP
wins by 10 %, and by 26 % on turbo.

## Rule

A topology's own floor is an advertisement, not a baseline. The baseline is the measured cost of the
mode that is serving today, and the added cost is compared against *that* - otherwise a lever looks
like a regression whenever it costs more than zero, and only a lever with free rounds survives.

A useful corollary found while fixing it: the round only has to clear (baseline - new floor) / rounds,
which is a per-host **threshold** (15.6 us supra, 50 us turbo here). That number is the one to carry
into a design review, because it stays meaningful when the round count or the floor changes.

## Blast radius

B0's first commit (`7009a1f`) cancelled B7 and redirected EP to prefill-only. Corrected the same
session in the plan, the report, TODO and PROGRESS with `7009a1f`'s history left intact, so the
correction is visible instead of rewritten.
