---
id: T-20261203-02
date: 2026-12-03
status: closed
resolved_by: D-20261203-01
trigger: Isaak's ship call on QWEN38_GDN_SPLIT (default-flip vs opt-in vs margin-quant-first)
areas: [qwen38, serving, gpu, spec]
question: Ship the GDN head split as the serving default, and on what evidence bar?
---

# GDN split ship bar — C MEASURED (2026-12-03 ~03:1x): exposure real, verdict A (hold opt-in)

## Battery result (full table in plans/20261202_gdn-head-split.md STATE 03:1x)

- Greedy/plain streams BITWISE-equal between configs at every window (streamhashes match; k2, tail,
  mid + mtp/b-load ids rows).
- Shallow windows (<=2.1k): fully clean — margins 0.5-0.7, spec streams bitwise too, +7.6-7.8% tg.
- Deep windows (60k, 117k): flagged spec-vs-plain flips at the two razor slots (mid L+35 margin
  0.003; ses L+5 margin 0.12) — the slots the DEFAULT also sits razor-thin at (0.037 / 0.23 —
  the L+35 flip was already investigated 2026-12-01 as pair-verify tie luck).
- Gain: +7.6..10.4% spec tg, +13.1% pp, rounds/token 384->288.

## Verdict and the remaining ask

C's own criterion ("any row under ~0.1 -> know the exposure") fired: exposure exists, is confined to
deep-window near-EOS/family-gap ties, and is a re-roll of a class the current default already carries.
House precedent (w-ses4: an ids-exact violation blocks ship) says: **stay opt-in (A), proceed to
half 4**. B becomes cheap to revisit if a same-family plain/verify pairing is built (batch1 n=1
shares the staged-scan family with the verify rows — a bitwise pairing would remove the tie-class by
construction; untested). If Isaak instead accepts the re-rolled-tie exposure for the +10% now, the
flip is one env line + re-anchored battery rows.
