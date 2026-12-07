---
id: L-20261207-04
date: 2026-12-07
status: standing
areas: [nemotron_h, testing, gates]
rule: A gate that skips unless an env var is set is not a gate; if the suite reports it as "skip",
  run it once with the real input and record the number before trusting the contract it names.
---

# `model_nemotron_h_prefill` spent weeks green-by-skipping and is red the first time it runs

## Symptom

The plan for the nemotron_h depth work listed "chunked prefill == per-token step logits" as a gate
every task must keep green. The ctest entry reports `Not Run`/skip without `NEMOTRON_H_SNAPSHOT`, so
every run so far passed it by not executing it. Written into the B1 gate list and run with the
snapshot set on 2026-12-07:

```
FAIL prefill/step logits at n=512  max=0.179719
FAIL prefill/step logits at n=1003 max=0.104114
FAIL prefill/step logits at n=1024 max=0.124561
```

Bar: `max_abs <= 5e-2`. Reproduced with `NEMOTRON_H_ATTN_SPLITS=1`, so the split-K change is not
the cause: it is pre-existing.

## Cause (bounded, not yet root-caused)

The test compares two different implementations of the whole model (chunked `prefill_chunk` vs
`step`), not one kernel's two paths, so every batched-vs-per-token difference accumulates through 52
layers. Attention itself is now covered by a direct oracle (`kernels_nemotron_h_attn`: split vs
fused <= 3.6e-7, both vs FP64), so the 0.10-0.18 lives in the chunked MoE/mamba/residual path or in
the tolerance being wrong for 52 layers of fp32 reassociation. Both are testable; neither is
established.

## Rule

- Run every gate once with its real input before citing it. "Skip" is not "pass", and a gate that
  has never executed has unknown state.
- When a contract test spans the whole model, bound each side against its own oracle first: a
  0.10-0.18 logit delta cannot be attributed to the subsystem you happen to be editing until the
  subsystem has a kernel-level oracle of its own.
- Tolerance design: state what the number is allowed to be noise (52 layers of fp32) versus a defect
  (a routing flip, a KV tail). A single `5e-2` with no decomposition is what let this sit.

## Follow-up

Closed 2026-12-07 (`d5f14fa`, D-20261207-08). The 0.10-0.18 was **not** a defect: `prefill_attn` vs
`decode_attn` differ by 1.6e-6 relative at n=128 on the same cache and q (new `prefill_matches_decode`
kernel test), and branch taps show that seed amplified ~x10 per attention layer into 2.3e-3 hidden
relrms by l=51. Layers 0-11 were bit-identical and no MoE layer showed a jump, which is what ruled
out a routing flip. The 5e-2 max-abs bar was replaced by relrms + top-8 overlap + argmax, with the
strict bar kept at the kernel level. The rule stands: the gate had never executed, and its first
execution is what produced the evidence that fixed the gate.
