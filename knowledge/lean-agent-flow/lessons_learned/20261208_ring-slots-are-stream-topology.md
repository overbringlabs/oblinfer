---
id: L-20261208-01
date: 2026-12-08
areas: [qwen35moe, multi-gpu, streams, protocol]
---

# Ring slots are a stream-topology property, not a round-robin counter

The depth-3 ring rotation (`slot = seq % 3`) was introduced to let two rounds be in flight at a
phase boundary - and it did exactly that, including the one combination that must never share a
buffer: the A-side embed round (stream s2_) and every third B round (stream s_, seq ≡ embed mod 3)
landed on the SAME slot, concurrently. Two in-flight rounds sharing scratch, host region, flags,
and arrived counters. Poked rounds survived by luck (the atomic acquire..release kernel
self-balances counts and the overlap window is narrow); staged rounds made the interleave fatal -
a hard 2/2 deadlock that a naive invariant argument said was impossible.

Rules this leaves behind:

1. When two streams can post concurrently, slot assignment must PARTITION by role (A owns slot 2;
   sequential B alternates 0/1), never cycle by global count. A rotation proves one-in-flight per
   slot only over a sequential stream; across streams it must be shown per pair.
2. When reasoning says the protocol is safe and the counters say otherwise, the counters convict
   and the reasoning has a hole - find the hole (here: the implicit "all rounds on one stream"
   assumption in the invariant) before shipping anything built on the reasoning.
3. A Heisenbug under a timing probe (probe on: PASS; probe off: hang 2/2) is a race signature, not
   a flake - and the stress gate for a race fix must be N attempts at the pre-fix hang rate, not
   one happy run (5/5 clean was the proof; 1/1 would have been nothing).
