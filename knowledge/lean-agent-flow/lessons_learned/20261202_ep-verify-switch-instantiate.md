---
id: L-20261202-03
date: 2026-12-02
areas: [inkling, cuda, graphs, spec]
touches: ["native/src/arch/inkling/model/spec.cpp", "native/src/arch/inkling/model/runtime.cpp"]
rule: Do not put a two-device step graph (cross-device child nodes) inside a cudaGraphCondTypeSwitch body — instantiate SIGSEGVs on CUDA 13.3.
---

# EP verify switch instantiate SIGSEGV

Symptom: `ingine-bench --spec` with EP+kv-split dies SIGSEGV during `Runtime::capture_switch` after every switch body spliced the already-captured two-device step graph (`AddChildGraphNode` returned success). One-device spec and EP without the switch (width readback + `run_step(m)`) are fine.

Cause: `cudaGraphInstantiate` of a conditional switch whose bodies contain nested cross-device child graphs. CUDA 13.3.73 on sm_120a, no error code — process SIGSEGV, empty stdout if stderr is fully buffered.

Rule: EP DSpark keeps the host width readback. The per-width step graph with hop children stays; only the switch wrapping them is forbidden.
