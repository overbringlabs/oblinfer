---
id: T-20261204-03
date: 2026-12-04
status: open
trigger: vision-impl's next commit of native/src/vision/qwen3vl/**
areas: [vision, multi-gpu, process]
question: The untracked qwen3vl sources were written before the oblinfer rebrand and still use the old brand.
---

# qwen3vl WIP sources still say `ingine` (vision-impl)

Commit `e7833e5` renamed the namespaces, targets and env tree-wide, and it renamed vision-impl's
*tracked* `native/src/vision/qwen3vl/{gemm,mrope}.h` headers (brand lines only, content preserved).
The still-untracked `native/src/vision/qwen3vl/{CMakeLists.txt,encoder.{h,cpp},kernels.{h,cu},gemm.cu}`
were written mid-flight after that and keep the old brand:

- `namespace ingine::vision` / `ingine::` refs — must become `oblinfer::` (the libraries no longer
  define the old namespace; it will not compile).
- `LIBS ingine_core ingine_kernels_quant` (or similar) in its CMakeLists — targets are `oblinfer_*`.
- Any `INGINE_*` env reads — now `OBLINFER_*`.
- Their `scripts/ingine`-era paths: include dir is `native/include/oblinfer/`.

Owner: vision-impl agent (its board claim covers the directory). Not for anyone else to touch —
collision discipline. Announce done by deleting this row; PROGRESS records it.
