# Building and configuring oblinfer

Developer/operator guide: how the per-pack build works, how to configure it, and what each of the two
Blackwell hosts actually is. User-facing install and serving docs are in [README.md](README.md);
engine internals are in [native/DESIGN.md](native/DESIGN.md) and
[native/KERNELS.md](native/KERNELS.md).

## One binary per architecture pack — and why

`OBLINFER_ARCH_PACK` selects exactly one pack under `native/src/arch/`, and that pack is the only one
that contributes `oblinfer_model`:

```cmake
# native/src/arch/qwen38/CMakeLists.txt:79
if(OBLINFER_ARCH_PACK STREQUAL "qwen38")
  add_library(oblinfer_model STATIC model/generator.cpp)
```

This is a deliberate constraint, not an oversight. A fat multi-pack binary is blocked by four things:

1. **One symbol, four definitions.** `oblinfer::model::make_generator(const RuntimeOptions&)` is
   defined in `inkling/model/generator.cpp:542`, `nemotron_h/model/generator.cpp:269`,
   `qwen35moe/model/generator.cpp:735` and `qwen38/model/generator.cpp:298`. Linking two packs is a
   duplicate-symbol error. Fixing it means pack-namespacing each entry point plus a runtime registry
   and arch detection (`RuntimeOptions` at `native/include/oblinfer/generator.h:152` has no arch
   field — only `model_dir`).
2. **`oblinfer_kernels_<area>` is a global target name** claimed by whichever pack is selected
   (`native/CMakeLists.txt:99`). Inkling owns `oblinfer_kernels_{common,dense,moe,attn,head,prefill,
   draft,vision}`; qwen38 already uses pack-prefixed names (`qwen38_attn`, `qwen38_batch`,
   `qwen38_decoder`, …), so only inkling would need renaming.
3. **Shape is a compile-time constant.** `OBLINFER_QWEN38_SHAPE` becomes a `target_compile_definitions`
   on `qwen38_data`, so one binary is one of `Shape27` / `Shape9` / `Shape4`. The kernels are already
   `template <class S>`, so all three could be instantiated and chosen at load — at roughly 3× that
   pack's kernel code size and build time.
4. **Cost.** Five packs of `sm_120a` CUDA in one artifact. qwen38 alone is `decoder.cu` 84.5 KB,
   `batch_attn.cu` 75.8 KB, `prefill_flash.cu` 62.3 KB, `prefill_tile.cuh` 58.1 KB,
   `prefill_gemm.cu` 49.6 KB of template-heavy nvcc.

Owner's call 2026-12-04: **keep per-pack builds.** The tree is nonetheless drifting toward shared
components — `src/kernels/{gdn,quant,dense}` and `src/vision/qwen3vl` are already pack-independent.

### Configure and build

`CMAKE_CUDA_ARCHITECTURES` is hard-validated to `120a`; anything else is a `FATAL_ERROR`
(`native/CMakeLists.txt:6-14`). Presets are in `native/CMakePresets.json`: `release` (apps, no
tests), `dev` (adds tests), `install` (private CUDA toolkit + RPATH, used by `setup.sh`).

```bash
# default pack (inkling), apps only
cmake --preset release                       # -> native/build
cmake --build native/build -j"$(nproc)"

# a different pack: ALWAYS a separate build directory
cmake -S native -B native/build-qwen38 -DOBLINFER_ARCH_PACK=qwen38 -DOBLINFER_BUILD_TESTS=ON
cmake --build native/build-qwen38 -j"$(nproc)"

# qwen38 at another shape (27 default, 9 or 4; compiles for all three, only 27 has weights + gates)
cmake -S native -B native/build-qwen38-9b -DOBLINFER_ARCH_PACK=qwen38 -DOBLINFER_QWEN38_SHAPE=9
```

nvcc resolution order when not set explicitly (`native/CMakeLists.txt:17-25`):
`../.cuda-toolkit/nvidia/cu13/bin/nvcc`, then `../.cuda-toolkit/bin/nvcc`, then `/opt/cuda/bin/nvcc`.
In a non-login shell (ssh one-liners, agent runners) that search can miss; pin it:
`-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc`.

### Flag-name trap

The real cache variables are **`OBLINFER_ARCH_PACK`** and **`OBLINFER_QWEN38_SHAPE`**. These
spellings exist in older docs and comments and are read by **nothing** — CMake accepts an unknown
`-D` silently and builds the default pack (inkling):

- `OBLINFER_XARCH_PACK`, `OBLINFER_XQWEN38_SHAPE` — rename artefacts
- `INGINE_ARCH_PACK`, `INGINE_QWEN38_SHAPE` — the pre-rebrand names

Still present at `native/CMakeLists.txt:81` (comment), `native/src/arch/nemotron_h/README.md:147`,
`native/src/arch/qwen35moe/README.md:80`, and `knowledge/lean-agent-flow/plans/20261204_vision-support.md:48,180`.
`native/src/arch/qwen38/README.md` is corrected.

### Verify a build directory before trusting its binaries

There are ~78 build trees under `/home/tisaak/work/` on supra, and a stale one has produced wrong
conclusions before (lesson L-20261203-03). Two lines settle it:

```bash
sed -n 's/^OBLINFER_ARCH_PACK:STRING=//p;s/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' <build>/CMakeCache.txt
```

**Caveat that bites:** `OBLINFER_ARCH_PACK` describes only the *server* binary. The pack test
targets link their own object libraries (`model_qwen38_bench` links `qwen38_decoder`,
`qwen38_uploader`, … directly, not `oblinfer_model`), so a build directory configured for `inkling`
can still contain **valid, current qwen38 test binaries**. Check the target's link line, not just the
cache variable, before declaring a binary unusable — and check its mtime against the sources it was
built from.

## Host profiles (measured 2026-12-04)

Both hosts are dual-Blackwell, compute capability 12.0, **no NVLink and no P2P** — activations hop
through pinned host memory, so PCIe width is the engine's synchronization bandwidth, not just its
load path. Read straight from sysfs (`max_link_*` is the negotiated capability, `current_link_width`
does not downshift when idle):

### supra — 2× RTX 5070 Ti 16 GB, symmetric

AMD Ryzen 7 9700X (AM5, Zen 5, "Raphael/Granite Ridge"), **15 GB host RAM**.

| GPU | BDF | root port | link cap | current | per-direction |
|---|---|---|---|---|---|
| 0 | `01:00.0` | `00:01.1` | **Gen5 x8** | x8 | ~32 GB/s |
| 1 | `02:00.0` | `00:01.3` | **Gen5 x8** | x8 | ~32 GB/s |

Both cards report `max_link_width 16` / `max_link_speed 32.0 GT/s`, i.e. they are x16 Gen5 capable;
**the root ports themselves cap at x8**, so the board bifurcates the CPU's 16 Gen5 lanes x8/x8.
Gen5 x8 ≈ Gen4 x16 in bandwidth, so the split costs nothing relative to a single x16 card — but see
"why not x16" below.

Configuration: cards are symmetric, so `--device 0 --second-gpu 1` (the default) is correct; there is
no fast/slow slot to choose between. **Host RAM is the tight resource** — 15 GB total, ~13 GB
available, and `/tmp` is tmpfs (RAM-backed). Keep artifacts off `/tmp`; use `/DATA/...` or
`/home/tisaak/...` (constraint C-20261203-01). The pinned exchange ring and the bf16 DMA staging
buffers are host allocations, so a full `/tmp` competes directly with the wire.

Measured (qwen38, greedy n=1, `model_qwen38_bench`, gen 64, default config):
weights **11,226 MiB/card** (`11226 + 11226 MiB arenas, 1861 tensors placed, 23.54 GB crossed`),
load ~9-11 s.

| depth | tok/s | ms/tok | rounds/token | % of DRAM roofline |
|---|---|---|---|---|
| 8,192 | 67.9 | 14.74 | 352 | 90% |
| 32,768 | 62.6 | 15.97 | 352 | ~84% |
| 117,000 | 49.3 | 20.30 | 352 | 73% |
| 117,000 + `QWEN38_GDN_SPLIT=1` | **51.7** | 19.33 | **256** | ~77% |

Roofline = (11.77 GB weights + KV) / 896 GB/s. Greedy decode is within 10% of the DRAM wall at 8k;
everything left at depth is the KV term.

### turbo — 2× RTX 5060 Ti 16 GB, asymmetric

AMD Ryzen 7 5700X (**AM4, Zen 3**, "Starship/Matisse"), **62 GB host RAM**.

| GPU | BDF | path | link cap | current | per-direction |
|---|---|---|---|---|---|
| 1 (clean) | `09:00.0` | root port `00:03.1` | Gen4 **x16** | **x8** | ~16 GB/s |
| 0 (desktop) | `04:00.0` | switch `02:00.0` → `03:02.0` | Gen4 **x4** | x4 | ~8 GB/s |

Both cards report `max_link_speed 32.0 GT/s` (Gen5 capable) and `max_link_width 16`.

**Configuration: make GPU 1 the primary.** `--device 1 --second-gpu 0`. `RuntimeOptions::device`
exists for exactly this ("set it to the card in the clean PCIe x8 slot on x8+x4 pairs"). GPU 0 is
behind a PCIe switch on a x4 link at half the clean card's bandwidth and also drives the desktop, so
it has less free VRAM (~13.8 GB). Put the card that streams weights and KV on the wider link.

The wire is 2× tighter than supra (16 GB/s vs 32), so **round count matters more here**: everything
that deletes exchange rounds (the QGate head split, already landed; `QWEN38_GDN_SPLIT=1`, 352→256)
pays relatively more on turbo. Host RAM is ample (62 GB), but `~/.cache` and `/tmp` are still tmpfs —
large downloads belong on `/mnt/nvme`.

36 SMs/card against supra's 70, so the attention wave rule auto-scales
(`attn_splits_ = min(sm_count/3, kMaxSplits)` = 12, `attn_splits_deep_` = 36). Do not pin
`QWEN38_SPLITS` to a supra-derived number.

### Why not PCIe 4.0 x16 on turbo? (and why x8/x8 on supra)

The 5060 Ti is **not** an x8 card — sysfs reports `max_link_width 16` and `max_link_speed 32.0 GT/s`
on both turbo cards. Two independent things cap it:

1. **Generation is the platform.** turbo's CPU is a Ryzen 7 5700X: AM4, Zen 3, whose root complex
   tops out at **PCIe 4.0** (parent bridges report `max 16.0 GT/s`). A Gen5-capable card cannot
   negotiate Gen5 with a Gen4 root complex. Only a platform change (AM5/LGA1700+) buys Gen5.
2. **Width is the board, because two cards are installed.** An AM4 CPU exposes a single x16 Gen4
   graphics link. With two GPUs the board splits it: the primary slot gets x8, and the remainder is
   fanned out through a PCIe switch where the second card gets x4. On supra the same thing happens at
   Gen5 — root ports `00:01.1` and `00:01.3` each report **max x8**, i.e. the CPU's x16 is
   bifurcated x8/x8 by the board.

A x16-capable card in a slot with 8 lanes routed trains to x8; there is no setting that makes it x16.
Getting x16 on either host means running **one** card — which these packs cannot do: the weights
exceed a single 16 GB card (supra loads 11,226 MiB per card, ~22 GB total) and host RAM cannot absorb
the spill (W-20261124-04). x8/x8 is the correct trade, and on supra it is a free one, since
Gen5 x8 = Gen4 x16 = ~32 GB/s.

One reading that looks like a fault and is not: `current_link_speed` reports **2.5 GT/s (Gen1)** at
idle on three of the four GPUs. That is dynamic link power management; the link trains up under load.
Link *width* does not downshift, so the x8/x4 numbers above are the real ones.

## Runtime configuration

### Shared (all packs)

`--device N` primary CUDA device, `--second-gpu N` second device (negative = single device),
`--max-ctx`, `--spec`. Inkling additionally takes `--expert-split 64 --kv-split --dense-fp8 --kv-fp8
--no-vision --park-mb 0 --loopcd …` (see README). Two-GPU operation is mandatory for every pack
here: no pack's weights fit one 16 GB card.

### qwen38

Every flag with a code default and an env override is **two configurations**, and the default is the
product — the full table with shipped defaults is in
[native/src/arch/qwen38/README.md](native/src/arch/qwen38/README.md#environment-surface-with-the-shipped-default-called-out).
The ones that matter for performance, with measurements:

| Flag | Default | Recommendation | Evidence |
|---|---|---|---|
| `QWEN38_SPLITS` | unset → 23 (supra) / 12 (turbo) | **leave unset.** 70 is slower at every depth: −1.2% @117k, −2.6% @32k, −3.7% @8k | 2026-12-04 A/B, 11 runs, <0.1% run-to-run variance |
| `QWEN38_GDN_SPLIT` | **on** (since 2026-12-04) | leave on. `0` is the A/B / escape hatch. **+4.9% greedy tg @117k** (49.3→51.7), rounds/token 352→256; **+13.1% pp**. Changes the placement, so it must be identical at load and at run — one reader in `placement.h` serves both. Flipped by owner ruling D-20261204-03, superseding D-20261203-02 | measured 2026-12-04 |
| `QWEN38_CHUNK_MODE` | **F16** | `FAST` is ~1.3-1.5× pp and is what every pp number in the ledgers was measured with — but it is **not** the shipped default, and the flip is gated on a real-model PPL/KL gate that qwen38 does not yet have a harness for (T-20261204-04) | measured arms; gate missing |
| `QWEN38_MMA_OFF` | off (MMA verify ON) | leave off. MMA verify is default for n∈[3,4] at depth ≥16384, 0.652-0.774× of the pair shape at every depth | `batch_attn.cu:1356-1366` |
| `QWEN38_VERIFY_SHAPES` | off | leave off — it breaks width-bitwise identity across verify widths | `batch_attn.cu:1340-1346` |
| `QWEN38_BF16_WIRE` / `QWEN38_DMA_WIRE` | on / on | leave on for prefill. Note both are gated on payload size (`n ≥ 32·HIDDEN` / `n ≥ 64·HIDDEN`), so **decode rounds stay fp32**; that is correct, because the decode wire is latency-bound (~10 µs/round in a captured graph, flat in payload), not byte-bound | measured |

### GPU access discipline on shared hosts

Both hosts are shared. Take the lock **per run**, never around a sweep, and let the loop sit outside
the lock:

```bash
ssh supra.local '/tmp/gpu-run.sh <one binary, one configuration>'   # flock /tmp/supra-gpu.lock
```

Declare any long hold in `knowledge/lean-agent-flow/IN_FLIGHT.md` with its duration. An owner
`llama-server` outranks everything — wait for it, never kill it. Check
`nvidia-smi --query-compute-apps=pid,used_memory --format=csv` before assuming the cards are free;
a peer's test binary looks identical to the owner's server.

## See also

- [native/src/arch/qwen38/README.md](native/src/arch/qwen38/README.md) — pack recipe, shapes, env surface, gates
- [native/src/arch/{inkling,qwen35moe,nemotron_h}/README.md](native/src/arch) — per-pack notes
- [runtime-manifest.json](runtime-manifest.json) — pinned checkpoints (inkling only today; qwen38 has no entry, which is why nothing pins its env defaults)
- [knowledge/lean-agent-flow/reviews/20261204_qwen38-pp-tg-headroom.md](knowledge/lean-agent-flow/reviews/20261204_qwen38-pp-tg-headroom.md) — the measurements behind the qwen38 rows above
