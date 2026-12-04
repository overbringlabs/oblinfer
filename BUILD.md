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

Measured on **head** (`aecc7a3391`, tree `/home/tisaak/work/ob-gdnsplit`, built from a clean
`git archive`; logs `/home/tisaak/qwen38-par/gdnsplit-flip/`), qwen38 greedy n=1,
`model_qwen38_bench`, gen 64, run-to-run variance <0.1%. Weights **11,226 MiB/card**
(`23.54 GB crossed, 1861 tensors, 333 vision skipped`), load 12-15 s.

| depth | shipped default (split ON) | | `QWEN38_GDN_SPLIT=0` | | gain |
|---|---|---|---|---|---|
| | tok/s | ms/tok | tok/s | ms/tok | |
| 8,192 | **72.6** | 13.78 | 67.9 | 14.74 | **+6.9%** |
| 117,000 | **51.7** | 19.34 | 49.3 | 20.30 | **+4.9%** |

rounds/token is **256** with the split and **352** without, matching `kRoundsPerTokenSplit` /
`kRoundsPerToken` (`decoder.h:441-444`) exactly. `splits` is 23 in every row — the wave rule, which
the A/B below shows is correct.

Against the DRAM roofline ((11.77 GB weights + KV) / 896 GB/s): **96% at 8k** (13.78 vs 13.25 ms) and
**77% at 117k** (19.34 vs 14.83 ms). Greedy single-token decode is essentially at the memory wall at
serving depth; the remaining depth gap is the KV term and is worth at most 1.3×. Growth has to come
from amortization (speculative depth), not a faster n=1 step.

The numbers above are `QWEN38_FAKE_DEPTH` (zero-filled cache), which is sound for *timing* greedy
decode — the kernels touch the same bytes regardless of content — and it agrees with the real-corpus
run to within 0.2%. The honest real-text rows, `model_qwen38_spec_depth` on the 116,984-id session
and friends, gen 64, chain 4, new default:

| window | depth | pp tok/s (prefill+fill) | greedy tok/s | spec tok/s | E (tok/verify) |
|---|---|---|---|---|---|
| 2k | 2,048 | 1,862 | 75.15 | 128.75 | 3.67 |
| tail | 2,104 | 1,753 | 75.06 | 111.43 | 3.14 |
| mid | 60,048 | **1,677** | 61.27 | 90.00 | 2.87 |
| **ses** | **116,984** | **1,531** | **51.65** | **62.73** | **2.20** |

pp comes from the same runs — `model_qwen38_spec_depth` prefills the whole real session before
decoding, so these are real-corpus numbers at shipped defaults, not fake-depth. Against the
llama.cpp bar at 117k (pp 1,760, tg 49.90 spec-on): **pp −13.0%**, greedy tg **+3.5%**, spec tg
**+25.7%**. The pp gap is `QWEN38_CHUNK_MODE` still defaulting to F16; the measured FAST/F16 ratio of
~1.30 would put it near 1,990 and clear the bar, but that flip is gated on a PPL/KL harness this pack
does not have (T-20261204-04).

Acceptance `E` falls steeply with depth (3.67 → 2.20), so the spec advantage narrows at depth even
though it never inverts. Before the flip the shipped default produced 49.27 greedy at 117k — *below*
the bar — pp 1,163, and its spec arm diverged from greedy at `first diverge: 5`.

The pre-flip wave rule, for reference — measured on the same host, `QWEN38_SPLITS` A/B
(`/home/tisaak/qwen38-par/splits-ab/`), split OFF, 11 runs:

| depth | splits 23 (wave rule) | splits 70 | Δ |
|---|---|---|---|
| 117,000 | 49.3 tok/s | 48.7 | −1.2% |
| 32,768 | 62.6 | 61.0 | −2.6% |
| 8,192 | 67.9 | 65.4 | −3.7% |

70 is slower at every depth and worse as depth shrinks — combine-pass overhead with less KV to
partition. **Leave `QWEN38_SPLITS` unset.** The 1.47× that once argued for it
(`batch_attn.cu:1352-1355`) is an n=4 MMA-verify measurement, and that path already receives 70 via
`attn_splits_deep_`. See lesson L-20261204-05.

### Maximum context on 2× 16 GB

**262,144 fits for decode.** Measured ladder, `model_qwen38_bench` on supra, greedy n=1, shipped
defaults, every row rc=0:

| depth | tok/s | ms/tok |
|---|---|---|
| 131,072 | 49.9 | 20.04 |
| 163,840 | 46.1 | 21.71 |
| 196,608 | 42.8 | 23.38 |
| 229,376 | 39.9 | 25.07 |
| 245,760 | 38.6 | 25.89 |
| 255,000 | 38.0 | 26.34 |
| **262,136** | **37.4** | **26.73** |

**Serving is the tight case**, because prefill allocates scratch the decode path never touches.
Per-card budget at `max_pos = 262,144`:

| term | MiB/card | source |
|---|---|---|
| weights arena | 11,226 | measured load line (`11226 + 11226 MiB arenas`) |
| KV, 16 full layers | 3,328 | `kv_cache_bytes`: 13,312 B/position/card (K q8_0 8,704 + V q4_0 4,608) |
| decode `Acts` (GDN state 72, conv 2.8, logits, partials) | ~77 | `decoder.cu` alloc block |
| `ChunkActs` at `kChunkRows=512` | ~262 | CH_AL fields 205 + `flash_partial` 48 + `a_stage` 9 |
| `kv_f16` pre-dequant scratch | 512 | `prefill_kv_f16_bytes(max_pos, 2)` = `max_pos × 1024 B` |
| CUDA context + modules | ~800 | derived: 16,303 − 4,146 memfree − 11,226 weights at the load gate |
| **total** | **~16,205 of 16,303** | **~100 MiB to spare** |

That ~100 MiB is why 262k is marginal and why the older note said "262k OOMs": whether it boots
depends on allocation order and fragmentation. `kv_f16` is the pressure valve — it is allocated
OOM-safely (`chunk.cu:145-158` frees and clears the error on failure), and `chunk.cu:479` then drops
`prefill_flash_v2` for the v1 MMA path. So a tight boot **silently costs pp** rather than failing,
which is worse than an OOM because nothing reports it.

Two operational notes:

- `--max-ctx` defaults to **65536** (`native/apps/serve/main.cpp:69`). The qwen38 generator's own
  `262144` fallback never fires, because serve always passes a value. You must pass
  `--max-ctx 262144` explicitly.
- Check **free VRAM, not just the flock**, before booting. The owner's `ingine-serve` does not take
  `/tmp/supra-gpu.lock`, so the lock reads free while 14.7 GB is resident and a qwen38 boot dies with
  `cudaMalloc of 11226 MiB on device 0 failed`.

**262,144 BOOTS BUT CANNOT SERVE — measured, not budgeted.** `oblinfer --engine --max-ctx 262144
--second-gpu 1 --spec --temperature 0` comes up healthy in ~12-30 s holding **15,078 MiB/card of
16,303** (weights 11,226 + KV 3,328 + Acts ~77 + CUDA context ~447), leaving ~1,225 MiB. Then *every*
generation fails:

```
500 {"error":{"message":"generation failed: std::runtime_error:
     qwen38 prefill: batch scratch alloc: out of memory"}}
```

So the KV cache is **not** what blocks 262k — the **prefill/batch scratch** is, and it is allocated
lazily on the first request, after the KV cache has already taken the memory. The three blocks that
do not fit in ~1,225 MiB, per card:

| block | MiB/card | where |
|---|---|---|
| `kv_f16` pre-dequant scratch (K and V) | 512 | `prefill_kv_f16_bytes(max_pos, 2)` = `max_pos × 1024 B`, `chunk.cu:145` |
| `b.gsnaps` spec rollback ring | 302 | `NUM_LINEAR_LAYERS(48) × kSnapWin(4) × 24×128×128` floats, `decoder.cu:1103` |
| `ChunkActs` + the rest of batch scratch | ~275 | `chunk.cu` CH_AL fields + `flash_partial` + `b.csnaps` |
| **total** | **~1,089** | against ~1,225 free — and it OOMs anyway, so fragmentation takes the rest |

This is why llama.cpp reaches 262,144 on the same hardware and this engine does not: it is not a KV
budget problem, it is that ~1.1 GB of *scratch* is sized off `max_pos` and allocated on top of a KV
cache already sized for the full context.

**Levers, priced at 262k per card** — any one of the top three should make it serve:

| lever | MiB/card | cost / risk |
|---|---|---|
| **`embed_tokens` vocab-split or FP8** | **−621** | It is 2.543 GB **replicated** (1,242 MiB/card — 7.6% of a card for a BF16 lookup table, while `lm_head` is already NVFP4 *and* vocab-split). Lowest risk; vocab-parallel embedding costs one extra reduce per token (~10 µs against 128 already). |
| **Cap `kv_f16` by depth** | −512 | It is already OOM-safe (`chunk.cu:145-158` frees and clears the error) and `chunk.cu:479` then drops `prefill_flash_v2` for v1 MMA — but that fallback is *silent*, so today you lose pp without any log line. Making the cap explicit and depth-based costs pp predictably instead of by allocation luck. |
| **`kSnapWin` 4 → 2 at deep ctx** | −151 | `decoder.h:295` notes accepts beyond the window already fall back to checkpoint+replay, so this degrades gracefully *by design*. Costs some spec acceptance at depth. |
| `--no-spec` at 262k | −302 | Drops `gsnaps` entirely, and with it the +25.7% spec advantage over the llama.cpp bar. |
| `kChunkRows` 512 → 256 above some depth | −131 | ~6% pp (qwen35moe measured 512 vs 256 = +6.4% pp @258k). |
| K `q8_0` → `q4_0` | −1,024 | **Last resort.** K feeds the softmax score directly, so error is exponentiated — the mechanism W-20261204-01 rejects for the projection planes. V is already q4_0 because it is a payload, not a score input. |

Recommended: `embed_tokens` + an explicit depth cap on `kv_f16`. Together that is ~1,133 MiB/card,
turning a −1,089 MiB shortfall into real headroom, without touching K precision, the chunk width, or
spec decode.

**Two flags you must pass regardless:**

- `--max-ctx 262144`. The flag defaults to **65536** (`apps/serve/main.cpp:69`) and serve always
  passes a value, so the qwen38 generator's own 262144 fallback never fires.
- `--temperature 0`. The checkpoint's `generation_config.json` publishes `temperature: 1.0`, serve
  adopts it as the default for requests that omit it (`main.cpp:49-53` → `openai.cpp:255`), and the
  qwen38 generator is greedy-only — so a stock OpenAI client gets **HTTP 500**. T-20261204-12.

**Servable ceiling measured by bisect** (`--spec`, one request per boot, logs
`/home/tisaak/qwen38-par/ctx-max/bisect-*.log`): **131,072 / 163,840 / 196,608 all serve OK**
(boot 13,320 / 13,796 / 14,204 MiB per card), 262,144 boots but OOMs on the first request. So the
ceiling is between 196,608 and 262,144, and the shortfall is only **~150-300 MiB/card** — a small,
well-priced fix, not a redesign. The decode ladder reaches 262,136 because `model_qwen38_bench`
never allocates prefill scratch; that gap *is* the problem. Full plan, priced levers and rejected
options: `knowledge/lean-agent-flow/todo/20261204_qwen38-ctx-262k-plan.md` (T-20261204-10).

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
| `QWEN38_CHUNK_MODE` | **FAST** (since 2026-12-04) | leave on. `F16`/`MMA` restores the old default. pp 1,535 → **2,139 tok/s** @117k (1.39×), spec tg 60.57 → **77.49** (E 2.20 → 2.75); greedy decode unchanged. Greedy ids are bitwise-identical to F16 at 2k but re-roll at ≥60k, so **deep streamhash anchors are mode-specific**. Flipped by D-20261204-06; a real-model PPL/KL gate for this pack still does not exist (T-20261204-04) | measured 2026-12-04 |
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
