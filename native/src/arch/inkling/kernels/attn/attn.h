// Attention core of one layer visit for M = 1..8 consecutive decode tokens (the PyTorch extension's kernel ported
// to a raw-pointer launcher; contract in native/KERNELS.md, area `attn`): q/rel post-processing, key/value convs +
// state update, KV cache write, split-K attention with relative bias, sink and output gate, in one kernel
// (`ks` = 1 / auto-off: the shipped cluster path; KS > 1 on full layers runs the two-kernel flat-grid
// key-split: kernel A + reduce B, launched together by attn_decode). The auto rule takes the key-split
// arm when `OBLINFER_ATTN_KS` pins it or, with no pin, when `depth` reaches `OBLINFER_ATTN_KS_MIN_CTX`
// (see ks_auto).
// Launched with programmatic dependent launch (as the Python binding does); graph capturable. One launch (two at
// KS > 1) covers `head_count` KV heads of the 8 (a KV-head split runs one launch per device).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace oblinfer::kernels::attn {

// SealKV store mirror (P-20261207-05 S3b): with a full-visit DecodeArgs::seal, the owner block
// additionally writes each new row as BF16 - positions < kSink to the sink arrays, positions >=
// kSink to the ring (slot (pos - kSink) mod kRing). Since S3c-2 the same struct carries the READ
// arm's regions (k_blk/v_blk/aux/cptc1024): with those set, full-visit rows resolve from
// sink/ring/codes instead of the linear cache - the caller must set cache_fp8 = false (the bf16
// instantiations run) and pin ks = 1. RAW-RING: all three regions are true-frame bf16.
struct SealStore {
  void* sink_k = nullptr;  // bf16 [kSink, cache_heads, 128]
  void* sink_v = nullptr;
  void* ring_k = nullptr;  // bf16 [kRing, cache_heads, 128] (plain true-frame, RAW-RING S3c-1)
  void* ring_v = nullptr;
  const uint8_t* k_blk = nullptr;  // sealed records [nblk, cache_heads, k_bytes] (read arm)
  const uint8_t* v_blk = nullptr;
  const uint8_t* aux = nullptr;    // [nblk, cache_heads, 144] mean records
  const float* cptc1024 = nullptr;  // this device's C_L table (seal::cptc1024_dev())
};

struct DecodeArgs {
  const float* proj = nullptr;  // fp32 [M, R]: R = 8600 (sliding) or 8664 (full), SEG order
  int M = 1;                    // 1..8
  const float* q_scale = nullptr;   // fp32 [24, 128]
  const float* r_scale = nullptr;   // fp32 [24, 16]
  const float* rel_proj = nullptr;  // fp32 [16, 1024]
  const float* k_conv = nullptr;    // sliding: fp32 [1024, 4] (conv1d order); full: k_static [4, 1024] by lag
  const float* v_conv = nullptr;
  float* conv_k_state = nullptr;    // fp32 [3, 1024]
  float* conv_v_state = nullptr;
  void* k_cache = nullptr;          // [rows, 8, 128] bf16, or float8_e4m3fn (full layers only)
  void* v_cache = nullptr;
  const SealStore* seal = nullptr;  // full visits: mirror the new rows to sink/ring (S3b); null = off
  bool cache_fp8 = false;
  std::int64_t cache_rows = 0;      // 1024 (sliding) or max_ctx (full), at most 2^30
  std::int64_t* kpos = nullptr;     // sliding: int64 [1024] slot positions (-1 = empty); full: unused
  const std::int64_t* pos = nullptr;  // int64 device, pos[0] = position of the first token
  int window = 0;                   // 1024 (sliding ring) or 0 (full layer, linear cache)
  bool log_scaling = false;         // full layers: q, rel *= tau(p)
  void* workspace = nullptr;        // workspace_bytes(M) bytes, zeroed once at allocation
  std::size_t workspace_size = 0;
  __nv_bfloat16* out = nullptr;     // bf16 [M, out_stride / D * D] rows, head-major from out_head0
  // KV-head split (--kv-split): this launch covers KV heads [head_begin, head_begin + head_count) of the 8;
  // the cache/conv-state rows hold `cache_heads` heads (its own shard) and `out` starts at query head
  // out_head0 with `out_stride` elements per row. The defaults are the one-device launch over all 8 heads.
  int head_begin = 0;
  int head_count = 8;
  int cache_heads = 8;   // heads per cache row and conv-state row on this device
  int out_head0 = 0;     // first query head written to `out` (3 per KV head, from head_begin)
  int out_stride = 3072; // elements between `out` rows
  // Full-attention key-split arm (WS-T1): 0 = auto (an OBLINFER_ATTN_KS pin of 1 / 2 / 4, else the depth
  // gate of `depth` below, both clamped to the device's single-wave ceiling), 1 = shipped cluster path,
  // 2 / 4 = force the two-kernel flat grid — an explicit force runs on ANY cluster size (the split arms
  // are CS = 8 instantiations on a cluster-free flat grid; only the AUTO rule keeps the CS = 8 policy).
  // Sliding layers ignore both the force and the auto rule. Forcing bypasses the ceiling — multi-wave
  // launches are legal, just less bandwidth-efficient — which is how a CUDA-graph capture bakes the arm
  // it wants (ks_auto).
  int ks = 0;
  // Host-known context depth of this launch: rows already in the full cache plus this call's rows.
  // Only the auto rule reads it (the KS > 1 depth gate); 0 = the host did not say, so the gate stays
  // inert and the shipped KS = 1 path runs. No device read: the host counters of the generator loop
  // supply it, so a wrong or stale value can only pick the other (still correct) arm.
  std::int64_t depth = 0;
};

// Bytes of workspace attn_decode needs for up to max_m tokens: a counter (zero the workspace once; the
// kernel resets the counter itself) and the split partials, sized for the widest cluster (CS = 16) and
// the KS = 4 key-split ceiling so the size is device and env independent. One workspace serves every
// layer of a stream-ordered decode step.
std::size_t workspace_bytes(int max_m);

// How many of the kernel's per-head clusters (8 per call) fit on the GPU at once.
int max_active_clusters(int M, int window);

// ---- the auto key-split rule (WS-T1; the Wave-3b #1 depth gate)
// Priority at the selection site, highest first:
//   1. `OBLINFER_ATTN_KS` ∈ {1, 2, 4} PINS one arm at every context depth: 2/4 the key-split arm
//      (clamped to the ceiling), 1 the shipped KS = 1 path — the A-B control column of the timed sweep
//      and the plan's fallback rows, which with the gate live only this pin can run. Unset or a negative
//      value means no pin (the gate decides); anything else warns once and acts as unset, never as 1.
//   2. the depth gate (no pin): a host-known context depth >= `OBLINFER_ATTN_KS_MIN_CTX` (default
//      131072, 0 = the gate is off) takes min(2, the device's single-wave ceiling); below the threshold
//      the shipped KS = 1 cluster path runs, bit-identical.
//   3. a capturing stream never lets the GATE decide: a captured step holds the arm baked at capture
//      while the positions are patched at replay, so a capture-time depth means nothing (the probe log
//      reads `captured->ks1`, and only where the ceiling had an arm to bake). A caller that wants the
//      key-split arm in a graph asks ks_auto() for it at the depth it means to serve, captures a SECOND
//      graph with DecodeArgs::ks set to that arm, and picks between the two per launch on the host depth
//      (Runtime::run_step).
// Rationale: R-20261204-05 §1a (70-SM pair) — KS = 2 is +18.75% tg at 250k but -2.69% / -0.88% at
// 8k / 32k, so the arm is worth its non-bit-identical summation order only at long context.
std::int64_t ks_min_ctx();
// True when the depth gate (no OBLINFER_ATTN_KS pin) is what decides the arm: ks_gate_live() == false
// means one graph per width is enough, because the pinned arm (1 = shipped, 2/4 = key-split) is right
// at every depth.
bool ks_gate_live();
// The arm the rule picks for a FULL-layer visit of width M with an fp8 / bf16 cache and `heads` KV heads
// at context depth `depth` (1 when the answer is the shipped path). `stream` = the launch target, or
// nullptr when the host only asks the rule (it is then treated as not capturing).
int ks_auto(int M, bool cache_fp8, int heads, std::int64_t depth, cudaStream_t stream = nullptr);
// The device's cached single-wave KS ceiling for a profile (no decision line). A graph arm is chosen
// over BOTH cards, so the runtime prints the minimum of this on each device, not device 0's alone.
int ks_ceiling(int M, bool cache_fp8, int heads);
// Log the decision of a REPLAYED decode graph (once per device, head slice and width): the graph path
// never re-enters attn_decode, so without this line the arm a served round ran is not in the log.
// `ceiling` (0 = probe this device) is the cross-card minimum the arm was clamped by.
void ks_log_graph_arm(int M, bool cache_fp8, int heads, std::int64_t depth, int arm, int ceiling = 0);

void attn_decode(const DecodeArgs& a, cudaStream_t stream);

}  // namespace oblinfer::kernels::attn
