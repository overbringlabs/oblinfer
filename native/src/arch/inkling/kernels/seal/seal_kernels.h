// Public boundary of the seal area (house rule: raw-pointer launchers, stream in, no alloc, no
// sync in hot paths, positions read from device memory - KERNELS.md conventions).
//
// S2 adds seal_pack_blocks / seal_step. BIT-IDENTITY CONTRACT: the device kernels are a
// statement-for-statement transcription of seal_ref.h (the reference is the definition of the
// format); test_seal memcmps device output against the reference on sm_120.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "seal.h"  // geometry constants (kRing default in SealPackArgs, Spec sizes)

namespace oblinfer::arch::inkling::kernels::seal {

struct SealDeviceConsts {  // header constants mirrored to the host for capture-time asserts
  int block, sink, ring, tail, delta, head_dim, aux_bytes;
  float sigma_c;
  uint32_t a0, a1;
};

// Upload the CPTC codebook into the module's constant memory (idempotent; call once per context
// after cubin load - the model init path owns this, same pattern as the other areas' tables).
void upload_codebook(cudaStream_t stream);

// Read the constant-memory table back (test gate: device == host, all 64 entries).
bool verify_codebook(double* host_back, cudaStream_t stream);

// Geometry mirror (test gate: device == header).
void fill_device_consts(SealDeviceConsts* host_out, cudaStream_t stream);

// One (visit, side) bufferset. Ring is the PLAIN BF16 region [kRing][heads][kHeadDim] (RAW-RING,
// S3c-1); with rotate_src the pack rotates rows in-register, so the codes match the ring's true-
// frame rows byte-for-byte. k_blk/v_blk/aux are [block][head] major with spec(b,b) strides.
struct SealPackArgs {
  const uint16_t* ring_k = nullptr;
  const uint16_t* ring_v = nullptr;
  uint8_t* k_blk = nullptr;
  uint8_t* v_blk = nullptr;
  uint8_t* aux = nullptr;
  int heads = 8;             // heads this device holds (kv-split: 4)
  int blk_first = 0;         // sealed-block index of grid.x == 0 (block b covers kSink+b*16 ...)
  int nblk = 1;              // blocks to pack
  const int64_t* pos_dev = nullptr;  // seal_step only; null for pack
  int step_m = 1;            // seal_step only: rows in this call; frontier = *pos_dev + step_m
  int* ctr = nullptr;        // seal_step only: int32 [heads][2] per (head, side) count of sealed
                             // blocks. Each step block owns its counter cell (no cross-block
                             // races), seals [ctr, sealed_blocks_at(frontier)) and stores back -
                             // so a verify round that advances the frontier by 1..8 or rolls it
                             // back cannot skip a boundary (the exact-match trigger could).
  // S3b-b2 (prefill): the bulk pack may read a CONTIGUOUS bf16 scratch of new rows instead of
  // the ring - a 3072-row chunk does not fit the 256-slot ring, and segment-wise ring packing
  // leaks blocks across segment edges. The kernel's row coordinate is kSink-RELATIVE (ring slot
  // = row & (kRing-1)); slot = (row - slot_base) & slot_mask, so a scratch covering absolute
  // positions [pos0, pos0+T) needs slot_base = pos0 - kSink (getting this wrong wraps negative
  // through the mask into a huge slot - illegal access). rotate_src rotates each loaded row
  // in-register (bf16-rounded, identical to what the mirror stores to the ring), so both
  // sources seal byte-identical. Defaults: ring semantics (slot_base 0, mask kRing-1).
  int slot_base = 0;
  int slot_mask = kRing - 1;
  bool rotate_src = false;
};

// Seal nblk complete blocks per head per side. Deterministic; identical inputs -> bit-identical
// outputs; equal to seal_ref::seal_side on the same ring bytes.
void seal_pack_blocks(cudaStream_t stream, const SealPackArgs& a);

// Per-decode-step variant: fixed grid, derives the frontier from device pos (+ step_m), and
// seals [ctr, sealed_blocks_at(frontier)) per (head, side) - the counter trigger cannot skip a
// boundary when a verify round advances the frontier by 1..8 or rolls it back, which an
// exact-match trigger can. CUDA-graph capturable: no host reads of pos, no allocation,
// constant launch shape.
void seal_step(cudaStream_t stream, const SealPackArgs& a);

// Gate helper: rotate n_rows fp32 rows of 128 (one warp each) to the ring's bf16 bits - the
// same transcription attn.cu's store uses; test_seal compares it against seal_ref::rotate_row.
void seal_rotate_rows(cudaStream_t stream, const float* raw, uint16_t* out, int n_rows);

// Prefill mirror (S3b-b2): bf16 chunk rows [nrows][heads][128] -> sink (pos < kSink) and rotated
// ring ((pos-kSink) mod kRing). Call per chunk per (visit, device shard); pack from the same
// scratch with rotate_src=true (byte-identical to packing the mirrored ring).
void seal_mirror_rows(cudaStream_t stream, const uint16_t* src_k, const uint16_t* src_v, int pos0, int nrows,
                      uint16_t* sink_k, uint16_t* sink_v, uint16_t* ring_k, uint16_t* ring_v, int heads);

// Device pointer of the full-window codebook table (fp32 C_L, 1024 entries; uploaded by
// upload_codebook). Read-side kernels take it as a parameter (test launcher + attn.cu S3c-2).
const float* cptc1024_dev();

// Gate helper (S3c-1): half-warp decode of every stored row -> out[bi][side][head][16][128] bf16.
void seal_decode_test(cudaStream_t stream, const uint8_t* k_blk, const uint8_t* v_blk, const uint8_t* aux,
                      uint16_t* out, int heads, int nblk);

}  // namespace oblinfer::arch::inkling::kernels::seal
