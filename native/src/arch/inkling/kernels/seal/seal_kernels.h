// Public boundary of the seal area (house rule: raw-pointer launchers, stream in, no alloc, no
// sync in hot paths, positions read from device memory - KERNELS.md conventions).
//
// S2 adds seal_pack_blocks / seal_step. BIT-IDENTITY CONTRACT: the device kernels are a
// statement-for-statement transcription of seal_ref.h (the reference is the definition of the
// format); test_seal memcmps device output against the reference on sm_120.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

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

// One (visit, side) bufferset. Ring is the rotated BF16 region [kRing][heads][kHeadDim];
// k_blk/v_blk/aux are [block][head] major with spec(b,b) strides (seal.h comment).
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
};

// Seal nblk complete blocks per head per side. Deterministic; identical inputs -> bit-identical
// outputs; equal to seal_ref::seal_side on the same ring bytes.
void seal_pack_blocks(cudaStream_t stream, const SealPackArgs& a);

// Per-decode-step variant: fixed grid, derives the block from device pos, fires only on the
// step whose (pos - kDelta) crosses a 16-token boundary (seals the just-completed block).
// CUDA-graph capturable: no host reads of pos, no allocation, constant launch shape.
void seal_step(cudaStream_t stream, const SealPackArgs& a);

}  // namespace oblinfer::arch::inkling::kernels::seal
