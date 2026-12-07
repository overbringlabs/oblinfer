// Public boundary of the seal area (house rule: raw-pointer launchers, stream in, no alloc, no
// sync in hot paths, positions read from device memory - KERNELS.md conventions).
//
// S1 shipped the codebook plumbing; S2 adds seal_pack_blocks / seal_step (full spec in
// plans/20261207_inkling-sealkv.md §S2-spec), which must be BIT-IDENTICAL to seal_ref's exact
// per-init enumeration - the reference is the contract, the device is a statement-for-statement
// warp transcription of it.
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

}  // namespace oblinfer::arch::inkling::kernels::seal
