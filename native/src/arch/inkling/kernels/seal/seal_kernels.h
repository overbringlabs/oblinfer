// Public boundary of the seal area (house rule: raw-pointer launchers, stream in, no alloc, no
// sync in hot paths, positions read from device memory - KERNELS.md conventions).
//
// S1 ships the codebook plumbing; the codec kernels (pack_block, seal_step, lut_fill) arrive in
// S2, and the attention integration in S3 (P-20261207-05).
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
bool verify_codebook(double* host_back /*[64]*/, cudaStream_t stream);

// Geometry mirror (test gate: device == header).
void fill_device_consts(SealDeviceConsts* host_out, cudaStream_t stream);

}  // namespace oblinfer::arch::inkling::kernels::seal
