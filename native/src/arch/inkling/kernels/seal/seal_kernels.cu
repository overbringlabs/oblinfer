// Device side of the seal area: the codebook constant and the init/verify launcher. The codec
// kernels (pack block, seal step, LUT fill) land with S2 of P-20261207-05; this file already
// compiles to sm_120a so the area exists for the battery and the table is proven device-visible.
#include "kernels/seal/seal.h"
#include "kernels/seal/seal_kernels.h"

namespace oblinfer::arch::inkling::kernels::seal {

__constant__ double kCptcTab64_dev[kTab64N];
__device__ SealDeviceConsts g_consts_dev;

namespace {

__global__ void device_consts_kernel() {
  // compile-time constants crossing the device boundary (geometry asserts from the header)
  g_consts_dev.block = kBlock;
  g_consts_dev.sink = kSink;
  g_consts_dev.ring = kRing;
  g_consts_dev.tail = kTail;
  g_consts_dev.delta = kDelta;
  g_consts_dev.head_dim = kHeadDim;
  g_consts_dev.aux_bytes = kAuxBytes;
  g_consts_dev.sigma_c = kSigmaC;
  g_consts_dev.a0 = kCptcA0;
  g_consts_dev.a1 = kCptcA1;
}

}  // namespace

void upload_codebook(cudaStream_t stream) {
  cudaMemcpyToSymbolAsync(kCptcTab64_dev, kCptcTab64.data(), kTab64N * sizeof(double), 0,
                          cudaMemcpyHostToDevice, stream);
}

bool verify_codebook(double* host_back, cudaStream_t stream) {
  (void)stream;
  return cudaMemcpyFromSymbol(host_back, kCptcTab64_dev, kTab64N * sizeof(double)) == cudaSuccess;
}

void fill_device_consts(SealDeviceConsts* host_out, cudaStream_t stream) {
  device_consts_kernel<<<1, 1, 0, stream>>>();
  (void)cudaStreamSynchronize(stream);
  cudaMemcpyFromSymbol(host_out, g_consts_dev, sizeof *host_out);
}

}  // namespace oblinfer::arch::inkling::kernels::seal
