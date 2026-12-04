#include "arch/qwen38/model/decode_graph.h"

#include <cstring>
#include <cstdio>
#include <stdexcept>

#include "arch/qwen38/model/decoder.h"

namespace oblinfer::arch::qwen38 {
namespace {

constexpr int kEmbedThreads = 256;  // dense_ops.cu's kThreads: same blocking, same result

void check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

__global__ void embedding_row_dev_kernel(const __nv_bfloat16* table, const int* row, float* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = __bfloat162float(table[std::size_t(row[0]) * n + i]);
}

// e4m3fn decode, the same arithmetic kernels/quant/gemv.cu uses for the fp8 planes (bias 7,
// subnormal mant * 2^-9, the NaN code decodes to 0).
__device__ __forceinline__ float embed_e4m3_to_float(std::uint8_t code) {
  const int sign = (code >> 7) & 1;
  const int exp = (code >> 3) & 0xF;
  const int mant = code & 0x7;
  if (exp == 0xF && mant == 0x7) return 0.0f;
  const float value = exp == 0 ? ldexpf(float(mant), -9) : ldexpf(1.0f + float(mant) / 8.0f, exp - 7);
  return sign ? -value : value;
}

__global__ void embedding_row_fp8_kernel(const std::uint8_t* table, float scale, int row, float* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = scale * embed_e4m3_to_float(table[std::size_t(row) * n + i]);
}

__global__ void embedding_row_dev_fp8_kernel(const std::uint8_t* table, float scale, const int* row, float* out,
                                             int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = scale * embed_e4m3_to_float(table[std::size_t(row[0]) * n + i]);
}

__global__ void set_step_token_kernel(int token, int* token_dev) { *token_dev = token; }

// The graph a stream is capturing into, plus how many nodes it holds so far. Captured nodes keep the
// order the launches made, so the range one launch produced is a contiguous window at the end.
cudaGraph_t capturing_graph(cudaStream_t stream, std::size_t* nodes) {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  cudaGraph_t graph = nullptr;
  const cudaGraphNode_t* deps = nullptr;
  const cudaGraphEdgeData* edges = nullptr;
  std::size_t n = 0;
  check(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &deps, &edges, &n), "capture state");
  if (status != cudaStreamCaptureStatusActive) throw std::runtime_error("the step stream is not capturing");
  if (nodes) {
    std::size_t count = 0;
    check(cudaGraphGetNodes(graph, nullptr, &count), "captured node count");
    *nodes = count;
  }
  return graph;
}

}  // namespace

cudaError_t embedding_row_dev(const __nv_bfloat16* table, const int* row, float* out, int n,
                              cudaStream_t stream) {
  if (!table || !row || !out || n <= 0) return cudaErrorInvalidValue;
  embedding_row_dev_kernel<<<(n + kEmbedThreads - 1) / kEmbedThreads, kEmbedThreads, 0, stream>>>(
      table, row, out, n);
  return cudaGetLastError();
}

cudaError_t embedding_row_fp8(const std::uint8_t* table, float scale, int row, float* out, int n,
                              cudaStream_t stream) {
  if (!table || !out || n <= 0 || row < 0) return cudaErrorInvalidValue;
  embedding_row_fp8_kernel<<<(n + kEmbedThreads - 1) / kEmbedThreads, kEmbedThreads, 0, stream>>>(table, scale, row,
                                                                                                  out, n);
  return cudaGetLastError();
}

cudaError_t embedding_row_dev_fp8(const std::uint8_t* table, float scale, const int* row, float* out, int n,
                                  cudaStream_t stream) {
  if (!table || !row || !out || n <= 0) return cudaErrorInvalidValue;
  embedding_row_dev_fp8_kernel<<<(n + kEmbedThreads - 1) / kEmbedThreads, kEmbedThreads, 0, stream>>>(table, scale,
                                                                                                      row, out, n);
  return cudaGetLastError();
}

cudaError_t set_step_token(int token, int* token_dev, cudaStream_t stream) {
  if (!token_dev) return cudaErrorInvalidValue;
  set_step_token_kernel<<<1, 1, 0, stream>>>(token, token_dev);
  return cudaGetLastError();
}

void GraphCapture::begin(cudaStream_t stream) {
  if (open_) throw std::runtime_error("a capture window is already open");
  capturing_graph(stream, &window_);
  open_ = true;
}

void GraphCapture::end(cudaStream_t stream, const void* args, std::size_t size, std::size_t pos_offset,
                       bool is_rope) {
  if (!open_) throw std::runtime_error("no capture window is open");
  open_ = false;
  std::size_t after = 0;
  cudaGraph_t graph = capturing_graph(stream, &after);
  if (after != window_ + 1)
    throw std::runtime_error("the position-bearing launch added " + std::to_string(after - window_) +
                             " nodes instead of one");
  std::vector<cudaGraphNode_t> nodes(after);
  check(cudaGraphGetNodes(graph, nodes.data(), &after), "captured nodes");
  const cudaGraphNode_t node = nodes[window_];
  cudaGraphNodeType type = cudaGraphNodeTypeKernel;
  check(cudaGraphNodeGetType(node, &type), "captured node type");
  if (type != cudaGraphNodeTypeKernel)
    throw std::runtime_error("a position-bearing launch captured a node that is not a kernel");
  cudaKernelNodeParams p{};
  check(cudaGraphKernelNodeGetParams(node, &p), "captured node params");
  if (!p.func || !p.kernelParams || !p.kernelParams[0])
    throw std::runtime_error("the captured kernel node exposes no argument buffer");
  // Every pos-bearing kernel in this pack takes exactly one argument, the struct — a launcher that
  // grows a scalar beside it would replay with a patched struct and a stale second entry, which the
  // Phase-3 id gate catches; the qwen35moe capture records such extra pointers, this one does not.
  // Every pos-bearing kernel in this pack opens its argument with a pointer and carries `pos` as an
  // int inside the recorded size, so these two reads identify the node without touching padding.
  const void* want_key = *static_cast<const void* const*>(args);
  const int want_pos = *reinterpret_cast<const int*>(static_cast<const char*>(args) + pos_offset);
  const void* node_key = *static_cast<const void* const*>(p.kernelParams[0]);
  int node_pos = 0;
  std::memcpy(&node_pos, static_cast<const char*>(p.kernelParams[0]) + pos_offset, sizeof(node_pos));
  if (node_key != want_key || node_pos != want_pos)
    throw std::runtime_error("a captured node does not hold the position argument it was recorded with");
  GraphPosNode pn;
  pn.node = node;
  pn.params = p;
  pn.params.kernelParams = nullptr;  // the node's own array is not ours to keep
  pn.bytes.assign(static_cast<const char*>(p.kernelParams[0]),
                  static_cast<const char*>(p.kernelParams[0]) + size);
  pn.offset = pos_offset;
  pn.is_rope = is_rope;
  pos_nodes_.push_back(std::move(pn));
}

void qwen_graph_free(CardGraph* g) {
  if (!g) return;
  if (g->exec) cudaGraphExecDestroy(g->exec);
  if (g->graph) cudaGraphDestroy(g->graph);
  g->exec = nullptr;
  g->graph = nullptr;
  g->pos_nodes.clear();
  g->card = -1;
  g->nodes = g->kernels = g->copies = 0;
}

bool qwen_graph_build(CardGraph* g, Decoder& dec, int card, std::string* error) {
  if (!g) return false;
  qwen_graph_free(g);
  try {
    if (card < 0 || card > 1) throw std::runtime_error("graph card out of range");
    const int pos = dec.capture_pos();
    if (pos < 0 || pos >= dec.max_pos()) throw std::runtime_error("the capture position leaves the cache");
    if (!dec.prepare_graph(card, error)) return false;
    g->card = card;

    check(cudaSetDevice(dec.graph_device(card)), "graph capture device");
    const cudaStream_t st = dec.graph_stream(card);
    check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin the step capture");
    cudaGraph_t graph = nullptr;
    GraphCapture cap;
    try {
      dec.enqueue_graph_card(card, pos, &cap);
    } catch (...) {
      if (cudaStreamEndCapture(st, &graph) == cudaSuccess && graph) cudaGraphDestroy(graph);
      throw;
    }
    check(cudaStreamEndCapture(st, &graph), "end the step capture");

    const int want = dec.graph_pos_nodes_expected();
    if (cap.pos_nodes() != want)
      throw std::runtime_error("the captured step holds " + std::to_string(cap.pos_nodes()) +
                               " position nodes, expected " + std::to_string(want));
    g->graph = graph;
    check(cudaGraphInstantiate(&g->exec, graph, 0), "instantiate the step graph");

    std::size_t n = 0;
    check(cudaGraphGetNodes(graph, nullptr, &n), "step graph nodes");
    g->nodes = int(n);
    std::vector<cudaGraphNode_t> nodes(n);
    check(cudaGraphGetNodes(graph, nodes.data(), &n), "step graph node list");
    for (cudaGraphNode_t node : nodes) {
      cudaGraphNodeType type = cudaGraphNodeTypeKernel;
      check(cudaGraphNodeGetType(node, &type), "step graph node type");
      if (type == cudaGraphNodeTypeKernel) ++g->kernels;
      else if (type == cudaGraphNodeTypeMemcpy) ++g->copies;
      else throw std::runtime_error("the captured step holds a node that is neither kernel nor copy");
    }
    g->pos_nodes = cap.take_pos_nodes();
    check(cudaGraphUpload(g->exec, st), "upload the step graph");
    std::fprintf(stderr, "[qwen38] graph card %d: %d nodes (%d kernels, %d copies, %d position-patched)\n",
                 card, g->nodes, g->kernels, g->copies, int(g->pos_nodes.size()));
    std::fflush(stderr);
    return true;
  } catch (const std::exception& e) {
    qwen_graph_free(g);
    if (error) *error = e.what();
    return false;
  }
}

namespace {

// Rewrites the position inside every argument the capture registered. Returns false with the reason
// on the first node that refuses the patch, which is what tells the caller to drop the graph.
bool patch_positions(CardGraph* g, int pos, std::string* error, int rope_delta) {
  for (std::size_t idx = 0; idx < g->pos_nodes.size(); ++idx) {
    auto& node = g->pos_nodes[idx];
    if (node.offset + sizeof(pos) > node.bytes.size()) {
      if (error) *error = "the captured argument is shorter than its position field";
      return false;
    }
    const int write = node.is_rope ? pos + rope_delta : pos;
    std::memcpy(node.bytes.data() + node.offset, &write, sizeof(write));
    void* kp = node.bytes.data();  // the array only has to outlive this call
    cudaKernelNodeParams p = node.params;
    p.kernelParams = &kp;
    p.extra = nullptr;
    const cudaError_t err = cudaGraphExecKernelNodeSetParams(g->exec, node.node, &p);
    if (err != cudaSuccess) {
      if (error)
        *error = "rewrite the captured position (card=" + std::to_string(g->card) +
                 " idx=" + std::to_string(idx) + " grid=" + std::to_string(p.gridDim.x) + "," +
                 std::to_string(p.gridDim.y) + "," + std::to_string(p.gridDim.z) + " smem=" +
                 std::to_string(p.sharedMemBytes) + "): " + cudaGetErrorString(err);
      return false;
    }
  }
  return true;
}

}  // namespace

bool qwen_graph_patch_positions(CardGraph* g, int pos, std::string* error, int rope_delta) {
  if (!g || !g->exec) {
    if (error) *error = "no captured graph";
    return false;
  }
  return patch_positions(g, pos, error, rope_delta);
}

bool qwen_graph_run(CardGraph* g, Decoder& dec, int card, int token, int pos, std::string* error,
                    int rope_delta) {
  const auto fail = [&](const std::string& what) {
    if (error) *error = what;
    return false;
  };
  if (!g || !g->exec) return fail("no captured step for this card");
  if (g->card != card) return fail("the captured step belongs to the other card");
  if (pos >= dec.max_pos()) return fail("the replay position leaves the cache");
  if (!patch_positions(g, pos, error, rope_delta)) return false;
  const cudaStream_t st = dec.graph_stream(card);
  const cudaError_t in = set_step_token(token, dec.token_dev(card), st);
  if (in != cudaSuccess) return fail(std::string("stage the step token: ") + cudaGetErrorString(in));
  const cudaError_t launch = cudaGraphLaunch(g->exec, st);
  if (launch != cudaSuccess) return fail(std::string("replay the step graph: ") + cudaGetErrorString(launch));
  return true;
}

}  // namespace oblinfer::arch::qwen38
