#include "arch/qwen35moe/model/decode_graph.h"

#include <cstring>
#include <stdexcept>
#include <string>

#include "arch/qwen35moe/kernels/attn/decode_attn.h"
#include "arch/qwen35moe/model/decoder.h"

namespace oblinfer::arch::qwen35moe {
namespace {

namespace attn = oblinfer::arch::qwen35moe::kernels;

constexpr int kEmbedThreads = 256;  // dense_ops.cu's kThreads: same blocking, same result

void check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

std::uint64_t as_handle(void* p) { return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p)); }

void* as_pointer(std::uint64_t h) { return reinterpret_cast<void*>(static_cast<std::uintptr_t>(h)); }

__global__ void embedding_row_dev_kernel(const __nv_bfloat16* table, const int* row, float* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = __bfloat162float(table[std::size_t(row[0]) * n + i]);
}

__global__ void set_step_inputs_kernel(int token, int pos, int* token_dev, int* pos_dev) {
  *token_dev = token;
  *pos_dev = pos;
}

// The graph a stream is capturing into, plus how many nodes it holds so far. Captured nodes keep the order the
// launches made, so the range a launch produced is a contiguous window at the end.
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

cudaError_t embedding_row_dev(const __nv_bfloat16* table, const int* row, float* out, int n, cudaStream_t stream) {
  if (!table || !row || !out || n <= 0) return cudaErrorInvalidValue;
  embedding_row_dev_kernel<<<(n + kEmbedThreads - 1) / kEmbedThreads, kEmbedThreads, 0, stream>>>(table, row, out,
                                                                                                  n);
  return cudaGetLastError();
}

cudaError_t set_step_inputs(int token, int pos, int* token_dev, int* pos_dev, cudaStream_t stream) {
  if (!token_dev || !pos_dev) return cudaErrorInvalidValue;
  set_step_inputs_kernel<<<1, 1, 0, stream>>>(token, pos, token_dev, pos_dev);
  return cudaGetLastError();
}

void DecodeGraphCapture::begin(cudaStream_t stream) {
  if (open_) throw std::runtime_error("a capture window is already open");
  capturing_graph(stream, &window_);
  open_ = true;
}

void DecodeGraphCapture::end(cudaStream_t stream, const void* args, std::size_t size, std::size_t pos_offset,
                             const int* counts, int expected, bool is_rope) {
  if (!open_) throw std::runtime_error("no capture window is open");
  open_ = false;
  std::size_t after = 0;
  cudaGraph_t graph = capturing_graph(stream, &after);
  if (after <= window_) throw std::runtime_error("the position-bearing launch added no node to the capture");
  if (counts && after - window_ != std::size_t(expected))
    throw std::runtime_error("the launch added " + std::to_string(after - window_) + " nodes instead of " +
                             std::to_string(expected));
  std::vector<cudaGraphNode_t> nodes(after);
  check(cudaGraphGetNodes(graph, nodes.data(), &after), "captured nodes");
  // Both argument structs open with a pointer member and carry `pos` as an int inside the recorded size, so
  // these two reads identify the node without touching padding.
  const void* want_key = *static_cast<const void* const*>(args);
  const int want_pos = *reinterpret_cast<const int*>(static_cast<const char*>(args) + pos_offset);
  for (std::size_t i = window_; i < after; ++i) {
    cudaGraphNodeType type = cudaGraphNodeTypeKernel;
    check(cudaGraphNodeGetType(nodes[i], &type), "captured node type");
    if (type != cudaGraphNodeTypeKernel)
      throw std::runtime_error("a position-bearing launch captured a node that is not a kernel");
    cudaKernelNodeParams p{};
    check(cudaGraphKernelNodeGetParams(nodes[i], &p), "captured node params");
    if (!p.func || !p.kernelParams || !p.kernelParams[0])
      throw std::runtime_error("a captured kernel node exposes no argument buffer");
    const void* node_key = *static_cast<const void* const*>(p.kernelParams[0]);
    int node_pos = 0;
    std::memcpy(&node_pos, static_cast<const char*>(p.kernelParams[0]) + pos_offset, sizeof(node_pos));
    if (node_key != want_key || node_pos != want_pos)
      throw std::runtime_error("a captured node does not hold the position argument it was recorded with");
    // The rope and attention launchers pass their args struct as the kernel's first parameter (norm_rope_kernel
    // in rope_norm.cu; kv_store_*, decode_kernel and decode_split_kernel in decode_attn.cu; the batch store and
    // verify kernels), so the struct is one kernelParams entry. decode_graph_run rebuilds that entry per replay.
    DecodeGraphPosNode pn;
    pn.node = nodes[i];
    pn.params = p;
    pn.params.kernelParams = nullptr;  // the node's own array is not ours to keep
    pn.params.extra = nullptr;
    pn.bytes.assign(static_cast<const char*>(p.kernelParams[0]),
                    static_cast<const char*>(p.kernelParams[0]) + size);
    const int count = counts ? counts[i - window_] : 1;
    for (int k = 1; k < count; ++k) pn.extra.push_back(p.kernelParams[k]);
    pn.offset = pos_offset;
    pn.is_rope = is_rope;
    pos_nodes_.push_back(std::move(pn));
  }
}

void DecodeGraphCapture::copy_begin(cudaStream_t stream) {
  if (copy_open_) throw std::runtime_error("a copy window is already open");
  capturing_graph(stream, &copy_window_);
  copy_open_ = true;
}

void DecodeGraphCapture::copy_end(cudaStream_t stream) {
  if (!copy_open_) throw std::runtime_error("no copy window is open");
  copy_open_ = false;
  std::size_t after = 0;
  cudaGraph_t graph = capturing_graph(stream, &after);
  if (after <= copy_window_) throw std::runtime_error("the output copy added no node to the capture");
  std::vector<cudaGraphNode_t> nodes(after);
  check(cudaGraphGetNodes(graph, nodes.data(), &after), "captured copy nodes");
  for (std::size_t i = copy_window_; i < after; ++i) {
    cudaGraphNodeType type = cudaGraphNodeTypeKernel;
    check(cudaGraphNodeGetType(nodes[i], &type), "captured copy node type");
    if (type != cudaGraphNodeTypeMemcpy)
      throw std::runtime_error("the output copy captured a node that is not a memcpy");
    DecodeGraphCopyNode cn;
    cn.node = nodes[i];
    check(cudaGraphMemcpyNodeGetParams(nodes[i], &cn.params), "captured copy params");
    copy_nodes_.push_back(cn);
  }
}

void DecodeGraphCapture::splice(cudaStream_t stream, cudaGraph_t child) {  if (!child) throw std::runtime_error("no second-device graph to splice into the step");
  if (hop_) throw std::runtime_error("a second-device graph is already waiting to be joined");
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  cudaGraph_t graph = nullptr;
  const cudaGraphNode_t* deps = nullptr;
  const cudaGraphEdgeData* edges = nullptr;
  std::size_t n = 0;
  check(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &deps, &edges, &n), "capture dependencies");
  if (status != cudaStreamCaptureStatusActive) throw std::runtime_error("the step stream is not capturing");
  cudaGraphNode_t node = nullptr;
  check(cudaGraphAddChildGraphNode(&node, graph, deps, n, child), "splice the second-device graph");
  hop_ = node;
  ++hops_;
}

void DecodeGraphCapture::join(cudaStream_t stream) {
  if (!hop_) throw std::runtime_error("join with no second-device graph spliced");
  check(cudaStreamUpdateCaptureDependencies(stream, &hop_, nullptr, 1, cudaStreamAddCaptureDependencies),
        "join the second-device graph");
  hop_ = nullptr;
}

void decode_graph_free(DecodeGraph* g) {
  if (!g) return;
  if (g->exec) cudaGraphExecDestroy(g->exec);
  if (g->graph) cudaGraphDestroy(g->graph);
  g->exec = nullptr;
  g->graph = nullptr;
  g->pos_nodes.clear();
  g->copy_nodes.clear();
  g->stats = {};
  g->splits = 0;
  g->n = 1;
  g->ids_dev = 0;
  g->ids_count = 0;
  g->stream = nullptr;
}

namespace {

// Instantiates a capture that has just been ended, tallies its nodes, hands the per-replay patch lists to `g`
// and uploads the executable. Shared by the single-token and the verify step so the two cannot drift.
void finish_capture(DecodeGraph* g, cudaGraph_t graph, DecodeGraphCapture* cap) {
  g->graph = graph;
  check(cudaGraphInstantiate(&g->exec, graph, 0), "instantiate the step graph");

  std::size_t n = 0;
  check(cudaGraphGetNodes(graph, nullptr, &n), "step graph nodes");
  g->stats.nodes = int(n);
  std::vector<cudaGraphNode_t> nodes(n);
  check(cudaGraphGetNodes(graph, nodes.data(), &n), "step graph node list");
  for (cudaGraphNode_t node : nodes) {
    cudaGraphNodeType type = cudaGraphNodeTypeKernel;
    check(cudaGraphNodeGetType(node, &type), "step graph node type");
    if (type == cudaGraphNodeTypeKernel) ++g->stats.kernels;
    else if (type == cudaGraphNodeTypeMemcpy) ++g->stats.copies;
    else if (type == cudaGraphNodeTypeMemset) ++g->stats.memsets;
    // A spliced second-device graph lands as a node that executes an embedded graph.
    else if (type == cudaGraphNodeTypeGraph) ++g->stats.hops;
  }
  // The recorder says how many hops it spliced; the graph says how many landed. A difference is dropped work.
  if (g->stats.hops != cap->hops())
    throw std::runtime_error("the captured step holds " + std::to_string(g->stats.hops) + " of " +
                             std::to_string(cap->hops()) + " second-device hops");
  g->pos_nodes = cap->take_pos_nodes();
  g->copy_nodes = cap->take_copy_nodes();
  g->stats.pos_nodes = int(g->pos_nodes.size());
  if (g->pos_nodes.empty()) throw std::runtime_error("the captured step holds no position-bearing node");
  check(cudaGraphUpload(g->exec, g->stream), "upload the step graph");
}

}  // namespace

bool decode_graph_build(DecodeGraph* g, Decoder& dec, int splits, std::string* error) {
  if (!g) return false;
  decode_graph_free(g);
  try {
    if (splits < 1 || splits > attn::kMaxSplits) throw std::runtime_error("attention split bucket out of range");
    const int pos = dec.capture_pos(splits);
    if (pos < 0 || pos >= dec.max_pos()) throw std::runtime_error("no capture position inside the bucket");
    if (!dec.prepare_graph(error)) return false;
    g->splits = splits;
    g->stream = dec.graph_stream();
    g->token_dev = as_handle(dec.token_dev());
    g->pos_dev = as_handle(dec.pos_dev());

    DecodeGraphCapture cap;
    check(cudaStreamBeginCapture(g->stream, cudaStreamCaptureModeThreadLocal), "begin the step capture");
    cudaGraph_t graph = nullptr;
    try {
      dec.enqueue_graph(pos, &cap);
    } catch (...) {
      if (cudaStreamEndCapture(g->stream, &graph) == cudaSuccess && graph) cudaGraphDestroy(graph);
      throw;
    }
    check(cudaStreamEndCapture(g->stream, &graph), "end the step capture");
    finish_capture(g, graph, &cap);
    return true;
  } catch (const std::exception& e) {
    decode_graph_free(g);
    if (error) *error = e.what();
    return false;
  }
}

namespace {

// Rewrites the position inside every argument the capture registered. Returns false with the reason on the
// first node that refuses the patch, which is what tells the caller to drop the graph and step eagerly.
bool patch_positions(DecodeGraph* g, int pos, std::string* error, int rope_delta = 0) {
  for (auto& node : g->pos_nodes) {
    if (node.offset + sizeof(pos) > node.bytes.size()) {
      if (error) *error = "the captured argument is shorter than its position field";
      return false;
    }
    // Rope nodes take the multimodal-shifted angle position; KV/attention nodes the raw cache slot.
    const int write = node.is_rope ? pos + rope_delta : pos;
    std::memcpy(node.bytes.data() + node.offset, &write, sizeof(write));
    // The whole argument list is rebuilt: the struct from our own copy, then the node's own pointers for the
    // scalars a launch passed beside it.
    void* kp[4] = {node.bytes.data(), nullptr, nullptr, nullptr};
    for (std::size_t k = 0; k < node.extra.size() && k + 1 < 4; ++k) kp[k + 1] = node.extra[k];
    cudaKernelNodeParams p = node.params;
    p.kernelParams = kp;  // the array only has to outlive this call
    p.extra = nullptr;
    const cudaError_t err = cudaGraphExecKernelNodeSetParams(g->exec, node.node, &p);
    if (err != cudaSuccess) {
      if (error) *error = std::string("rewrite the captured position: ") + cudaGetErrorString(err);
      return false;
    }
  }
  return true;
}

}  // namespace

bool decode_graph_build_batch(DecodeGraph* g, Decoder& dec, int n, int pos, std::string* error) {
  if (!g) return false;
  decode_graph_free(g);
  try {
    if (n < 1 || n > attn::BATCH_MAX) throw std::runtime_error("verify width outside 1..BATCH_MAX");
    if (pos < 0 || pos + n > dec.max_pos()) throw std::runtime_error("the verify block leaves the cache");
    // A band plan that splits the cache across the cards puts the peer's store and split inside the step, and
    // those carry the position by value; a spliced child graph cannot be patched afterwards (decode_graph.h).
    if (dec.bands_split())
      throw std::runtime_error("a two-card band plan runs eager: the peer's band kernels carry the position");
    if (!dec.prepare_batch_graph(n, error)) return false;
    if (!dec.prepare_graph(error)) return false;  // the capture stream and the step-input ints
    g->n = n;
    g->splits = dec.splits_at(pos + n - 1);
    g->stream = dec.graph_stream();
    g->ids_dev = as_handle(dec.batch_ids_dev());
    g->ids_count = n;

    DecodeGraphCapture cap;
    check(cudaStreamBeginCapture(g->stream, cudaStreamCaptureModeThreadLocal), "begin the verify capture");
    cudaGraph_t graph = nullptr;
    try {
      dec.enqueue_batch_graph(n, pos, &cap);
    } catch (...) {
      if (cudaStreamEndCapture(g->stream, &graph) == cudaSuccess && graph) cudaGraphDestroy(graph);
      throw;
    }
    check(cudaStreamEndCapture(g->stream, &graph), "end the verify capture");
    finish_capture(g, graph, &cap);
    if (g->copy_nodes.empty()) throw std::runtime_error("the captured verify step holds no output copy");
    return true;
  } catch (const std::exception& e) {
    decode_graph_free(g);
    if (error) *error = e.what();
    return false;
  }
}

bool decode_graph_run_batch(DecodeGraph* g, const int* ids, int n, int pos, int* next_tokens, std::string* error,
                            int rope_delta) {
  const auto fail = [&](const std::string& what) {
    if (error) *error = what;
    return false;
  };
  if (!g || !g->exec) return fail("no captured verify step for this width and bucket");
  if (!ids || !next_tokens) return fail("the verify step needs ids and an output array");
  if (n != g->ids_count) return fail("the verify width does not match the captured step");
  if (!patch_positions(g, pos, error)) return false;
  // The id block is the one input the graph reads from device memory rather than from a captured argument, so
  // it is staged on the replay stream instead of patched. n is at most eight ints.
  const cudaError_t in =
      cudaMemcpyAsync(as_pointer(g->ids_dev), ids, std::size_t(n) * sizeof(int), cudaMemcpyHostToDevice, g->stream);
  if (in != cudaSuccess) return fail(std::string("stage the verify ids: ") + cudaGetErrorString(in));
  for (auto& copy : g->copy_nodes) {
    cudaMemcpy3DParms p = copy.params;
    p.dstPtr.ptr = next_tokens;  // source, pitch and extent stay as captured
    const cudaError_t err = cudaGraphExecMemcpyNodeSetParams(g->exec, copy.node, &p);
    if (err != cudaSuccess) return fail(std::string("repoint the captured output copy: ") + cudaGetErrorString(err));
  }
  const cudaError_t launch = cudaGraphLaunch(g->exec, g->stream);
  if (launch != cudaSuccess) return fail(std::string("replay the verify graph: ") + cudaGetErrorString(launch));
  return true;
}

bool decode_graph_run(DecodeGraph* g, int token, int pos, std::string* error, int rope_delta) {
  const auto fail = [&](const std::string& what) {
    if (error) *error = what;
    return false;
  };
  if (!g || !g->exec) return fail("no captured step for this bucket");
  if (!patch_positions(g, pos, error)) return false;
  const cudaError_t in = set_step_inputs(token, pos, static_cast<int*>(as_pointer(g->token_dev)),
                  static_cast<int*>(as_pointer(g->pos_dev)), g->stream);
  if (in != cudaSuccess) return fail(std::string("step inputs: ") + cudaGetErrorString(in));
  const cudaError_t launch = cudaGraphLaunch(g->exec, g->stream);
  if (launch != cudaSuccess) return fail(std::string("replay the step graph: ") + cudaGetErrorString(launch));
  return true;
}

}  // namespace oblinfer::arch::qwen35moe
