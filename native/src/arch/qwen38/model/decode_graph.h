// Per-card CUDA graph of the qwen38 dense-27B tensor-parallel decode step (plan
// 20261127_qwen38-27b-handoff.md, Phase 3).
//
// The eager step enqueues ~1,900 launches and 512 exchange-round calls per token across two cards, so
// the host issue cost, not the math, sets the floor the Phase-3 table measured (40 tok/s at 1k against
// a ~90 weight-floor). Each card's entire half of the step is one graph, captured on its own stream.
// The MoE pack's refusal of its TP step (decoder.cu: "every collective switches the host thread's
// device inside the step") does not apply here: this pack's ring needs no event, no host operation and
// no graph edge (collective.h), and each card's half was capture-legal on its own stream from day one.
// There is no per-layer hop either, so no child-graph splice — cross-card ordering lives in the ring
// flags and resolves at replay time, exactly as the eager path resolves it.
//
// Two values change per token and neither may bake into a node:
//   - the token id reaches the embedding through a device int the graph reads (the graph pass uses
//     embedding_row_dev, same blocking as dense::embedding_row, bit-identical output), written just
//     before each replay by set_step_token; and
//   - the position reaches qk_norm_rope, decode_kv_store and decode_split through by-value argument
//     structs, so the capture registers each node those launches append and qwen_graph_run rewrites
//     the recorded position in place before every replay (the qwen35moe decode_graph.h mechanism).
// Everything else the graph holds is init-time-stable: activation pointers, ring views per slot, the
// argmax copies into the pinned pair of host floats.
//
// One ring consequence of freezing a step: the slot sequence repeats from slot 0 every replay, while
// the eager counter would rotate (256 logical rounds mod 3 slots). Both cards replay the identical
// frozen sequence, so producer and consumer always pair; the only cost is one extra acquire wait at
// each step boundary (last round of step k and first of k+1 share a slot). The protocol is
// counter-based, so this is latency of microseconds, never a correctness question.
//
// A graph is built once per card on the first step that wants one; any refusal (a node the capture
// did not produce, an API error) frees both halves and turns the run eager for good, with the reason
// on stderr — the MoE pack's contract for an unverified graph.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace oblinfer::arch::qwen38 {

class Decoder;

// out[i] = float(table[*row * n + i]). dense::embedding_row takes the row on the host, which a
// captured graph cannot vary; this reads it from device memory with dense_ops.cu's own blocking
// (256 threads, one element per thread, same conversion), so the FP32 row is bit-identical.
cudaError_t embedding_row_dev(const __nv_bfloat16* table, const int* row, float* out, int n,
                              cudaStream_t stream);

// FP8-storage variants (QWEN38_EMBED_FP8=1): table is the packed e4m3 plane the uploader wrote,
// scale is its per-tensor amax/448. Same blocking as the BF16 twins; out[i] = scale * e4m3(table[...]).
cudaError_t embedding_row_fp8(const std::uint8_t* table, float scale, int row, float* out, int n,
                              cudaStream_t stream);
cudaError_t embedding_row_dev_fp8(const std::uint8_t* table, float scale, const int* row, float* out, int n,
                                  cudaStream_t stream);

// Writes the token id into the device int the captured embedding node reads. Called outside the
// graph before each replay, so the id reaches the kernel as an argument rather than through host
// memory the graph would have to alias. (The qwen35moe twin also stages a position int; this pack's
// position only ever lives inside patched argument structs, so one int travels.)
cudaError_t set_step_token(int token, int* token_dev, cudaStream_t stream);

// One captured kernel node whose by-value argument holds the position (DecodeGraphPosNode of the
// qwen35moe pack, minus the scalar-beside-struct support: every pos-bearing launcher in this pack
// passes exactly one argument, the struct).
struct GraphPosNode {
  cudaGraphNode_t node = nullptr;
  cudaKernelNodeParams params{};  // func, grid, block as captured; kernelParams rebuilt per replay
  std::vector<char> bytes;        // the captured argument, with the position rewritten in place
  std::size_t offset = 0;         // where the position sits inside bytes
  // Multimodal RoPE: rope nodes replay at `pos + rope_delta`; KV/attention nodes keep `pos` (cache slot).
  bool is_rope = false;
};

// Collects, while a capture is open, the nodes a replay must patch. Every method throws
// std::runtime_error with the reason when the capture does not look like the step it was opened for;
// a failure is the caller's signal to drop the graph and run eager.
class GraphCapture {
 public:
  // Call around the launch of a kernel whose by-value argument `args` carries the position at
  // `pos_offset`. begin() notes the node count, end() takes the single node the launch appended and
  // checks its recorded argument against `args` (first pointer member and the position int), so a
  // kernel that dropped out of the capture — or a second node nobody asked for — cannot pass unnoticed.
  void begin(cudaStream_t stream);
  void end(cudaStream_t stream, const void* args, std::size_t size, std::size_t pos_offset, bool is_rope = false);

  std::vector<GraphPosNode> take_pos_nodes() { return std::move(pos_nodes_); }
  int pos_nodes() const { return int(pos_nodes_.size()); }

 private:
  std::size_t window_ = 0;
  bool open_ = false;
  std::vector<GraphPosNode> pos_nodes_;
};

// One card's captured step: the definition (which outlives every replay, because
// cudaGraphExecKernelNodeSetParams names nodes of it), the executable, and the patch list.
struct CardGraph {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  std::vector<GraphPosNode> pos_nodes;
  int card = -1;
  int nodes = 0;
  int kernels = 0;
  int copies = 0;
  bool ready() const { return exec != nullptr; }
};

// Captures card `card`'s half of one token at the decoder's capture position. Returns false with the
// reason when any part of the step cannot be captured.
bool qwen_graph_build(CardGraph* g, Decoder& dec, int card, std::string* error);

// Repoints every captured position at `pos`, stages the token id into the device int the embedding
// node reads, and replays. Enqueue-only: the caller drains the card's stream and reads the pinned
// argmax pair afterwards. The decoder's current device must be this card's.
bool qwen_graph_run(CardGraph* g, Decoder& dec, int card, int token, int pos, std::string* error,
                    int rope_delta = 0);
bool qwen_graph_patch_positions(CardGraph* g, int pos, std::string* error, int rope_delta = 0);

void qwen_graph_free(CardGraph* g);

}  // namespace oblinfer::arch::qwen38
