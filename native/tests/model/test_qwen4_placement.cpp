// Placement planner for the Qwen4-35B-A3B pack: dense slots and one contiguous expert block per MoE layer
// from the published RadixArk export's name patterns, the host-resident PLE block validated and excluded
// from the arena, and the routed-expert split arithmetic both target hosts run on. Host only; the byte
// sizes are synthetic-real (shape x element size of the live export) because the planner takes them from
// the caller (the safetensors headers) and must stay dtype-agnostic.
#include "arch/qwen4/model/placement.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace q4 = oblinfer::arch::qwen4;

#define CHECK(cond)                                                                \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                                \
    }                                                                              \
  } while (0)

namespace {

constexpr std::uint64_t k2 = 2;  // BF16 element
constexpr std::uint64_t kShardRows = 1024;  // synthetic; the live export ships 1,250,028

std::string layer_prefix(int l) {
  return "model.language_model.layers." + std::to_string(l);
}

void add(std::vector<q4::TensorSize>& out, std::string name, std::uint64_t bytes,
         std::vector<std::uint64_t> shape = {}) {
  out.push_back({std::move(name), bytes, std::move(shape)});
}

void add_bf16(std::vector<q4::TensorSize>& out, std::string name, std::uint64_t rows, std::uint64_t cols) {
  add(out, name, rows * cols * k2, {rows, cols});
}

void add_vec(std::vector<q4::TensorSize>& out, std::string name, std::uint64_t n) {
  add(out, name, n * k2, {n});
}

// One layer's GR pair (attn + mlp sides) - the four tensors the live export publishes per side.
void add_gr(std::vector<q4::TensorSize>& out, const std::string& p) {
  for (const char* side : {"attn_hyper_connection", "mlp_hyper_connection"}) {
    add_bf16(out, p + "." + side + ".input_mix_weight_up.weight", 8192, 256);
    add_bf16(out, p + "." + side + ".input_mix_weight_down.weight", 256, 8192);
    add_bf16(out, p + "." + side + ".block_inject_weight.weight", 4, 8192);
    add_vec(out, p + "." + side + ".hc_norm.weight", 8192);
  }
}

void add_mlp_shared(std::vector<q4::TensorSize>& out, const std::string& p) {
  add_bf16(out, p + ".mlp.gate.weight", 256, 2048);
  add_bf16(out, p + ".mlp.shared_expert_gate.weight", 1, 2048);
  add_bf16(out, p + ".mlp.shared_expert.gate_proj.weight", 512, 2048);
  add_bf16(out, p + ".mlp.shared_expert.up_proj.weight", 512, 2048);
  add_bf16(out, p + ".mlp.shared_expert.down_proj.weight", 2048, 512);
}

// The full-attention set: gated q_proj (2 x Q_DIM rows), 2 KV heads x 256, and the QSA indexer.
void add_full_attn(std::vector<q4::TensorSize>& out, const std::string& p) {
  add_bf16(out, p + ".self_attn.q_proj.weight", 8192, 2048);
  add_bf16(out, p + ".self_attn.k_proj.weight", 512, 2048);
  add_bf16(out, p + ".self_attn.v_proj.weight", 512, 2048);
  add_bf16(out, p + ".self_attn.o_proj.weight", 2048, 4096);
  add_vec(out, p + ".self_attn.q_norm.weight", 256);
  add_vec(out, p + ".self_attn.k_norm.weight", 256);
  add_bf16(out, p + ".self_attn.indexer.index_qk_proj.weight", 640, 2048);
  add_vec(out, p + ".self_attn.indexer.q_layernorm.weight", 128);
  add_vec(out, p + ".self_attn.indexer.k_layernorm.weight", 128);
}

void add_gdn(std::vector<q4::TensorSize>& out, const std::string& p) {
  add_bf16(out, p + ".linear_attn.in_proj_qkv.weight", 8192, 2048);
  add_bf16(out, p + ".linear_attn.in_proj_z.weight", 4096, 2048);
  add_bf16(out, p + ".linear_attn.in_proj_a.weight", 32, 2048);
  add_bf16(out, p + ".linear_attn.in_proj_b.weight", 32, 2048);
  add(out, p + ".linear_attn.conv1d.weight", 8192 * 1 * 4 * k2, {8192, 1, 4});
  add(out, p + ".linear_attn.A_log", 32 * 4, {32});
  add(out, p + ".linear_attn.dt_bias", 32 * 4, {32});
  add_vec(out, p + ".linear_attn.norm.weight", 128);
  add_bf16(out, p + ".linear_attn.out_proj.weight", 2048, 4096);
}

// Per-expert NVFP4 artifacts, the live export's shapes: packed U8, F8_E4M3 block scales (one per 16),
// two F32 scalars per projection.
void add_experts(std::vector<q4::TensorSize>& out, const std::string& p, int expert) {
  const std::string b = p + ".mlp.experts." + std::to_string(expert);
  add(out, b + ".gate_proj.weight", 512 * 1024, {512, 1024});
  add(out, b + ".gate_proj.weight_scale", 512 * 128, {512, 128});
  add(out, b + ".gate_proj.weight_scale_2", 4, {});
  add(out, b + ".gate_proj.input_scale", 4, {});
  add(out, b + ".up_proj.weight", 512 * 1024, {512, 1024});
  add(out, b + ".up_proj.weight_scale", 512 * 128, {512, 128});
  add(out, b + ".up_proj.weight_scale_2", 4, {});
  add(out, b + ".up_proj.input_scale", 4, {});
  add(out, b + ".down_proj.weight", 2048 * 256, {2048, 256});
  add(out, b + ".down_proj.weight_scale", 2048 * 32, {2048, 32});
  add(out, b + ".down_proj.weight_scale_2", 4, {});
  add(out, b + ".down_proj.input_scale", 4, {});
}

// The PLE block under layers.1: the mixer weights (device-resident) and the n-gram table (host-resident).
void add_ple(std::vector<q4::TensorSize>& out, const std::string& p, int skip_shard = -1,
             int bad_rows_shard = -1, int bad_width_shard = -1, bool no_meta = false, bool no_scale = false) {
  const std::string ple = p + ".ple";
  add_bf16(out, ple + ".key_proj.weight", 8192, 2048);
  add_bf16(out, ple + ".value_proj.weight", 2048, 2048);
  add_vec(out, ple + ".norm_key.weight", 8192);
  add_vec(out, ple + ".norm_query.weight", 8192);
  add_vec(out, ple + ".norm_conv.weight", 8192);
  add(out, ple + ".conv1d.weight", 8192 * 1 * 4 * k2, {8192, 1, 4});
  const std::string emb = ple + ".ple_embedding";
  if (!no_meta) {
    add(out, emb + ".layer_multipliers", 3 * 8, {3});
    add(out, emb + ".ngram_heads_vocab_sizes", 16 * 8, {16});
    add(out, emb + ".ngram_heads_offsets", 16 * 8, {16});
  }
  if (!no_scale) add(out, emb + ".ngram_embedding.weight_scale", 4, {1});
  for (int s = 0; s < q4::SPLIT_NGRAM_PARTS; ++s) {
    if (s == skip_shard) continue;
    const std::uint64_t rows = s == bad_rows_shard ? kShardRows / 2 : kShardRows;
    const std::uint64_t width = s == bad_width_shard ? 64 : 128;
    add(out, emb + ".ngram_embedding.shard_" + std::to_string(s) + ".weight", rows * width, {rows, width});
  }
}

struct Opts {
  bool with_mtp = true;
  int skip_shard = -1;
  int bad_rows_shard = -1;
  int bad_width_shard = -1;
  bool no_ple_meta = false;
  bool no_ple_scale = false;
  bool no_ple_at_all = false;
  bool drop_expert_artifact = false;   // expert 5 of layer 0 loses gate_proj.weight_scale_2
  bool duplicate_q_proj = false;       // layer 3's q_proj twice
  bool unknown_name = false;           // a name the classifier must reject
  bool mixed_packed = false;           // a per-expert tensor inside the packed MTP block
};

std::vector<q4::TensorSize> checkpoint(const Opts& o) {
  std::vector<q4::TensorSize> out;
  for (int l = 0; l < q4::LAYERS; ++l) {
    const std::string p = layer_prefix(l);
    add_gr(out, p);
    add_mlp_shared(out, p);
    if (q4::is_full_layer(l)) add_full_attn(out, p); else add_gdn(out, p);
    // Experts on two layers only (the planner checks slot-set consistency where they exist; the live
    // export ships all 40 - the test keeps the inventory small).
    if (l == 0 || l == 39) {
      for (int e = 0; e < q4::EXPERTS; ++e) {
        if (o.drop_expert_artifact && e == 5) {
          const std::string b = p + ".mlp.experts.5";
          add(out, b + ".gate_proj.weight", 512 * 1024, {512, 1024});
          add(out, b + ".gate_proj.weight_scale", 512 * 128, {512, 128});
          add(out, b + ".gate_proj.input_scale", 4, {});
          add(out, b + ".up_proj.weight", 512 * 1024, {512, 1024});
          add(out, b + ".up_proj.weight_scale", 512 * 128, {512, 128});
          add(out, b + ".up_proj.weight_scale_2", 4, {});
          add(out, b + ".up_proj.input_scale", 4, {});
          add(out, b + ".down_proj.weight", 2048 * 256, {2048, 256});
          add(out, b + ".down_proj.weight_scale", 2048 * 32, {2048, 32});
          add(out, b + ".down_proj.weight_scale_2", 4, {});
          add(out, b + ".down_proj.input_scale", 4, {});
          continue;
        }
        add_experts(out, p, e);
      }
    }
    if (l == 1 && !o.no_ple_at_all) {
      add_ple(out, p, o.skip_shard, o.bad_rows_shard, o.bad_width_shard, o.no_ple_meta, o.no_ple_scale);
    }
    if (o.duplicate_q_proj && l == 3) add_bf16(out, p + ".self_attn.q_proj.weight", 8192, 2048);
  }

  add_bf16(out, "model.language_model.embed_tokens.weight", 248320, 2048);
  add_bf16(out, "lm_head.weight", 248320, 2048);
  // The final combine mixer: no block_inject at model level (the live export ships three tensors).
  add_bf16(out, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", 8192, 256);
  add_bf16(out, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", 256, 8192);
  add_vec(out, "model.language_model.hyper_connection_mixer.hc_norm.weight", 8192);

  if (o.with_mtp) {
    add_bf16(out, "mtp.fc_embedding.weight", 2048, 2048);
    add_bf16(out, "mtp.fc_hidden.weight", 2048, 2048);
    add_vec(out, "mtp.pre_fc_norm_embedding.weight", 2048);
    add_vec(out, "mtp.pre_fc_norm_hidden.weight", 8192);
    add_bf16(out, "mtp.hyper_connection_mixer.input_mix_weight_up.weight", 8192, 256);
    add_bf16(out, "mtp.hyper_connection_mixer.input_mix_weight_down.weight", 256, 8192);
    add_vec(out, "mtp.hyper_connection_mixer.hc_norm.weight", 8192);
    const std::string m = "mtp.layers.0";
    add_gr(out, m);
    add_mlp_shared(out, m);
    add_full_attn(out, m);  // the MTP layer runs QSA too
    // The packed MTP experts publish WITHOUT an artifact suffix (tensor_names.cpp:182).
    add(out, m + ".mlp.experts.gate_up_proj", 256ull * 1024 * 2048 * k2, {256, 1024, 2048});
    add(out, m + ".mlp.experts.down_proj", 256ull * 2048 * 512 * k2, {256, 2048, 512});
    if (o.mixed_packed) add_experts(out, m, 3);
  }
  if (o.unknown_name) add(out, "model.language_model.layers.0.mlp.experts.banana.weight", 4, {});
  return out;
}

const q4::TensorSlot* find_slot(const q4::PlacementPlan& plan, const std::string& name) {
  for (const q4::TensorSlot& s : plan.model)
    if (s.source == name) return &s;
  for (const q4::LayerPlan& lp : plan.layers) {
    for (const q4::TensorSlot& s : lp.dense)
      if (s.source == name) return &s;
    for (const q4::TensorSlot& s : lp.experts.slots)
      if (s.source == name) return &s;
  }
  return nullptr;
}

std::uint64_t align16(std::uint64_t v) { return (v + 15) / 16 * 16; }

// --------------------------------------------------------------------------- EP plan + PLE geometry

void test_ep_plan() {
  const auto tensors = checkpoint({});
  std::string error;
  const auto plan = q4::plan_placement(tensors, &error);
  if (!plan.has_value()) {
    std::fprintf(stderr, "plan_placement failed: %s\n", error.c_str());
    std::exit(1);
  }
  const q4::PlacementPlan& p = *plan;

  // The host PLE block: validated geometry, table bytes reported, arena untouched.
  CHECK(p.ple.present);
  CHECK(p.ple.shards == q4::SPLIT_NGRAM_PARTS);
  CHECK(p.ple.rows_per_shard == kShardRows);
  CHECK(p.ple.row_bytes == 128);
  CHECK(p.ple.total_rows == kShardRows * q4::SPLIT_NGRAM_PARTS);
  CHECK(p.ple.table_bytes == kShardRows * q4::SPLIT_NGRAM_PARTS * 128);
  CHECK(p.ple.meta);

  // The arena excludes exactly the host tensors: the table, its scale and the three meta vectors.
  std::uint64_t placed_sum = 0;
  for (const q4::TensorSize& t : tensors) {
    const auto parsed = q4::parse_tensor_name(t.name);
    CHECK(parsed.has_value());
    const bool host = parsed->role == q4::Role::Ple &&
                      (parsed->projection == q4::Projection::PleTable ||
                       parsed->projection == q4::Projection::PleMeta);
    if (!host) placed_sum += t.bytes;
  }
  CHECK(p.total_bytes >= placed_sum);
  CHECK(p.total_bytes - placed_sum < 20000);  // alignment padding only (<=15 B per slot, ~900 slots)

  // The PLE mixer weights ARE placed, in layer 1's dense area; the table shards are not.
  CHECK(find_slot(p, layer_prefix(1) + ".ple.key_proj.weight") != nullptr);
  CHECK(find_slot(p, layer_prefix(1) + ".ple.ple_embedding.ngram_embedding.shard_0.weight") == nullptr);
  CHECK(find_slot(p, "model.language_model.hyper_connection_mixer.hc_norm.weight") != nullptr);
  CHECK(find_slot(p, "mtp.layers.0.self_attn.indexer.index_qk_proj.weight") != nullptr);
  CHECK(find_slot(p, "mtp.fc_embedding.weight") != nullptr);

  // Expert blocks: stride = the 12-artifact sum rounded to 16; per-expert layers hold EXPERTS copies.
  const q4::LayerPlan& l0 = p.layers[0];
  const std::uint64_t one_artifact_group = 512 * 1024 + 512 * 128 + 4 + 4;
  const std::uint64_t down_group = 2048 * 256 + 2048 * 32 + 4 + 4;
  CHECK(l0.has_experts);
  CHECK(l0.experts.slots.size() == 12);
  CHECK(l0.experts.stride == align16(2 * one_artifact_group + down_group));
  CHECK(l0.experts.stride % 16 == 0);
  CHECK(l0.experts.bytes == l0.experts.stride * q4::EXPERTS);
  CHECK(p.layers[39].experts.bytes == l0.experts.bytes);

  // The MTP block's packed experts: one stride, not EXPERTS copies.
  const q4::LayerPlan& mtp = p.layers[q4::LAYERS];
  CHECK(mtp.has_experts);
  CHECK(mtp.experts.slots.size() == 2);
  CHECK(mtp.experts.bytes == mtp.experts.stride);
  CHECK(mtp.experts.stride ==
        align16(256ull * 1024 * 2048 * k2 + 256ull * 2048 * 512 * k2));

  // Areas are monotone and non-overlapping: dense before experts, layer after layer.
  std::uint64_t cursor = 0;
  for (const q4::LayerPlan& lp : p.layers) {
    CHECK(lp.dense_arena_offset >= cursor);
    cursor = lp.dense_arena_offset + lp.dense_bytes;
    if (lp.has_experts) {
      CHECK(lp.experts.arena_offset >= cursor);
      cursor = lp.experts.arena_offset + lp.experts.bytes;
    }
  }
  CHECK(cursor == p.total_bytes);
  std::printf("PASS ep plan: arena %llu MiB, ple host table %llu MiB, stride %llu\n",
              static_cast<unsigned long long>(p.total_bytes >> 20),
              static_cast<unsigned long long>(p.ple.table_bytes >> 20),
              static_cast<unsigned long long>(l0.experts.stride));
}

void test_include_mtp_off() {
  const auto tensors = checkpoint({});
  std::string error;
  const auto full = q4::plan_placement(tensors, &error, q4::PlacementMode::ExpertParallel, true);
  const auto lean = q4::plan_placement(tensors, &error, q4::PlacementMode::ExpertParallel, false);
  CHECK(full.has_value() && lean.has_value());
  CHECK(lean->total_bytes < full->total_bytes);
  CHECK(lean->layers[q4::LAYERS].dense.empty() && !lean->layers[q4::LAYERS].has_experts);
  for (const q4::TensorSlot& s : lean->model) CHECK(!s.source.starts_with("mtp."));
  std::printf("PASS include_mtp=false drops the block (%llu -> %llu MiB)\n",
              static_cast<unsigned long long>(full->total_bytes >> 20),
              static_cast<unsigned long long>(lean->total_bytes >> 20));
}

// --------------------------------------------------------------------------- PLE refusals

void expect_fail_substr(const std::vector<q4::TensorSize>& tensors, const char* needle) {
  std::string error;
  const auto plan = q4::plan_placement(tensors, &error);
  CHECK(!plan.has_value());
  CHECK(error.find(needle) != std::string::npos);
}

void test_ple_refusals() {
  Opts o;
  o.skip_shard = 7;
  expect_fail_substr(checkpoint(o), "127 shards");
  o = {};
  o.bad_rows_shard = 3;
  expect_fail_substr(checkpoint(o), "unequal row counts");
  o = {};
  o.bad_width_shard = 9;
  expect_fail_substr(checkpoint(o), "[rows, 128]");
  o = {};
  o.no_ple_meta = true;
  expect_fail_substr(checkpoint(o), "0 meta tensors");
  o = {};
  o.no_ple_scale = true;
  expect_fail_substr(checkpoint(o), "0 table scales");
  o = {};
  o.no_ple_at_all = true;
  expect_fail_substr(checkpoint(o), "no PLE n-gram block");
  std::printf("PASS ple refusals\n");
}

void test_malformed() {
  Opts o;
  o.duplicate_q_proj = true;
  expect_fail_substr(checkpoint(o), "duplicate tensor");
  o = {};
  o.unknown_name = true;
  expect_fail_substr(checkpoint(o), "unknown tensor name");
  o = {};
  o.drop_expert_artifact = true;
  expect_fail_substr(checkpoint(o), "expert 5 is missing a 2 artifact");
  o = {};
  o.mixed_packed = true;
  expect_fail_substr(checkpoint(o), "mixed packed and per-expert");
  std::printf("PASS malformed refusals\n");
}

// --------------------------------------------------------------------------- expert split arithmetic

std::uint64_t l0_expert_stride() {
  const std::uint64_t group = 512 * 1024 + 512 * 128 + 4 + 4;
  const std::uint64_t down = 2048 * 256 + 2048 * 32 + 4 + 4;
  return align16(2 * group + down);
}

void test_expert_split() {
  // supra: 2x 5070 Ti at 896 GB/s; turbo: 2x 5060 Ti at 448 GB/s. Equal cards -> halves on BOTH hosts.
  q4::ExpertFit fit;
  fit.per_expert_bytes = l0_expert_stride();
  fit.packed_bytes = 0;
  fit.room[0] = fit.room[1] = 8ull << 30;
  fit.bandwidth[0] = fit.bandwidth[1] = 896ull << 30;
  q4::ExpertSplit s = q4::plan_expert_split(fit);
  CHECK(s.bandwidth_symmetric);
  CHECK(s.ideal == 128);
  CHECK(s.experts_on_first == 128);
  CHECK(s.fits);
  fit.bandwidth[0] = fit.bandwidth[1] = 448ull << 30;  // turbo reads half as fast, still symmetric
  s = q4::plan_expert_split(fit);
  CHECK(s.bandwidth_symmetric && s.experts_on_first == 128);

  // An unequal pair: 2:1 bandwidth -> the weighted share, and the balanced flag when the fit allows it.
  fit.bandwidth[0] = 2 * (448ull << 30);
  fit.bandwidth[1] = 448ull << 30;
  s = q4::plan_expert_split(fit);
  CHECK(!s.bandwidth_symmetric);
  CHECK(s.ideal == 171);  // 256 * 2/3 rounded
  CHECK(s.experts_on_first == 171);
  CHECK(s.bandwidth_balanced);

  // Room clamps: span 1 can only hold 100 experts -> at least 156 on span 0.
  fit = q4::ExpertFit{};
  fit.per_expert_bytes = 1ull << 20;
  fit.room[0] = 100ull << 20;
  fit.room[1] = 100ull << 20;
  fit.bandwidth[0] = fit.bandwidth[1] = 1;
  s = q4::plan_expert_split(fit);
  CHECK(!s.fits);  // 156 > 100: no split holds everything
  CHECK(s.fit_high == 100);
  CHECK(s.experts_on_first == 100);

  // Packed bytes cannot move: room0 must cover them before any expert fits there.
  fit = q4::ExpertFit{};
  fit.per_expert_bytes = 1ull << 20;
  fit.packed_bytes = 90ull << 20;
  fit.room[0] = 100ull << 20;
  fit.room[1] = 400ull << 20;
  fit.bandwidth[0] = fit.bandwidth[1] = 1;
  s = q4::plan_expert_split(fit);
  CHECK(s.fit_high == 10);
  std::printf("PASS expert split (halves on both equal-card hosts, weighted + clamps otherwise)\n");
}

// --------------------------------------------------------------------------- TP layouts

void test_tp_modes() {
  const auto tensors = checkpoint({});
  std::string error;
  const auto plan = q4::plan_placement(tensors, &error, q4::PlacementMode::TensorParallelInput);
  CHECK(plan.has_value());

  const std::string q = layer_prefix(3) + ".self_attn.q_proj.weight";
  const q4::TensorSlot* qs = find_slot(*plan, q);
  CHECK(qs != nullptr);
  CHECK(qs->split.axis == q4::SplitAxis::Input);
  CHECK(qs->split.count[0] == 1024 && qs->split.begin[1] == 1024);
  CHECK(qs->split.partial);
  CHECK(qs->split.bytes[0] + qs->split.bytes[1] == qs->split.dims[0] * qs->split.dims[1] * k2);
  const q4::SpanLayout sl = q4::span_layout(qs->split, 0);
  CHECK(sl.rows == 8192 && sl.cols == 1024 && sl.partial);

  // Whole in every generic mode: the indexer's 5x128 rows, the router, the table and the head.
  CHECK(find_slot(*plan, layer_prefix(3) + ".self_attn.indexer.index_qk_proj.weight")
            ->split.axis == q4::SplitAxis::Replicated);
  CHECK(find_slot(*plan, layer_prefix(0) + ".mlp.gate.weight")->split.axis == q4::SplitAxis::Replicated);
  CHECK(find_slot(*plan, "model.language_model.embed_tokens.weight")->split.axis == q4::SplitAxis::Replicated);
  CHECK(find_slot(*plan, "lm_head.weight")->split.axis == q4::SplitAxis::Replicated);

  // Equal spans: every split halves an even byte count, every replicated tensor sits whole on both.
  CHECK(plan->total_bytes_span[0] == plan->total_bytes_span[1]);

  // Mixed: trunk experts take the output axis (whole rows per span), dense matmuls stay on the input axis.
  const auto mixed = q4::plan_placement(tensors, &error, q4::PlacementMode::TensorParallelMixed);
  CHECK(mixed.has_value());
  const q4::TensorSlot* gate = find_slot(*mixed, layer_prefix(0) + ".mlp.experts.0.gate_proj.weight");
  CHECK(gate != nullptr);
  CHECK(gate->split.axis == q4::SplitAxis::Output);
  CHECK(gate->split.count[0] == 256);
  CHECK(!gate->split.partial);
  CHECK(find_slot(*mixed, q)->split.axis == q4::SplitAxis::Input);

  // Layer parallel: embedding on span 0, head + the whole MTP block on span 1, layers cut at 20.
  const auto pp = q4::plan_placement(tensors, &error, q4::PlacementMode::LayerParallel);
  CHECK(pp.has_value());
  CHECK(find_slot(*pp, "model.language_model.embed_tokens.weight")->split.bytes[1] == 0);
  CHECK(find_slot(*pp, "lm_head.weight")->split.bytes[0] == 0);
  CHECK(find_slot(*pp, layer_prefix(19) + ".mlp.gate.weight")->split.bytes[1] == 0);
  CHECK(find_slot(*pp, layer_prefix(20) + ".mlp.gate.weight")->split.bytes[0] == 0);
  CHECK(find_slot(*pp, "mtp.layers.0.self_attn.q_proj.weight")->split.bytes[0] == 0);
  std::printf("PASS tp layouts\n");
}

void test_parse_mode() {
  CHECK(q4::parse_placement_mode("").value() == q4::PlacementMode::ExpertParallel);
  CHECK(q4::parse_placement_mode("ep").value() == q4::PlacementMode::ExpertParallel);
  CHECK(q4::parse_placement_mode("tp").value() == q4::PlacementMode::TensorParallelMixed);
  CHECK(q4::parse_placement_mode("tp-in").value() == q4::PlacementMode::TensorParallelInput);
  CHECK(q4::parse_placement_mode("tp-output").value() == q4::PlacementMode::TensorParallelOutput);
  CHECK(q4::parse_placement_mode("pp").value() == q4::PlacementMode::LayerParallel);
  CHECK(!q4::parse_placement_mode("megatron"));  // the qwen35moe-only mode is not this pack's
  CHECK(!q4::parse_placement_mode("garbage"));
  std::printf("PASS mode parsing\n");
}

}  // namespace

int main() {
  test_ep_plan();
  test_include_mtp_off();
  test_ple_refusals();
  test_malformed();
  test_expert_split();
  test_tp_modes();
  test_parse_mode();
  std::printf("ALL PASS\n");
  return 0;
}
