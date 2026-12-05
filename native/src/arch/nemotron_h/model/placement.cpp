#include "arch/nemotron_h/model/placement.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace oblinfer::arch::nemotron_h {
namespace {

// shortcut: fixed lower-bound placeholder for recurrent state; replace with the measured per-layer state size
// when the runtime allocator lands. The KV term below is exact and dominates at long context.
constexpr std::uint64_t kMambaStateBytesPerLayer = 4096;

LayerKind kind_at(const ResolvedConfig& cfg, int layer) {
  if (cfg.shape == ShapeId::Bolt74 && layer < Shape74::LAYERS) return Shape74::LAYER_KIND[layer];
  if (cfg.shape == ShapeId::Lightning30 && layer < Shape30::LAYERS) return Shape30::LAYER_KIND[layer];
  return LayerKind::Mamba;
}

struct Item {
  std::string name;
  TensorInfo info;
  std::uint64_t bytes;
};

// moe_step indexes an expert's packed weights by its numeric id, so the arena must store expert tensors in
// numeric order. Name ordering would give 0, 1, 10, 100, ... and route to the wrong weights.
int expert_rank(TensorKey key) {
  switch (key) {
    case TensorKey::ExpertUp: return 0;
    case TensorKey::ExpertDown: return 1;
    case TensorKey::SharedUp: return 2;
    case TensorKey::SharedDown: return 3;
    default: return -1;
  }
}

bool placement_less(const Item& a, const Item& b) {
  const int ra = expert_rank(a.info.key);
  const int rb = expert_rank(b.info.key);
  if (ra >= 0 || rb >= 0) {
    if (ra != rb) return ra < rb;
    if (a.info.layer != b.info.layer) return a.info.layer < b.info.layer;
    const bool aw = a.info.scale == ScaleKind::None;
    const bool bw = b.info.scale == ScaleKind::None;
    if (aw != bw) return aw > bw;  // packed weights before their block scales
    // All block scales of a key, then all its F32 weight_scale_2 scalars: moe_step strides expert e's block
    // scale as e * (rows * cols / 16) bytes and reads the per-expert tensor scale separately.
    if (a.info.scale != b.info.scale) return a.info.scale < b.info.scale;
    if (a.info.expert != b.info.expert) return a.info.expert < b.info.expert;
    return a.name < b.name;
  }
  return a.bytes != b.bytes ? a.bytes > b.bytes : a.name < b.name;
}

}  // namespace

PlacementPlan plan_placement(const SafetensorsModel& model, const ResolvedConfig& cfg,
                             std::uint64_t budget_bytes) {
  std::vector<Item> items;
  for (const std::string& name : model.names()) {
    const TensorInfo info = classify_tensor(name);
    if (info.key == TensorKey::Skip) continue;
    items.push_back({name, info, model.at(name)->bytes});
  }

  const std::uint64_t kv_per_layer =
      2ull * static_cast<std::uint64_t>(KV_HEADS) * static_cast<std::uint64_t>(HEAD_DIM) *
      static_cast<std::uint64_t>(cfg.max_pos);
  auto totals = [&](int cut, std::uint64_t used[2]) {
    used[0] = used[1] = 0;
    for (const Item& it : items) {
      const int span = (it.info.layer >= 0 && it.info.layer >= cut) ? 1 : 0;
      used[span] += it.bytes;
    }
    for (int layer = 0; layer < cfg.layers; ++layer) {
      const int span = layer >= cut ? 1 : 0;
      const LayerKind kind = kind_at(cfg, layer);
      used[span] += kind == LayerKind::Attention
                        ? kv_per_layer
                        : (kind == LayerKind::Mamba ? kMambaStateBytesPerLayer : 0);
    }
    return used[0] <= budget_bytes && used[1] <= budget_bytes;
  };

  int best = -1;
  std::uint64_t best_used[2] = {0, 0};
  for (int cut = 1; cut <= cfg.layers; ++cut) {
    std::uint64_t used[2];
    if (totals(cut, used)) {
      best = cut;
      best_used[0] = used[0];
      best_used[1] = used[1];
    }
  }
  if (best < 0)
    throw std::runtime_error("nemotron_h: no layer cut fits " + std::to_string(budget_bytes) +
                             " bytes per span; smallest totals " + std::to_string(best_used[0]) + "/" +
                             std::to_string(best_used[1]));

  PlacementPlan plan;
  plan.cut_layer = best;
  std::vector<const Item*> by_span[2];
  for (const Item& it : items)
    by_span[(it.info.layer >= 0 && it.info.layer >= best) ? 1 : 0].push_back(&it);
  for (int span = 0; span < 2; ++span) {
    std::sort(by_span[span].begin(), by_span[span].end(),
              [](const Item* a, const Item* b) { return placement_less(*a, *b); });
    std::uint64_t offset = 0;
    for (const Item* it : by_span[span]) {
      plan.tensors.push_back({it->name, it->info, span, offset, it->bytes});
      offset += it->bytes;
    }
    plan.span_bytes[span] = offset;
  }
  return plan;
}

}  // namespace oblinfer::arch::nemotron_h
