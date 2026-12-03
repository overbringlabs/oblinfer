// Nemotron-H shape constants against the Lightning and Bolt configs: Bolt's 88-layer block order, its
// per-block MoE geometry and the two different context ceilings.
#include "arch/nemotron_h/model/model_data.h"  // global include path puts arch/inkling first

#include <cstdio>

using namespace oblinfer::arch::nemotron_h;

namespace {

template <class S>
constexpr bool slot_tables_cover_every_layer() {
  int mamba = 0, moe = 0, attention = 0;
  for (int l = 0; l < S::LAYERS; ++l) {
    switch (S::LAYER_KIND[l]) {
      case LayerKind::Mamba:
        if (S::MAMBA_INDEX[l] != mamba || S::MOE_INDEX[l] != -1 || S::ATTENTION_INDEX[l] != -1) return false;
        ++mamba;
        break;
      case LayerKind::Moe:
        if (S::MAMBA_INDEX[l] != -1 || S::MOE_INDEX[l] != moe || S::ATTENTION_INDEX[l] != -1) return false;
        ++moe;
        break;
      case LayerKind::Attention:
        if (S::MAMBA_INDEX[l] != -1 || S::MOE_INDEX[l] != -1 || S::ATTENTION_INDEX[l] != attention) return false;
        ++attention;
        break;
    }
  }
  return mamba == S::NUM_MAMBA_LAYERS && moe == S::NUM_MOE_LAYERS && attention == S::NUM_ATTENTION_LAYERS &&
         mamba + moe + attention == S::LAYERS;
}

static_assert(slot_tables_cover_every_layer<Shape74>(), "Bolt slot tables cover every decoder layer");

}  // namespace

int main() {
  bool ok = true;
  auto expect = [&](bool c, const char* what) {
    if (!c) std::printf("FAIL %s\n", what);
    ok &= c;
  };

  expect(Shape74::LAYERS == 88 && Shape74::HIDDEN == 4096 && Shape74::HEADS == 32, "Bolt text shape");
  expect(Shape74::MAMBA_HEADS == 128 && Shape74::NUM_MAMBA_LAYERS == 40 && Shape74::NUM_MOE_LAYERS == 40 &&
             Shape74::NUM_ATTENTION_LAYERS == 8,
         "Bolt 40 Mamba + 40 MoE + 8 attention, 128 Mamba heads");
  expect(Shape74::MAX_POS == 262144 && Shape30::MAX_POS == 1048576, "per-shape context ceilings");

  expect(BOLT_BLOCK_TYPE[7] == LayerKind::Attention, "Bolt attention at layer 7");
  expect(BOLT_BLOCK_TYPE[16] == LayerKind::Attention && BOLT_BLOCK_TYPE[87] == LayerKind::Moe,
         "Bolt block order endpoints");

  expect(BOLT_MOE_CONFIG[1].experts == 240 && BOLT_MOE_CONFIG[1].top_k == 9 &&
             BOLT_MOE_CONFIG[1].intermediate == 2048,
         "Bolt block 1 MoE geometry");
  expect(BOLT_MOE_CONFIG[8].experts == 304 && BOLT_MOE_CONFIG[8].intermediate == 2304, "Bolt block 8 MoE geometry");
  expect(BOLT_MOE_CONFIG[48].experts == 496 && BOLT_MOE_CONFIG[48].intermediate == 2560 &&
             BOLT_MOE_CONFIG[48].routed_scaling == 5.0f,
         "Bolt block 48 MoE geometry");
  for (int l = 0; l < 88; ++l) {
    const auto& c = BOLT_MOE_CONFIG[l];
    expect(BOLT_BLOCK_TYPE[l] != LayerKind::Moe ||
               (c.experts > 0 && c.top_k == 9 && c.intermediate > 0 && c.shared_intermediate == 5376 &&
                c.routed_scaling == 5.0f),
           "every Bolt MoE block has complete geometry");
  }

  std::printf("%s nemotron_h shape data\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
