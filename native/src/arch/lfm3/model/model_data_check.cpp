// Compile guard for the header-only phase of the pack (house pattern from qwen38): this TU makes
// the default build compile model/model_data.h — a broken constant or layer table fails the build
// without linking anything into ingine-serve. It also self-checks the layer table at compile time.
#include "arch/lfm3/model/model_data.h"

namespace {

using namespace ingine::arch::lfm3;

constexpr bool layer_table_matches_counts() {
  int conv = 0, full = 0, swa = 0;
  for (const auto k : LAYER_KIND) {
    conv += k == LayerKind::Conv;
    full += k == LayerKind::Full;
    swa += k == LayerKind::Swa;
  }
  return conv == NUM_CONV && full == NUM_FULL && swa == NUM_SWA && conv + full + swa == LAYERS;
}
static_assert(layer_table_matches_counts(), "LAYER_KIND disagrees with NUM_CONV/NUM_FULL/NUM_SWA");

} // namespace
