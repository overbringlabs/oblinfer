// The pack is header-only at this stage, so this translation unit exists to make the default build compile
// model/model_data.h: a broken constant or layer table fails `oblinfer`'s build without linking anything from
// the pack into it.
#include "model/model_data.h"

namespace {

using namespace oblinfer::arch::qwen4;

static_assert(LAYER_KIND.size() == LAYERS && FULL_INDEX.size() == LAYERS && LINEAR_INDEX.size() == LAYERS,
 "layer tables cover every decoder layer");
static_assert(NUM_FULL_LAYERS + NUM_LINEAR_LAYERS == LAYERS);
static_assert(MTP_LAYER_BEGIN == LAYERS && MTP_LAYERS == 1);
static_assert(PLE_TENSOR_LAYER >= 0 && PLE_TENSOR_LAYER < LAYERS);
static_assert(PLE_LAYER_IDS[0] == 2, "the PLE table feeds layer 2 (config ple_layer_ids)");
static_assert(INDEXER_BUDGET % 512 == 0 && INDEXER_KV_HEADS <= INDEXER_N_HEADS,
 "indexer geometry: budget is a whole number of 512-row selection blocks");

} // namespace