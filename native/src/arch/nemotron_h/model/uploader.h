// Streams a Nemotron-H safetensors checkpoint into the two layer-split device arenas.
#pragma once

#include "arch/nemotron_h/model/weights.h"

#include <filesystem>
#include <string>

namespace oblinfer::arch::nemotron_h {

// Allocates one device arena per span and copies every planned tensor into its offset. Returns false and fills
// `error` instead of throwing on a bad directory, unknown tensor, missing scale, allocation failure or a missing
// second device when the plan needs one.
bool upload_nemotron_model(const std::filesystem::path& dir, const ResolvedConfig& cfg, int second_gpu,
                           WeightBlock* out, std::string* error);

void free_weight_block(WeightBlock* block);

}  // namespace oblinfer::arch::nemotron_h
