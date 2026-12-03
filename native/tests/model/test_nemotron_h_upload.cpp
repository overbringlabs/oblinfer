// Streaming two-device upload: host-side scale validation, then a real Lightning load and byte comparison.
#include "arch/nemotron_h/model/config.h"
#include "arch/nemotron_h/model/placement.h"
#include "arch/nemotron_h/model/uploader.h"
#include "core/fixture.h"
#include "core/safetensors.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <tuple>
#include <vector>

namespace {

namespace fs = std::filesystem;
using oblinfer::test::FixtureTensor;
using oblinfer::test::TempDir;
using oblinfer::test::pattern_bytes;
using oblinfer::test::write_safetensors;
using namespace oblinfer::arch::nemotron_h;

bool ok = true;

bool expect(bool c, const std::string& what) {
  if (!c) {
    std::printf("FAIL %s\n", what.c_str());
    ok = false;
  }
  return c;
}

void write_lightning_config(const fs::path& dir) {
  std::vector<std::string> kinds;
  for (int l = 0; l < Shape30::LAYERS; ++l)
    kinds.push_back(Shape30::LAYER_KIND[l] == LayerKind::Attention ? "attention"
                    : Shape30::LAYER_KIND[l] == LayerKind::Moe    ? "moe"
                                                                  : "mamba");
  const nlohmann::json j = {
      {"architectures", {"NemotronHForCausalLM"}},
      {"model_type", "nemotron_h"},
      {"max_position_embeddings", Shape30::MAX_POS},
      {"hidden_size", Shape30::HIDDEN},
      {"layers_block_type", kinds},
      {"n_routed_experts", Shape30::EXPERTS},
      {"num_experts_per_tok", Shape30::TOP_K},
      {"moe_intermediate_size", Shape30::MOE_INTER},
      {"moe_shared_expert_intermediate_size", Shape30::SHARED_INTER},
      {"routed_scaling_factor", 2.5},
  };
  std::ofstream(dir / "config.json") << j.dump(2);
}

bool two_sm120_devices() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) return false;
  for (int d = 0; d < 2; ++d) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, d) != cudaSuccess || p.major != 12 || p.minor != 0) return false;
  }
  return true;
}

void host_missing_scale() {
  TempDir dir;
  write_lightning_config(dir.path);
  const std::string base = "backbone.layers.0.mixer.in_proj.weight";
  const std::vector<FixtureTensor> both = {
      {base, "U8", {16384}, pattern_bytes(16384, 1)},
      {base + "_scale", "F8_E4M3", {1024}, pattern_bytes(1024, 2)},
      {base + "_scale_2", "F32", {}, pattern_bytes(4, 3)},
  };
  write_safetensors(dir.path / "model.safetensors", both);

  // First prove the fixture is valid, then remove one scale and expect a rejected upload.
  {
    const ResolvedConfig cfg = resolve_config(dir.path);
    WeightBlock block{};
    std::string error;
    expect(upload_nemotron_model(dir.path, cfg, 1, &block, &error), "complete fixture uploads: " + error);
    free_weight_block(&block);
  }
  write_safetensors(dir.path / "model.safetensors", {both[0], both[2]});
  const ResolvedConfig cfg = resolve_config(dir.path);
  WeightBlock block{};
  std::string error;
  const bool uploaded = upload_nemotron_model(dir.path, cfg, 1, &block, &error);
  expect(!uploaded, "missing scale rejected");
  expect(error.find("scale") != std::string::npos, "error names scale: " + error);
  free_weight_block(&block);
}

void device(const fs::path& dir) {
  const ResolvedConfig cfg = resolve_config(dir);
  const oblinfer::SafetensorsModel model(dir);
  WeightBlock block{};
  std::string error;
  if (!upload_nemotron_model(dir, cfg, 1, &block, &error)) {
    expect(false, "real upload: " + error);
    return;
  }
  expect(block.spans.size() == 2, "two device spans");
  constexpr std::uint64_t budget = 15ull << 30;
  for (const DeviceSpan& s : block.spans) expect(s.bytes <= budget, "span within 15 GiB");

  const std::vector<std::string> names = {
      "backbone.embeddings.weight",
      "lm_head.weight",
      "lm_head.weight_scale",
      "backbone.layers.0.mixer.in_proj.weight",
      "backbone.layers.0.mixer.in_proj.weight_scale",
      "backbone.layers.5.mixer.q_proj.weight",
      "backbone.layers.1.mixer.experts.0.up_proj.weight",
      "backbone.layers.1.mixer.experts.0.up_proj.weight_scale",
      "backbone.layers.1.mixer.experts.0.up_proj.weight_scale_2",
      "mtp.layers.0.eh_proj.weight",
      "backbone.layers.0.mixer.out_proj.weight",
      "backbone.layers.0.mixer.out_proj.weight_scale",
  };
  for (const std::string& name : names) {
    const auto it = std::find_if(block.placed.begin(), block.placed.end(),
                                 [&](const PlacedTensor& p) { return p.name == name; });
    if (!expect(it != block.placed.end(), "placed " + name)) continue;
    const std::vector<std::byte> want = model.read(name);
    std::vector<std::byte> got(want.size());
    const int span = it->span;
    if (cudaSetDevice(block.spans[span].cuda_device) != cudaSuccess ||
        cudaMemcpy(got.data(), static_cast<const std::byte*>(block.spans[span].device) + it->offset, want.size(),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
      expect(false, "read back " + name);
      continue;
    }
    expect(want.size() == it->bytes && got == want, "byte-compare " + name);
  }
  free_weight_block(&block);
}

}  // namespace

int main() {
  host_missing_scale();
  const char* snapshot = std::getenv("NEMOTRON_H_SNAPSHOT");
  if (snapshot == nullptr || *snapshot == '\0' || !two_sm120_devices()) {
    std::printf("skip: device upload needs NEMOTRON_H_SNAPSHOT and two sm_120 devices\n");
    return ok ? 77 : 1;
  }
  device(snapshot);
  std::printf("%s nemotron_h upload\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
