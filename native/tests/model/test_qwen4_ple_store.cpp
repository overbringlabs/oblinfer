// The PLE row store against a synthetic two-file checkpoint: parse, cross-file gather bitwise
// against an independent transcription of the transformers hash formula, read_shard from both
// files, the prewarm thread, and the loader's refusals. Host only: no GPU, no model files.
#include "core/fixture.h"

#include "arch/qwen4/model/ple_store.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4 = oblinfer::arch::qwen4;
using namespace oblinfer::test;

namespace {

#define CHECK(cond)                                                  \
  do {                                                               \
    if (!(cond)) {                                                   \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
      std::exit(1);                                                  \
    }                                                                \
  } while (0)

#define CHECK_THROWS(expr)                                                 \
  do {                                                                     \
    bool threw_ = false;                                                   \
    try {                                                                  \
      expr;                                                                \
    } catch (const std::exception&) {                                      \
      threw_ = true;                                                       \
    }                                                                      \
    CHECK(threw_);                                                         \
  } while (0)

constexpr int kShardRows = 1024;
constexpr std::int64_t kHead = 8192;  // rows per head (synthetic)
constexpr int kShards = q4::NGRAM_SHARDS;
constexpr float kScale = 0.0137f;

std::string prefix() {
  return "model.language_model.layers." + std::to_string(q4::PLE_TENSOR_LAYER) +
         ".ple.ple_embedding.";
}

std::vector<std::uint8_t> i64_bytes(const std::int64_t* v, size_t n) {
  std::vector<std::uint8_t> b(n * 8);
  std::memcpy(b.data(), v, b.size());
  return b;
}

std::uint16_t bf16_bits(float f) {
  std::uint32_t w;
  std::memcpy(&w, &f, 4);
  return std::uint16_t((w + 0x7fffu + ((w >> 16) & 1u)) >> 16);
}

struct Opts {
  std::string scale_dtype = "F32";
  int skip_shard = -1;
  int bad_rows_shard = -1;             // shard with a different row count
  std::int64_t bad_head_size = 0;      // overrides head_sizes[0] when non-zero
  bool bad_mult_dtype = false;
};

// Writes a full synthetic two-file checkpoint: shards 0..63 in A.safetensors, 64..127 in B.
void build_checkpoint(const std::filesystem::path& dir, const Opts& o) {
  std::vector<FixtureTensor> A, B;
  std::map<std::string, std::string> index;
  const std::string pre = prefix();
  auto add_a = [&](FixtureTensor t) {
    index[t.name] = "A.safetensors";
    A.push_back(std::move(t));
  };
  auto add_b = [&](FixtureTensor t) {
    index[t.name] = "B.safetensors";
    B.push_back(std::move(t));
  };

  std::int64_t mult[3] = {97, 89, 83};
  if (o.bad_mult_dtype) {
    // A valid BF16 [3] tensor - the file parses, PleStore is the one that must refuse it.
    add_a({pre + "layer_multipliers", "BF16", {3}, std::vector<std::uint8_t>(6, 0x3d)});
  } else {
    add_a({pre + "layer_multipliers", "I64", {3}, i64_bytes(mult, 3)});
  }
  std::int64_t sizes[q4::NGRAM_HEADS], offsets[q4::NGRAM_HEADS];
  for (int h = 0; h < q4::NGRAM_HEADS; ++h) {
    sizes[h] = (h == 0 && o.bad_head_size != 0) ? o.bad_head_size : kHead;
    offsets[h] = kHead * h;
  }
  add_a({pre + "ngram_heads_vocab_sizes", "I64", {q4::NGRAM_HEADS},
         i64_bytes(sizes, q4::NGRAM_HEADS)});
  add_a({pre + "ngram_heads_offsets", "I64", {q4::NGRAM_HEADS},
         i64_bytes(offsets, q4::NGRAM_HEADS)});

  if (o.scale_dtype == "F32") {
    std::uint32_t w;
    std::memcpy(&w, &kScale, 4);
    std::vector<std::uint8_t> b(4);
    std::memcpy(b.data(), &w, 4);
    add_a({pre + "ngram_embedding.weight_scale", "F32", {1}, b});
  } else {
    const std::uint16_t bits = bf16_bits(kScale);
    std::vector<std::uint8_t> b(2);
    std::memcpy(b.data(), &bits, 2);
    if (o.scale_dtype == "U8") b.resize(1);  // valid U8 [1]; PleStore must refuse the dtype
    add_a({pre + "ngram_embedding.weight_scale", o.scale_dtype, {1}, b});
  }

  for (int s = 0; s < kShards; ++s) {
    if (s == o.skip_shard) continue;
    const std::int64_t rows = (s == o.bad_rows_shard) ? kShardRows / 2 : kShardRows;
    std::vector<std::uint8_t> data =
        pattern_bytes(size_t(rows) * q4::NGRAM_ROW_BYTES, std::uint64_t(s) + 1);
    const std::string name =
        pre + "ngram_embedding.shard_" + std::to_string(s) + ".weight";
    FixtureTensor t{name, "F8_E4M3", {rows, q4::NGRAM_ROW_BYTES}, std::move(data)};
    if (s < kShards / 2) {
      add_a(std::move(t));
    } else {
      add_b(std::move(t));
    }
  }

  write_safetensors(dir / "A.safetensors", A);
  write_safetensors(dir / "B.safetensors", B);
  const nlohmann::json idx = {{"weight_map", index}};
  std::ofstream out(dir / "model.safetensors.index.json");
  out << idx.dump();
  CHECK(static_cast<bool>(out));
}

void test_parse_and_gather() {
  TempDir td;
  build_checkpoint(td.path, {});
  const oblinfer::SafetensorsModel model(td.path);
  q4::PleStore store(model);
  CHECK(store.params().multipliers[0] == 97);
  CHECK(store.params().multipliers[1] == 89);
  CHECK(store.params().multipliers[2] == 83);
  CHECK(store.weight_scale() == kScale);
  CHECK(store.params().shard_rows == std::uint64_t(kShardRows));
  CHECK(store.params().total_rows == std::uint64_t(kShardRows) * kShards);
  CHECK(store.shard_bytes() == std::uint64_t(kShardRows) * q4::NGRAM_ROW_BYTES);
  CHECK(store.table_bytes() == store.params().total_rows * q4::NGRAM_ROW_BYTES);
  CHECK(store.lookups() == 0);
  for (int h = 0; h < q4::NGRAM_HEADS; ++h) {
    CHECK(store.params().head_sizes[h] == kHead);
    CHECK(store.params().head_offsets[h] == kHead * h);
  }

  // The synthetic shard bytes, one pattern per shard.
  std::vector<std::vector<std::uint8_t>> shard_pat(kShards);
  for (int s = 0; s < kShards; ++s) {
    shard_pat[s] = pattern_bytes(size_t(kShardRows) * q4::NGRAM_ROW_BYTES, std::uint64_t(s) + 1);
  }

  // The independent hash: the eos-mask formulation of the transformers formula, deliberately a
  // different transcription from ple_store.cpp's carry formulation.
  const std::int32_t eos = q4::EOS_TOKEN_ID;
  auto row_ids = [&](const std::vector<std::int32_t>& tokens, const q4::NgramHistory& h) {
    std::vector<std::uint64_t> out(tokens.size() * q4::NGRAM_HEADS);
    for (size_t t = 0; t < tokens.size(); ++t) {
      const auto tok = [&](int i) -> std::int32_t { return i >= 0 ? tokens[size_t(i)] : eos; };
      const std::int64_t x0 = tokens[t];
      const std::int64_t h1 = (t == 0) ? h.prev1 : tokens[t - 1];
      const std::int64_t h2 = (h1 == eos) ? eos : ((t < 2) ? h.prev2 : tokens[t - 2]);
      const std::int64_t mixed2 = (x0 * 97) ^ (h1 * 89);
      const std::int64_t mixed3 = mixed2 ^ (h2 * 83);
      for (int hh = 0; hh < q4::NGRAM_HEADS; ++hh) {
        const std::int64_t m = hh < 8 ? mixed2 : mixed3;
        out[t * q4::NGRAM_HEADS + hh] = std::uint64_t(m % kHead + kHead * hh);
      }
    }
    return out;
  };

  std::vector<std::int32_t> tokens(200);
  std::uint64_t s0 = 12345;
  for (auto& t : tokens) {
    s0 ^= s0 << 13;
    s0 ^= s0 >> 7;
    s0 ^= s0 << 17;
    t = std::int32_t(s0 % 240000);
  }
  tokens[7] = eos;  // forces the h2 clamp at t=8

  int cross_file = 0;
  for (const int T : {8, 32, 200}) {
    std::vector<std::uint8_t> staging(size_t(T) * q4::PLE_EMBED_DIM, 0xAA);
    store.gather_tokens(tokens.data(), T, q4::NgramHistory::start(eos), staging.data());
    const std::vector<std::uint64_t> ids = row_ids(tokens, q4::NgramHistory::start(eos));
    for (int t = 0; t < T; ++t) {
      for (int h = 0; h < q4::NGRAM_HEADS; ++h) {
        const std::uint64_t row = ids[size_t(t) * q4::NGRAM_HEADS + h];
        const std::uint64_t shard = row / kShardRows;
        const std::uint64_t local = row % kShardRows;
        if (shard >= std::uint64_t(kShards) / 2) ++cross_file;
        const std::uint8_t* expect = shard_pat[shard].data() + local * q4::NGRAM_ROW_BYTES;
        const std::uint8_t* got =
            staging.data() + size_t(t) * q4::PLE_EMBED_DIM + h * q4::NGRAM_ROW_BYTES;
        CHECK(std::memcmp(got, expect, q4::NGRAM_ROW_BYTES) == 0);
      }
    }
  }
  CHECK(cross_file > 0);  // the gather really crossed the two files
  CHECK(store.lookups() == std::uint64_t(8 + 32 + 200) * q4::NGRAM_HEADS);
  std::printf("PASS parse + cross-file gather (T=8/32/200, %d rows from file B)\n", cross_file);
}

void test_history() {
  const std::int32_t eos = q4::EOS_TOKEN_ID;
  const std::int32_t tokens[4] = {5, 6, 7, 8};
  const auto h0 = q4::NgramHistory::start(eos);
  CHECK(h0.prev1 == eos && h0.prev2 == eos);
  const auto h0b = h0.advanced(tokens, 0);
  CHECK(h0b.prev1 == eos && h0b.prev2 == eos);
  const auto h1 = h0.advanced(tokens, 1);
  CHECK(h1.prev1 == 5 && h1.prev2 == eos);
  const auto h2 = h0.advanced(tokens, 2);
  CHECK(h2.prev1 == 6 && h2.prev2 == 5);
  const auto h4 = h0.advanced(tokens, 4);
  CHECK(h4.prev1 == 8 && h4.prev2 == 7);
  // eos in the tail carries through prev2
  const std::int32_t eos_tokens[2] = {eos, 9};
  const auto e1 = h0.advanced(eos_tokens, 1);
  CHECK(e1.prev1 == eos && e1.prev2 == eos);
  const auto e2 = h0.advanced(eos_tokens, 2);
  CHECK(e2.prev1 == 9 && e2.prev2 == eos);
  std::printf("PASS history advance\n");
}

void test_read_shard() {
  TempDir td;
  build_checkpoint(td.path, {});
  const oblinfer::SafetensorsModel model(td.path);
  q4::PleStore store(model);
  const std::uint64_t sb = store.shard_bytes();
  std::vector<std::uint8_t> buf(sb);
  store.read_shard(5, buf.data());  // file A
  CHECK(buf == pattern_bytes(sb, 6));
  store.read_shard(70, buf.data());  // file B
  CHECK(buf == pattern_bytes(sb, 71));
  store.read_shard(0, buf.data());
  CHECK(buf == pattern_bytes(sb, 1));
  store.read_shard(127, buf.data());
  CHECK(buf == pattern_bytes(sb, 128));
  CHECK_THROWS(store.read_shard(128, buf.data()));
  CHECK_THROWS(store.read_shard(-1, buf.data()));
  // After the release the pread path still works (gather is undefined then - not tested).
  store.release_host_mappings();
  store.read_shard(5, buf.data());
  CHECK(buf == pattern_bytes(sb, 6));
  store.release_host_mappings();  // idempotent
  std::printf("PASS read_shard (both files, bounds, post-release)\n");
}

void test_prewarm() {
  TempDir td;
  build_checkpoint(td.path, {});
  const oblinfer::SafetensorsModel model(td.path);
  {
    q4::PleStore store(model);
    ::setenv("OBLINFER_PLE_PREWARM", "1", 1);
    store.start_background_prewarm();
    store.start_background_prewarm();  // second call is a no-op
    // A gather while the prewarm thread reads still works.
    const std::int32_t tokens[3] = {1, 2, 3};
    std::vector<std::uint8_t> staging(3 * q4::PLE_EMBED_DIM, 0);
    store.gather_tokens(tokens, 3, q4::NgramHistory::start(q4::EOS_TOKEN_ID), staging.data());
    CHECK(store.lookups() == 3 * q4::NGRAM_HEADS);
  }  // the destructor joins the prewarm thread
  ::setenv("OBLINFER_PLE_PREWARM", "0", 1);
  {
    q4::PleStore store(model);
    store.start_background_prewarm();  // headroom-gated; either way it must not crash
  }
  std::printf("PASS prewarm (forced + headroom-gated, joined at destruction)\n");
}

void test_negatives() {
  {  // multipliers with the wrong dtype
    TempDir td;
    Opts o;
    o.bad_mult_dtype = true;
    build_checkpoint(td.path, o);
    const oblinfer::SafetensorsModel model(td.path);
    CHECK_THROWS(q4::PleStore store(model));
  }
  {  // a head range beyond the table
    TempDir td;
    Opts o;
    o.bad_head_size = std::int64_t(kShardRows) * kShards + 1;
    build_checkpoint(td.path, o);
    const oblinfer::SafetensorsModel model(td.path);
    CHECK_THROWS(q4::PleStore store(model));
  }
  {  // a missing shard
    TempDir td;
    Opts o;
    o.skip_shard = 7;
    build_checkpoint(td.path, o);
    const oblinfer::SafetensorsModel model(td.path);
    CHECK_THROWS(q4::PleStore store(model));
  }
  {  // unequal shard row counts
    TempDir td;
    Opts o;
    o.bad_rows_shard = 1;
    build_checkpoint(td.path, o);
    const oblinfer::SafetensorsModel model(td.path);
    CHECK_THROWS(q4::PleStore store(model));
  }
  {  // weight_scale with the wrong dtype
    TempDir td;
    Opts o;
    o.scale_dtype = "U8";
    build_checkpoint(td.path, o);
    const oblinfer::SafetensorsModel model(td.path);
    CHECK_THROWS(q4::PleStore store(model));
  }
  {  // BF16 weight_scale happy path: parsed as bits << 16
    TempDir td;
    Opts o;
    o.scale_dtype = "BF16";
    build_checkpoint(td.path, o);
    const oblinfer::SafetensorsModel model(td.path);
    q4::PleStore store(model);
    std::uint32_t expect_w = std::uint32_t(bf16_bits(kScale)) << 16;
    float expect;
    std::memcpy(&expect, &expect_w, 4);
    CHECK(store.weight_scale() == expect);
    std::printf("PASS BF16 weight_scale parse\n");
  }
  std::printf("PASS loader refusals\n");
}

}  // namespace

int main() {
  test_parse_and_gather();
  test_history();
  test_read_shard();
  test_prewarm();
  test_negatives();
  std::printf("ALL PASS\n");
  return 0;
}