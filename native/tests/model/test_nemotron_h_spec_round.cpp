// The DFlash round's position contract: bonus at pos, draft i at pos + 1 + i, each stepped exactly once, and a stop
// token emitted but never stepped. Host only; the trunk is a stub.
#include "arch/nemotron_h/model/spec_round.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace oblinfer::arch::nemotron_h;

#define CHECK(cond)                                                                  \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);   \
      std::exit(1);                                                                  \
    }                                                                                \
  } while (0)

namespace {

constexpr int32_t kBonus = 7;
constexpr int64_t kPos = 10;

struct Stub {
  std::vector<int32_t> samples;   // returned in call order
  std::vector<int64_t> stepped;   // positions the round asked the trunk to step
  std::vector<int> indices;       // output index handed to each step
  std::vector<int32_t> emitted;
  bool stop_bonus = false;
  std::vector<int32_t> stop_tokens;
  int emit_fail_at = -1;  // 0-based emit call that returns false

  SpecStepAndSample step() {
    return [this](int32_t tok, int64_t at, int index) {
      (void)tok;
      stepped.push_back(at);
      indices.push_back(index);
      const std::size_t n = stepped.size() - 1;
      return n < samples.size() ? samples[n] : -1;
    };
  }

  std::function<bool(int32_t)> is_stop() {
    return [this](int32_t tok) {
      if (tok == kBonus) return stop_bonus;
      for (int32_t s : stop_tokens) {
        if (s == tok) return true;
      }
      return false;
    };
  }

  std::function<bool(int32_t)> emit() {
    return [this](int32_t tok) {
      emitted.push_back(tok);
      return static_cast<int>(emitted.size()) - 1 != emit_fail_at;
    };
  }
};

void accept_all_case() {
  Stub stub;
  stub.samples = {8, 9, 10, 11};
  const std::vector<int32_t> drafts = {8, 9, 10};
  const DraftRound r = verify_draft_round(drafts, kBonus, kPos, 10, stub.step(), stub.is_stop(), stub.emit());
  CHECK(r.emitted == std::vector<int32_t>({7, 8, 9, 10}));
  CHECK(r.stepped == std::vector<int64_t>({10, 11, 12, 13}));
  CHECK(stub.indices == std::vector<int>({1, 2, 3, 4}));
  CHECK(r.next == 11);
  CHECK(r.accepted == 3);
  CHECK(r.rejected_at == -1);
}

void reject_first_case() {
  Stub stub;
  stub.samples = {99};
  const std::vector<int32_t> drafts = {8};
  const DraftRound r = verify_draft_round(drafts, kBonus, kPos, 10, stub.step(), stub.is_stop(), stub.emit());
  CHECK(r.emitted == std::vector<int32_t>({7}));
  CHECK(r.stepped == std::vector<int64_t>({10}));
  CHECK(r.next == 99);
  CHECK(r.accepted == 0);
  CHECK(r.rejected_at == 0);
}

void stop_bonus_case() {
  Stub stub;
  stub.stop_bonus = true;
  const std::vector<int32_t> drafts = {8, 9};
  const DraftRound r = verify_draft_round(drafts, kBonus, kPos, 10, stub.step(), stub.is_stop(), stub.emit());
  CHECK(r.emitted == std::vector<int32_t>({7}));
  CHECK(r.stepped.empty());
  CHECK(r.next == 7);
  CHECK(r.accepted == 0);
}

void stop_draft_case() {
  Stub stub;
  stub.samples = {9};
  stub.stop_tokens = {9};
  const std::vector<int32_t> drafts = {9};
  const DraftRound r = verify_draft_round(drafts, kBonus, kPos, 10, stub.step(), stub.is_stop(), stub.emit());
  CHECK(r.emitted == std::vector<int32_t>({7, 9}));
  CHECK(r.stepped == std::vector<int64_t>({10}));
  CHECK(r.next == 9);
  CHECK(r.accepted == 1);
}

void room_limited_case() {
  Stub stub;
  stub.samples = {8};
  const std::vector<int32_t> drafts = {8, 9};
  const DraftRound r = verify_draft_round(drafts, kBonus, kPos, 2, stub.step(), stub.is_stop(), stub.emit());
  CHECK(r.emitted == std::vector<int32_t>({7, 8}));
  CHECK(r.stepped == std::vector<int64_t>({10}));
  CHECK(r.next == 8);
  CHECK(r.accepted == 1);
}

void emit_stop_case() {
  Stub stub;
  stub.samples = {8, 9};
  stub.emit_fail_at = 1;
  const std::vector<int32_t> drafts = {8, 9};
  const DraftRound r = verify_draft_round(drafts, kBonus, kPos, 10, stub.step(), stub.is_stop(), stub.emit());
  CHECK(r.emitted == std::vector<int32_t>({7, 8}));
  CHECK(r.stepped == std::vector<int64_t>({10}));
  CHECK(r.next == 8);
  CHECK(r.accepted == 1);
}

void json_line_case() {
  Stub stub;
  stub.samples = {8, 9, 10, 11};
  const std::vector<int32_t> drafts = {8, 9, 10};
  const DraftRound r = verify_draft_round(drafts, kBonus, kPos, 10, stub.step(), stub.is_stop(), stub.emit());
  const std::string line = spec_round_json(drafts, kBonus, kPos, r);
  CHECK(line ==
        "{\"pos\":10,\"width\":3,\"bonus\":7,\"drafts\":[8,9,10],\"targets\":[8,9,10,11],\"accepted\":3,"
        "\"rejected_at\":-1,\"stepped\":[10,11,12,13],\"next\":11}");
}

}  // namespace

int main() {
  accept_all_case();
  reject_first_case();
  stop_bonus_case();
  stop_draft_case();
  room_limited_case();
  emit_stop_case();
  json_line_case();
  std::printf("nemotron_h spec round: ok\n");
  return 0;
}
