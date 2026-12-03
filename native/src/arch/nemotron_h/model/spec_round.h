// One DFlash speculative round over the trunk, kept host-only so its position contract can be tested without a GPU.
//
// Layout follows llama.cpp's DFlash: the block is `[id_last, mask ...]` at positions `pos0 .. pos0 + n`, and the
// hidden state at a block row predicts the token at that row's own position. So the already-sampled token at
// `bonus_pos` is a free bonus (block row 0), and draft `i` is the block row at `bonus_pos + 1 + i`, predicting the
// token at that same position. Every stepped token is stepped exactly once, at its own position.
#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace oblinfer::arch::nemotron_h {

struct DraftRound {
  std::vector<int32_t> emitted;   // tokens delivered to the client, in order
  std::vector<int64_t> stepped;   // positions the trunk actually processed
  std::vector<int32_t> samples;   // step results in order: sample i is compared to draft i
  int32_t next = 0;               // the token the caller emits on its next iteration
  int accepted = 0;               // drafts that matched the target, bonus excluded
  int rejected_at = -1;           // index of the first rejected draft, -1 when none
};

// Steps `token` at `pos` and returns the greedy sample from the resulting logits; `output_index` is that sample's
// output position (the `forced()` index), i.e. the number of tokens already emitted.
using SpecStepAndSample = std::function<int32_t(int32_t token, int64_t pos, int output_index)>;

// `emit` delivers a token and returns false to stop. `is_stop` marks a stop token, which is emitted but never
// stepped. `max_emit` caps the round at the request's remaining room.
inline DraftRound verify_draft_round(std::span<const int32_t> drafts, int32_t bonus, int64_t bonus_pos,
                                     int max_emit, const SpecStepAndSample& step_and_sample,
                                     const std::function<bool(int32_t)>& is_stop,
                                     const std::function<bool(int32_t)>& emit) {
  DraftRound round;
  if (max_emit <= 0) {
    round.next = bonus;
    return round;
  }
  round.emitted.push_back(bonus);
  if (!emit(bonus) || is_stop(bonus) || static_cast<int>(round.emitted.size()) >= max_emit) {
    round.next = bonus;
    return round;
  }
  round.stepped.push_back(bonus_pos);
  int32_t want = step_and_sample(bonus, bonus_pos, static_cast<int>(round.emitted.size()));
  round.samples.push_back(want);
  for (std::size_t i = 0; i < drafts.size(); ++i) {
    if (drafts[i] != want) {
      round.next = want;
      round.rejected_at = static_cast<int>(i);
      return round;
    }
    round.emitted.push_back(drafts[i]);
    ++round.accepted;
    if (!emit(drafts[i]) || is_stop(drafts[i]) || static_cast<int>(round.emitted.size()) >= max_emit) {
      round.next = drafts[i];
      return round;
    }
    const int64_t at = bonus_pos + 1 + static_cast<int64_t>(i);
    round.stepped.push_back(at);
    want = step_and_sample(drafts[i], at, static_cast<int>(round.emitted.size()));
    round.samples.push_back(want);
  }
  round.next = want;
  return round;
}

// One JSON line per round for `NEMOTRON_H_SPEC_TRACE`: the drafts, the target samples they were compared to, and
// where the first mismatch happened. Numbers only, so no escaping is needed.
inline std::string spec_round_json(std::span<const int32_t> drafts, int32_t bonus, int64_t bonus_pos,
                                   const DraftRound& round) {
  const auto list = [](const auto& values) {
    std::string out = "[";
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (i != 0) out += ',';
      out += std::to_string(values[i]);
    }
    return out + "]";
  };
  return "{\"pos\":" + std::to_string(bonus_pos) + ",\"width\":" + std::to_string(drafts.size()) +
         ",\"bonus\":" + std::to_string(bonus) + ",\"drafts\":" + list(drafts) + ",\"targets\":" +
         list(round.samples) + ",\"accepted\":" + std::to_string(round.accepted) +
         ",\"rejected_at\":" + std::to_string(round.rejected_at) + ",\"stepped\":" + list(round.stepped) +
         ",\"next\":" + std::to_string(round.next) + "}";
}

}  // namespace oblinfer::arch::nemotron_h
