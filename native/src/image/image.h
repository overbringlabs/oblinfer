// Image input for the vision towers (CPU, CUDA-free): data: URIs -> the RGB pixels the reference
// image processor produces, their token count and a content identity for the prompt cache.
//
// Inkling-2 sees an image as a grid of 40x40-pixel tiles, one language-model token each, in raster order:
// ceil(H/40) x ceil(W/40) tokens. Pixels are never resized by the model; an image above `max_tokens` is
// reduced here (area average, aspect ratio kept) so that it fits. Transparency is composited onto the
// processor's 8-pixel checkerboard of grey 204 / 153.
//
// Qwen3.5/3.6/3.8 (`ResizeSpec::smart_bicubic`) instead follows the HF smart_resize: the side lengths move
// to exact multiples of the tile (32 = 16-patch x 2-merge), bicubic resampled, bounded by min/max pixels —
// no padding, no tile that straddles the image edge.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace oblinfer::image {

inline constexpr int TILE = 40;                 // pixels per side of one image token
inline constexpr int MAX_TOKENS = 10609;        // 103 x 103 tiles: 4096 x 4096 pixels, the model's range

struct Limits {
  int max_tokens = 4096;                        // per image; larger images are reduced to fit
  int max_side = 16384;                         // source pixels per side
  std::int64_t max_pixels = std::int64_t(1) << 26;  // source pixels (decoded before any reduction)
};

// How to lay out pixels for one tower. All-zero/default keeps the Inkling pipeline byte-identical.
struct ResizeSpec {
  int tile = TILE;                              // pixels per side of one image token
  int max_tokens_cap = MAX_TOKENS;              // hard ceiling on `Limits::max_tokens`
  std::int64_t min_pixels = 0;                  // smart_resize lower bound (Qwen3: 65536); 0 = none
  std::int64_t max_pixels = 0;                  // smart_resize upper bound (Qwen3: 16777216); 0 = cap only
  bool smart_bicubic = false;                   // HF smart_resize + bicubic instead of area-average fit
};

// A malformed or unsupported image (HTTP 400). what() is the client-facing message.
struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Image {
  int width = 0, height = 0;                    // pixels in `rgb`
  int source_width = 0, source_height = 0;      // as decoded; differ from width/height after a reduction
  std::vector<std::uint8_t> rgb;                // [height, width, 3]
  std::uint64_t hash = 0;                       // of width, height and rgb
  int tile = TILE;                              // pixels per side of one token (from the ResizeSpec)

  [[nodiscard]] int rows() const { return (height + tile - 1) / tile; }
  [[nodiscard]] int cols() const { return (width + tile - 1) / tile; }
  [[nodiscard]] int tokens() const { return rows() * cols(); }
};

// Tokens of a height x width image.
[[nodiscard]] int tokens(int height, int width);

// The largest (height, width) with the aspect ratio of the source and at most max_tokens tokens; the source
// size when it already fits. Never enlarges.
[[nodiscard]] std::pair<int, int> fit(int height, int width, int max_tokens);

// Standard base64 (RFC 4648 alphabet); ASCII whitespace is skipped and padding is optional.
[[nodiscard]] std::string decode_base64(std::string_view text);

// PNG, JPEG, WebP, GIF or BMP bytes (the first frame of an animation) -> Image. Throws Error.
[[nodiscard]] Image decode(std::span<const std::uint8_t> bytes, const Limits& limits = {},
                           const ResizeSpec& spec = {});

// "data:[<media type>];base64,<data>" -> Image. The media type is ignored: the bytes say what they are.
[[nodiscard]] Image decode_data_uri(std::string_view uri, const Limits& limits = {},
                                    const ResizeSpec& spec = {});

// Area-average reduction of [height, width, 3] bytes to [out_height, out_width, 3].
[[nodiscard]] std::vector<std::uint8_t> reduce(std::span<const std::uint8_t> rgb, int height, int width,
                                               int out_height, int out_width);

// The HF Qwen2VL/Qwen3VL smart_resize: side lengths to multiples of `factor`, aspect kept, within
// [min_pixels, max_pixels] (round-half-to-even like Python round(), then floor/ceil to stay inside the
// bound). Returns {height, width}.
[[nodiscard]] std::pair<int, int> smart_resize_qwen3(int height, int width, int factor,
                                                     std::int64_t min_pixels, std::int64_t max_pixels);

// Keys-bicubic (a = -0.75, anti-aliased like PIL) resample of [height, width, 3] to
// [out_height, out_width, 3]; enlarges as well as shrinks.
[[nodiscard]] std::vector<std::uint8_t> resize_bicubic(std::span<const std::uint8_t> rgb, int height, int width,
                                                       int out_height, int out_width);

[[nodiscard]] std::uint64_t hash_pixels(int width, int height, std::span<const std::uint8_t> rgb);

// Prompt id of image token k (0-based, raster order) of the image with this hash: negative, so it is
// never a vocabulary id, and a function of the image content and k, so the id-based prompt caches tell
// images apart and never match the middle of one image against another. In [-2^31, -1].
[[nodiscard]] std::int32_t token_id(std::uint64_t hash, int k);

}  // namespace oblinfer::image
