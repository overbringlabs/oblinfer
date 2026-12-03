// Area-average (box filter) reduction: every output pixel is the mean of the source area it covers, with
// partial pixels weighted by their overlap. Separable: columns first, then rows.
#include "image/image.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace oblinfer::image {

namespace {

struct Tap {
  int first = 0;               // first source index
  std::vector<float> weights;  // overlap of each source cell with the output cell, normalised to sum 1
};

std::vector<Tap> taps(int in, int out) {
  std::vector<Tap> result(static_cast<std::size_t>(out));
  const double step = double(in) / double(out);
  for (int o = 0; o < out; ++o) {
    const double lo = o * step, hi = (o + 1) * step;
    const int first = std::min(in - 1, int(std::floor(lo)));
    const int last = std::min(in - 1, std::max(first, int(std::ceil(hi)) - 1));
    Tap& tap = result[static_cast<std::size_t>(o)];
    tap.first = first;
    double sum = 0;
    for (int i = first; i <= last; ++i) {
      const double w = std::max(0.0, std::min(hi, double(i + 1)) - std::max(lo, double(i)));
      tap.weights.push_back(float(w));
      sum += w;
    }
    for (float& w : tap.weights) w = float(w / sum);
  }
  return result;
}

}  // namespace

std::vector<std::uint8_t> reduce(std::span<const std::uint8_t> rgb, int height, int width, int out_height,
                                 int out_width) {
  if (height < 1 || width < 1 || out_height < 1 || out_width < 1 || out_height > height || out_width > width ||
      rgb.size() != std::size_t(height) * width * 3) {
    throw std::invalid_argument("image::reduce: bad sizes");
  }
  const std::vector<Tap> tx = taps(width, out_width), ty = taps(height, out_height);
  std::vector<float> rows(std::size_t(height) * out_width * 3);  // [height, out_width, 3]
  for (int y = 0; y < height; ++y) {
    const std::uint8_t* src = rgb.data() + std::size_t(y) * width * 3;
    float* dst = rows.data() + std::size_t(y) * out_width * 3;
    for (int x = 0; x < out_width; ++x, dst += 3) {
      const Tap& tap = tx[static_cast<std::size_t>(x)];
      float acc[3] = {0, 0, 0};
      const std::uint8_t* p = src + std::size_t(tap.first) * 3;
      for (const float w : tap.weights) {
        acc[0] += w * p[0];
        acc[1] += w * p[1];
        acc[2] += w * p[2];
        p += 3;
      }
      dst[0] = acc[0];
      dst[1] = acc[1];
      dst[2] = acc[2];
    }
  }
  std::vector<std::uint8_t> out(std::size_t(out_height) * out_width * 3);
  std::vector<float> acc(std::size_t(out_width) * 3);
  for (int y = 0; y < out_height; ++y) {
    const Tap& tap = ty[static_cast<std::size_t>(y)];
    std::fill(acc.begin(), acc.end(), 0.0f);
    for (std::size_t i = 0; i < tap.weights.size(); ++i) {
      const float w = tap.weights[i];
      const float* src = rows.data() + (std::size_t(tap.first) + i) * out_width * 3;
      for (std::size_t j = 0; j < acc.size(); ++j) acc[j] += w * src[j];
    }
    std::uint8_t* dst = out.data() + std::size_t(y) * out_width * 3;
    for (std::size_t j = 0; j < acc.size(); ++j) {
      dst[j] = std::uint8_t(std::clamp(std::lround(acc[j]), 0l, 255l));
    }
  }
  return out;
}

// HF Qwen2VL/Qwen3VL smart_resize, byte-for-byte the Python logic: sides to multiples of `factor`
// (Python round() = half-to-even, which std::nearbyint on the default FE_TONEAREST mode reproduces),
// then area back into [min_pixels, max_pixels] (floor steps down / ceil steps up to stay inside).
std::pair<int, int> smart_resize_qwen3(int height, int width, int factor, std::int64_t min_pixels,
                                       std::int64_t max_pixels) {
  if (height <= 0 || width <= 0 || factor <= 0) throw std::invalid_argument("image::smart_resize_qwen3: bad input");
  const double h = double(height), w = double(width);
  int h_bar = int(std::nearbyint(h / factor)) * factor;
  int w_bar = int(std::nearbyint(w / factor)) * factor;
  if (std::int64_t(h_bar) * w_bar > max_pixels) {
    const double beta = std::sqrt((h * w) / double(max_pixels));
    h_bar = int(std::floor(h / beta / factor)) * factor;
    w_bar = int(std::floor(w / beta / factor)) * factor;
  } else if (std::int64_t(h_bar) * w_bar < min_pixels) {
    const double beta = std::sqrt(double(min_pixels) / (h * w));
    h_bar = int(std::ceil(h * beta / factor)) * factor;
    w_bar = int(std::ceil(w * beta / factor)) * factor;
  }
  return {std::max(factor, h_bar), std::max(factor, w_bar)};
}

namespace {

// Keys cubic kernel with a = -0.5 (Catmull-Rom) — the kernel PyTorch F.interpolate(mode="bicubic")
// actually uses (verified by impulse-response fitting against torch 2.14, antialias=True).
// NOT a = -0.75 (the classic Keys value PIL calls "bicubic" is Mitchell-Netraville, a third kernel;
// neither of those matches Qwen2VLImageProcessorFast, which is the checkpoint's real processor).
double cubic11(double x) {  // |x| <= 1
  return 1.5 * x * x * x - 2.5 * x * x + 1.0;
}
double cubic12(double x) {  // 1 < |x| < 2
  return -0.5 * x * x * x + 2.5 * x * x - 4.0 * x + 2.0;
}

struct Contribs {
  std::vector<int> first;             // per output: first contributing input index
  std::vector<std::vector<float>> w;  // per output: normalised tap weights from `first`
};

// One axis of PIL's antialiased bicubic: support 2 * scale, tap distance x / scale.
Contribs contribs(int in, int out) {
  const double scale = std::max(1.0, double(in) / double(out));
  const double support = 2.0 * scale;
  Contribs c;
  c.first.resize(static_cast<std::size_t>(out));
  c.w.resize(static_cast<std::size_t>(out));
  for (int o = 0; o < out; ++o) {
    const double src = (o + 0.5) * (double(in) / double(out)) - 0.5;
    const int lo = std::max(0, int(std::ceil(src - support)));
    const int hi = std::min(in - 1, int(std::floor(src + support)));
    std::vector<float>& taps = c.w[static_cast<std::size_t>(o)];
    c.first[static_cast<std::size_t>(o)] = lo;
    double sum = 0;
    for (int x = lo; x <= hi; ++x) {
      const double d = std::abs(src - x) / scale;
      const float v = float(d <= 1.0 ? cubic11(d) : (d < 2.0 ? cubic12(d) : 0.0));
      taps.push_back(v);
      sum += v;
    }
    if (sum > 0)
      for (float& v : taps) v = float(v / sum);
  }
  return c;
}

}  // namespace

std::vector<std::uint8_t> resize_bicubic(std::span<const std::uint8_t> rgb, int height, int width, int out_height,
                                         int out_width) {
  if (height < 1 || width < 1 || out_height < 1 || out_width < 1 ||
      rgb.size() != std::size_t(height) * width * 3) {
    throw std::invalid_argument("image::resize_bicubic: bad sizes");
  }
  const Contribs tx = contribs(width, out_width), ty = contribs(height, out_height);
  std::vector<float> rows(std::size_t(height) * out_width * 3);  // horizontal pass in float
  for (int y = 0; y < height; ++y) {
    const std::uint8_t* src = rgb.data() + std::size_t(y) * width * 3;
    float* dst = rows.data() + std::size_t(y) * out_width * 3;
    for (int x = 0; x < out_width; ++x, dst += 3) {
      const int first = tx.first[static_cast<std::size_t>(x)];
      const std::vector<float>& taps = tx.w[static_cast<std::size_t>(x)];
      float acc[3] = {0, 0, 0};
      const std::uint8_t* p = src + std::size_t(first) * 3;
      for (const float w : taps) {
        acc[0] += w * p[0];
        acc[1] += w * p[1];
        acc[2] += w * p[2];
        p += 3;
      }
      dst[0] = acc[0];
      dst[1] = acc[1];
      dst[2] = acc[2];
    }
  }
  std::vector<std::uint8_t> out(std::size_t(out_height) * out_width * 3);
  std::vector<float> acc(std::size_t(out_width) * 3);
  for (int y = 0; y < out_height; ++y) {
    const int first = ty.first[static_cast<std::size_t>(y)];
    const std::vector<float>& taps = ty.w[static_cast<std::size_t>(y)];
    std::fill(acc.begin(), acc.end(), 0.0f);
    for (std::size_t i = 0; i < taps.size(); ++i) {
      const float w = taps[i];
      const float* src = rows.data() + (std::size_t(first) + i) * out_width * 3;
      for (std::size_t j = 0; j < acc.size(); ++j) acc[j] += w * src[j];
    }
    std::uint8_t* dst = out.data() + std::size_t(y) * out_width * 3;
    for (std::size_t j = 0; j < acc.size(); ++j) dst[j] = std::uint8_t(std::clamp(std::lround(acc[j]), 0l, 255l));
  }
  return out;
}

}  // namespace oblinfer::image
