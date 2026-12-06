#!/usr/bin/env python3
"""Convert a mmangkad-dialect Qwen3.6-35B-A3B export to the canonical checkpoint format.

The mmangkad export (mmangkad/Qwen3.6-35B-A3B-NVFP4) ships NVFP4 routed experts but leaves
the trunk's dense projections, shared experts and lm_head as plain BF16 with no
`weight_scale`/`weight_scale_2` tensors, and names the per-tensor K/V cache scales under the
projection (`self_attn.k_proj.k_scale`). The oblinfer qwen35moe pack reads trunk dense
projections as FP8 E4M3 with a per-tensor scale, shared experts and lm_head as NVFP4, and
expects the bare unsloth-style scale names.

This tool rewrites the checkpoint into exactly what the committed loader already accepts:

  BF16 dense projections  -> F8_E4M3 [rows, cols] + <base>.weight_scale F32 []   (amax / 448)
  BF16 shared experts     -> U8 [rows, cols/2] + <base>.weight_scale F8_E4M3 [rows, cols/16]
                             + <base>.weight_scale_2 F32 []   (global amax / (6 * 448))
  BF16 lm_head            -> NVFP4, same recipe
  self_attn.k_proj.k_scale -> self_attn.k_scale (and v_proj.v_scale -> self_attn.v_scale)
  everything else byte-for-byte: routed experts are already NVFP4, and the MTP block and the
  vision tower are BF16 in the canonical dialect too.

Quantization is deterministic RN-even, satfinite, matching the kernels' decode
(kernels/quant/gemv.h): value = scale2 * e4m3(block scale) * e2m1(code). Idempotent: a tensor
that is not BF16 passes through unchanged, so running the tool on an already-canonical
checkpoint is a copy.

Usage:  python3 mk_canonical.py SRC_DIR OUT_DIR [--verify]
SRC_DIR holds model.safetensors (single-file export) plus the config/tokenizer files, which
are copied verbatim.
"""

import argparse
import json
import os
import re
import shutil
import struct
import time

import numpy as np

# ------------------------------------------------------------------ format tables

def _e4m3_decode():
    """All 256 e4m3fn byte values as floats (fn: no inf, 0x7F/0xFF are NaN, max 448)."""
    vals = np.zeros(256, dtype=np.float64)
    for b in range(256):
        s, e, m = (b >> 7) & 1, (b >> 3) & 0xF, b & 7
        if e == 0xF and m == 7:
            vals[b] = np.nan
        elif e == 0:
            v = m * 2.0 ** -9
        else:
            v = (8 + m) * 2.0 ** (e - 10)
        vals[b] = -v if s else v
    return vals


E4M3_DEC = _e4m3_decode()
_e4 = sorted(((E4M3_DEC[b], b) for b in range(0x7F)))  # magnitudes ascending, 0x7F is NaN
E4M3_MAGS = np.array([v for v, _ in _e4], dtype=np.float64)
E4M3_CODES = np.array([b for _, b in _e4], dtype=np.uint8)
assert np.all(E4M3_MAGS[1:] > E4M3_MAGS[:-1]), "e4m3 magnitudes must be strictly ascending"
E4M3_BOUNDS = (E4M3_MAGS[:-1] + E4M3_MAGS[1:]) / 2
E4M3_LSB = (E4M3_CODES & 1).astype(np.int64)

E2M1_MAGS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
E2M1_BOUNDS = (E2M1_MAGS[:-1] + E2M1_MAGS[1:]) / 2
E2M1_LSB = (np.arange(8) & 1).astype(np.int64)


def _rn_index(ax, bounds, lsb):
    """Round-to-nearest-even binning: searchsorted left puts a tie on the lower value; bump
    exact ties whose lower code has an odd mantissa LSB up to the even one."""
    flat = ax.ravel()
    idx = np.searchsorted(bounds, flat, side="left")
    below = np.nonzero(idx < bounds.size)[0]
    if below.size:
        ii = idx[below]
        tie = flat[below] == bounds[ii]
        odd = lsb[ii] == 1
        idx[below[tie & odd]] += 1
    return idx


def e4m3_encode(x):
    """RN-even, satfinite to +-448, sign preserved. Returns uint8 bytes."""
    arr = np.asarray(x, dtype=np.float64)
    ax = np.clip(np.abs(arr), 0.0, 448.0)
    idx = _rn_index(ax, E4M3_BOUNDS, E4M3_LSB)
    codes = E4M3_CODES[idx].reshape(ax.shape)
    sign = (np.signbit(arr).astype(np.uint8) << 7)
    return codes | sign


def e2m1_encode(x):
    """RN-even, satfinite to +-6. Returns nibble codes (bit 3 = sign)."""
    arr = np.asarray(x, dtype=np.float64)
    ax = np.clip(np.abs(arr), 0.0, 6.0)
    idx = _rn_index(ax, E2M1_BOUNDS, E2M1_LSB)
    codes = idx.astype(np.uint8).reshape(ax.shape)
    return codes | (np.signbit(arr).astype(np.uint8) << 3)


def e2m1_decode(codes):
    mag = E2M1_MAGS[(codes & 7).astype(np.int64)]
    return np.where(codes & 8, -mag, mag)


def e4m3_decode_bytes(b):
    return E4M3_DEC[np.asarray(b, dtype=np.uint8)]


# ------------------------------------------------------------------ bf16 helpers

def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def bf16_amax(u16):
    """Max |value| of a BF16 array: clearing the sign bit leaves magnitude-ordered uint16s."""
    m = int(np.max(u16 & 0x7FFF))
    return float(bf16_to_f32(np.array([m], dtype=np.uint16))[0])


# ------------------------------------------------------------------ checkpoint rules

FP8_RE = re.compile(
    r"^model\.language_model\.layers\.\d+\."
    r"(?:linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)|self_attn\.(?:q_proj|k_proj|v_proj|o_proj))"
    r"\.weight$"
)
NVFP4_RE = re.compile(
    r"^(?:model\.language_model\.layers\.\d+\.mlp\.shared_expert\.(?:gate|up|down)_proj|lm_head)\.weight$"
)
KSCALE_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.self_attn\.k_proj\.k_scale$")
VSCALE_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.self_attn\.v_proj\.v_scale$")

CHUNK_ROWS = 16384


def action_for(name, dtype):
    """(action, out_name) for a source tensor. bf16-only conversions; anything else copies."""
    if dtype == "BF16":
        if FP8_RE.match(name):
            return "fp8", name
        if NVFP4_RE.match(name):
            return "nvfp4", name
    m = KSCALE_RE.match(name)
    if m:
        return "copy", "model.language_model.layers.%s.self_attn.k_scale" % m.group(1)
    m = VSCALE_RE.match(name)
    if m:
        return "copy", "model.language_model.layers.%s.self_attn.v_scale" % m.group(1)
    return "copy", name


# ------------------------------------------------------------------ safetensors IO

class Safetensors:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.data_off = 8 + n
        self._f = None

    @property
    def f(self):
        if self._f is None:
            self._f = open(self.path, "rb")
        return self._f

    def tensors(self):
        items = []
        for k, v in self.header.items():
            if k == "__metadata__":
                continue
            s, e = v["data_offsets"]
            items.append((k, v["dtype"], list(v["shape"]), s, e - s))
        items.sort(key=lambda t: t[3])
        return items

    def read(self, offset, nbytes):
        self.f.seek(self.data_off + offset)
        buf = self.f.read(nbytes)
        assert len(buf) == nbytes, "short read at %d" % offset
        return buf

    def close(self):
        if self._f:
            self._f.close()


# ------------------------------------------------------------------ quantizers

def fp8_params(src, s):
    """Per-tensor scale for a BF16 [rows, cols] weight: amax / 448."""
    name, dtype, shape, offset, nbytes = s
    rows, cols = shape
    row_bytes = cols * 2
    step = min(rows, CHUNK_ROWS)
    amax = 0.0
    for r0 in range(0, rows, step):
        cnt = min(step, rows - r0)
        u = np.frombuffer(src.read(offset + r0 * row_bytes, cnt * row_bytes), dtype=np.uint16)
        amax = max(amax, bf16_amax(u))
    return amax / 448.0 if amax > 0 else 1.0


def fp8_stream(src, s, scale):
    """Yield byte chunks of the F8_E4M3 weight, row-chunked."""
    name, dtype, shape, offset, nbytes = s
    rows, cols = shape
    row_bytes = cols * 2
    step = min(rows, CHUNK_ROWS)
    for r0 in range(0, rows, step):
        cnt = min(step, rows - r0)
        u = np.frombuffer(src.read(offset + r0 * row_bytes, cnt * row_bytes), dtype=np.uint16)
        x = bf16_to_f32(u).reshape(cnt, cols).astype(np.float64) / scale
        yield e4m3_encode(x).tobytes()


def nvfp4_params(src, s):
    """(block_scale_bytes [rows, cols/16], scale2) for a BF16 [rows, cols] weight.

    scale2 = global amax / (6 * 448) so the largest block scale encodes to 448; the block
    byte is the e4m3 RN encoding of (block amax / 6) / scale2, and the codes are quantized
    against the DECODED block scale so the kernel's product reproduces the weight.
    """
    name, dtype, shape, offset, nbytes = s
    rows, cols = shape
    row_bytes = cols * 2
    nb = cols // 16
    step = min(rows, CHUNK_ROWS)
    block_amax = np.zeros((rows, nb), dtype=np.float64)
    for r0 in range(0, rows, step):
        cnt = min(step, rows - r0)
        u = np.frombuffer(src.read(offset + r0 * row_bytes, cnt * row_bytes), dtype=np.uint16)
        x = np.abs(bf16_to_f32(u).reshape(cnt, cols)).astype(np.float64)
        block_amax[r0:r0 + cnt] = x.reshape(cnt, nb, 16).max(axis=2)
    global_amax = float(block_amax.max()) if block_amax.size else 0.0
    scale2 = global_amax / (6.0 * 448.0) if global_amax > 0 else 1.0
    sb = e4m3_encode(block_amax / 6.0 / scale2)
    return sb, scale2


def nvfp4_codes(src, s, sb, scale2):
    """Packed U8 [rows, cols/2] codes: even column in the low nibble."""
    name, dtype, shape, offset, nbytes = s
    rows, cols = shape
    row_bytes = cols * 2
    nb = cols // 16
    step = min(rows, CHUNK_ROWS)
    sb_dec = e4m3_decode_bytes(sb) * scale2
    out = np.zeros((rows, cols // 2), dtype=np.uint8)
    for r0 in range(0, rows, step):
        cnt = min(step, rows - r0)
        u = np.frombuffer(src.read(offset + r0 * row_bytes, cnt * row_bytes), dtype=np.uint16)
        x = bf16_to_f32(u).reshape(cnt, cols).astype(np.float64)
        sd = sb_dec[r0:r0 + cnt]
        codes = e2m1_encode(x.reshape(cnt, nb, 16) / np.where(sd > 0, sd, 1.0)[:, :, None])
        out[r0:r0 + cnt] = (codes[:, :, 0::2] | (codes[:, :, 1::2] << 4)).reshape(cnt, cols // 2)
    return out.tobytes()


# ------------------------------------------------------------------ plan and write

def build_plan(src):
    """Output entries in deterministic order: (name, dtype, shape, nbytes, kind, source)."""
    items = []
    counts = {"fp8": 0, "nvfp4": 0, "renamed": 0, "copy": 0}
    for name, dtype, shape, offset, nbytes in src.tensors():
        s = (name, dtype, shape, offset, nbytes)
        action, out_name = action_for(name, dtype)
        if action == "fp8":
            rows, cols = shape
            base = out_name[: -len(".weight")]
            items.append((out_name, "F8_E4M3", [rows, cols], rows * cols, "fp8w", s))
            items.append((base + ".weight_scale", "F32", [], 4, "fp8s", s))
            counts["fp8"] += 1
        elif action == "nvfp4":
            rows, cols = shape
            assert cols % 16 == 0, out_name
            base = out_name[: -len(".weight")]
            items.append((out_name, "U8", [rows, cols // 2], rows * cols // 2, "n4w", s))
            items.append((base + ".weight_scale", "F8_E4M3", [rows, cols // 16],
                          rows * cols // 16, "n4s", s))
            items.append((base + ".weight_scale_2", "F32", [], 4, "n4s2", s))
            counts["nvfp4"] += 1
        else:
            counts["renamed" if out_name != name else "copy"] += 1
            items.append((out_name, dtype, shape, nbytes, "copy", s))
    return items, counts


def pad8(n):
    return (n + 7) & ~7


def convert(src_path, out_path):
    src = Safetensors(src_path)
    items, counts = build_plan(src)

    entries = {}
    off = 0
    for name, dtype, shape, nbytes, kind, s in items:
        entries[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nbytes]}
        off = pad8(off + nbytes)
    hdr = {"__metadata__": src.header["__metadata__"], **entries} if "__metadata__" in src.header else entries
    js = json.dumps(hdr, separators=(",", ":")).encode()
    hlen = pad8(len(js) + 1)
    hlen = hlen + 4096 if hlen % 4096 else hlen + 4096  # page-pad so data starts aligned
    total = off

    print("tensors: %d out (%d fp8, %d nvfp4, %d renamed, %d copy) | %.3f GB data (source %.3f GB)" %
          (len(items), counts["fp8"], counts["nvfp4"], counts["renamed"], counts["copy"],
           total / 1e9, sum(t[4] for t in src.tensors()) / 1e9))

    t0 = time.time()
    cache = {}
    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", hlen))
        f.write(js)
        f.write(b" " * (hlen - len(js)))
        for name, dtype, shape, nbytes, kind, s in items:
            f.seek(8 + hlen + entries[name]["data_offsets"][0])
            if kind == "copy":
                f.write(src.read(s[3], s[4]))
            elif kind == "fp8w":
                scale = cache.setdefault(name, fp8_params(src, s))
                for chunk in fp8_stream(src, s, scale):
                    f.write(chunk)
            elif kind == "fp8s":
                scale = cache.get(s[0]) or fp8_params(src, s)
                cache[s[0]] = scale
                f.write(struct.pack("<f", scale))
            elif kind == "n4w":
                sb, scale2 = cache.setdefault(s[0] + "#p", nvfp4_params(src, s))
                f.write(nvfp4_codes(src, s, sb, scale2))
            elif kind == "n4s":
                sb, scale2 = cache[s[0] + "#p"]
                f.write(sb.tobytes())
            elif kind == "n4s2":
                sb, scale2 = cache[s[0] + "#p"]
                f.write(struct.pack("<f", scale2))
            else:
                raise AssertionError(kind)
    src.close()
    print("wrote %s in %.1f s" % (out_path, time.time() - t0))
    return counts


# ------------------------------------------------------------------ verification

VERIFY_SAMPLE = [
    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
    "model.language_model.layers.3.self_attn.q_proj.weight",
    "model.language_model.layers.3.self_attn.o_proj.weight",
    "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
    "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
    "lm_head.weight",
]


def verify(src_path, out_path):
    """Row-chunked: a 16 GB host must survive checking a 1 GB lm_head (the whole-tensor
    float64 form OOM-killed the first supra run after the file was already written)."""
    src, out = Safetensors(src_path), Safetensors(out_path)
    src_items = {t[0]: t for t in src.tensors()}
    out_items = {t[0]: t for t in out.tensors()}
    ok = True
    for name in VERIFY_SAMPLE:
        if name not in src_items:
            continue
        sname, sdtype, shape, soff, snbytes = src_items[name]
        rows, cols = shape
        base = name[: -len(".weight")]
        w, wdtype, wshape, woff, wnbytes = out_items[name]
        scale = scale2 = None
        if wdtype == "F8_E4M3":
            scale = struct.unpack("<f", out.read(*out_items[base + ".weight_scale"][3:5]))[0]
        else:
            scale2 = struct.unpack("<f", out.read(*out_items[base + ".weight_scale_2"][3:5]))[0]
        row_bytes, wrb = cols * 2, cols
        nb = cols // 16
        step = min(rows, CHUNK_ROWS)
        amax, max_err, sum_err, count = 0.0, 0.0, 0.0, 0
        for r0 in range(0, rows, step):
            cnt = min(step, rows - r0)
            x = bf16_to_f32(np.frombuffer(src.read(soff + r0 * row_bytes, cnt * row_bytes),
                                            dtype=np.uint16)).reshape(cnt, cols).astype(np.float64)
            if wdtype == "F8_E4M3":
                b = np.frombuffer(out.read(woff + r0 * wrb, cnt * wrb), dtype=np.uint8).reshape(cnt, cols)
                rec = e4m3_decode_bytes(b & 0x7F) * np.where(b & 0x80, -1.0, 1.0) * scale
            else:
                packed = np.frombuffer(out.read(woff + r0 * (cols // 2), cnt * (cols // 2)),
                                       dtype=np.uint8).reshape(cnt, cols // 2)
                vals = np.empty((cnt, cols), dtype=np.float64)
                vals[:, 0::2] = e2m1_decode(packed & 0x0F)
                vals[:, 1::2] = e2m1_decode(packed >> 4)
                sb = np.frombuffer(out.read(out_items[base + ".weight_scale"][3] + r0 * nb, cnt * nb),
                                   dtype=np.uint8).reshape(cnt, nb)
                rec = (vals.reshape(cnt, nb, 16) * (e4m3_decode_bytes(sb) * scale2)[:, :, None]).reshape(cnt, cols)
            amax = max(amax, float(np.abs(x).max()))
            err = np.abs(rec - x)
            max_err = max(max_err, float(err.max()))
            sum_err += float(err.sum())
            count += err.size
        print("  %-64s amax=%.4f max_err=%.5f mean_err=%.6f" % (name, amax, max_err, sum_err / count))
        if wdtype == "F8_E4M3" and max_err > 0.07 * amax:
            print("    !! FP8 error above 7% of amax"); ok = False
        if wdtype == "U8" and max_err > 0.30 * amax:
            print("    !! NVFP4 error above 30% of amax"); ok = False
    src.close()
    out.close()
    return ok


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--no-copy-config", action="store_true")
    args = ap.parse_args()

    src_path = os.path.join(args.src_dir, "model.safetensors")
    out_path = os.path.join(args.out_dir, "model.safetensors")
    os.makedirs(args.out_dir, exist_ok=True)

    convert(src_path, out_path)

    if not args.no_copy_config:
        for fn in sorted(os.listdir(args.src_dir)):
            if fn == "model.safetensors":
                continue
            s = os.path.join(args.src_dir, fn)
            if os.path.isfile(s):
                shutil.copy2(s, os.path.join(args.out_dir, fn))
        print("copied config/tokenizer files")

    if args.verify:
        print("verify (dequantize vs source, kernel formulas):")
        if not verify(src_path, out_path):
            sys.exit("VERIFY FAILED")
        print("verify OK")


if __name__ == "__main__":
    main()
