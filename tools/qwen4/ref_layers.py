#!/usr/bin/env python3
"""Numpy FP64 reference for the qwen4 pack's layers 0-1, on the real RadixArk safetensors.

Bisection tool for the PR-5c anchor bug (model_qwen4_decoder red): computes the step-0 activations
the engine dumps with QWEN4_DUMP=<dir> - layer 0's attention y, MoE output, the stack after layers 0
and 1, and layer 1's mixed input - and reports max/relative error against the dumps.

Formulas are transcribed from transformers/models/qwen4_exp/modeling_qwen4_exp.py (the ground truth
the checkpoint ships with): Qwen4ExpTextGatedResidual:1007-1026, Qwen4ExpTextGatedDeltaNet:559-625,
torch_recurrent_gated_delta_rule:390-446, Qwen4ExpTextSparseMoeBlock:973-991, Qwen4ExpTextPLELayer:1180-1244.

usage: ref_layers.py <snapshot-dir> <dump-dir> [token]
"""
import glob
import json
import os
import struct
import sys

import numpy as np

DTYPE_SIZES = {"BF16": 2, "F32": 4, "I64": 8, "U8": 1, "F8_E4M3": 1}

# ------------------------------------------------------------------ safetensors + quant codecs

_files = {}


def open_file(path):
    if path not in _files:
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
            _files[path] = (header, n + 8, fh)
    return _files[path]


class Snap:
    def __init__(self, d):
        self.d = d
        self.index = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]

    def meta(self, name):
        path = os.path.join(self.d, self.index[name])
        header, base, _ = open_file(path)
        return header[name], path, base

    def tensor(self, name):
        t, path, base = self.meta(name)
        with open(path, "rb") as fh:
            fh.seek(base + t["data_offsets"][0])
            raw = fh.read(t["data_offsets"][1] - t["data_offsets"][0])
        dt = t["dtype"]
        shape = tuple(t["shape"])
        if dt == "BF16":
            a = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
            return (a << 16).view(np.float32).astype(np.float64).reshape(shape)
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).astype(np.float64).reshape(shape)
        if dt == "I64":
            return np.frombuffer(raw, dtype=np.int64).reshape(shape)
        if dt == "U8":
            return np.frombuffer(raw, dtype=np.uint8).reshape(shape)
        if dt == "F8_E4M3":
            return e4m3_lut()[np.frombuffer(raw, dtype=np.uint8)].astype(np.float64).reshape(shape)
        raise SystemExit(f"unhandled dtype {dt} for {name}")

    def scalar(self, name, default=1.0):
        if name not in self.index:
            return default
        return float(self.tensor(name).reshape(-1)[0])


_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                  -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float64)


def e4m3_lut():
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if b & 0x80 else 1.0
        e = (b >> 3) & 0xF
        m = b & 7
        if e == 0:
            v = m / 8.0 * 2.0 ** -6
        elif e == 15 and m == 7:
            v = float("nan")
        else:
            v = (1.0 + m / 8.0) * 2.0 ** (e - 7)
        lut[b] = sign * v
    return lut


def dequant_nvfp4(w_u8, scales_e4m3, scale2):
    """w_u8 [R, C/2], scales [R, C/16], scale2 scalar -> [R, C] float64. Low nibble = even column.

    scales_e4m3 may be raw F8_E4M3 bytes (uint8) or already-decoded float values: Snap.tensor
    returns the decoded floats for F8_E4M3 tensors, so re-LUT-ing them would decode twice.
    """
    r, half = w_u8.shape
    cols = half * 2
    lo = w_u8 & 0xF
    hi = w_u8 >> 4
    vals = np.empty((r, cols), dtype=np.float64)
    vals[:, 0::2] = _E2M1[lo]
    vals[:, 1::2] = _E2M1[hi]
    if scales_e4m3.dtype == np.uint8:
        sc = e4m3_lut()[scales_e4m3].astype(np.float64)  # [R, C/16]
    else:
        sc = scales_e4m3.astype(np.float64)
    vals = vals * np.repeat(sc, 16, axis=1) * scale2
    return vals


# ------------------------------------------------------------------ the layer math (FP64)

EPS = 1e-6
HC, N, LR = 4, 2048, 256


def rms_groups(x, mult, group=N):
    """Per-group RMSNorm with the (1+w) multiplier applied as the reference does."""
    r = x.reshape(-1, group)
    inv = 1.0 / np.sqrt((r * r).mean(axis=1, keepdims=True) + EPS)
    return (r * inv * mult.reshape(-1, group)).reshape(x.shape)


def silu(x):
    return x / (1.0 + np.exp(-x))


def gr_read(S, snap, base):
    S = S.reshape(-1)
    xn = rms_groups(S, 1.0 + snap.tensor(base + ".hc_norm.weight"))
    lo = silu((xn @ snap.tensor(base + ".input_mix_weight_down.weight").T) / HC)
    gate = 1.0 / (1.0 + np.exp(-(lo @ snap.tensor(base + ".input_mix_weight_up.weight").T)))
    mixed = (gate.reshape(HC, N) * xn.reshape(HC, N)).mean(axis=0)
    inj = None
    if base + ".block_inject_weight.weight" in snap.index:
        inj = 2.0 / (1.0 + np.exp(-(xn @ snap.tensor(base + ".block_inject_weight.weight").T) / HC))
    return mixed, inj


def gr_write(S, out, inj):
    return (S.reshape(HC, N) + out[None, :] * inj[:, None]).reshape(-1)


def gdn(x, snap, p, state_zero=True):
    qkv = x @ snap.tensor(p + ".in_proj_qkv.weight").T
    # causal conv, state zero at pos 0: only tap 3 multiplies the current value.
    conv_w = snap.tensor(p + ".conv1d.weight").reshape(8192, 4)
    y = silu(conv_w[:, 3] * qkv)
    z = x @ snap.tensor(p + ".in_proj_z.weight").T
    a = x @ snap.tensor(p + ".in_proj_a.weight").T
    b = x @ snap.tensor(p + ".in_proj_b.weight").T
    beta = 1.0 / (1.0 + np.exp(-b))
    A_log = snap.tensor(p + ".A_log")
    dt_bias = snap.tensor(p + ".dt_bias")
    g = -np.exp(A_log) * np.log1p(np.exp(a + dt_bias))  # softplus
    q = y[0:2048].reshape(16, 128)
    k = y[2048:4096].reshape(16, 128)
    v = y[4096:8192].reshape(32, 128)
    q = q / np.sqrt((q * q).sum(axis=1, keepdims=True) + 1e-6) / np.sqrt(128.0)
    k = k / np.sqrt((k * k).sum(axis=1, keepdims=True) + 1e-6)
    q = np.repeat(q, 2, axis=0)
    k = np.repeat(k, 2, axis=0)
    S = np.zeros((32, 128, 128))
    S = S * np.exp(g)[:, None, None]
    kv_mem = (S * k[:, :, None]).sum(axis=1)
    delta = (v - kv_mem) * beta[:, None]
    S = S + k[:, :, None] * delta[:, None, :]
    out = (S * q[:, :, None]).sum(axis=1)
    w_norm = snap.tensor(p + ".norm.weight")  # [128] full multiplier (RMSNormGated, plain), shared across v heads
    out = out.reshape(32, 128)
    out = out / np.sqrt((out * out).mean(axis=1, keepdims=True) + EPS) * w_norm[None, :]
    out = out * silu(z.reshape(32, 128))
    return out.reshape(4096) @ snap.tensor(p + ".out_proj.weight").T


def moe(x, snap, p, split=71):
    logits = x @ snap.tensor(p + ".gate.weight").T
    m = logits.max()
    e = np.exp(logits - m)
    probs = e / e.sum()
    order = np.argsort(-logits, kind="stable")[:8]
    sel = probs[order]
    sel = sel / sel.sum()          # norm_topk_prob=True (HF default): renormalize the top-8
    home = np.zeros(2048)
    peer = np.zeros(2048)
    for i, t in enumerate(order):
        base = p + f".experts.{t}."
        gw = dequant_nvfp4(snap.tensor(base + "gate_proj.weight"),
                           snap.tensor(base + "gate_proj.weight_scale"),
                           snap.scalar(base + "gate_proj.weight_scale_2"))
        uw = dequant_nvfp4(snap.tensor(base + "up_proj.weight"),
                           snap.tensor(base + "up_proj.weight_scale"),
                           snap.scalar(base + "up_proj.weight_scale_2"))
        dw = dequant_nvfp4(snap.tensor(base + "down_proj.weight"),
                           snap.tensor(base + "down_proj.weight_scale"),
                           snap.scalar(base + "down_proj.weight_scale_2"))
        h = silu(gw @ x) * (uw @ x)
        part = sel[i] * (dw @ h)
        if t < split:
            home += part
        else:
            peer += part
    sg = snap.tensor(p + ".shared_expert.gate_proj.weight") @ x
    su = snap.tensor(p + ".shared_expert.up_proj.weight") @ x
    sd = snap.tensor(p + ".shared_expert.down_proj.weight") @ (silu(sg) * su)
    gate = 1.0 / (1.0 + np.exp(-(snap.tensor(p + ".shared_expert_gate.weight").reshape(-1) @ x)))
    return {"total": home + peer + gate * sd, "home": home, "peer": peer, "shared_ungated": sd,
            "shared_gated": gate * sd}


def ple(S, snap, token, prev1, prev2):
    emb = snap.d  # placeholder
    base = "model.language_model.layers.1.ple."
    mults = snap.tensor(base + "ple_embedding.layer_multipliers")
    sizes = snap.tensor(base + "ple_embedding.ngram_heads_vocab_sizes")
    offs = snap.tensor(base + "ple_embedding.ngram_heads_offsets")
    scale = snap.scalar(base + "ple_embedding.ngram_embedding.weight_scale")
    h1 = prev1 if prev1 == 248044 else prev2
    h2 = 248044 if prev1 == 248044 else prev2
    mixed2 = np.int64(token) * np.int64(mults[0]) ^ np.int64(h1) * np.int64(mults[1])
    mixed3 = mixed2 ^ np.int64(h2) * np.int64(mults[2])
    E = np.zeros(2048)
    rows_per_shard = 1250028
    shard_base = {}
    for hh in range(16):
        m = mixed2 if hh < 8 else mixed3
        row = np.int64(m) % np.int64(sizes[hh]) + np.int64(offs[hh])
        s = int(row // rows_per_shard)
        local = int(row % rows_per_shard)
        name = base + f"ple_embedding.ngram_embedding.shard_{s}.weight"
        if name not in shard_base:
            t, path, hdr_end = snap.meta(name)
            shard_base[name] = (path, hdr_end + t["data_offsets"][0])
        path, off = shard_base[name]
        with open(path, "rb") as fh:
            fh.seek(off + local * 128)
            raw = np.frombuffer(fh.read(128), dtype=np.uint8)
        E[hh * 128:(hh + 1) * 128] = e4m3_lut()[raw] * scale
    K = rms_groups(E @ snap.tensor(base + "key_proj.weight").T, 1.0 + snap.tensor(base + "norm_key.weight"))
    V = E @ snap.tensor(base + "value_proj.weight").T
    Qn = rms_groups(S, 1.0 + snap.tensor(base + "norm_query.weight"))
    gvec = (K.reshape(HC, N) * Qn.reshape(HC, N)).sum(axis=1) / np.sqrt(float(N))
    gvec = np.sign(gvec) * np.sqrt(np.maximum(np.abs(gvec), 1e-6))
    sig = 1.0 / (1.0 + np.exp(-gvec))
    gv = (sig[:, None] * V[None, :]).reshape(HC * N)
    cflat = rms_groups(gv, 1.0 + snap.tensor(base + "norm_conv.weight"))
    conv_w = snap.tensor(base + "conv1d.weight").reshape(HC * N, 4)
    act = silu(conv_w[:, 3] * cflat)  # taps 0-2 read the zero conv state at pos 0
    return gv + act


# ------------------------------------------------------------------ driver

def rel(a, b):
    d = np.abs(a - b)
    return float(d.max()), float(d.max() / max(1e-12, np.abs(b).max()))


def main():
    snap_dir, dump_dir = sys.argv[1], sys.argv[2]
    token = int(sys.argv[3]) if len(sys.argv) > 3 else 760
    snap = Snap(snap_dir)
    P = "model.language_model.layers."

    S = np.tile(snap.tensor("model.language_model.embed_tokens.weight")[token], HC)

    # layer 0 (linear)
    mixed, inj = gr_read(S, snap, P + "0.attn_hyper_connection")
    y = gdn(mixed, snap, P + "0.linear_attn")
    S = gr_write(S, y, inj)
    mixed2, inj2 = gr_read(S, snap, P + "0.mlp_hyper_connection")
    mo = moe(mixed2, snap, P + "0.mlp")["total"]
    S = gr_write(S, mo, inj2)

    # layer 1: PLE first, then linear attn + MoE
    S = S + ple(S, snap, token, 248044, 248044)
    mixed_l1, inj_l1 = gr_read(S, snap, P + "1.attn_hyper_connection")
    y1 = gdn(mixed_l1, snap, P + "1.linear_attn")
    S = gr_write(S, y1, inj_l1)
    m2_l1, i2_l1 = gr_read(S, snap, P + "1.mlp_hyper_connection")
    mo1 = moe(m2_l1, snap, P + "1.mlp")["total"]
    S = gr_write(S, mo1, i2_l1)

    def load(name, n):
        a = np.fromfile(os.path.join(dump_dir, name), dtype=np.float32)
        assert a.size == n, f"{name}: {a.size} != {n}"
        return a.astype(np.float64)

    # recompute the layer-0 stack for its own comparison
    S0 = np.tile(snap.tensor("model.language_model.embed_tokens.weight")[token], HC)
    mx, ij = gr_read(S0, snap, P + "0.attn_hyper_connection")
    yy = gdn(mx, snap, P + "0.linear_attn")
    S0 = gr_write(S0, yy, ij)
    mx2, ij2 = gr_read(S0, snap, P + "0.mlp_hyper_connection")
    mo0_parts = moe(mx2, snap, P + "0.mlp")
    mo0 = mo0_parts["total"]
    S0_after = gr_write(S0, mo0, ij2)

    checks = [("l0_attn_y.bin", y), ("l0_mlp_mixed.bin", mx2), ("l0_moe_home.bin", mo0_parts["home"]),
              ("l0_moe_merged.bin", mo0_parts["home"] + mo0_parts["peer"]),
              ("l0_shared.bin", mo0_parts["shared_ungated"]),
              ("l0_moe_out.bin", mo0), ("l0_stack_after.bin", S0_after), ("l1_stack_after.bin", S)]
    for name, ref in checks:
        path = os.path.join(dump_dir, name)
        if not os.path.exists(path):
            print(f"{name}: MISSING dump")
            continue
        got = load(name, ref.size)
        amax, relerr = rel(got, ref)
        print(f"{name}: max|engine-ref| = {amax:.4e}, relative = {relerr:.4e}, |ref|max = {np.abs(ref).max():.3f}")

    # Routing: ids as raw int32 bits, weights as bf16-rounded probabilities.
    ids_path = os.path.join(dump_dir, "l0_router_ids.bin")
    if os.path.exists(ids_path):
        got_ids = np.fromfile(ids_path, dtype=np.int32)
        logits0 = mx2 @ snap.tensor(P + "0.mlp.gate.weight").T
        m0 = logits0.max()
        e0 = np.exp(logits0 - m0)
        probs0 = e0 / e0.sum()
        want_ids = np.argsort(-logits0, kind="stable")[:8]
        print("router ids engine:", got_ids.tolist(), "ref:", want_ids.tolist(),
              "match" if np.array_equal(got_ids, want_ids) else "MISMATCH")
        got_w = load("l0_router_weights.bin", 8)
        ref_w = np.array([np.float32(probs0[t]) for t in want_ids], dtype=np.float64)
        print("router weights engine:", [round(float(v), 6) for v in got_w])
        print("router weights ref:   ", [round(float(v), 6) for v in ref_w])

        # Per-expert h rows from the fused scratch: scratch_gate holds silu(gate)*up, slot r = ids[r].
        gp = os.path.join(dump_dir, "l0_home_gate.bin")
        if os.path.exists(gp):
            g = np.fromfile(gp, dtype=np.float32).astype(np.float64).reshape(8, 512)
            for r, t in enumerate(want_ids):
                if t >= 71:
                    continue  # peer card
                base = P + f"0.mlp.experts.{t}.gate_proj."
                gw = dequant_nvfp4(snap.tensor(base + "weight"), snap.tensor(base + "weight_scale"),
                                   snap.scalar(base + "weight_scale_2"))
                uw = dequant_nvfp4(snap.tensor(base.replace("gate", "up") + "weight"),
                                   snap.tensor(base.replace("gate", "up") + "weight_scale"),
                                   snap.scalar(base.replace("gate", "up") + "weight_scale_2"))
                gg = gw @ mx2
                uu = uw @ mx2
                refh = (gg / (1.0 + np.exp(-gg))) * uu
                am, rm = rel(g[r], refh)
                print(f"expert {t} h row: max|diff|={am:.4e} rel={rm:.4e} "
                      f"|engine|max={np.abs(g[r]).max():.4g} |ref|max={np.abs(refh).max():.4g}")


if __name__ == "__main__":
    main()
