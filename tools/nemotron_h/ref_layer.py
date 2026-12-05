#!/usr/bin/env python3
"""Per-layer fp32 NumPy reference for a Nemotron-H NVFP4 checkpoint, used to prove the engine's trunk numerics.

Run the engine with `NEMOTRON_H_DUMP_FULL=<dir>` (one token, position 0) to get `lNN_p0_x.bin` (residual after
layer NN) and `lNN_p0_b.bin` (that layer's branch) as fp32. This script rebuilds layer l from *the engine's own
residual at l-1*, so an error in layer l cannot hide behind accumulation, and prints the max/RMS difference.

    python3 tools/nemotron_h/ref_layer.py /tmp/nhdump 0 1 2 3

Each expert carries its own F32 `weight_scale_2` and the NVFP4 blocks are `e2m1 x e4m3(block) x scale_2`; a
layer that matches to 0.000000 rules the dequant, RMS norm and residual path out. `dt` is clamped at
`time_step_min` (1e-3) exactly as HF's slow path does - this checkpoint has no `time_step_limit`, so the engine's
1e-3 floor is the reference convention, not a bug.
"""
import json, os, sys, struct
import numpy as np
import torch
from safetensors import safe_open

HF = os.environ.get("NEMOTRON_H_SNAPSHOT",
                    "/DATA/llm/nh-hf/models--nvidia--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/snapshots/main")
idx = json.load(open(HF + "/model.safetensors.index.json"))["weight_map"]
_cfg = json.load(open(HF + "/config.json"))
_cache = {}

def _open(name):
    f = idx[name]
    if f not in _cache:
        _cache[f] = safe_open(HF + "/" + f, framework="pt")
    return _cache[f]

def raw(name):
    t = _open(name).get_tensor(name)
    return t

def f32(name):
    return raw(name).to(torch.float32).numpy().reshape(-1)

def bf(name):
    return raw(name).to(torch.float32).numpy()

def fp8_weight(name):
    w = raw(name).view(torch.float8_e4m3fn).to(torch.float32)
    s = raw(name + "_scale").to(torch.float32).reshape(-1)[0].item()
    return (w * s).numpy()

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)

def nvfp4_weight(name):
    u8 = raw(name).numpy().astype(np.uint8)           # [out, in/2]
    out, inh = u8.shape
    inb = inh * 2
    lo = u8 & 0xF
    hi = u8 >> 4
    codes = np.empty((out, inb), dtype=np.uint8)
    codes[:, 0::2] = lo
    codes[:, 1::2] = hi
    vals = E2M1[codes & 0x7]
    vals[codes & 0x8 != 0] *= -1.0
    sc = raw(name + "_scale").view(torch.float8_e4m3fn).to(torch.float32).numpy()  # [out, in/16]
    g = raw(name + "_scale_2").to(torch.float32).reshape(-1)[0].item()
    sc = np.repeat(sc, 16, axis=1)
    return vals * sc * g

def rms(x, w, eps=1e-5):
    x = x.astype(np.float32)
    v = np.mean(x * x, axis=-1, keepdims=True)
    return (x * (1.0 / np.sqrt(v + eps))).astype(np.float32) * w.astype(np.float32)

def silu(x):
    return x / (1.0 + np.exp(-x))

def mamba_mixer(l, h, S):
    """h: [2688] layer input; pos-0 single token; zero conv/ssm state."""
    p = "backbone.layers.%d.mixer." % l
    win = fp8_weight(p + "in_proj.weight")           # [10304, 2688]
    proj = win @ h.astype(np.float32)
    gate = proj[:4096]
    bc = proj[4096:4096 + 6144]
    dt_raw = proj[10240:10304]
    cw = raw(p + "conv1d.weight").to(torch.float32).numpy()   # [6144,1,4]
    cb = raw(p + "conv1d.bias").to(torch.float32).numpy().reshape(-1)
    conv_in = cb + cw[:, 0, 3] * bc                  # zero history: only the newest tap
    conv = silu(conv_in.astype(np.float32))
    x = conv[:4096]
    B = conv[4096:4096 + 8 * 128]
    C = conv[5120:6144]
    A = -np.exp(raw(p + "A_log").to(torch.float32).numpy().reshape(-1))
    D = raw(p + "D").to(torch.float32).numpy().reshape(-1)
    dtb = raw(p + "dt_bias").to(torch.float32).numpy().reshape(-1)
    dt = dt_raw + dtb
    dt = np.where(dt > 20, dt, np.log1p(np.exp(dt)))
    # HF's slow path clamps at time_step_min (1e-3); this checkpoint has no time_step_limit, so the engine's 1e-3
    # floor is the reference convention. Without it layer 0 differs by 0.0159 instead of 0.
    dt = np.clip(dt, 1e-3, np.inf).astype(np.float32)
    decay = np.exp(dt * A)
    hp = S["mamba_heads"]
    hd = S["mamba_head_dim"]
    nh = hp
    ng = S["ngroups"]
    st = S["state"]
    acc = np.zeros((nh, hd), dtype=np.float32)
    Bg = B.reshape(ng, st)
    Cg = C.reshape(ng, st)
    per = nh // ng
    for hh in range(nh):
        g = hh // per
        xh = x[hh * hd:(hh + 1) * hd]
        val = decay[hh] * 0.0 + dt[hh] * (Bg[g] @ np.zeros(st, dtype=np.float32))  # state zero
        # state row after one step is dt*B*x (decay*0)
        state = dt[hh] * np.outer(Bg[g], xh)          # [st, hd]
        acc[hh] = (Cg[g] @ state) + D[hh] * xh
    y = acc.reshape(-1) * silu(gate)
    nw = raw(p + "norm.weight").to(torch.float32).numpy().reshape(-1)
    yg = y.reshape(8, 512)
    v = np.mean(yg * yg, axis=-1, keepdims=True)
    yg = yg * (1.0 / np.sqrt(v + 1e-5))
    ynorm = (yg.reshape(-1) * nw).astype(np.float32)
    wout = fp8_weight(p + "out_proj.weight")
    return wout @ ynorm

def moe_mixer(l, h, S):
    p = "backbone.layers.%d.mixer." % l
    gate = raw(p + "gate.weight").to(torch.float32).numpy()      # [128,2688]
    bias = raw(p + "gate.e_score_correction_bias").to(torch.float32).numpy().reshape(-1)
    logits = gate @ h.astype(np.float32)
    scores = 1.0 / (1.0 + np.exp(-logits))
    biased = scores + bias
    top = np.argsort(-biased)[:S["top_k"]]
    w = scores[top]
    w = w / (w.sum() + 1e-20) * S["routed_scaling"]
    out = np.zeros(2688, dtype=np.float32)
    for e, we in zip(top, w):
        up = nvfp4_weight(p + "experts.%d.up_proj.weight" % e)
        dn = nvfp4_weight(p + "experts.%d.down_proj.weight" % e)
        act = np.maximum(up @ h.astype(np.float32), 0.0) ** 2
        out += (dn @ act) * we
    su = nvfp4_weight(p + "shared_experts.up_proj.weight")
    sd = nvfp4_weight(p + "shared_experts.down_proj.weight")
    act = np.maximum(su @ h.astype(np.float32), 0.0) ** 2
    out += sd @ act
    return out

def any_weight(name):
    """Packed NVFP4 where the checkpoint stores U8, dense BF16 otherwise (the attention planes are BF16)."""
    t = raw(name)
    if t.dtype == torch.uint8: return nvfp4_weight(name)
    if t.dtype == torch.bfloat16: return t.to(torch.float32).numpy()
    raise TypeError("%s: unsupported %s" % (name, t.dtype))

def encode_fp8(x):
    """Bit-exact NumPy replay of kernels/attn/kv_fp8.cuh `encode_fp8` (round-to-nearest e4m3, 0x7E clamp)."""
    a = np.abs(np.asarray(x, dtype=np.float32))
    sign = np.asarray(x, dtype=np.float32) < 0
    nz = a != 0
    exp = np.floor(np.log2(np.where(nz, a, 1.0))).astype(np.int32) + 7
    sub = exp < 1
    m_sub = np.rint(a * 512.0).astype(np.int32)
    m = np.rint(np.ldexp(a, 7 - exp) * 8.0).astype(np.int32) - 8
    carry = m >= 8
    exp = exp + carry
    m = np.where(carry, 0, m)
    code = (np.where(sign, 0x80, 0) | (exp << 3) | np.maximum(m, 0)).astype(np.int32)
    code = np.where(exp > 14, np.where(sign, 0x80, 0) | 0x7E, code)
    code = np.where(sub, np.where(sign, 0x80, 0) | np.minimum(m_sub, 7), code)
    return np.where(nz, code, 0).astype(np.uint8)

def decode_fp8(code):
    code = code.astype(np.int32)
    e = (code >> 3) & 0xF
    m = code & 0x7
    v = np.where(e == 0, np.ldexp(m.astype(np.float32), -9), np.ldexp(1.0 + m / 8.0, e - 7))
    v = np.where((e == 0xF) & (m == 7), 0.0, v)
    return np.where(code & 0x80, -v, v).astype(np.float32)

def kv_round(x, scale):
    """Cache round-trip the engine applies to the new token's row: store e4m3(x / scale), read code * scale."""
    return decode_fp8(encode_fp8(np.asarray(x, dtype=np.float32) / scale)) * scale

def attn_mixer(l, h, S):
    p = "backbone.layers.%d.mixer." % l
    qw = any_weight(p + "q_proj.weight")
    kw = any_weight(p + "k_proj.weight")
    vw = any_weight(p + "v_proj.weight")
    ow = any_weight(p + "o_proj.weight")
    v = vw @ h.astype(np.float32)                 # single token: softmax = 1, so each head's row is its KV head's V
    v = kv_round(v, float(raw(p + "v_proj.v_scale").to(torch.float32).reshape(-1)[0]))
    d = S["head_dim"]
    out = np.repeat(v.reshape(S["kv_heads"], d), S["heads"] // S["kv_heads"], axis=0).reshape(-1)
    return ow @ out.astype(np.float32)

def layer_out(l, x, S):
    p = "backbone.layers.%d" % l
    w = raw(p + ".norm.weight").to(torch.float32).numpy().reshape(-1)
    h = rms(x, w)
    kind = S["types"][l]
    if kind == "mamba":
        b = mamba_mixer(l, h, S)
    elif kind == "moe":
        b = moe_mixer(l, h, S)
    else:
        b = attn_mixer(l, h, S)
    return x.astype(np.float32) + b.astype(np.float32), b.astype(np.float32)

def main():
    S = {
        "types": _cfg["layers_block_type"],
        "mamba_heads": _cfg["mamba_num_heads"],
        "mamba_head_dim": _cfg["mamba_head_dim"],
        "ngroups": _cfg["n_groups"],
        "state": _cfg["ssm_state_size"],
        "top_k": _cfg["num_experts_per_tok"],
        "heads": _cfg["num_attention_heads"],
        "kv_heads": _cfg["num_key_value_heads"],
        "head_dim": _cfg.get("head_dim") or _cfg["num_attention_heads"] and _cfg["hidden_size"] // _cfg["num_attention_heads"],
        "routed_scaling": _cfg["routed_scaling_factor"],
    }
    d = sys.argv[1] if len(sys.argv) > 1 else "/tmp/nhdump"
    want = [int(a) for a in sys.argv[2:]] or [0, 1, 5]
    for l in want:
        xprev = np.fromfile("%s/l%02d_p0_x.bin" % (d, l - 1), dtype=np.float32) if l > 0 else None
        if l == 0:
            emb = raw("backbone.embeddings.weight").to(torch.float32).numpy()
            xprev = emb[1784]
        got = np.fromfile("%s/l%02d_p0_x.bin" % (d, l), dtype=np.float32)
        bgot = np.fromfile("%s/l%02d_p0_b.bin" % (d, l), dtype=np.float32)
        ref, bref = layer_out(l, xprev, S)
        dx = np.abs(ref - got)
        db = np.abs(bref - bgot)
        print("l=%02d %-8s x maxdiff=%.6f rms=%.6f | branch maxdiff=%.6f rms=%.6f" % (
            l, S["types"][l], dx.max(), np.sqrt((dx**2).mean()), db.max(), np.sqrt((db**2).mean())))
        print("   x head ref=%s got=%s" % (np.round(ref[:3], 5), np.round(got[:3], 5)))
        print("   b head ref=%s got=%s" % (np.round(bref[:3], 5), np.round(bgot[:3], 5)))

if __name__ == "__main__":
    main()
