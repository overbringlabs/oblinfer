#!/usr/bin/env python3
"""Phase 0 ground-truth oracle for the shared Qwen3.5/3.6/3.8 vision tower.

Dumps FP32 reference tensors (PyTorch CPU) for the engine's CUDA implementation
in native/src/vision/qwen3vl/ — see knowledge/lean-agent-flow/plans/20261204_vision-support.md.

Works on any checkpoint whose vision tower is the 27-layer Qwen3.5 ViT
(model_type qwen3_5 / qwen3_5_moe), e.g.:
  * /mnt/nvme/llm/DaisyRose-27B-NVFP4                (out_hidden 5120)
  * models--nvidia--Qwen3.6-35B-A3B-NVFP4           (out_hidden 2048)

Outputs (raw little-endian .bin + meta.json):
  rgb_<name>.u8.bin            [H, W, 3]     uint8 input pixels
  pixel_values_<name>.f32.bin  [S, 768]      processor patchify (channel-temporal-major, dup frames)
  grid_<name>.i32.bin          [3]           (t, hp, wp)
  vpos_<name>.i32.bin          [S, 2]        ViT axial position ids (row=h, col=w)
  stage_<name>_after_patch_embed.f32.bin [S, 1152]  conv3d output (before pos_embed)
  stage_<name>_pos_embeds.f32.bin        [S, 1152]  interpolated 48x48 table (align_corners=True)
  stage_<name>_after_block_0.f32.bin     [S, 1152]
  stage_<name>_after_block_13.f32.bin    [S, 1152]
  stage_<name>_after_block_26.f32.bin    [S, 1152]
  stage_<name>_merger_out.f32.bin        [N, out_hidden]
  vit_inv_freq.f32.bin         [18]          axial vision rope inv_freq (theta 10000, spatial_dim 36)
  vit_cos_<name>.f32.bin       [S, 72]       vision rope cos
  vit_sin_<name>.f32.bin       [S, 72]       vision rope sin
  mrope_pos_t/h/w.i32.bin      [26]          text MRoPE positions for the synthetic prompt
  mrope_rope_delta.i32.bin     [1]
  mrope_theta_cos/sin.f32.bin  [26, 64]      Qwen3_5TextRotaryEmbedding over interleaved [11,11,10]
  mrope_q.f32.bin              [26, 64]      deterministic random pre-rotation vectors
  mrope_q_rot.f32.bin          [26, 64]      reference post-rotation vectors

Usage:
  python3 tools/qwen3vl_vision_oracle.py --model-dir DIR --out-dir DIR
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch


def load_visual_state(model_dir: Path) -> tuple[dict, dict]:
    """Load ONLY model.visual.* tensors (FP32) from the shards that hold them."""
    from safetensors import safe_open

    cfg = json.loads((model_dir / "config.json").read_text())
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        wmap = json.loads(index.read_text())["weight_map"]
        shards = {}
        for k, v in wmap.items():
            if k.startswith("model.visual."):
                shards.setdefault(v, []).append(k)
    else:
        single = next(model_dir.glob("*.safetensors"))
        shards = {single.name: None}  # None -> take all visual keys

    out = {}
    for shard, keys in shards.items():
        with safe_open(str(model_dir / shard), framework="pt") as f:
            names = keys if keys is not None else [k for k in f.keys() if k.startswith("model.visual.")]
            for k in names:
                out[k[len("model.visual."):]] = f.get_tensor(k).to(torch.float32)
    if len(out) != 333:
        print(f"WARNING: loaded {len(out)} visual tensors (expected 333)", file=sys.stderr)
    return cfg, out


def build_vision_model(cfg: dict, state: dict):
    """Instantiate the installed HF Qwen3_5 vision model (dense or moe module) and load FP32 weights."""
    mt = cfg.get("model_type", "")
    vmt = cfg.get("vision_config", {}).get("model_type", "")
    if "moe" in mt or "moe" in vmt:
        import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as mod
        vcfg = mod.Qwen3_5MoeVisionConfig(**cfg["vision_config"])
        model = mod.Qwen3_5MoeVisionModel(vcfg)
    else:
        import transformers.models.qwen3_5.modeling_qwen3_5 as mod
        vcfg = mod.Qwen3_5VisionConfig(**cfg["vision_config"])
        model = mod.Qwen3_5VisionModel(vcfg)
    model = model.to(torch.float32)
    model.eval()
    missing, unexpected = [], []
    own = model.state_dict()
    for k, v in state.items():
        if k in own:
            own[k].copy_(v)
        else:
            unexpected.append(k)
    for k in own:
        if k not in state:
            missing.append(k)
    assert not missing and not unexpected, (missing[:8], unexpected[:8])
    return model, vcfg


def make_fixtures(root: Path) -> list[dict]:
    """Deterministic uint8 RGB fixtures. Names double as dump filename stems.

    Resizes use the checkpoint's actual image processor semantics: torch F.interpolate
    mode=bicubic (Keys a=-0.75) antialias=True, align_corners=False, rounded to uint8 —
    NOT PIL's Mitchell bicubic. Targets are the smart_resize(32, 65536, 16777216) results,
    so each fixture is exactly what a served request would produce."""
    import torch
    import torch.nn.functional as F
    from PIL import Image

    def bicubic(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
        x = torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        y = F.interpolate(x, size=(out_h, out_w), mode="bicubic", align_corners=False, antialias=True)
        y = (y.clamp(0, 1) * 255).round()
        return y[0].permute(1, 2, 0).numpy().astype(np.uint8)

    fx: list[dict] = []

    def add(name: str, rgb: np.ndarray):
        assert rgb.shape[0] % 32 == 0 and rgb.shape[1] % 32 == 0, name
        fx.append({"name": name, "rgb": rgb})  # rgb: [H, W, 3]

    def checker(h: int, w: int, c=32) -> np.ndarray:
        yy, xx = np.indices((h, w))
        a = (yy // c + xx // c) % 2
        arr = np.zeros((h, w, 3), np.uint8)
        arr[..., 0] = np.clip(xx * 2 + a * 40, 0, 255)
        arr[..., 1] = np.clip(yy * 2 * (1 - a) + 100 * a, 0, 255)
        arr[..., 2] = np.clip((xx + yy) % 256, 0, 255)
        return arr

    # 64x96 -> grid (1,4,6): S=24 patches, N=6 merged (synthetic, no resize)
    add("grad_64x96", checker(64, 96))
    # 320x80 OCR fixture -> smart_resize 128x512 -> grid (1,8,32): S=256, N=64
    p = root / "native/tests/golden/vision/fixtures/text_inkling42_320x80.png"
    if p.exists():
        add("text_128x512", bicubic(np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8), 128, 512))
    # solid 32x64 -> grid (1,2,4): N=2
    add("solid_32x64", np.tile(np.array([[[255, 0, 0]]], np.uint8).reshape(1, 1, 3), (32, 64, 1)))
    # 160x120 photo -> 96x96 -> grid (1,6,6): N=9 (odd Np pass)
    p2 = root / "native/tests/golden/vision/fixtures/photo_160x120.jpg"
    if p2.exists():
        add("odd_96x96", bicubic(np.asarray(Image.open(p2).convert("RGB"), dtype=np.uint8), 96, 96))
    # minimal 32x32 -> grid (1,2,2): N=1, S=4
    add("tiny_32x32", checker(32, 32, 16))
    return fx


def patchify(rgb: np.ndarray, patch: int = 16, temporal: int = 2) -> tuple[np.ndarray, list[int]]:
    """Qwen3.5 image-processor patchify for static images.

    rgb [H, W, 3] with H, W exact multiples of patch*spatial_merge (=32).
    Returns pixel_values [Hp*Wp, 3*temporal*patch*patch] in view order
    (c, t, py, px) and grid [1, Hp, Wp]. Frames are duplicated along t.
    """
    h, w, c = rgb.shape
    hp, wp = h // patch, w // patch
    x = rgb.astype(np.float32)
    x = (x - 127.5) / 127.5                      # image mean/std = 0.5
    # Merge-block-major patch order (HF processor): view (Hp/2, 2, P, Wp/2, 2, P, C) -> permute.
    x = x.reshape(hp // 2, 2, patch, wp // 2, 2, patch, c)   # (br, ir, py, bc, ic, px, C)
    x = x.transpose(0, 3, 1, 4, 6, 2, 5)                      # (br, bc, ir, ic, C, py, px)
    x = x.reshape(-1, c, patch, patch)                        # (S, C, py, px)
    x = np.repeat(x[:, :, None], temporal, axis=2)             # (S, C, T, py, px)
    x = x.reshape(-1, c * temporal * patch * patch)           # row = view(-1, C, T, P, P)
    return np.ascontiguousarray(x), [1, hp, wp]


def dump(out_dir: Path, name: str, arr: np.ndarray, dtype: str) -> None:
    a = arr.astype(dtype)
    a.tofile(out_dir / name)
    print(f"  {name:48s} {a.shape} {dtype} min={a.min():+.4g} max={a.max():+.4g} rms={np.sqrt((a.astype(np.float64)**2).mean()):.4g}")


def vit_forward_stages(model, pixel_values: torch.Tensor, grid: torch.Tensor) -> dict:
    stages = {}
    handles = []

    def hook(tag):
        def fn(_m, _i, o):
            stages[tag] = o.detach().clone()
        return fn

    handles.append(model.patch_embed.register_forward_hook(hook("after_patch_embed")))
    for idx in (0, 13, 26):
        handles.append(model.blocks[idx].register_forward_hook(hook(f"after_block_{idx}")))

    from transformers.models.qwen3_5 import modeling_qwen3_5 as q35

    interp_idx, interp_w = q35.get_vision_interpolation_indices_and_weights(
        grid, num_grid_per_side=model.num_grid_per_side, mode=model.interpolation_mode,
        align_corners=model.interpolation_align_corners, spatial_merge_size=model.config.spatial_merge_size)
    pos_embeds = (model.pos_embed(interp_idx) * interp_w[:, :, None]).sum(1)
    stages["pos_embeds"] = pos_embeds.detach().clone()

    out = model(pixel_values, grid_thw=grid)
    stages["merger_out"] = out.pooler_output.detach().clone()
    for h in handles:
        h.remove()
    return stages


def mrope_reference(cfg: dict, out_dir: Path, image_token_id: int):
    """Synthetic text/image/text/image/text prompt -> pos_t/h/w, rope_delta, cos/sin, rotated q."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as q35

    text_cfg = q35.Qwen3_5TextConfig(**cfg["text_config"])
    # Stub instance: get_rope_index only touches config + its own methods.
    stub = q35.Qwen3_5Model.__new__(q35.Qwen3_5Model)
    stub.config = q35.Qwen3_5Config(vision_config=cfg["vision_config"], text_config=cfg["text_config"])

    grids = [[1, 4, 6], [1, 8, 4]]  # -> merged (2,3)=6 tok and (4,2)=8 tok
    n_img = [grids[0][1] * grids[0][2] // 4, grids[1][1] * grids[1][2] // 4]
    ids = []
    ids += list(range(10, 15))                      # text(5)
    ids += [image_token_id] * n_img[0]               # image1 (6)
    ids += list(range(20, 24))                       # text(4)
    ids += [image_token_id] * n_img[1]               # image2 (8)
    ids += list(range(30, 33))                       # text(3)
    input_ids = torch.tensor([ids], dtype=torch.long)
    assert input_ids.shape[1] == 26, input_ids.shape
    token_type = torch.zeros_like(input_ids)
    for s, n in ((5, n_img[0]), (15, n_img[1])):
        token_type[0, s:s + n] = 1
    grid_thw = torch.tensor(grids, dtype=torch.long)

    pos_ids, deltas = stub.get_rope_index(input_ids, token_type, image_grid_thw=grid_thw)
    pos_t, pos_h, pos_w = (pos_ids[i, 0].numpy().astype(np.int32) for i in range(3))
    delta = int(deltas[0, 0].item())
    print(f"  mrope: pos_t[-1]={pos_t[-1]} delta={delta} (plan expects delta=-7)")
    assert delta == -7, delta

    rotary = q35.Qwen3_5TextRotaryEmbedding(text_cfg)
    rotary = rotary.to(torch.float32)
    position = torch.stack([torch.tensor(p) for p in (pos_t, pos_h, pos_w)])[None]  # [1,3,26] -> expand
    position = position.permute(1, 0, 2)                                             # [3,1,26]
    x = torch.zeros(1, 26, 1)
    cos, sin = rotary(x, position.to(torch.long))                                    # [1,26,64]
    cos, sin = cos[0].numpy(), sin[0].numpy()

    g = np.random.default_rng(20261204)
    q = g.standard_normal((26, 64)).astype(np.float32)
    # HF apply_rotary_pos_emb uses rotate_half over the rotary dim:
    #   q_rot = q*cos + rotate_half(q)*sin ; rotate_half(x) = cat(-x[..., 32:], x[..., :32])
    qh = np.concatenate([-q[:, 32:], q[:, :32]], axis=1)
    q_rot = (q * cos + qh * sin).astype(np.float32)

    dump(out_dir, "mrope_pos_t.i32.bin", pos_t, "<i4")
    dump(out_dir, "mrope_pos_h.i32.bin", pos_h, "<i4")
    dump(out_dir, "mrope_pos_w.i32.bin", pos_w, "<i4")
    dump(out_dir, "mrope_rope_delta.i32.bin", np.array([delta], dtype=np.int32), "<i4")
    dump(out_dir, "mrope_theta_cos.f32.bin", cos, "<f4")
    dump(out_dir, "mrope_theta_sin.f32.bin", sin, "<f4")
    dump(out_dir, "mrope_q.f32.bin", q, "<f4")
    dump(out_dir, "mrope_q_rot.f32.bin", q_rot, "<f4")
    return {"pos_t": pos_t.tolist(), "pos_h": pos_h.tolist(), "pos_w": pos_w.tolist(),
            "rope_delta": delta, "mrope_section": cfg["text_config"]["rope_parameters"]["mrope_section"],
            "rotary_dim": 64, "head_dim": cfg["text_config"].get("head_dim", 256),
            "rope_theta": cfg["text_config"]["rope_parameters"]["rope_theta"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    torch.set_grad_enabled(False)
    cfg, state = load_visual_state(args.model_dir)
    model, vcfg = build_vision_model(cfg, state)
    print(f"vision model: depth={vcfg.depth} hidden={vcfg.hidden_size} heads={vcfg.num_heads} "
          f"intermediate={vcfg.intermediate_size} out_hidden={vcfg.out_hidden_size} "
          f"patch={vcfg.patch_size} temporal={vcfg.temporal_patch_size} merge={vcfg.spatial_merge_size} "
          f"pos_emb={vcfg.num_position_embeddings} act={vcfg.hidden_act}")

    meta = {
        "model_dir": str(args.model_dir),
        "model_type": cfg.get("model_type"),
        "vision": {k: getattr(vcfg, k, None) for k in
                   ["depth", "hidden_size", "num_heads", "intermediate_size", "out_hidden_size",
                    "patch_size", "temporal_patch_size", "spatial_merge_size", "num_position_embeddings",
                    "hidden_act", "rope_parameters"]},
        "text": {"hidden_size": cfg["text_config"]["hidden_size"],
                 "head_dim": cfg["text_config"].get("head_dim"),
                 "rope_parameters": cfg["text_config"].get("rope_parameters")},
        "token_ids": {k: cfg.get(k) for k in
                      ["image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"]},
        "images": {},
    }

    # Vision rope inv_freq (axial: spatial_dim = head_dim//2 = 36 -> 18 freqs)
    inv_freq = model.rotary_pos_emb.inv_freq.numpy()
    dump(args.out_dir, "vit_inv_freq.f32.bin", inv_freq, "<f4")
    meta["vit_rope"] = {"inv_freq": inv_freq.tolist(), "head_dim": vcfg.hidden_size // vcfg.num_heads,
                        "theta": (vcfg.rope_parameters or {}).get("rope_theta", 10000.0)}

    from transformers.models.qwen3_5 import modeling_qwen3_5 as q35

    for fx in make_fixtures(args.repo_root):
        name = fx["name"]
        rgb = fx["rgb"]
        h, w = rgb.shape[0], rgb.shape[1]
        if h % 32 or w % 32:
            raise SystemExit(f"fixture {name}: H={h} W={w} must be multiples of 32")
        pv, grid = patchify(rgb)
        pvt = torch.from_numpy(pv)
        gt = torch.tensor([grid], dtype=torch.long)
        print(f"== {name}: rgb {h}x{w} grid {grid} S={pv.shape[0]} N={pv.shape[0] // 4}")

        stages = vit_forward_stages(model, pvt, gt)
        vpos = q35.get_vision_position_ids(gt, vcfg.spatial_merge_size)
        cos, sin = model.rotary_pos_emb(torch.zeros(1), vpos)

        dump(args.out_dir, f"rgb_{name}.u8.bin", rgb, "|u1")
        dump(args.out_dir, f"pixel_values_{name}.f32.bin", pv, "<f4")
        dump(args.out_dir, f"grid_{name}.i32.bin", np.array(grid, dtype=np.int32), "<i4")
        dump(args.out_dir, f"vpos_{name}.i32.bin", vpos.numpy().astype(np.int32), "<i4")
        dump(args.out_dir, f"vit_cos_{name}.f32.bin", cos.numpy().astype(np.float32), "<f4")
        dump(args.out_dir, f"vit_sin_{name}.f32.bin", sin.numpy().astype(np.float32), "<f4")
        for tag in ["after_patch_embed", "pos_embeds", "after_block_0", "after_block_13", "after_block_26", "merger_out"]:
            t = stages[tag]
            if not torch.isfinite(t).all():
                raise SystemExit(f"NON-FINITE stage {tag} for {name}")
            dump(args.out_dir, f"stage_{name}_{tag}.f32.bin", t.numpy(), "<f4")

        meta["images"][name] = {
            "h": int(h), "w": int(w), "grid": grid,
            "S": int(pv.shape[0]), "N": int(pv.shape[0] // 4),
            "stages": {tag: list(stages[tag].shape) for tag in stages},
        }

    meta["mrope"] = mrope_reference(cfg, args.out_dir, int(cfg.get("image_token_id", 248056)))
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"OK wrote {args.out_dir / 'meta.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
