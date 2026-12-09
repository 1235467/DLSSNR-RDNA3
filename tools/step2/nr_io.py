#!/usr/bin/env python3
"""Shared I/O, NRMODEL1 loader, burst decoder, 5-tap history warp, and E4M3 STE helpers."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

EXP_SLOPE = 0.044921875
EXP_OFFSET = 1.30078125
E4M3_MAX = 448.0


# ---- E4M3 Straight-Through Estimator (QAT) ------------------------------------------------------

def q8_exact(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float32).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).to(torch.float32)


def q8_ste(x: torch.Tensor) -> torch.Tensor:
    """Round to E4M3 in forward pass, identity gradient (clamped to +-448) in backward pass."""
    xc = x.clamp(-E4M3_MAX, E4M3_MAX)
    q = xc.to(torch.float8_e4m3fn).to(xc.dtype)
    return xc + (q - xc).detach()


def encode_e4m3_bytes(t: torch.Tensor) -> bytes:
    """Encode float tensor to raw uint8 E4M3 bytes (matching NRMODEL1 / e4m3_emul.glsl)."""
    q = t.detach().cpu().to(torch.float32).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return q.view(torch.uint8).contiguous().numpy().tobytes()


def encode_f16_bytes(t: torch.Tensor) -> bytes:
    return t.detach().cpu().to(torch.float16).contiguous().numpy().tobytes()


# ---- NR_FIXP bias <-> probability swizzle (exact inverse of dlssnr.layers.swin._deswizzle_bias) -

def _bias_swizzle_index() -> np.ndarray:
    i = np.arange(64)[:, None]
    j = np.arange(64)[None, :]
    lane = 4 * ((i % 16) % 8) + ((j % 16) % 8) // 2
    slot = (j % 2) | (((i % 16) // 8) << 1) | (((j % 16) // 8) << 2)
    return (4 * (i // 16) + (j // 16)) * 256 + lane * 8 + slot


def swizzle_probs_to_bias_f16(probs: torch.Tensor) -> bytes:
    """Convert trained [64, 64] NR_FIXP probability table to swizzled FP16 attn_pos_bias.bin bytes.

    Host (nr_graph.cpp:2507) computes baked = fma(bias, 0.044921875, 1.30078125) -> e4m3(f16(baked)).
    So we store bias = (P - 1.30078125) / 0.044921875 in MMA C-fragment order.
    """
    p = probs.detach().cpu().to(torch.float32).reshape(64, 64).numpy()
    bias = ((p - EXP_OFFSET) / EXP_SLOPE).astype(np.float16)
    idx = _bias_swizzle_index().reshape(-1)
    out = np.empty(4096, dtype=np.float16)
    out[idx] = bias.reshape(-1)
    return out.tobytes()


# ---- NRMODEL1 pack reader -> dlssnr.weights.Weights ---------------------------------------------

def read_nrmodel_entries(pack_path: str | Path) -> dict[str, bytes]:
    data = Path(pack_path).read_bytes()
    if data[:8] != b"NRMODEL1":
        raise ValueError(f"{pack_path} is not a valid NRMODEL1 file")
    (count,) = struct.unpack_from("<I", data, 8)
    entries: dict[str, bytes] = {}
    at = 16
    for _ in range(count):
        (nlen,) = struct.unpack_from("<I", data, at)
        name = data[at + 4 : at + 4 + nlen].decode("utf-8")
        off, size = struct.unpack_from("<QQ", data, at + 4 + nlen)
        entries[name] = data[off : off + size]
        at += 4 + nlen + 16
    return entries


def _deswizzle_splitswin(blob: bytes, base: int, n: int, k: int) -> bytes:
    """Unpack NVIDIA SplitSwin 16x32 MMA B-fragment matrix to canonical [N][K] E4M3."""
    ngrp, kgrp = n // 16, k // 32
    arr = np.frombuffer(blob, dtype=np.uint8, count=n * k, offset=base).reshape(kgrp, ngrp, 8, 4, 2, 4, 2)
    return np.ascontiguousarray(arr.transpose(1, 4, 2, 0, 5, 3, 6)).tobytes()


def _deswizzle_vit_qkv(blob: bytes) -> bytes:
    """Unpack CCVit1DQKV alternating 1024-byte Q/K/V tiles (after 128-byte header) to [3, 1024, 1024] E4M3."""
    arr = np.frombuffer(blob, dtype=np.uint8, count=3 * 1024 * 1024, offset=128).reshape(
        32, 32, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2
    )
    return np.ascontiguousarray(arr.transpose(2, 1, 3, 9, 4, 5, 6, 0, 10, 11, 7, 8, 12)).tobytes()


def swizzle_vit_qkv(header_128: bytes, qkv_e4m3: bytes) -> bytes:
    """Exact inverse of _deswizzle_vit_qkv: pack [3, 1024, 1024] E4M3 back with its 128-byte header."""
    assert len(header_128) == 128 and len(qkv_e4m3) == 3 * 1024 * 1024
    arr = np.frombuffer(qkv_e4m3, dtype=np.uint8).reshape(
        3, 32, 2, 2, 2, 2, 2, 32, 2, 2, 2, 2, 2
    )
    packed = np.ascontiguousarray(arr.transpose(7, 1, 0, 2, 4, 5, 6, 10, 11, 3, 8, 9, 12)).tobytes()
    out = header_128 + packed
    assert _deswizzle_vit_qkv(out) == qkv_e4m3
    return out


def load_nrmodel_as_weights(pack_path: str | Path, network: str = "small"):
    """Load an NRMODEL1 .bin pack directly into dlssnr.weights.Weights."""
    from dlssnr.weights import Weights

    entries = read_nrmodel_entries(pack_path)
    tensors: dict[str, torch.Tensor] = {}
    for name, raw in entries.items():
        # Strip leading directory (unpacked/, unpacked-preblock/, unpacked-postblock/, inventory/weights/)
        base = name.rsplit("/", 1)[-1]
        if not base.endswith(".bin"):
            continue
        if name.startswith("inventory/weights/") and base.endswith(".layer.bin"):
            prefix = base[: -len(".layer.bin")]
            if len(raw) == 524288:  # CCSplitSwin16HFfwd: ffwd_a (512x512) + ffwd_b (512x512)
                tensors[f"{prefix}.ffwd_a"] = torch.frombuffer(
                    bytearray(_deswizzle_splitswin(raw, 0, 512, 512)), dtype=torch.uint8
                ).clone()
                tensors[f"{prefix}.ffwd_b"] = torch.frombuffer(
                    bytearray(_deswizzle_splitswin(raw, 262144, 512, 512)), dtype=torch.uint8
                ).clone()
                continue
            if len(raw) == 3145856:  # CCVit1DQKV: 128-byte header + 3 x 1024x1024 Q/K/V
                qkv = _deswizzle_vit_qkv(raw)
                tensors[f"{prefix}.header"] = torch.frombuffer(bytearray(raw[:128]), dtype=torch.uint8).clone()
                for i, part in enumerate(("q", "k", "v")):
                    tensors[f"{prefix}.{part}"] = torch.frombuffer(
                        bytearray(qkv[i * 1048576 : (i + 1) * 1048576]), dtype=torch.uint8
                    ).clone()
                continue
        stem = base[:-4].replace(".layer.", ".")
        tensors[stem] = torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone()
    return Weights(tensors, metadata={"network": network, "source": str(pack_path)})


# ---- Step 1 burst decoder -----------------------------------------------------------------------

def decode_color_raw(raw: bytes, w: int, h: int, vk_fmt: int) -> np.ndarray:
    if vk_fmt in (37, 43):  # RGBA8
        arr = np.frombuffer(raw, np.uint8).reshape(h, w, 4)[..., :3].astype(np.float32) / 255.0
    elif vk_fmt in (44, 50):  # BGRA8
        arr = np.frombuffer(raw, np.uint8).reshape(h, w, 4)[..., [2, 1, 0]].astype(np.float32) / 255.0
    elif vk_fmt == 97:  # RGBA16F
        arr = np.frombuffer(raw, np.float16).reshape(h, w, 4)[..., :3].astype(np.float32)
    elif vk_fmt == 91:  # RGBA16_UNORM
        arr = np.frombuffer(raw, np.uint16).reshape(h, w, 4)[..., :3].astype(np.float32) / 65535.0
    elif vk_fmt == 64:  # A2B10G10R10
        u = np.frombuffer(raw, np.uint32).reshape(h, w)
        arr = np.stack([(u & 1023) / 1023.0, ((u >> 10) & 1023) / 1023.0, ((u >> 20) & 1023) / 1023.0], axis=-1).astype(np.float32)
    elif vk_fmt == 58:  # A2R10G10B10
        u = np.frombuffer(raw, np.uint32).reshape(h, w)
        arr = np.stack([((u >> 20) & 1023) / 1023.0, ((u >> 10) & 1023) / 1023.0, (u & 1023) / 1023.0], axis=-1).astype(np.float32)
    elif vk_fmt == 109:  # RGBA32F
        arr = np.frombuffer(raw, np.float32).reshape(h, w, 4)[..., :3].copy()
    else:
        raise ValueError(f"Unsupported color VkFormat: {vk_fmt}")
    return np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def decode_mv_raw(raw: bytes, w: int, h: int, vk_fmt: int) -> np.ndarray:
    if vk_fmt == 83:  # RG16F
        mv = np.frombuffer(raw, np.float16).reshape(h, w, 2).astype(np.float32)
    elif vk_fmt == 97:  # RGBA16F
        mv = np.frombuffer(raw, np.float16).reshape(h, w, 4)[..., :2].astype(np.float32)
    elif vk_fmt == 103:  # RG32F
        mv = np.frombuffer(raw, np.float32).reshape(h, w, 2).copy()
    elif vk_fmt == 109:  # RGBA32F
        mv = np.frombuffer(raw, np.float32).reshape(h, w, 4)[..., :2].copy()
    elif vk_fmt == 77:  # RG16_SNORM
        mv = np.clip(np.frombuffer(raw, np.int16).reshape(h, w, 2).astype(np.float32) / 32767.0, -1.0, 1.0)
    else:
        raise ValueError(f"Unsupported motion VkFormat: {vk_fmt}")
    return np.nan_to_num(mv, nan=0.0, posinf=0.0, neginf=0.0)


def load_burst(burst_dir: str | Path) -> dict[str, Any]:
    """Load an 8-frame burst (raw .bin OR lossless color.mkv/.bsz + mv.bsz) into float32 RGB & pixel MV."""
    bdir = Path(burst_dir)
    meta = json.loads((bdir / "meta.json").read_text())
    w, h = int(meta["width"]), int(meta["height"])
    mvw, mvh = int(meta["mv_width"]), int(meta["mv_height"])
    n = int(meta["frames"])
    comp = meta.get("compression", {})

    if comp.get("color") == "x264rgb_qp0":
        from pack_lossless import decode_rgb24_x264
        rgb_u8 = decode_rgb24_x264(bdir / "color.mkv", w, h, n)
        c_list = [rgb_u8[i].astype(np.float32) / 255.0 for i in range(n)]
    elif comp.get("color") == "bsz":
        from pack_lossless import decode_bsz
        raws = decode_bsz((bdir / "color.bsz").read_bytes(), n, w * h, int(meta["color_bpp"]))
        c_list = [decode_color_raw(r, w, h, int(meta["color_format"])) for r in raws]
    else:
        c_list = [decode_color_raw((bdir / f"f{i}_color.bin").read_bytes(), w, h, int(meta["color_format"])) for i in range(n)]

    if comp.get("mv") == "bsz":
        from pack_lossless import decode_bsz
        m_raws = decode_bsz((bdir / "mv.bsz").read_bytes(), n, mvw * mvh, int(meta["mv_bpp"]))
        m_list = [decode_mv_raw(r, mvw, mvh, int(meta["mv_format"])) for r in m_raws]
    else:
        m_list = [decode_mv_raw((bdir / f"f{i}_mv.bin").read_bytes(), mvw, mvh, int(meta["mv_format"])) for i in range(n)]

    colors, mvs, resets = [], [], []
    iy = (np.arange(h) * mvh // h) if (mvw, mvh) != (w, h) else None
    ix = (np.arange(w) * mvw // w) if (mvw, mvh) != (w, h) else None

    for i in range(n):
        rgb = c_list[i]
        mv = m_list[i]
        if iy is not None:
            mv = mv[iy[:, None], ix[None, :]]
        pf = meta["per_frame"][i]
        sx, sy = float(pf["motion_scale_x"]), float(pf["motion_scale_y"])
        # Convert to pixel displacement in (x, y)
        mv_px = np.stack([mv[..., 0] * sx * w, mv[..., 1] * sy * h], axis=0).astype(np.float32)
        colors.append(rgb.transpose(2, 0, 1))
        mvs.append(mv_px)
        resets.append(bool(pf["reset"]))

    return {
        "color": torch.from_numpy(np.stack(colors, axis=0)),  # [T, 3, H, W]
        "mv_px": torch.from_numpy(np.stack(mvs, axis=0)),     # [T, 2, H, W]
        "reset": resets,
        "meta": meta,
    }


# ---- Differentiable temporal history warp (bicubic / Catmull-Rom) -------------------------------

def warp_history(prev_rgb: torch.Tensor, mv_px: torch.Tensor) -> torch.Tensor:
    """Warp prev_rgb [B, 3, H, W] using backward pixel displacement mv_px [B, 2, H, W]."""
    b, _, h, w = prev_rgb.shape
    device, dtype = prev_rgb.device, prev_rgb.dtype
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    sx = xx[None] + mv_px[:, 0].float()
    sy = yy[None] + mv_px[:, 1].float()
    gx = 2.0 * ((sx + 0.5) / w) - 1.0
    gy = 2.0 * ((sy + 0.5) / h) - 1.0
    grid = torch.stack([gx, gy], dim=-1)
    warped = F.grid_sample(prev_rgb.float(), grid, mode="bicubic", padding_mode="border", align_corners=False)
    return warped.clamp(0.0, 1.0).to(dtype)
