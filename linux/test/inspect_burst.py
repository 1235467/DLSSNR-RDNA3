#!/usr/bin/env python3
"""Verify a captured burst_XXXX directory from nr_burst_capture.hpp.

Usage:
    python3 inspect_burst.py /path/to/burst_0001 [--out /tmp/preview]
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def decode_color(raw: bytes, w: int, h: int, vk_fmt: int) -> np.ndarray:
    """Decode raw Vulkan color buffer to float32 RGB in [0, 1] (clipped for preview/metrics)."""
    # VK_FORMAT_R8G8B8A8_UNORM (37), SRGB (43)
    if vk_fmt in (37, 43):
        arr = np.frombuffer(raw, np.uint8).reshape(h, w, 4)[..., :3].astype(np.float32) / 255.0
    # VK_FORMAT_B8G8R8A8_UNORM (44), SRGB (50)
    elif vk_fmt in (44, 50):
        arr = np.frombuffer(raw, np.uint8).reshape(h, w, 4)[..., [2, 1, 0]].astype(np.float32) / 255.0
    # VK_FORMAT_R16G16B16A16_SFLOAT (97)
    elif vk_fmt == 97:
        arr = np.frombuffer(raw, np.float16).reshape(h, w, 4)[..., :3].astype(np.float32)
    # VK_FORMAT_R16G16B16A16_UNORM (91)
    elif vk_fmt == 91:
        arr = np.frombuffer(raw, np.uint16).reshape(h, w, 4)[..., :3].astype(np.float32) / 65535.0
    # VK_FORMAT_A2B10G10R10_UNORM_PACK32 (64)
    elif vk_fmt == 64:
        u = np.frombuffer(raw, np.uint32).reshape(h, w)
        r = (u & 1023) / 1023.0
        g = ((u >> 10) & 1023) / 1023.0
        b = ((u >> 20) & 1023) / 1023.0
        arr = np.stack([r, g, b], axis=-1).astype(np.float32)
    # VK_FORMAT_A2R10G10B10_UNORM_PACK32 (58)
    elif vk_fmt == 58:
        u = np.frombuffer(raw, np.uint32).reshape(h, w)
        b = (u & 1023) / 1023.0
        g = ((u >> 10) & 1023) / 1023.0
        r = ((u >> 20) & 1023) / 1023.0
        arr = np.stack([r, g, b], axis=-1).astype(np.float32)
    # VK_FORMAT_R32G32B32A32_SFLOAT (109)
    elif vk_fmt == 109:
        arr = np.frombuffer(raw, np.float32).reshape(h, w, 4)[..., :3].copy()
    else:
        raise ValueError(f"Unsupported VkFormat for color: {vk_fmt}")
    return arr


def decode_mv(raw: bytes, w: int, h: int, vk_fmt: int) -> np.ndarray:
    """Decode raw Vulkan motion vector buffer to float32 (H, W, 2)."""
    # VK_FORMAT_R16G16_SFLOAT (83)
    if vk_fmt == 83:
        mv = np.frombuffer(raw, np.float16).reshape(h, w, 2).astype(np.float32)
    # VK_FORMAT_R16G16B16A16_SFLOAT (97)
    elif vk_fmt == 97:
        mv = np.frombuffer(raw, np.float16).reshape(h, w, 4)[..., :2].astype(np.float32)
    # VK_FORMAT_R32G32_SFLOAT (103)
    elif vk_fmt == 103:
        mv = np.frombuffer(raw, np.float32).reshape(h, w, 2).copy()
    # VK_FORMAT_R32G32B32A32_SFLOAT (109)
    elif vk_fmt == 109:
        mv = np.frombuffer(raw, np.float32).reshape(h, w, 4)[..., :2].copy()
    # VK_FORMAT_R16G16_SNORM (77)
    elif vk_fmt == 77:
        mv = np.clip(np.frombuffer(raw, np.int16).reshape(h, w, 2).astype(np.float32) / 32767.0, -1.0, 1.0)
    else:
        raise ValueError(f"Unsupported VkFormat for motion: {vk_fmt}")
    return np.nan_to_num(mv, nan=0.0, posinf=0.0, neginf=0.0)


def warp_bilinear(prev_img: np.ndarray, dx_px: np.ndarray, dy_px: np.ndarray) -> np.ndarray:
    h, w, _ = prev_img.shape
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    sx = np.clip(xx + dx_px, 0.0, w - 1.001)
    sy = np.clip(yy + dy_px, 0.0, h - 1.001)
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    fx = (sx - x0)[..., None]
    fy = (sy - y0)[..., None]
    c00 = prev_img[y0, x0]
    c10 = prev_img[y0, x0 + 1]
    c01 = prev_img[y0 + 1, x0]
    c11 = prev_img[y0 + 1, x0 + 1]
    return (c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("burst_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    meta = json.loads((args.burst_dir / "meta.json").read_text())
    w, h = meta["width"], meta["height"]
    mvw, mvh = meta["mv_width"], meta["mv_height"]
    n = meta["frames"]
    print(f"Burst #{meta['serial']}: {n} frames, color={w}x{h} (VkFormat {meta['color_format']}), "
          f"mv={mvw}x{mvh} (VkFormat {meta['mv_format']}), depth_inverted={meta['depth_inverted']}")

    f0 = decode_color((args.burst_dir / "f0_color.bin").read_bytes(), w, h, meta["color_format"])
    f1 = decode_color((args.burst_dir / "f1_color.bin").read_bytes(), w, h, meta["color_format"])
    flast = decode_color((args.burst_dir / f"f{n - 1}_color.bin").read_bytes(), w, h, meta["color_format"])
    mv1 = decode_mv((args.burst_dir / "f1_mv.bin").read_bytes(), mvw, mvh, meta["mv_format"])

    # Resize MV to color resolution if needed (nearest, matching NR's point sampling)
    if (mvw, mvh) != (w, h):
        iy = (np.arange(h) * mvh // h)
        ix = (np.arange(w) * mvw // w)
        mv1_full = mv1[iy[:, None], ix[None, :]]
    else:
        mv1_full = mv1

    p1 = meta["per_frame"][1]
    sx, sy = float(p1["motion_scale_x"]), float(p1["motion_scale_y"])
    dx = mv1_full[..., 0] * sx * w
    dy = mv1_full[..., 1] * sy * h
    mag = np.hypot(dx, dy)
    moving = mag > 0.5

    print(f"Color range f0: min={f0.min():.4f}, max={f0.max():.4f}, mean={f0.mean():.4f}")
    print(f"MV1 scale=({sx}, {sy}), pixel disp: median={np.median(mag):.2f}px, p95={np.percentile(mag, 95):.2f}px, "
          f"moving(>0.5px)={100.0 * moving.mean():.1f}%")

    if moving.mean() > 0.01:
        f0c, f1c = np.clip(f0, 0, 1), np.clip(f1, 0, 1)
        err_none = np.abs(f1c - f0c)[moving].mean()
        err_pos = np.abs(f1c - warp_bilinear(f0c, dx, dy))[moving].mean()
        err_neg = np.abs(f1c - warp_bilinear(f0c, -dx, -dy))[moving].mean()
        print(f"Warp L1 on moving pixels: no_mv={err_none:.5f}, +mv={err_pos:.5f}, -mv={err_neg:.5f}")
        verdict = "PASS (+mv beats both)" if (err_pos < err_none and err_pos < err_neg) else \
                  "CHECK SIGN (-mv beats +mv!)" if err_neg < err_pos else "CHECK SCALE (no_mv wins)"
        print(f"MV sanity verdict: {verdict}")
    else:
        print("Scene is nearly static between f0 and f1; try a moving camera burst for MV sanity check.")

    out_dir = args.out or (args.burst_dir / "preview")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, img in [("preview_f0.png", f0), ("preview_flast.png", flast)]:
        u8 = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(u8).save(out_dir / name)
    mv_vis = np.zeros((h, w, 3), dtype=np.uint8)
    mv_vis[..., 0] = np.clip(np.abs(dx) * 8.0, 0, 255).astype(np.uint8)
    mv_vis[..., 1] = np.clip(np.abs(dy) * 8.0, 0, 255).astype(np.uint8)
    Image.fromarray(mv_vis).save(out_dir / "preview_mv1.png")
    print(f"Saved previews to {out_dir}")


if __name__ == "__main__":
    main()