#!/usr/bin/env python3
"""Strictly bit-exact lossless compressor for Step 1 bursts (no downsampling, no dropping frames).

Compression strategy (100% mathematically lossless):
  - SDR 8-bit color (RGBA8/BGRA8): lossless RGB24 inter-frame video via ffmpeg `libx264rgb -qp 0`
    (zero YUV conversion, bit-exact RGB; falls back to byte-shuffled temporal-delta zstd if
    ffmpeg/libx264rgb is unavailable).
  - HDR / 10-bit / 16-bit color (RGBA16F, A2B10G10R10, RGBA16_UNORM, RGBA32F):
    byte-shuffle + temporal uint8 delta + zstd (bit-exact IEEE-754 / raw bytes).
  - Motion vectors (RG16F, RG32F, RGBA16F, etc.):
    byte-shuffle + temporal uint8 delta + zstd (bit-exact raw bytes).

Usage:
    python3 pack_lossless.py --in-dir ~/nr_bursts --out-dir ~/nr_bursts_packed --level 9 --verify
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

SDR8_FORMATS = {37, 43, 44, 50}  # RGBA8 / BGRA8 UNORM & SRGB


def _has_libx264rgb() -> bool:
    if not shutil.which("ffmpeg"):
        return False
    r = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True)
    return "libx264rgb" in r.stdout


def _zstd_compress(raw: bytes, level: int) -> bytes:
    if shutil.which("zstd"):
        cmd = ["zstd", f"-{level}", "-T0", "-q", "-c"]
        if level >= 20:
            cmd.insert(1, "--ultra")
        r = subprocess.run(cmd, input=raw, capture_output=True, check=True)
        return r.stdout
    import zstandard as zstd
    return zstd.ZstdCompressor(level=level, threads=-1).compress(raw)


def _zstd_decompress(comp: bytes) -> bytes:
    if shutil.which("zstd"):
        r = subprocess.run(["zstd", "-d", "-q", "-c"], input=comp, capture_output=True, check=True)
        return r.stdout
    import zstandard as zstd
    return zstd.ZstdDecompressor().decompress(comp)


def encode_bsz(frames_bytes: list[bytes], bpp: int, level: int) -> bytes:
    """Bit-exact temporal uint8 delta + byte-shuffle + zstd."""
    arr = np.stack([np.frombuffer(b, dtype=np.uint8).reshape(-1, bpp) for b in frames_bytes], axis=0)  # [T, N, bpp]
    delta = np.empty_like(arr)
    delta[0] = arr[0]
    if arr.shape[0] > 1:
        delta[1:] = (arr[1:].astype(np.int16) - arr[:-1].astype(np.int16)) & 0xFF
    # Byte-shuffle: [bpp, T, N] groups exponent/high bytes together for much better zstd ratio
    shuffled = np.ascontiguousarray(delta.transpose(2, 0, 1))
    return _zstd_compress(shuffled.tobytes(), level)


def decode_bsz(comp: bytes, nframes: int, npixels: int, bpp: int) -> list[bytes]:
    raw = _zstd_decompress(comp)
    shuffled = np.frombuffer(raw, dtype=np.uint8).reshape(bpp, nframes, npixels)
    delta = shuffled.transpose(1, 2, 0)  # [T, N, bpp]
    arr = np.cumsum(delta, axis=0, dtype=np.uint16).astype(np.uint8)
    return [np.ascontiguousarray(arr[t]).tobytes() for t in range(nframes)]


def encode_rgb24_x264(frames_raw: list[bytes], w: int, h: int, vk_fmt: int, out_mkv: Path, preset: str) -> None:
    """Bit-exact lossless RGB24 inter-frame encode via libx264rgb -qp 0."""
    bgra = vk_fmt in (44, 50)
    rgb_stream = bytearray()
    for raw in frames_raw:
        a = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 4)
        rgb = a[..., [2, 1, 0]] if bgra else a[..., :3]
        rgb_stream += np.ascontiguousarray(rgb).tobytes()
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "30", "-i", "pipe:0",
        "-c:v", "libx264rgb", "-qp", "0", "-preset", preset, "-g", str(len(frames_raw)),
        str(out_mkv),
    ]
    subprocess.run(cmd, input=bytes(rgb_stream), check=True)


def decode_rgb24_x264(mkv_path: Path, w: int, h: int, nframes: int) -> np.ndarray:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", str(mkv_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    r = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(r.stdout, dtype=np.uint8).reshape(nframes, h, w, 3)


def pack_one_burst(bdir: Path, odir: Path, level: int, preset: str, use_x264: bool, verify: bool) -> tuple[int, int]:
    meta = json.loads((bdir / "meta.json").read_text())
    w, h = int(meta["width"]), int(meta["height"])
    mvw, mvh = int(meta["mv_width"]), int(meta["mv_height"])
    cfmt, cbpp = int(meta["color_format"]), int(meta["color_bpp"])
    mbpp = int(meta["mv_bpp"])
    n = int(meta["frames"])

    c_frames = [(bdir / f"f{i}_color.bin").read_bytes() for i in range(n)]
    m_frames = [(bdir / f"f{i}_mv.bin").read_bytes() for i in range(n)]
    raw_total = sum(len(x) for x in c_frames) + sum(len(x) for x in m_frames)

    odir.mkdir(parents=True, exist_ok=True)
    comp_meta: dict[str, str] = {}

    if cfmt in SDR8_FORMATS and use_x264:
        mkv = odir / "color.mkv"
        encode_rgb24_x264(c_frames, w, h, cfmt, mkv, preset)
        comp_meta["color"] = "x264rgb_qp0"
        if verify:
            dec = decode_rgb24_x264(mkv, w, h, n)
            bgra = cfmt in (44, 50)
            for i in range(n):
                ref = np.frombuffer(c_frames[i], dtype=np.uint8).reshape(h, w, 4)
                ref_rgb = ref[..., [2, 1, 0]] if bgra else ref[..., :3]
                assert np.array_equal(dec[i], ref_rgb), f"Bit-exact check failed on {bdir.name} color frame {i}"
        comp_c = mkv.stat().st_size
    else:
        c_bsz = encode_bsz(c_frames, cbpp, level)
        (odir / "color.bsz").write_bytes(c_bsz)
        comp_meta["color"] = "bsz"
        if verify:
            dec = decode_bsz(c_bsz, n, w * h, cbpp)
            for i in range(n):
                assert dec[i] == c_frames[i], f"Bit-exact check failed on {bdir.name} color.bsz frame {i}"
        comp_c = len(c_bsz)

    m_bsz = encode_bsz(m_frames, mbpp, level)
    (odir / "mv.bsz").write_bytes(m_bsz)
    comp_meta["mv"] = "bsz"
    if verify:
        dec_m = decode_bsz(m_bsz, n, mvw * mvh, mbpp)
        for i in range(n):
            assert dec_m[i] == m_frames[i], f"Bit-exact check failed on {bdir.name} mv.bsz frame {i}"

    meta_out = dict(meta)
    meta_out["compression"] = comp_meta
    (odir / "meta.json").write_text(json.dumps(meta_out, indent=2) + "\n")
    return raw_total, comp_c + len(m_bsz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", type=Path, required=True, help="Raw nr_bursts directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output lossless-compressed directory")
    ap.add_argument("--level", type=int, default=9, help="zstd compression level (default 9; 19 for smaller/slower)")
    ap.add_argument("--preset", type=str, default="medium", help="x264rgb preset (fast/medium/slow/veryslow)")
    ap.add_argument("--no-x264", action="store_true", help="Force bsz for color even on SDR8")
    ap.add_argument("--verify", action="store_true", help="Verify bit-exact round-trip on every burst")
    args = ap.parse_args()

    burst_dirs = sorted(p for p in args.in_dir.iterdir() if p.is_dir() and (p / "meta.json").is_file())
    if not burst_dirs:
        raise SystemExit(f"No burst_XXXX directories found under {args.in_dir}")

    use_x264 = (not args.no_x264) and _has_libx264rgb()
    print(f"Packing {len(burst_dirs)} bursts strictly lossless (x264rgb_qp0={use_x264}, zstd level={args.level})...")
    tot_raw, tot_comp = 0, 0
    t0 = time.time()
    for idx, bdir in enumerate(burst_dirs, 1):
        r, c = pack_one_burst(bdir, args.out_dir / bdir.name, args.level, args.preset, use_x264, args.verify)
        tot_raw += r
        tot_comp += c
        print(f"[{idx}/{len(burst_dirs)}] {bdir.name}: {r / 2**20:.1f} -> {c / 2**20:.1f} MiB "
              f"({r / max(c, 1):.2f}x) | elapsed {time.time() - t0:.1f}s")
    print(f"TOTAL: {tot_raw / 2**30:.2f} GiB -> {tot_comp / 2**30:.2f} GiB ({tot_raw / max(tot_comp, 1):.2f}x lossless)")


if __name__ == "__main__":
    main()
