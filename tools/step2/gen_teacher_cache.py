#!/usr/bin/env python3
"""Offline 4K CC_SILVER_AARDWOLD teacher cache generator (with temporal history recursion).

Reads raw 8-frame bursts captured by Step 1 (nr_burst_capture.hpp), runs 4K CC_SILVER_AARDWOLD
autoregressively with warped previous-frame history in PreBlock channels 7..9, then Lanczos-downsamples:
  - 4K teacher output -> target resolution (e.g. 2560x1600 / 2560x1440 via --target-scale 0.666667)
  - 4K game input     -> student input resolution (e.g. 1920x1200 / 1920x1080 via --input-scale 0.5)
  - 4K motion vectors -> student MV resolution (nearest sampled, scaled by --input-scale)

Usage (on rented cloud GPU, e.g. L40S or RTX PRO 6000):
    PYTHONPATH=/path/to/dlssnr-pytorch python3 gen_teacher_cache.py \
        --teacher-pack /path/to/CC_SILVER_AARDWOLD.bin \
        --bursts-dir /path/to/nr_bursts \
        --out-dir /path/to/teacher_cache \
        --input-scale 0.5 --target-scale 0.6666667
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from nr_io import load_burst, load_nrmodel_as_weights, warp_history


def lanczos_resize(rgb_chw: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
    """High-quality Lanczos resize on [3, H, W] float32 in [0, 1] -> [3, out_h, out_w] float16."""
    if rgb_chw.shape[1] == out_h and rgb_chw.shape[2] == out_w:
        return rgb_chw.to(torch.float16)
    hwc = rgb_chw.clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
    chans = []
    for c in range(3):
        im = Image.fromarray(hwc[..., c], mode="F").resize((out_w, out_h), Image.Resampling.LANCZOS)
        chans.append(np.asarray(im, dtype=np.float32))
    out = np.clip(np.stack(chans, axis=0), 0.0, 1.0)
    return torch.from_numpy(out).to(torch.float16)


def patch_swin_chunked(chunks: int = 4) -> None:
    """Chunk 4K full-res swin_core calls along H (exact 8px window stripes) to cut peak VRAM ~4x.

    At 3840x2400, full-res PreBlock/PostBlock Swin runs 144k windows in one batch (~20+ GiB).
    Splitting along H into 8px-aligned stripes (with an 8px halo when shift_y != 0) is
    mathematically exact and keeps peak VRAM under ~7 GiB on 24 GB L4 / 16 GB T4.
    """
    import dlssnr.layers.pre_post as pre_post_mod
    import dlssnr.layers.swin as swin_mod

    orig_swin_core = swin_mod.swin_core
    if getattr(orig_swin_core, "_nr_chunked", False):
        return

    def chunked_swin_core(params, x: torch.Tensor, shift_x: int, shift_y: int, accumulator: bool = False):
        h, w = x.shape[-2], x.shape[-1]
        if chunks <= 1 or h * w <= 2_500_000 or (h % 8) != 0:
            return orig_swin_core(params, x, shift_x, shift_y, accumulator=accumulator)

        halo = 8 if shift_y != 0 else 0
        rows_per = max(8, ((h // chunks) // 8) * 8)
        wide_parts: list[torch.Tensor] = []
        acc_parts: list[torch.Tensor] = []

        y0 = 0
        while y0 < h:
            y1 = h if (h - y0) <= rows_per + 8 else (y0 + rows_per)
            sy0 = max(0, y0 - halo)
            sy1 = min(h, y1 + halo)
            ct = y0 - sy0
            cb = ct + (y1 - y0)
            res = orig_swin_core(params, x[:, :, sy0:sy1, :].contiguous(), shift_x, shift_y, accumulator=accumulator)
            if isinstance(res, tuple):
                wide_parts.append(res[0][:, :, ct:cb, :])
                acc_parts.append(res[1][:, :, ct:cb, :])
            else:
                wide_parts.append(res[:, :, ct:cb, :])
            del res
            y0 = y1

        if acc_parts:
            return torch.cat(wide_parts, dim=2), torch.cat(acc_parts, dim=2)
        return torch.cat(wide_parts, dim=2)

    chunked_swin_core._nr_chunked = True
    swin_mod.swin_core = chunked_swin_core
    pre_post_mod.swin_core = chunked_swin_core


def patch_preblock_temporal(net) -> None:
    """Enable temporal history injection into PreBlock channels 7..9 (matching temporal_history.glsl)."""
    from dlssnr.layers.pre_post import CONSTANT_FEATURE, _centred_colour

    pre = net.layers[0]
    pre._history_padded = None

    def features_with_history(image: torch.Tensor) -> torch.Tensor:
        _, _, h, w = image.shape
        colour = _centred_colour(image)
        hist = _centred_colour(pre._history_padded) if pre._history_padded is not None else colour
        constants = torch.tensor([CONSTANT_FEATURE], device=image.device)
        conditioning = torch.tensor(pre.controls.conditioning(), device=image.device).to(torch.float16).float()

        def spread(values: torch.Tensor) -> torch.Tensor:
            return values.view(1, -1, 1, 1).expand(1, -1, h, w)

        return torch.cat(
            [pre.noise(h, w, image.device), spread(constants), colour, hist,
             spread(conditioning), spread(torch.zeros(1, device=image.device))],
            dim=1,
        )

    pre.features = features_with_history


def _run_net_streaming(net, padded_in: torch.Tensor, controls) -> torch.Tensor:
    """Execute NRNet layer-by-layer while freeing dead intermediate tensors immediately.

    NRNet.run() retains every layer output in `outputs` until the end of the forward pass,
    which peaks at ~20+ GiB at 4K (3840x2400). Evicting outputs after their last consumer
    cuts peak VRAM to ~6-8 GiB (fits comfortably on 24 GB L4 and 16 GB T4).
    """
    if controls is not None:
        net.layers[0].controls = controls
    n_layers = len(net.plan)
    skip_src = net.skip_source
    last_use = [i + 1 for i in range(n_layers)]
    last_use[-1] = n_layers - 1
    for i, s in enumerate(skip_src):
        if s is not None and i > last_use[s]:
            last_use[s] = i

    outputs: dict[int, object] = {}
    for i, (spec, layer) in enumerate(zip(net.plan, net.layers)):
        skip = skip_src[i]
        skip_val = None if skip is None else outputs[skip]
        prev = outputs[i - 1] if i > 0 else None
        # Free dead references BEFORE executing layer so peak VRAM (especially PostBlock at 4K) is minimized
        if i > 0 and last_use[i - 1] <= i:
            del outputs[i - 1]
        if skip is not None and last_use[skip] <= i and skip in outputs:
            del outputs[skip]
        if i == 2 and 0 in outputs and isinstance(outputs[0], tuple):
            # Drop PreBlock's pooled half-res tensor (only used by layer 1); keep only skip[1] for PostBlock
            outputs[0] = (None, outputs[0][1])

        if spec.kind == "PreBlock":
            out = layer(padded_in)
            net.layers[0]._history_padded = None
        elif spec.kind == "PostBlock":
            p = prev[0] if isinstance(prev, tuple) else prev
            s = skip_val[1] if isinstance(skip_val, tuple) else skip_val
            del prev, skip_val
            if padded_in.device.type == "cuda":
                torch.cuda.empty_cache()
            out = layer(p, s, padded_in)
            del p, s
        elif spec.kind == "SplitFfwdProj":
            out = layer(prev)
            del prev, skip_val
        else:
            p = prev[0] if isinstance(prev, tuple) else prev
            if spec.kind == "DecInputUpsample" and isinstance(skip_val, tuple):
                skip_val = skip_val[0]
            if isinstance(skip_val, tuple):
                try:
                    out = layer(p, skip_val)
                except (TypeError, AttributeError):
                    out = layer(p, skip_val[1])
            else:
                out = layer(p, skip_val)
            del p, prev, skip_val
        outputs[i] = out
        for k in list(outputs.keys()):
            if k < i and last_use[k] <= i:
                del outputs[k]

    final = outputs[n_layers - 1]
    if isinstance(final, tuple):
        final = final[0]
    return final


@torch.no_grad()
def run_teacher_frame(
    net,
    rgb_1chw: torch.Tensor,
    hist_1chw: torch.Tensor | None,
    controls,
    seed: int,
    amp_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Run one frame through NRNet (float32 [1, 3, H, W] in [0, 1]) -> [1, 3, H, W] float32."""
    left, right, top, bottom = net.padding
    padded_in = F.pad(rgb_1chw, (left, right, top, bottom), mode="replicate")
    padded_hist = F.pad(hist_1chw, (left, right, top, bottom), mode="replicate") if hist_1chw is not None else None
    controls.seed = seed
    net.layers[0]._history_padded = padded_hist
    if amp_dtype is not None and rgb_1chw.device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out_padded = _run_net_streaming(net, padded_in, controls)
    else:
        out_padded = _run_net_streaming(net, padded_in, controls)
    return out_padded[:, :, top : top + net.height, left : left + net.width].float().clamp(0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-pack", type=Path, required=True, help="Path to CC_SILVER_AARDWOLD.bin")
    ap.add_argument("--bursts-dir", type=Path, required=True, help="Directory containing burst_XXXX folders (flat or nested)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for .pt teacher cache files")
    ap.add_argument("--input-scale", type=float, default=0.5, help="Student input scale vs captured frame (0.5: 4K->1080p/1200p)")
    ap.add_argument("--target-scale", type=float, default=2.0 / 3.0, help="Target scale vs captured frame (2/3: 4K->1440p/1600p)")
    ap.add_argument("--amp-dtype", choices=["none", "bf16", "fp16"], default="none", help="Optional CUDA autocast dtype for 4K teacher")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    from dlssnr.io import Controls
    from dlssnr.model import NRNet

    args.out_dir.mkdir(parents=True, exist_ok=True)
    burst_dirs = sorted(p.parent for p in args.bursts_dir.rglob("meta.json") if p.is_file())
    if not burst_dirs:
        raise SystemExit(f"No burst_XXXX directories found under {args.bursts_dir}")

    amp_map = {"none": None, "bf16": torch.bfloat16, "fp16": torch.float16}
    amp_dtype = amp_map[args.amp_dtype]
    if amp_dtype == torch.bfloat16 and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        print("Warning: bf16 not supported on this GPU; falling back to fp16")
        amp_dtype = torch.float16

    print(f"Found {len(burst_dirs)} bursts under {args.bursts_dir}")
    print(f"Loading 4K teacher weights from {args.teacher_pack} (amp={args.amp_dtype}) ...")
    patch_swin_chunked(chunks=4)
    weights = load_nrmodel_as_weights(args.teacher_pack, network="ht")
    device = torch.device(args.device)
    active_hw: tuple[int, int] | None = None
    net = None
    controls = Controls()

    t0 = time.time()
    for idx, bdir in enumerate(burst_dirs, 1):
        rel_parts = bdir.relative_to(args.bursts_dir).parts
        stem = "__".join(rel_parts) if rel_parts else bdir.name
        out_file = args.out_dir / f"{stem}.pt"
        if out_file.exists() and not args.overwrite:
            print(f"[{idx}/{len(burst_dirs)}] skip existing {out_file.name}")
            continue

        burst = load_burst(bdir)
        color = burst["color"]  # [T, 3, H, W]
        mv_px = burst["mv_px"]  # [T, 2, H, W]
        resets = burst["reset"]
        T, _, H, W = color.shape

        if active_hw != (W, H):
            if net is not None:
                del net
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            print(f"Building CC_SILVER_AARDWOLD teacher for {W}x{H} on {device} ...")
            net = NRNet(weights, W, H, network="ht").to(device).eval()
            patch_preblock_temporal(net)
            active_hw = (W, H)

        in_h, in_w = int(round(H * args.input_scale)), int(round(W * args.input_scale))
        tg_h, tg_w = int(round(H * args.target_scale)), int(round(W * args.target_scale))
        # Ensure student input dims are even
        in_h, in_w = (in_h // 2) * 2, (in_w // 2) * 2

        in_frames, tg_frames, mv_frames = [], [], []
        prev_out_4k = None

        for t in range(T):
            cur_4k = color[t : t + 1].to(device)
            mv_4k = mv_px[t : t + 1].to(device)
            if prev_out_4k is None or resets[t]:
                hist_4k = None
            else:
                hist_4k = warp_history(prev_out_4k.to(device), mv_4k)

            # Downsample input & MV now, then free mv_4k / prev_out_4k from GPU before 4K teacher runs
            in_frames.append(lanczos_resize(cur_4k[0], in_h, in_w))
            mv_small = F.interpolate(mv_4k, size=(in_h, in_w), mode="nearest")[0]
            mv_small[0] *= float(in_w) / float(W)
            mv_small[1] *= float(in_h) / float(H)
            mv_frames.append(mv_small.cpu().to(torch.float16))
            del mv_4k, mv_small

            # Frame-varying seed matching temporal mode
            out_4k = run_teacher_frame(net, cur_4k, hist_4k, controls, seed=t, amp_dtype=amp_dtype)
            del cur_4k, hist_4k
            prev_out_4k = out_4k.cpu()
            tg_frames.append(lanczos_resize(out_4k[0], tg_h, tg_w))
            del out_4k

        tmp_file = out_file.with_suffix(".pt.tmp")
        torch.save(
            {
                "input": torch.stack(in_frames, dim=0),   # [T, 3, in_h, in_w] fp16
                "target": torch.stack(tg_frames, dim=0),  # [T, 3, tg_h, tg_w] fp16
                "mv_px": torch.stack(mv_frames, dim=0),   # [T, 2, in_h, in_w] fp16
                "reset": resets,
                "src_hw": (H, W),
            },
            tmp_file,
        )
        os.replace(tmp_file, out_file)
        dt = time.time() - t0
        print(f"[{idx}/{len(burst_dirs)}] {out_file.name}: {T}x ({in_w}x{in_h} -> {tg_w}x{tg_h}) | elapsed {dt:.1f}s")


if __name__ == "__main__":
    main()
