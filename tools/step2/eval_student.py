#!/usr/bin/env python3
"""Evaluate trained 43-layer Student vs Input, Oracle ceiling, and Baseline 76-layer Small.

Evaluates on the exact same 10% stratified validation split as train_distill.py
(center crop, 4-frame autoregressive unroll) and reports PSNR & SSIM per burst and overall.
Optionally saves side-by-side PNG strips: [Input | Baseline 76L | Student 43L (E4M3) | 4K Teacher].

Usage:
    PYTHONPATH=/content/dlssnr-pytorch python3 tools/step2/eval_student.py \
        --init-pack /content/drive/MyDrive/dlssnr_step2/models/CC_SMALL_FP8_EXPERIMENTAL.bin \
        --ckpt /content/drive/MyDrive/dlssnr_step2/runs/student43/student_final.pt \
        --cache-dir /content/teacher_cache \
        --save-pngs /content/drive/MyDrive/dlssnr_step2/runs/student43/eval_pngs
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from nr_io import load_nrmodel_as_weights, warp_history
from student_model import StudentNRNet

os.environ.setdefault("DLSS5_TRITON", "0")
torch._dynamo.config.disable = True


def psnr_db(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = F.mse_loss(pred.float(), target.float()).item()
    return 10.0 * math.log10(1.0 / max(mse, 1e-10))


def ssim_val(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = pred.float()
    target = target.float()
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_x = F.avg_pool2d(pred, 11, 1, 5)
    mu_y = F.avg_pool2d(target, 11, 1, 5)
    sigma_x = (F.avg_pool2d(pred * pred, 11, 1, 5) - mu_x * mu_x).clamp_min(0.0)
    sigma_y = (F.avg_pool2d(target * target, 11, 1, 5) - mu_y * mu_y).clamp_min(0.0)
    sigma_xy = F.avg_pool2d(pred * target, 11, 1, 5) - mu_x * mu_y
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return float((num / den.clamp_min(1e-6)).mean().item())


def slice_pair(cache: dict, t: int, y: int, x: int, crop: int, device: torch.device):
    inp = cache["input"][t : t + 1, :, y : y + crop, x : x + crop].to(device, dtype=torch.float32)
    mv = cache["mv_px"][t : t + 1, :, y : y + crop, x : x + crop].to(device, dtype=torch.float32)
    in_h, in_w = cache["input"].shape[-2:]
    tg_h, tg_w = cache["target"].shape[-2:]
    sy, sx = tg_h / in_h, tg_w / in_w
    ty, tx = int(round(y * sy)), int(round(x * sx))
    th, tw = int(round(crop * sy)), int(round(crop * sx))
    ty = min(ty, tg_h - th)
    tx = min(tx, tg_w - tw)
    tgt = cache["target"][t : t + 1, :, ty : ty + th, tx : tx + tw].to(device, dtype=torch.float32)
    return inp, mv, tgt


def match_to_target(pred_in: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    if pred_in.shape[-2:] == tgt.shape[-2:]:
        return pred_in.clamp(0.0, 1.0)
    return F.interpolate(pred_in, size=tgt.shape[-2:], mode="bicubic", align_corners=False).clamp(0.0, 1.0)


def patch_preblock_temporal(net) -> None:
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


@torch.no_grad()
def run_baseline_small(net, controls, b: dict, y: int, x: int, crop: int, device: torch.device, frames: int):
    T = b["input"].shape[0]
    n = min(T, frames)
    prev_pred = None
    pred_tg = None
    tgt = None
    for t in range(n):
        inp, mv, tgt = slice_pair(b, t, y, x, crop, device)
        hist = None if (prev_pred is None or b["reset"][t]) else warp_history(prev_pred, mv)
        net.layers[0]._history_padded = hist
        controls.seed = t
        outputs = net.run(inp, controls=controls, capture=False)
        out = outputs[len(net.plan) - 1]
        if isinstance(out, tuple):
            out = out[0]
        pred_in = out.float().clamp(0.0, 1.0)
        pred_tg = match_to_target(pred_in, tgt)
        prev_pred = pred_in
    net.layers[0]._history_padded = None
    return pred_tg, tgt


@torch.no_grad()
def run_student(model: StudentNRNet, b: dict, y: int, x: int, crop: int, device: torch.device, frames: int, qat: bool):
    model.eval()
    model.qat = qat
    T = b["input"].shape[0]
    n = min(T, frames)
    prev_pred = None
    pred_tg = None
    tgt = None
    for t in range(n):
        inp, mv, tgt = slice_pair(b, t, y, x, crop, device)
        hist = None if (prev_pred is None or b["reset"][t]) else warp_history(prev_pred, mv)
        pred_in = model(inp, history=hist, seed=t).float()
        pred_tg = match_to_target(pred_in, tgt)
        prev_pred = pred_in
    return pred_tg, tgt


def tensor_to_u8(t: torch.Tensor) -> np.ndarray:
    arr = t[0].detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (arr * 255.0 + 0.5).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-pack", type=Path, required=True, help="CC_SMALL_FP8_EXPERIMENTAL.bin")
    ap.add_argument("--ckpt", type=Path, required=True, help="Trained student checkpoint (.pt)")
    ap.add_argument("--cache-dir", type=Path, required=True, help="Teacher cache directory (.pt files)")
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--skip-baseline", action="store_true", help="Skip unpruned 76-layer baseline")
    ap.add_argument("--save-pngs", type=Path, default=None, help="Optional dir to save comparison strips")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device)
    cache_files = sorted(args.cache_dir.glob("*.pt"))
    if not cache_files:
        raise SystemExit(f"No .pt teacher cache files in {args.cache_dir}")
    val_files = [p for i, p in enumerate(cache_files) if len(cache_files) >= 10 and (i % 10 == 9)] or cache_files[-1:]
    print(f"Evaluating on {len(val_files)} held-out validation bursts (crop={args.crop}, frames={args.frames})...")

    # Load Student
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    kept_blocks = ckpt.get("kept_blocks", None)
    mlp_ratio2_max_c = int(ckpt.get("mlp_ratio2_max_c", 256))
    student = StudentNRNet(
        args.init_pack,
        crop_w=args.crop,
        crop_h=args.crop,
        grad_checkpoint=False,
        kept_blocks=set(kept_blocks) if kept_blocks is not None else None,
        mlp_ratio2_max_c=mlp_ratio2_max_c,
    ).to(device)
    model_sd = student.state_dict()
    filtered = {k: v for k, v in ckpt["state_dict"].items() if k in model_sd and model_sd[k].shape == v.shape}
    student.load_state_dict(filtered, strict=False)
    student.eval()
    print(f"Loaded Student checkpoint: {args.ckpt} (step={ckpt.get('step', '?')}, stage={ckpt.get('stage', '?')})")

    # Load Baseline 76L Small
    baseline = None
    controls = None
    if not args.skip_baseline:
        from dlssnr.io import Controls
        from dlssnr.model import NRNet

        w_small = load_nrmodel_as_weights(args.init_pack, network="small")
        baseline = NRNet(w_small, args.crop, args.crop, network="small").to(device).eval()
        patch_preblock_temporal(baseline)
        controls = Controls()
        print("Loaded Baseline 76-layer CC_SMALL_FP8_EXPERIMENTAL")

    if args.save_pngs is not None:
        args.save_pngs.mkdir(parents=True, exist_ok=True)

    methods = ["Input (Bicubic)", "Oracle (512->683)"]
    if baseline is not None:
        methods.append("Baseline 76L")
    methods.extend(["Student 43L FP32", "Student 43L E4M3"])

    scores: dict[str, list[tuple[float, float]]] = {m: [] for m in methods}

    print()
    header = f"{'Burst':<40} | {'Input':>8} | {'Oracle':>8}"
    if baseline is not None:
        header += f" | {'Base76L':>8}"
    header += f" | {'Stu FP32':>8} | {'Stu E4M3':>8}"
    print(header)
    print("-" * len(header))

    for p in val_files:
        b = torch.load(p, map_location="cpu", weights_only=False)
        T, _, in_h, in_w = b["input"].shape
        y = ((max(0, in_h - args.crop) // 2) // 8) * 8
        x = ((max(0, in_w - args.crop) // 2) // 8) * 8
        t_last = min(T, args.frames) - 1

        inp_last, _, tgt = slice_pair(b, t_last, y, x, args.crop, device)
        inp_up = match_to_target(inp_last, tgt)
        oracle_in = F.interpolate(tgt, size=(args.crop, args.crop), mode="area")
        oracle_up = match_to_target(oracle_in, tgt)

        row_vals = {}
        row_vals["Input (Bicubic)"] = (psnr_db(inp_up, tgt), ssim_val(inp_up, tgt))
        row_vals["Oracle (512->683)"] = (psnr_db(oracle_up, tgt), ssim_val(oracle_up, tgt))

        base_up = None
        if baseline is not None:
            base_up, _ = run_baseline_small(baseline, controls, b, y, x, args.crop, device, args.frames)
            row_vals["Baseline 76L"] = (psnr_db(base_up, tgt), ssim_val(base_up, tgt))

        stu_fp32, _ = run_student(student, b, y, x, args.crop, device, args.frames, qat=False)
        row_vals["Student 43L FP32"] = (psnr_db(stu_fp32, tgt), ssim_val(stu_fp32, tgt))

        stu_e4m3, _ = run_student(student, b, y, x, args.crop, device, args.frames, qat=True)
        row_vals["Student 43L E4M3"] = (psnr_db(stu_e4m3, tgt), ssim_val(stu_e4m3, tgt))

        for m in methods:
            scores[m].append(row_vals[m])

        line = f"{p.stem[:40]:<40} | {row_vals['Input (Bicubic)'][0]:>7.2f} | {row_vals['Oracle (512->683)'][0]:>7.2f}"
        if baseline is not None:
            line += f" | {row_vals['Baseline 76L'][0]:>7.2f}"
        line += f" | {row_vals['Student 43L FP32'][0]:>7.2f} | {row_vals['Student 43L E4M3'][0]:>7.2f}"
        print(line)

        if args.save_pngs is not None:
            panels = [tensor_to_u8(inp_up)]
            if base_up is not None:
                panels.append(tensor_to_u8(base_up))
            panels.append(tensor_to_u8(stu_e4m3))
            panels.append(tensor_to_u8(tgt))
            sep = np.full((panels[0].shape[0], 2, 3), 255, dtype=np.uint8)
            strip_parts = []
            for idx, pan in enumerate(panels):
                if idx > 0:
                    strip_parts.append(sep)
                strip_parts.append(pan)
            strip = np.concatenate(strip_parts, axis=1)
            Image.fromarray(strip).save(args.save_pngs / f"{p.stem}_strip.png")

    print("\n=== Summary (Mean over Validation Bursts) ===")
    print(f"{'Method':<22} | {'PSNR (dB)':>10} | {'SSIM':>8}")
    print("-" * 46)
    for m in methods:
        avg_p = sum(v[0] for v in scores[m]) / len(scores[m])
        avg_s = sum(v[1] for v in scores[m]) / len(scores[m])
        print(f"{m:<22} | {avg_p:>10.2f} | {avg_s:>8.4f}")
    if args.save_pngs is not None:
        print(f"\nSaved side-by-side strips [Input | Baseline 76L | Student 43L E4M3 | 4K Teacher] to {args.save_pngs}")


if __name__ == "__main__":
    main()
