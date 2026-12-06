#!/usr/bin/env python3
"""3-stage full-network-unfrozen distillation for the locked 43-layer Student.

Stage 1 (Spatial, 60% steps): single-frame + teacher-forced history on random 512x512 crops
        (upscaled 1.333x bicubic to match the 75% model_scale runtime upscale against 2K teacher target).
        Loss = Charbonnier + 0.15 * (1 - SSIM) + 0.05 * LPIPS (if lpips installed).
Stage 2 (Temporal BPTT, 25% steps): 4-frame autoregressive unroll with warp_history + temporal
        warp consistency loss + 5% random reset / MV jitter.
Stage 3 (STE E4M3 QAT, 15% steps): enables exact q8_ste() on all weights & activation boundaries.

Usage (on rented L40S / RTX PRO 6000):
    PYTHONPATH=/path/to/dlssnr-pytorch python3 train_distill.py \
        --init-pack /path/to/CC_SMALL_FP8_EXPERIMENTAL.bin \
        --cache-dir /path/to/teacher_cache \
        --out-dir /path/to/runs/student43 \
        --total-steps 20000 --crop 512
"""
from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from nr_io import warp_history
from student_model import StudentNRNet


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    diff = pred - target
    return torch.sqrt(diff * diff + eps * eps).mean()


def ssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Fast differentiable 11x11 box-approximated SSIM loss (1 - SSIM)."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_x = F.avg_pool2d(pred, 11, 1, 5)
    mu_y = F.avg_pool2d(target, 11, 1, 5)
    sigma_x = F.avg_pool2d(pred * pred, 11, 1, 5) - mu_x * mu_x
    sigma_y = F.avg_pool2d(target * target, 11, 1, 5) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(pred * target, 11, 1, 5) - mu_x * mu_y
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return 1.0 - (num / den.clamp_min(1e-6)).mean()


def psnr_db(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = F.mse_loss(pred.float(), target.float()).item()
    return 10.0 * math.log10(1.0 / max(mse, 1e-10))


def sample_crop_coords(in_h: int, in_w: int, crop: int) -> tuple[int, int]:
    y = random.randint(0, max(0, in_h - crop))
    x = random.randint(0, max(0, in_w - crop))
    # Align to 8px window grid
    return (y // 8) * 8, (x // 8) * 8


def slice_pair(cache: dict, t: int, y: int, x: int, crop: int, device: torch.device):
    """Extract aligned student crop [1,3,crop,crop], MV crop [1,2,crop,crop], and scaled target crop."""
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
    """Bicubic-upscale student output to match 2K target crop (simulating 75% model_scale runtime)."""
    if pred_in.shape[-2:] == tgt.shape[-2:]:
        return pred_in
    return F.interpolate(pred_in, size=tgt.shape[-2:], mode="bicubic", align_corners=False).clamp(0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-pack", type=Path, required=True, help="CC_SMALL_FP8_EXPERIMENTAL.bin")
    ap.add_argument("--cache-dir", type=Path, required=True, help="Directory of .pt files from gen_teacher_cache.py")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--total-steps", type=int, default=20000)
    ap.add_argument("--crop", type=int, default=512, help="Student training crop size (multiple of 64)")
    ap.add_argument("--bptt-frames", type=int, default=4, help="Unrolled frames in Stage 2/3")
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--use-lpips", action="store_true", help="Enable LPIPS perceptual loss (requires pip install lpips)")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    assert args.crop % 64 == 0, "--crop must be a multiple of 64"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    cache_files = sorted(args.cache_dir.glob("*.pt"))
    if not cache_files:
        raise SystemExit(f"No .pt teacher cache files in {args.cache_dir}")
    print(f"Found {len(cache_files)} teacher bursts. Preloading metadata...")
    # Keep a small LRU or preload all bursts in RAM if host RAM allows (~5-15 GB for 200 bursts)
    bursts = [torch.load(p, map_location="cpu", weights_only=False) for p in cache_files]
    val_bursts = bursts[-max(1, len(bursts) // 10) :]
    train_bursts = bursts[: -len(val_bursts)] or bursts

    model = StudentNRNet(args.init_pack, crop_w=args.crop, crop_h=args.crop, grad_checkpoint=True).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Initialized 43-layer Student: {n_params / 1e6:.2f}M trainable parameters")

    lpips_fn = None
    if args.use_lpips:
        import lpips
        lpips_fn = lpips.LPIPS(net="vgg").to(device).eval()
        for p in lpips_fn.parameters():
            p.requires_grad_(False)

    stage1_end = int(args.total_steps * 0.60)
    stage2_end = int(args.total_steps * 0.85)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)

    def lr_lambda(step: int) -> float:
        if step < 300:
            return float(step + 1) / 300.0
        if step < stage2_end:
            prog = (step - 300) / max(1, stage2_end - 300)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        # Stage 3 QAT: low LR cosine 0.1x -> 0.01x
        prog = (step - stage2_end) / max(1, args.total_steps - stage2_end)
        return 0.01 + 0.09 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    t0 = time.time()
    running_loss, running_psnr = 0.0, 0.0

    for step in range(1, args.total_steps + 1):
        stage = 1 if step <= stage1_end else (2 if step <= stage2_end else 3)
        model.qat = (stage == 3)
        model.train()
        opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        step_psnr = 0.0

        for _ in range(args.grad_accum):
            b = random.choice(train_bursts)
            T, _, in_h, in_w = b["input"].shape
            y, x = sample_crop_coords(in_h, in_w, args.crop)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if stage == 1:
                    t = random.randint(0, T - 1)
                    inp, mv, tgt = slice_pair(b, t, y, x, args.crop, device)
                    if t > 0 and not b["reset"][t] and random.random() > 0.1:
                        # Teacher-forced history (downsampled teacher prev output -> student res)
                        _, _, prev_tgt = slice_pair(b, t - 1, y, x, args.crop, device)
                        prev_in_res = F.interpolate(prev_tgt, size=(args.crop, args.crop), mode="area")
                        hist = warp_history(prev_in_res, mv)
                    else:
                        hist = None
                    pred_in = model(inp, history=hist, seed=t)
                    pred_tg = match_to_target(pred_in, tgt)
                    loss = charbonnier_loss(pred_tg, tgt) + 0.15 * ssim_loss(pred_tg, tgt)
                    if lpips_fn is not None:
                        loss = loss + 0.05 * lpips_fn(pred_tg * 2 - 1, tgt * 2 - 1).mean()
                    cur_psnr = psnr_db(pred_tg, tgt)
                else:
                    # Stage 2 & 3: 4-frame autoregressive temporal BPTT
                    k = min(args.bptt_frames, T)
                    t_start = random.randint(0, T - k)
                    prev_pred = None
                    prev_tgt_in = None
                    loss = torch.zeros((), device=device)
                    for dt in range(k):
                        t = t_start + dt
                        inp, mv, tgt = slice_pair(b, t, y, x, args.crop, device)
                        # Mild MV jitter for occlusion robustness
                        if random.random() < 0.2:
                            mv_use = mv + torch.randn_like(mv) * 0.25
                        else:
                            mv_use = mv
                        do_reset = b["reset"][t] or (dt > 0 and random.random() < 0.05)
                        hist = None if (prev_pred is None or do_reset) else warp_history(prev_pred, mv_use)
                        pred_in = model(inp, history=hist, seed=t)
                        pred_tg = match_to_target(pred_in, tgt)

                        l_spatial = charbonnier_loss(pred_tg, tgt) + 0.15 * ssim_loss(pred_tg, tgt)
                        if lpips_fn is not None and dt == k - 1:
                            l_spatial = l_spatial + 0.05 * lpips_fn(pred_tg * 2 - 1, tgt * 2 - 1).mean()

                        tgt_in_res = F.interpolate(tgt, size=(args.crop, args.crop), mode="area")
                        l_temp = torch.zeros((), device=device)
                        if prev_pred is not None and not do_reset:
                            w_pred = warp_history(prev_pred.detach(), mv)
                            w_tgt = warp_history(prev_tgt_in, mv)
                            l_temp = 0.25 * F.l1_loss(pred_in - w_pred, tgt_in_res - w_tgt)

                        loss = loss + (l_spatial + l_temp) / k
                        prev_pred = pred_in
                        prev_tgt_in = tgt_in_res
                    cur_psnr = psnr_db(pred_tg, tgt)

            (loss / args.grad_accum).backward()
            step_loss += loss.item() / args.grad_accum
            step_psnr += cur_psnr / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        running_loss += step_loss
        running_psnr += step_psnr

        if step % 50 == 0 or step == 1:
            n_log = 1 if step == 1 else 50
            dt = time.time() - t0
            print(
                f"step {step:6d}/{args.total_steps} [S{stage}{' QAT' if model.qat else ''}] "
                f"lr={sched.get_last_lr()[0]:.2e} loss={running_loss / n_log:.5f} "
                f"psnr={running_psnr / n_log:.2f} dB ({dt:.0f}s)"
            )
            running_loss, running_psnr = 0.0, 0.0

        if step % args.save_every == 0 or step == args.total_steps:
            ckpt_path = args.out_dir / f"student_step{step:06d}.pt"
            torch.save({"step": step, "stage": stage, "state_dict": model.state_dict()}, ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")

    final_path = args.out_dir / "student_final.pt"
    torch.save({"step": args.total_steps, "stage": 3, "state_dict": model.state_dict()}, final_path)
    print(f"Training complete! Final checkpoint: {final_path}")


if __name__ == "__main__":
    main()
