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
from collections import OrderedDict
import contextlib
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from nr_io import warp_history
from student_model import StudentNRNet


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    diff = pred.float() - target.float()
    return torch.sqrt(diff * diff + eps * eps).mean()


def ssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Fast differentiable 11x11 box-approximated SSIM loss (1 - SSIM) in fp32."""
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


class BurstPool:
    """Teacher cache loader with optional bounded LRU RAM cache (for low-RAM Colab/cloud instances)."""

    def __init__(self, paths: list[Path], max_ram: int = 0):
        self.paths = list(paths)
        self.max_ram = max(0, int(max_ram))
        self._cache: OrderedDict[int, dict] = OrderedDict()
        if self.max_ram == 0:
            for idx, p in enumerate(self.paths):
                self._cache[idx] = torch.load(p, map_location="cpu", weights_only=False)

    def __len__(self) -> int:
        return len(self.paths)

    def get(self, idx: int) -> dict:
        if idx in self._cache:
            if self.max_ram > 0:
                self._cache.move_to_end(idx)
            return self._cache[idx]
        data = torch.load(self.paths[idx], map_location="cpu", weights_only=False)
        self._cache[idx] = data
        if self.max_ram > 0:
            while len(self._cache) > self.max_ram:
                self._cache.popitem(last=False)
        return data

    def sample(self) -> dict:
        return self.get(random.randrange(len(self.paths)))


def atomic_torch_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def eval_val_psnr(model: StudentNRNet, val_pool: BurstPool, crop: int, device: torch.device, amp_dtype: torch.dtype | None) -> float:
    model.eval()
    psnrs = []
    for idx in range(len(val_pool)):
        b = val_pool.get(idx)
        T, _, in_h, in_w = b["input"].shape
        y = ((max(0, in_h - crop) // 2) // 8) * 8
        x = ((max(0, in_w - crop) // 2) // 8) * 8
        prev_pred = None
        for t in range(min(T, 4)):
            inp, mv, tgt = slice_pair(b, t, y, x, crop, device)
            hist = None if (prev_pred is None or b["reset"][t]) else warp_history(prev_pred, mv)
            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    pred_in = model(inp, history=hist, seed=t)
            else:
                pred_in = model(inp, history=hist, seed=t)
            pred_tg = match_to_target(pred_in.float(), tgt)
            if t == min(T, 4) - 1:
                psnrs.append(psnr_db(pred_tg, tgt))
            prev_pred = pred_in.float()
    return sum(psnrs) / max(1, len(psnrs))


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
    ap.add_argument("--save-latest-every", type=int, default=500, help="Overwrite latest.pt every N steps for fast disconnect recovery")
    ap.add_argument("--resume", type=str, default="", help="Checkpoint path to resume from, or 'auto' for out_dir/latest.pt")
    ap.add_argument("--max-ram-bursts", type=int, default=0, help="Max bursts cached in CPU RAM (0 = preload all; e.g. 16 for 12GB Colab)")
    ap.add_argument("--amp-dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto", help="Mixed precision dtype (auto: bf16 if supported else fp16)")
    ap.add_argument("--use-lpips", action="store_true", help="Enable LPIPS perceptual loss (requires pip install lpips)")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    assert args.crop % 64 == 0, "--crop must be a multiple of 64"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    if args.amp_dtype == "fp32" or device.type != "cuda":
        amp_dtype = None
    elif args.amp_dtype == "bf16":
        amp_dtype = torch.bfloat16
    elif args.amp_dtype == "fp16":
        amp_dtype = torch.float16
    else:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    use_scaler = (amp_dtype == torch.float16) and (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    cache_files = sorted(args.cache_dir.glob("*.pt"))
    if not cache_files:
        raise SystemExit(f"No .pt teacher cache files in {args.cache_dir}")
    # Stratified 10% validation split across sorted filenames (so multi-game caches are evenly represented)
    val_files = [p for i, p in enumerate(cache_files) if len(cache_files) >= 10 and (i % 10 == 9)] or cache_files[-1:]
    val_set = set(val_files)
    train_files = [p for p in cache_files if p not in val_set] or cache_files
    print(
        f"Found {len(cache_files)} teacher bursts ({len(train_files)} train, {len(val_files)} val). "
        f"RAM cache={'all' if args.max_ram_bursts == 0 else args.max_ram_bursts}, amp={amp_dtype}"
    )
    train_pool = BurstPool(train_files, max_ram=args.max_ram_bursts)
    val_pool = BurstPool(val_files, max_ram=args.max_ram_bursts)

    model = StudentNRNet(args.init_pack, crop_w=args.crop, crop_h=args.crop, grad_checkpoint=True).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Initialized 43-layer Student: {n_params / 1e6:.2f}M trainable parameters")

    lpips_fn = None
    if args.use_lpips:
        import lpips

        # Fix classic LPIPS backward NaN: put eps INSIDE sqrt so zero ReLU activations don't produce 0 * inf = NaN
        def _safe_normalize_tensor(in_feat: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
            f = in_feat.float()
            norm_factor = torch.sqrt(torch.sum(f * f, dim=1, keepdim=True) + eps)
            return (f / norm_factor).to(in_feat.dtype)

        lpips.normalize_tensor = _safe_normalize_tensor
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

    start_step = 0
    resume_path: Path | None = None
    if args.resume == "auto":
        cand = args.out_dir / "latest.pt"
        if cand.is_file():
            resume_path = cand
    elif args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise SystemExit(f"Resume checkpoint not found: {resume_path}")

    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        if "optimizer" in ckpt:
            opt.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            sched.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt and use_scaler:
            scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt.get("step", 0))
        print(f"Resumed from {resume_path} at step {start_step}/{args.total_steps} (lr={sched.get_last_lr()[0]:.2e})")

    def make_ckpt(step_num: int, stage_num: int) -> dict:
        payload = {
            "step": step_num,
            "stage": stage_num,
            "state_dict": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
        }
        if use_scaler:
            payload["scaler"] = scaler.state_dict()
        return payload

    t0 = time.time()
    running_loss, running_psnr, running_gnorm, running_count = 0.0, 0.0, 0.0, 0
    nan_skips = 0

    for step in range(start_step + 1, args.total_steps + 1):
        stage = 1 if step <= stage1_end else (2 if step <= stage2_end else 3)
        model.qat = (stage == 3)
        model.train()
        opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        step_psnr = 0.0
        valid_micro = 0

        for _ in range(args.grad_accum):
            b = train_pool.sample()
            T, _, in_h, in_w = b["input"].shape
            y, x = sample_crop_coords(in_h, in_w, args.crop)

            amp_ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if (amp_dtype is not None and device.type == "cuda")
                else contextlib.nullcontext()
            )
            if stage == 1:
                t = random.randint(0, T - 1)
                inp, mv, tgt = slice_pair(b, t, y, x, args.crop, device)
                if t > 0 and not b["reset"][t] and random.random() > 0.1:
                    _, _, prev_tgt = slice_pair(b, t - 1, y, x, args.crop, device)
                    prev_in_res = F.interpolate(prev_tgt, size=(args.crop, args.crop), mode="area")
                    hist = warp_history(prev_in_res, mv)
                else:
                    hist = None
                with amp_ctx:
                    pred_in = model(inp, history=hist, seed=t)
                pred_tg = match_to_target(pred_in.float(), tgt)
                loss = charbonnier_loss(pred_tg, tgt) + 0.15 * ssim_loss(pred_tg, tgt)
                if lpips_fn is not None:
                    loss = loss + 0.05 * lpips_fn(pred_tg * 2 - 1, tgt * 2 - 1).mean()
                cur_psnr = psnr_db(pred_tg, tgt)
            else:
                k = min(args.bptt_frames, T)
                t_start = random.randint(0, T - k)
                prev_pred = None
                prev_tgt_in = None
                loss = torch.zeros((), device=device)
                for dt in range(k):
                    t = t_start + dt
                    inp, mv, tgt = slice_pair(b, t, y, x, args.crop, device)
                    mv_use = mv + torch.randn_like(mv) * 0.25 if random.random() < 0.2 else mv
                    do_reset = b["reset"][t] or (dt > 0 and random.random() < 0.05)
                    hist = None if (prev_pred is None or do_reset) else warp_history(prev_pred, mv_use)
                    with amp_ctx:
                        pred_in = model(inp, history=hist, seed=t)
                    pred_in_f = pred_in.float()
                    pred_tg = match_to_target(pred_in_f, tgt)

                    l_spatial = charbonnier_loss(pred_tg, tgt) + 0.15 * ssim_loss(pred_tg, tgt)
                    if lpips_fn is not None and dt == k - 1:
                        l_spatial = l_spatial + 0.05 * lpips_fn(pred_tg * 2 - 1, tgt * 2 - 1).mean()

                    tgt_in_res = F.interpolate(tgt, size=(args.crop, args.crop), mode="area")
                    l_temp = torch.zeros((), device=device)
                    if prev_pred is not None and not do_reset:
                        w_pred = warp_history(prev_pred.detach(), mv)
                        w_tgt = warp_history(prev_tgt_in, mv)
                        l_temp = 0.25 * F.l1_loss(pred_in_f - w_pred, tgt_in_res - w_tgt)

                    loss = loss + (l_spatial + l_temp) / k
                    prev_pred = pred_in_f
                    prev_tgt_in = tgt_in_res
                cur_psnr = psnr_db(pred_tg, tgt)

            if not torch.isfinite(loss):
                nan_skips += 1
                if nan_skips <= 10:
                    print(f"[WARN] step {step}: non-finite loss ({loss.item()}), skipping micro-batch")
                continue

            scaler.scale(loss / args.grad_accum).backward()
            step_loss += loss.item()
            step_psnr += cur_psnr
            valid_micro += 1

        if valid_micro == 0:
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue

        step_loss /= valid_micro
        step_psnr /= valid_micro

        scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(grad_norm):
            scaler.step(opt)
            scaler.update()
            running_loss += step_loss
            running_psnr += step_psnr
            running_gnorm += float(grad_norm)
            running_count += 1
        else:
            nan_skips += 1
            if nan_skips <= 10:
                bad = [
                    n for n, p in model.named_parameters()
                    if p.grad is not None and not torch.isfinite(p.grad).all()
                ][:5]
                print(f"[WARN] step {step}: non-finite grad_norm ({grad_norm}), skipping step! bad params: {bad}")
            opt.zero_grad(set_to_none=True)
            if use_scaler:
                scaler.update()
        sched.step()

        if step % 50 == 0 or step in (start_step + 1, start_step + 10):
            n_log = max(1, running_count)
            dt = time.time() - t0
            print(
                f"step {step:6d}/{args.total_steps} [S{stage}{' QAT' if model.qat else ''}] "
                f"lr={sched.get_last_lr()[0]:.2e} loss={running_loss / n_log:.5f} "
                f"psnr={running_psnr / n_log:.2f} dB gnorm={running_gnorm / n_log:.2f} "
                f"skips={nan_skips} ({dt:.0f}s)"
            )
            running_loss, running_psnr, running_gnorm, running_count = 0.0, 0.0, 0.0, 0

        if args.save_latest_every > 0 and (step % args.save_latest_every == 0):
            atomic_torch_save(make_ckpt(step, stage), args.out_dir / "latest.pt")

        if step % args.save_every == 0 or step == args.total_steps:
            val_psnr = eval_val_psnr(model, val_pool, args.crop, device, amp_dtype)
            ckpt_payload = make_ckpt(step, stage)
            ckpt_path = args.out_dir / f"student_step{step:06d}.pt"
            atomic_torch_save(ckpt_payload, ckpt_path)
            atomic_torch_save(ckpt_payload, args.out_dir / "latest.pt")
            print(f"Saved checkpoint: {ckpt_path} | val_psnr={val_psnr:.2f} dB")

    final_path = args.out_dir / "student_final.pt"
    atomic_torch_save(make_ckpt(args.total_steps, 3), final_path)
    print(f"Training complete! Final checkpoint: {final_path}")


if __name__ == "__main__":
    main()
