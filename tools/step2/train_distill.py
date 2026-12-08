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

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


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


def get_full_frame_pair(
    cache: dict, t: int, out_h: int, out_w: int, device: torch.device, hflip: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full-frame resize of input, scaled pixel MV, and SAME-RES teacher target [1,C,out_h,out_w]."""
    inp = cache["input"][t : t + 1].to(device, dtype=torch.float32)
    mv = cache["mv_px"][t : t + 1].to(device, dtype=torch.float32)
    tgt = cache["target"][t : t + 1].to(device, dtype=torch.float32)

    in_h, in_w = inp.shape[-2:]
    if (in_h, in_w) != (out_h, out_w):
        inp = F.interpolate(inp, size=(out_h, out_w), mode="area")
        mv = F.interpolate(mv, size=(out_h, out_w), mode="bilinear", align_corners=False)
        mv = torch.stack([mv[:, 0] * (out_w / in_w), mv[:, 1] * (out_h / in_h)], dim=1)
    if tgt.shape[-2:] != (out_h, out_w):
        tgt = F.interpolate(tgt, size=(out_h, out_w), mode="area")

    if hflip:
        inp = inp.flip(-1)
        tgt = tgt.flip(-1)
        mv = mv.flip(-1).clone()
        mv[:, 0] = -mv[:, 0]
    return inp, mv, tgt


def slice_pair(cache: dict, t: int, y: int, x: int, crop: int, device: torch.device):
    """Extract aligned student crop [1,3,crop,crop], MV crop [1,2,crop,crop], and same-res target crop."""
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
    if tgt.shape[-2:] != (crop, crop):
        tgt = F.interpolate(tgt, size=(crop, crop), mode="area")
    return inp, mv, tgt


def lpips_crop_loss(lpips_fn, pred: torch.Tensor, tgt: torch.Tensor, max_side: int = 512) -> torch.Tensor:
    """Compute LPIPS on a random aligned crop (<= 512x512) to keep full-frame VRAM low."""
    _, _, h, w = pred.shape
    ch, cw = min(h, max_side), min(w, max_side)
    y = random.randint(0, h - ch) if h > ch else 0
    x = random.randint(0, w - cw) if w > cw else 0
    p = pred[:, :, y : y + ch, x : x + cw] * 2.0 - 1.0
    g = tgt[:, :, y : y + ch, x : x + cw] * 2.0 - 1.0
    return lpips_fn(p, g).mean()


class BurstPool:
    """Teacher cache loader with optional bounded LRU RAM cache and |delta|-weighted sampling."""

    def __init__(self, paths: list[Path], max_ram: int = 0, delta_weighted: bool = False):
        self.paths = list(paths)
        self.max_ram = max(0, int(max_ram))
        self._cache: OrderedDict[int, dict] = OrderedDict()
        self.weights: list[float] | None = None

        deltas: list[float] = []
        if self.max_ram == 0 or delta_weighted:
            for idx, p in enumerate(self.paths):
                data = torch.load(p, map_location="cpu", weights_only=False)
                if delta_weighted:
                    inp0 = data["input"][0:1].float()
                    tgt0 = data["target"][0:1].float()
                    if tgt0.shape[-2:] != inp0.shape[-2:]:
                        tgt0 = F.interpolate(tgt0, size=inp0.shape[-2:], mode="area")
                    deltas.append(float((tgt0 - inp0).abs().mean().item()))
                if self.max_ram == 0:
                    self._cache[idx] = data
        if delta_weighted and deltas:
            self.weights = [max(d, 0.002) ** 0.75 for d in deltas]
            print(
                f"Burst |delta| weighting active: min={min(deltas):.5f}, "
                f"median={sorted(deltas)[len(deltas)//2]:.5f}, max={max(deltas):.5f}"
            )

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
        if self.weights is not None:
            idx = random.choices(range(len(self.paths)), weights=self.weights, k=1)[0]
        else:
            idx = random.randrange(len(self.paths))
        return self.get(idx)


def atomic_torch_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def eval_val_metrics(
    model: StudentNRNet,
    val_pool: BurstPool,
    full_frame: bool,
    train_h: int,
    train_w: int,
    crop: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[float, float, float]:
    """Return (val_psnr, val_input_psnr, val_delta_ratio) on held-out bursts."""
    model.eval()
    psnrs, in_psnrs, ratios = [], [], []
    for idx in range(len(val_pool)):
        b = val_pool.get(idx)
        T, _, in_h, in_w = b["input"].shape
        y = ((max(0, in_h - crop) // 2) // 8) * 8
        x = ((max(0, in_w - crop) // 2) // 8) * 8
        prev_pred = None
        for t in range(min(T, 4)):
            if full_frame:
                inp, mv, tgt = get_full_frame_pair(b, t, train_h, train_w, device, hflip=False)
            else:
                inp, mv, tgt = slice_pair(b, t, y, x, crop, device)
            hist = None if (prev_pred is None or b["reset"][t]) else warp_history(prev_pred, mv)
            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    pred_in = model(inp, history=hist, seed=t)
            else:
                pred_in = model(inp, history=hist, seed=t)
            pred_f = pred_in.float()
            if t == min(T, 4) - 1:
                psnrs.append(psnr_db(pred_f, tgt))
                in_psnrs.append(psnr_db(inp, tgt))
                pd = float((pred_f - inp).abs().mean().item())
                td = max(float((tgt - inp).abs().mean().item()), 1e-6)
                ratios.append(pd / td)
            prev_pred = pred_f
    n = max(1, len(psnrs))
    return sum(psnrs) / n, sum(in_psnrs) / n, sum(ratios) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-pack", type=Path, required=True, help="CC_SMALL_FP8_EXPERIMENTAL.bin")
    ap.add_argument("--cache-dir", type=Path, required=True, help="Directory of .pt files from gen_teacher_cache.py")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--total-steps", type=int, default=8000)
    ap.add_argument("--mode", choices=["full", "crop"], default="full", help="full: full-frame resize (recommended for ViT global relighting); crop: local crop")
    ap.add_argument("--train-w", type=int, default=1280, help="Full-frame training width (multiple of 64)")
    ap.add_argument("--train-h", type=int, default=768, help="Full-frame training height (multiple of 64)")
    ap.add_argument("--crop", type=int, default=512, help="Local crop size when --mode crop (multiple of 64)")
    ap.add_argument("--delta-weight", type=float, default=3.0, help="Explicit residual Charbonnier(pred-inp, tgt-inp) weight")
    ap.add_argument("--no-delta-sampling", action="store_true", help="Disable |delta|-weighted burst sampling")
    ap.add_argument("--bptt-frames", type=int, default=4, help="Unrolled frames in Stage 2/3")
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--save-latest-every", type=int, default=250, help="Overwrite latest.pt every N steps for fast disconnect recovery")
    ap.add_argument("--resume", type=str, default="", help="Checkpoint path to resume from, or 'auto' for out_dir/latest.pt")
    ap.add_argument("--max-ram-bursts", type=int, default=0, help="Max bursts cached in CPU RAM (0 = preload all; e.g. 16 for 12GB Colab)")
    ap.add_argument("--amp-dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto", help="Mixed precision dtype (auto: bf16 if supported else fp16)")
    ap.add_argument("--use-lpips", action="store_true", help="Enable LPIPS perceptual loss (requires pip install lpips)")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    full_frame = (args.mode == "full")
    net_w = args.train_w if full_frame else args.crop
    net_h = args.train_h if full_frame else args.crop
    assert net_w % 64 == 0 and net_h % 64 == 0, "Training width and height must be multiples of 64"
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
        f"mode={args.mode} ({net_w}x{net_h}), delta_w={args.delta_weight}, "
        f"RAM cache={'all' if args.max_ram_bursts == 0 else args.max_ram_bursts}, amp={amp_dtype}"
    )
    train_pool = BurstPool(train_files, max_ram=args.max_ram_bursts, delta_weighted=not args.no_delta_sampling)
    val_pool = BurstPool(val_files, max_ram=args.max_ram_bursts, delta_weighted=False)

    model = StudentNRNet(args.init_pack, crop_w=net_w, crop_h=net_h, grad_checkpoint=True).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Initialized 43-layer Student ({net_w}x{net_h}): {n_params / 1e6:.2f}M trainable parameters")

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
    running_loss, running_psnr, running_gain, running_dratio, running_gnorm, running_count = 0.0, 0.0, 0.0, 0.0, 0.0, 0
    nan_skips = 0

    for step in range(start_step + 1, args.total_steps + 1):
        stage = 1 if step <= stage1_end else (2 if step <= stage2_end else 3)
        model.qat = (stage == 3)
        model.train()
        opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        step_psnr = 0.0
        step_gain = 0.0
        step_dratio = 0.0
        valid_micro = 0

        for _ in range(args.grad_accum):
            b = train_pool.sample()
            T, _, in_h, in_w = b["input"].shape
            hflip = full_frame and (random.random() < 0.5)
            y, x = (0, 0) if full_frame else sample_crop_coords(in_h, in_w, args.crop)

            def _fetch(frame_idx: int):
                if full_frame:
                    return get_full_frame_pair(b, frame_idx, net_h, net_w, device, hflip=hflip)
                return slice_pair(b, frame_idx, y, x, args.crop, device)

            amp_ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if (amp_dtype is not None and device.type == "cuda")
                else contextlib.nullcontext()
            )
            if stage == 1:
                t = random.randint(0, T - 1)
                inp, mv, tgt = _fetch(t)
                if t > 0 and not b["reset"][t] and random.random() > 0.1:
                    _, _, prev_tgt = _fetch(t - 1)
                    hist = warp_history(prev_tgt, mv)
                else:
                    hist = None
                with amp_ctx:
                    pred_in = model(inp, history=hist, seed=t)
                pred_f = pred_in.float()
                loss = charbonnier_loss(pred_f, tgt) + 0.15 * ssim_loss(pred_f, tgt)
                if args.delta_weight > 0.0:
                    loss = loss + args.delta_weight * charbonnier_loss(pred_f - inp, tgt - inp, eps=1e-4)
                if lpips_fn is not None:
                    loss = loss + 0.05 * lpips_crop_loss(lpips_fn, pred_f, tgt)
                cur_psnr = psnr_db(pred_f, tgt)
                cur_gain = cur_psnr - psnr_db(inp, tgt)
                pd = float((pred_f - inp).abs().mean().item())
                td = max(float((tgt - inp).abs().mean().item()), 1e-6)
                cur_dratio = pd / td
            else:
                k = min(args.bptt_frames, T)
                t_start = random.randint(0, T - k)
                prev_pred = None
                prev_tgt = None
                loss = torch.zeros((), device=device)
                for dt in range(k):
                    t = t_start + dt
                    inp, mv, tgt = _fetch(t)
                    mv_use = mv + torch.randn_like(mv) * 0.25 if random.random() < 0.2 else mv
                    do_reset = b["reset"][t] or (dt > 0 and random.random() < 0.05)
                    hist = None if (prev_pred is None or do_reset) else warp_history(prev_pred, mv_use)
                    with amp_ctx:
                        pred_in = model(inp, history=hist, seed=t)
                    pred_f = pred_in.float()

                    l_spatial = charbonnier_loss(pred_f, tgt) + 0.15 * ssim_loss(pred_f, tgt)
                    if args.delta_weight > 0.0:
                        l_spatial = l_spatial + args.delta_weight * charbonnier_loss(pred_f - inp, tgt - inp, eps=1e-4)
                    if lpips_fn is not None and dt == k - 1:
                        l_spatial = l_spatial + 0.05 * lpips_crop_loss(lpips_fn, pred_f, tgt)

                    l_temp = torch.zeros((), device=device)
                    if prev_pred is not None and not do_reset:
                        w_pred = warp_history(prev_pred.detach(), mv)
                        w_tgt = warp_history(prev_tgt, mv)
                        l_temp = 0.25 * F.l1_loss(pred_f - w_pred, tgt - w_tgt)

                    loss = loss + (l_spatial + l_temp) / k
                    prev_pred = pred_f
                    prev_tgt = tgt
                cur_psnr = psnr_db(pred_f, tgt)
                cur_gain = cur_psnr - psnr_db(inp, tgt)
                pd = float((pred_f - inp).abs().mean().item())
                td = max(float((tgt - inp).abs().mean().item()), 1e-6)
                cur_dratio = pd / td

            if not torch.isfinite(loss):
                nan_skips += 1
                if nan_skips <= 10:
                    print(f"[WARN] step {step}: non-finite loss ({loss.item()}), skipping micro-batch")
                continue

            scaler.scale(loss / args.grad_accum).backward()
            step_loss += loss.item()
            step_psnr += cur_psnr
            step_gain += cur_gain
            step_dratio += cur_dratio
            valid_micro += 1

        if valid_micro == 0:
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue

        step_loss /= valid_micro
        step_psnr /= valid_micro
        step_gain /= valid_micro
        step_dratio /= valid_micro

        scaler.unscale_(opt)
        if step == start_step + 1:
            n_req = sum(1 for p in model.parameters() if p.requires_grad)
            n_got = sum(1 for p in model.parameters() if p.requires_grad and p.grad is not None and float(p.grad.abs().sum().item()) > 0.0)
            vit_got = sum(
                1 for spec, layer in zip(model.plan, model.layers)
                if spec.block in (11, 12, 13)
                and any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in layer.parameters() if p.requires_grad)
            )
            vit_tot = sum(1 for spec in model.plan if spec.block in (11, 12, 13))
            print(f"[Grad-Flow Check] trainable tensors with non-zero grad: {n_got}/{n_req} | ViT layers with grad: {vit_got}/{vit_tot}")
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        spike_skip = (step > 300) and torch.isfinite(grad_norm) and (float(grad_norm) > 25.0)
        if torch.isfinite(grad_norm) and not spike_skip:
            scaler.step(opt)
            scaler.update()
            running_loss += step_loss
            running_psnr += step_psnr
            running_gain += step_gain
            running_dratio += step_dratio
            running_gnorm += float(grad_norm)
            running_count += 1
        else:
            nan_skips += 1
            if nan_skips <= 20:
                if spike_skip:
                    print(f"[WARN] step {step}: grad_norm spike ({float(grad_norm):.1f} > 25.0), skipping step to protect weights")
                else:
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
                f"psnr={running_psnr / n_log:.2f} dB (gain={running_gain / n_log:+.2f}) "
                f"d_ratio={running_dratio / n_log:.2f} gnorm={running_gnorm / n_log:.2f} "
                f"skips={nan_skips} ({dt:.0f}s)"
            )
            running_loss, running_psnr, running_gain, running_dratio, running_gnorm, running_count = 0.0, 0.0, 0.0, 0.0, 0.0, 0

        if args.save_latest_every > 0 and (step % args.save_latest_every == 0):
            atomic_torch_save(make_ckpt(step, stage), args.out_dir / "latest.pt")

        if step % args.save_every == 0 or step == args.total_steps:
            val_psnr, val_in_psnr, val_dratio = eval_val_metrics(
                model, val_pool, full_frame, net_h, net_w, args.crop, device, amp_dtype
            )
            ckpt_payload = make_ckpt(step, stage)
            ckpt_path = args.out_dir / f"student_step{step:06d}.pt"
            atomic_torch_save(ckpt_payload, ckpt_path)
            atomic_torch_save(ckpt_payload, args.out_dir / "latest.pt")
            print(
                f"Saved checkpoint: {ckpt_path} | val_psnr={val_psnr:.2f} dB "
                f"(in={val_in_psnr:.2f}, gain={val_psnr - val_in_psnr:+.2f} dB, d_ratio={val_dratio:.2f})"
            )

    final_path = args.out_dir / "student_final.pt"
    atomic_torch_save(make_ckpt(args.total_steps, 3), final_path)
    print(f"Training complete! Final checkpoint: {final_path}")


if __name__ == "__main__":
    main()
