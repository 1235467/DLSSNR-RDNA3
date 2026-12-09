#!/usr/bin/env python3
"""Run full-resolution single-image inference with the trained 43-layer Student (E4M3)
and optionally compare side-by-side against the 4K CC_SILVER_AARDWOLD teacher.

Usage (on Colab):
    PYTHONPATH=/content/dlssnr-pytorch python3 tools/step2/infer_image.py \
        --image /content/test.jpg \
        --init-pack /content/drive/MyDrive/dlssnr_step2/models/CC_SMALL_FP8_EXPERIMENTAL.bin \
        --ckpt /content/drive/MyDrive/dlssnr_step2/runs/student43/student_final.pt \
        --teacher-pack /content/drive/MyDrive/dlssnr_step2/models/CC_SILVER_AARDWOLD.bin \
        --out-dir /content/drive/MyDrive/dlssnr_step2/runs/student43/infer_test
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from nr_io import load_nrmodel_as_weights
from student_model import StudentNRNet

os.environ.setdefault("DLSS5_TRITON", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
torch._dynamo.config.disable = True


def load_image_tensor(path: Path, max_w: int = 0) -> torch.Tensor:
    im = Image.open(path).convert("RGB")
    if max_w > 0 and im.width > max_w:
        new_h = max(64, int(round(im.height * (max_w / im.width))))
        im = im.resize((max_w, new_h), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


def save_tensor_png(t: torch.Tensor, path: Path) -> None:
    arr = t[0].detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8)).save(path)


def pad_to_64(x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    _, _, h, w = x.shape
    ph = ((h + 63) // 64) * 64
    pw = ((w + 63) // 64) * 64
    if ph == h and pw == w:
        return x, h, w
    return F.pad(x, (0, pw - w, 0, ph - h), mode="reflect"), h, w


def load_student_any_res(init_pack: Path, ckpt_path: Path, pw: int, ph: int, device: torch.device) -> StudentNRNet:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    kept_blocks = ckpt.get("kept_blocks", None)
    mlp_ratio2_max_c = int(ckpt.get("mlp_ratio2_max_c", 256))
    model = StudentNRNet(
        init_pack,
        crop_w=pw,
        crop_h=ph,
        grad_checkpoint=False,
        kept_blocks=set(kept_blocks) if kept_blocks is not None else None,
        mlp_ratio2_max_c=mlp_ratio2_max_c,
    ).to(device)
    sd = ckpt["state_dict"]
    model_sd = model.state_dict()
    filtered = {}
    skipped = []
    for k, v in sd.items():
        if k in model_sd and model_sd[k].shape != v.shape:
            skipped.append((k, tuple(v.shape), tuple(model_sd[k].shape)))
            continue
        filtered[k] = v
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    if skipped:
        print(f"Skipped resolution-dependent buffers: {skipped}")
    if unexpected:
        print(f"[WARN] Unexpected keys: {unexpected[:5]}")
    non_skipped_missing = [k for k in missing if all(k != s[0] for s in skipped)]
    if non_skipped_missing:
        raise RuntimeError(f"Missing trained weights: {non_skipped_missing[:5]}")
    model.eval()
    return model


@torch.no_grad()
def run_baseline_small_single(init_pack: Path, img_pad: torch.Tensor, device: torch.device, iters: int) -> torch.Tensor:
    """Run unpruned 76-layer CC_SMALL_FP8 / CC_SMALL_FP8_EXPERIMENTAL with proper NR_FIXP+NR_VOMERGE support."""
    from dlssnr.io import Controls
    import dlssnr.layers.pre_post as pre_post_mod
    import dlssnr.layers.swin as swin_mod
    from dlssnr.model import NRNet
    from dlssnr.quant import q8
    from gen_teacher_cache import _run_net_streaming, patch_preblock_temporal

    _, _, ph, pw = img_pad.shape
    weights = load_nrmodel_as_weights(init_pack, network="small")
    net = NRNet(weights, pw, ph, network="small").to(device).eval()
    patch_preblock_temporal(net)

    # Detect decoder C=32 NR_FIXP+NR_VOMERGE blocks (row sums of exp_bias[0] ~ 1.0 instead of ~64)
    fixp_param_ids: set[int] = set()
    for spec, layer in zip(net.plan, net.layers):
        if hasattr(layer, "params") and layer.params.channels == 32 and layer.params.heads == 1:
            row_sum = float(layer.params.exp_bias[0].float().sum(dim=-1).mean().item())
            if 0.1 < row_sum < 2.5:
                fixp_param_ids.add(id(layer.params))
    if fixp_param_ids:
        print(f"Baseline 76L: detected {len(fixp_param_ids)} NR_FIXP+NR_VOMERGE C=32 layers")

    orig_swin_core = swin_mod.swin_core
    orig_swin_block = swin_mod.swin_block
    orig_pre_post_swin = pre_post_mod.swin_core
    pre_param_id = id(net.layers[0].params)

    def patched_swin_core(params, x: torch.Tensor, shift_x: int, shift_y: int,
                          x_wide: torch.Tensor | None = None, accumulator: bool = False):
        # CC_SMALL_FP8_EXPERIMENTAL uses ReLU (NR_SACT=1) on all Swin blocks except PreBlock,
        # and NR_FIXP + NR_VOMERGE on decoder C=32 blocks (28, 29, 30).
        is_fixp = id(params) in fixp_param_ids
        is_pre = id(params) == pre_param_id
        if is_pre and not is_fixp:
            return orig_swin_block(params, x, shift_x, shift_y, x_wide=x_wide, accumulator=accumulator)
        _, C, H, W = x.shape
        heads = params.heads
        tokens, grid = swin_mod._to_windows(x, shift_y, shift_x)
        res_tokens = swin_mod._to_windows(x_wide, shift_y, shift_x)[0] if (x_wide is not None and x_wide is not x) else tokens
        qx = q8(tokens)
        pre_act = torch.matmul(qx, q8(params.expand).t())
        h = swin_mod.activation(pre_act) if is_pre else F.relu(pre_act)
        qh = q8(h)
        if heads > 1:
            hd = C // heads
            hg = params.expand.shape[0] // heads
            mid_out = torch.einsum("nthk,hdk->nthd", qh.view(-1, swin_mod.TOKENS, heads, hg),
                                   q8(params.mid).view(heads, hd, hg)).reshape(-1, swin_mod.TOKENS, C)
            mlp_out = torch.matmul(q8(mid_out), q8(params.contract).t())
        else:
            mlp_out = torch.matmul(qh, q8(params.contract).t())
        y = res_tokens * params.mlp_scale.view(1, 1, C) + mlp_out
        qy = q8(y)
        if is_fixp:
            p_mat = q8(params.exp_bias[0])
            w_vo = q8(params.qkv[64:96])
            ctx = torch.matmul(p_mat.unsqueeze(0), torch.matmul(qy, w_vo.t()))
            out_acc = y * params.attn_scale.view(1, 1, C) + ctx
        else:
            qkv = torch.matmul(qy, q8(params.qkv).t()).view(-1, swin_mod.TOKENS, heads, 3, swin_mod.HEAD_DIM)
            Q, K, V = qkv[:, :, :, 0, :], qkv[:, :, :, 1, :], qkv[:, :, :, 2, :]
            Qf = Q.float()
            Kf = K.float()
            Qf = q8(Qf / torch.sqrt((Qf * Qf).sum(dim=-1, keepdim=True).clamp_min(swin_mod.NORM_FLOOR)) * params.head_scale.float().view(1, 1, heads, 1))
            Kf = q8(Kf / torch.sqrt((Kf * Kf).sum(dim=-1, keepdim=True).clamp_min(swin_mod.NORM_FLOOR)))
            logits = torch.einsum("nqhd,nkhd->nhqk", Qf, Kf)
            ramp = (logits * swin_mod.EXP_SLOPE + params.exp_bias.float().unsqueeze(0)).clamp(swin_mod.EXP_LOW, swin_mod.EXP_HIGH)
            prob_w = torch.exp2(32.0 * (ramp - 1.0) - 15.0)
            prob = q8(prob_w / prob_w.sum(dim=-1, keepdim=True).clamp_min(swin_mod.SUM_FLOOR)).to(V.dtype)
            ctx = torch.einsum("nhqk,nkhd->nqhd", prob, q8(V)).reshape(-1, swin_mod.TOKENS, C)
            out_acc = y * params.attn_scale.view(1, 1, C) + torch.matmul(q8(ctx), q8(params.out_proj).t())
        out_map = swin_mod._from_windows(out_acc, grid, H, W)
        return (out_map, out_map) if accumulator else out_map

    swin_mod.swin_core = patched_swin_core
    swin_mod.swin_block = patched_swin_core
    pre_post_mod.swin_core = patched_swin_core
    controls = Controls()
    prev = None
    out = None
    try:
        for t in range(iters):
            controls.seed = t
            net.layers[0]._history_padded = prev
            with torch.amp.autocast("cuda", dtype=torch.bfloat16) if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.no_grad():
                out = _run_net_streaming(net, img_pad, controls)
            prev = out.clamp(0.0, 1.0)
    finally:
        swin_mod.swin_core = orig_swin_core
        swin_mod.swin_block = orig_swin_block
        pre_post_mod.swin_core = orig_pre_post_swin
        net.layers[0]._history_padded = None
    del net, weights
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out.float().clamp(0.0, 1.0)


@torch.no_grad()
def run_teacher_single(teacher_pack: Path, img_pad: torch.Tensor, device: torch.device, iters: int) -> torch.Tensor:
    from dlssnr.io import Controls
    from dlssnr.model import NRNet
    from gen_teacher_cache import _run_net_streaming, patch_preblock_temporal, patch_swin_chunked

    _, _, ph, pw = img_pad.shape
    weights = load_nrmodel_as_weights(teacher_pack, network="ht")
    net = NRNet(weights, pw, ph, network="ht").to(device).eval()
    patch_preblock_temporal(net)
    patch_swin_chunked(chunks=4)
    controls = Controls()

    prev = None
    out = None
    for t in range(iters):
        controls.seed = t
        net.layers[0]._history_padded = prev
        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad():
            out = _run_net_streaming(net, img_pad, controls)
        prev = out.clamp(0.0, 1.0)
    net.layers[0]._history_padded = None
    del net, weights
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out.float().clamp(0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, required=True, help="Input PNG/JPG image")
    ap.add_argument("--init-pack", type=Path, required=True, help="CC_SMALL_FP8_EXPERIMENTAL.bin")
    ap.add_argument("--ckpt", type=Path, required=True, help="Trained student_final.pt")
    ap.add_argument("--teacher-pack", type=Path, default=None, help="Optional CC_SILVER_AARDWOLD.bin for comparison")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-width", type=int, default=1920, help="Resize input if wider than this (0 = keep native)")
    ap.add_argument("--iters", type=int, default=3, help="Static temporal warm-up frames (1 = single-frame reset)")
    ap.add_argument("--fp32", action="store_true", help="Disable E4M3 quantization (default: E4M3 QAT active)")
    ap.add_argument("--skip-baseline", action="store_true", help="Skip unpruned 76-layer Small baseline")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    img = load_image_tensor(args.image, max_w=args.max_width).to(device)
    img_pad, orig_h, orig_w = pad_to_64(img)
    _, _, ph, pw = img_pad.shape
    print(f"Input: {args.image.name} -> {orig_w}x{orig_h} (padded {pw}x{ph}), iters={args.iters}")

    stem = args.image.stem
    save_tensor_png(img, args.out_dir / f"{stem}_input.png")
    panels = [img]
    labels = ["Input"]

    # 1. Run unpruned 76-layer Small baseline (with NR_FIXP+NR_VOMERGE support)
    out_base = None
    if not args.skip_baseline:
        tb = time.time()
        out_base = run_baseline_small_single(args.init_pack, img_pad, device, args.iters)
        out_base = out_base[:, :, :orig_h, :orig_w].clamp(0.0, 1.0)
        delta_b = (out_base - img).abs().mean().item()
        print(f"Baseline 76L done in {time.time() - tb:.2f}s | mean|delta|={delta_b:.5f}")
        save_tensor_png(out_base, args.out_dir / f"{stem}_baseline76.png")
        panels.append(out_base)
        labels.append("Baseline76")

    # 2. Run Student 43L (E4M3)
    t0 = time.time()
    student = load_student_any_res(args.init_pack, args.ckpt, pw, ph, device)
    student.qat = not args.fp32
    prev = None
    with torch.no_grad():
        for t in range(args.iters):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad():
                out_stu = student(img_pad, history=prev, seed=t).float()
            prev = out_stu
    out_stu = out_stu[:, :, :orig_h, :orig_w].clamp(0.0, 1.0)
    delta_s = (out_stu - img).abs().mean().item()
    print(f"Student 43L ({'FP32' if args.fp32 else 'E4M3'}) done in {time.time() - t0:.2f}s | mean|delta|={delta_s:.5f}")
    save_tensor_png(out_stu, args.out_dir / f"{stem}_student43.png")
    panels.append(out_stu)
    labels.append("Student43")

    del student
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Optionally run 4K Teacher
    if args.teacher_pack is not None:
        t1 = time.time()
        out_tea = run_teacher_single(args.teacher_pack, img_pad, device, args.iters)
        out_tea = out_tea[:, :, :orig_h, :orig_w].clamp(0.0, 1.0)
        delta_t = (out_tea - img).abs().mean().item()
        print(f"Teacher 70L done in {time.time() - t1:.2f}s | mean|delta|={delta_t:.5f}")
        save_tensor_png(out_tea, args.out_dir / f"{stem}_teacher.png")
        panels.append(out_tea)
        labels.append("Teacher")

        def _psnr(a: torch.Tensor, b: torch.Tensor) -> float:
            mse = F.mse_loss(a.float(), b.float()).item()
            return 10.0 * np.log10(1.0 / max(mse, 1e-10))

        print(f"PSNR vs Teacher | Input={_psnr(img, out_tea):.2f} dB", end="")
        if out_base is not None:
            print(f" | Baseline76={_psnr(out_base, out_tea):.2f} dB", end="")
        print(f" | Student43={_psnr(out_stu, out_tea):.2f} dB")

    # 3. Save full side-by-side strip + 512x512 center detail crop strip
    def make_strip(tensors: list[torch.Tensor]) -> Image.Image:
        imgs = [
            (t[0].detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)
            for t in tensors
        ]
        sep = np.full((imgs[0].shape[0], 4, 3), 255, dtype=np.uint8)
        parts = []
        for i, im in enumerate(imgs):
            if i > 0:
                parts.append(sep)
            parts.append(im)
        return Image.fromarray(np.concatenate(parts, axis=1))

    make_strip(panels).save(args.out_dir / f"{stem}_compare_full.png")

    # Save center-upper crop (usually face/subject) at 1:1 pixels
    ch, cw = min(768, orig_h), min(768, orig_w)
    cy = max(0, (orig_h - ch) // 3)
    cx = max(0, (orig_w - cw) // 2)
    crops = [p[:, :, cy : cy + ch, cx : cx + cw] for p in panels]
    make_strip(crops).save(args.out_dir / f"{stem}_compare_crop.png")

    print(f"Saved ({' | '.join(labels)}) outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
