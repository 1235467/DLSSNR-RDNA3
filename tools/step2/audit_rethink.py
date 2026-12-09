#!/usr/bin/env python3
"""15-second zero-training audit on T4/L4 (<0.01 CU):
1. Inspects dlssnr-pytorch vit.py / split_swin.py / decoder.py for bit-shift autograd breaks & tuple skip order.
2. Lists the exact 11 trainable tensors that received zero gradient in StudentNRNet.
3. Runs a factor-by-factor forward ablation on the test image against Baseline76 (41.37 dB) / Teacher:
   - Full 76L Baseline
   - Only Encoder C=32 FIXP+VOMERGE (blocks 0,1,2)
   - Only Swin MLP 4C->2C
   - Only Drop b09 & b20 (keep all 8 ViT)
   - Drop b09/b20 + Keep 3 ViT [11,12,13] vs [11,15,18] vs 4 ViT [11,13,16,18] vs 5 ViT [11,13,15,17,18]
"""
from __future__ import annotations

import argparse
import dataclasses
import inspect
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from nr_io import load_nrmodel_as_weights
import student_model as sm

os.environ.setdefault("DLSS5_TRITON", "0")
torch._dynamo.config.disable = True


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = F.mse_loss(a.float(), b.float()).item()
    return 10.0 * np.log10(1.0 / max(mse, 1e-10))


def load_img(path: Path, max_w: int = 1280) -> tuple[torch.Tensor, int, int]:
    im = Image.open(path).convert("RGB")
    if max_w > 0 and im.width > max_w:
        im = im.resize((max_w, max(64, int(round(im.height * max_w / im.width)))), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    _, _, h, w = t.shape
    ph, pw = ((h + 63) // 64) * 64, ((w + 63) // 64) * 64
    return F.pad(t, (0, pw - w, 0, ph - h), mode="reflect"), h, w


@torch.no_grad()
def run_custom_variant(
    weights,
    img_pad: torch.Tensor,
    orig_h: int,
    orig_w: int,
    kept_blocks: set[int],
    mlp_ratio2: bool,
    enc_c32_fixp: bool,
    dec_skip_idx: int = 1,
) -> torch.Tensor:
    from dlssnr.model import NRNet
    import dlssnr.layers.pre_post as pre_post_mod
    import dlssnr.layers.swin as swin_mod
    from dlssnr.quant import q8

    _, _, ph, pw = img_pad.shape
    device = img_pad.device
    full = NRNet(weights, pw, ph, network="small").to(device).eval()

    kept_specs, kept_layers = [], []
    sorted_vit = sorted(b for b in kept_blocks if 11 <= b <= 18)
    prev_vit_map = {}
    for idx_v, b in enumerate(sorted_vit):
        prev_vit_map[b] = 10 if idx_v == 0 else sorted_vit[idx_v - 1]

    for spec, layer in zip(full.plan, full.layers):
        if spec.block in kept_blocks:
            kept_specs.append(spec)
            kept_layers.append(layer)

    reindexed = []
    for new_idx, (spec, layer) in enumerate(zip(kept_specs, kept_layers)):
        upd = {"index": new_idx}
        if spec.kind == "DecInputUpsample":
            upd["skip_block"] = 10
        new_s = dataclasses.replace(spec, **upd)
        reindexed.append(new_s)
        if hasattr(layer, "spec"):
            layer.spec = new_s

    index = {(s.block, s.layer): s.index for s in reindexed}
    skip_sources = []
    for s in reindexed:
        src = None
        if s.kind in ("SplitProj", "SplitProjPool", "SplitFinalHead"):
            src = index[s.block, 1 if s.kind != "SplitFinalHead" else 3]
        elif s.kind == "VitFfnContract":
            src = index[prev_vit_map[s.block], 4]
        elif s.kind == "VitProjection":
            src = index[s.block, 1]
        elif s.skip_block >= 0:
            src = index[s.skip_block, 3 if s.kind == "DecInputUpsample" else 0]
        skip_sources.append(src)

    fixp_blocks = {0, 1, 2, 28, 29, 30} if enc_c32_fixp else {28, 29, 30}
    pre_param_id = id(kept_layers[0].params)
    for spec, layer in zip(reindexed, kept_layers):
        if hasattr(layer, "params"):
            if mlp_ratio2:
                sm._prune_swin_mlp_ratio2(layer.params)
            if spec.block in fixp_blocks:
                sm._init_c32_fixp_vomerge(layer.params, spec.block)

    orig_swin_core = swin_mod.swin_core
    orig_swin_block = swin_mod.swin_block
    orig_pp_swin = pre_post_mod.swin_core

    def custom_swin(params, x, shift_x, shift_y, x_wide=None, accumulator=False):
        is_pre = (id(params) == pre_param_id) and not enc_c32_fixp and not mlp_ratio2
        if is_pre:
            return orig_swin_block(params, x, shift_x, shift_y, x_wide=x_wide, accumulator=accumulator)
        return sm._student_swin_core(params, x, shift_x, shift_y, x_wide=x_wide, qat=True, accumulator=accumulator)

    swin_mod.swin_core = custom_swin
    swin_mod.swin_block = custom_swin
    pre_post_mod.swin_core = custom_swin
    try:
        outs = {}
        for spec, layer in zip(reindexed, kept_layers):
            i = spec.index
            sk = skip_sources[i]
            sv = None if sk is None else outs[sk]
            pv = outs[i - 1] if i > 0 else None
            if isinstance(pv, tuple) and spec.kind != "SplitFfwdProj":
                pv = pv[0]
            if spec.kind == "PreBlock":
                out = layer(img_pad)
            elif spec.kind == "PostBlock":
                out = layer(pv, sv, img_pad)
            elif spec.kind == "SplitFfwdProj":
                out = layer(pv)
            else:
                if spec.kind == "DecInputUpsample" and isinstance(sv, tuple):
                    sv = sv[dec_skip_idx]
                out = layer(pv, sv)
            outs[i] = out
        res = outs[len(reindexed) - 1]
        if isinstance(res, tuple):
            res = res[0]
        return res[:, :, :orig_h, :orig_w].float().clamp(0.0, 1.0)
    finally:
        swin_mod.swin_core = orig_swin_core
        swin_mod.swin_block = orig_swin_block
        pre_post_mod.swin_core = orig_pp_swin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-pack", type=Path, required=True)
    ap.add_argument("--image", type=Path, required=True)
    args = ap.parse_args()

    # 1. Source inspection of dlssnr-pytorch
    import dlssnr.layers.decoder as dec_mod
    import dlssnr.layers.split_swin as ss_mod
    import dlssnr.layers.vit as vit_mod

    print("=== 1. Inspecting DecInputUpsample & SplitProjPool ===")
    print(inspect.getsource(dec_mod))
    for name in ("SplitProjPool", "SplitQKVAttn"):
        if hasattr(ss_mod, name):
            print(f"--- split_swin.{name} ---")
            print(inspect.getsource(getattr(ss_mod, name)))

    print("=== 2. Checking vit.py / split_swin.py for int16 bit-shift softmax ===")
    for mname, mod in [("vit.py", vit_mod), ("split_swin.py", ss_mod)]:
        src = inspect.getsource(mod)
        hits = [line for line in src.splitlines() if "int16" in line or "0x3FF" in line or "<< 5" in line or "softmax" in line.lower() or "exp" in line.lower()]
        print(f"--- {mname} hits ---")
        for h in hits[:25]:
            print("  ", h)

    # 2. Exact zero-grad parameter check on StudentNRNet
    print("\n=== 3. Checking which trainable tensors get 0 grad in StudentNRNet ===")
    stu = sm.StudentNRNet(args.init_pack, 512, 512, grad_checkpoint=False).cuda().train()
    x = torch.rand(1, 3, 512, 512, device="cuda") * 0.8 + 0.1
    y = stu(x)
    (y - x).abs().mean().backward()
    zero_params = [n for n, p in stu.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().sum().item()) == 0.0)]
    print(f"Zero-grad trainable params ({len(zero_params)}):")
    for zp in zero_params:
        print("  ", zp)
    del stu
    torch.cuda.empty_cache()

    # 3. Factor-by-factor ablation on test image against Full 76L Baseline
    print("\n=== 4. Zero-Training Ablation on Test Image (vs Full 76L Baseline) ===")
    img_pad, oh, ow = load_img(args.image, max_w=1280)
    img_pad = img_pad.cuda()
    img_crop = img_pad[:, :, :oh, :ow]
    weights = load_nrmodel_as_weights(args.init_pack, network="small")

    all_blocks = set(range(31))
    no_b9_b20 = all_blocks - {9, 20}

    # Test both dec_skip_idx=1 and dec_skip_idx=0 on Full 76L first!
    base_sk0 = run_custom_variant(weights, img_pad, oh, ow, all_blocks, False, False, dec_skip_idx=0)
    base_sk1 = run_custom_variant(weights, img_pad, oh, ow, all_blocks, False, False, dec_skip_idx=1)
    print(f"Full76 dec_skip[0] mean|delta|={(base_sk0 - img_crop).abs().mean().item():.5f}")
    print(f"Full76 dec_skip[1] mean|delta|={(base_sk1 - img_crop).abs().mean().item():.5f}")
    print(f"Diff between dec_skip[0] and dec_skip[1]: {(base_sk0 - base_sk1).abs().max().item():.6f}")
    ref = base_sk0  # reference Full76

    print(f"\n{'Variant':<38} | {'PSNR vs Base76':>14} | {'mean|delta|':>11}")
    print("-" * 70)
    print(f"{'Input (identity)':<38} | {psnr(img_crop, ref):>11.2f} dB | {0.0:>11.5f}")

    configs = [
        ("1. Only Enc C=32 FIXP+VOMERGE", all_blocks, False, True),
        ("2. Only Swin MLP 4C->2C", all_blocks, True, False),
        ("3. Only Drop b09 & b20 (keep 8 ViT)", no_b9_b20, False, False),
        ("4a. Drop b9/20 + 3 ViT [11,12,13]", no_b9_b20 - {14, 15, 16, 17, 18}, False, False),
        ("4b. Drop b9/20 + 3 ViT [11,15,18]", no_b9_b20 - {12, 13, 14, 16, 17}, False, False),
        ("4c. Drop b9/20 + 4 ViT [11,13,16,18]", no_b9_b20 - {12, 14, 15, 17}, False, False),
        ("4d. Drop b9/20 + 5 ViT [11,13,15,17,18]", no_b9_b20 - {12, 14, 16}, False, False),
        ("5a. ALL cuts + 3 ViT [11,12,13] (curr)", no_b9_b20 - {14, 15, 16, 17, 18}, True, True),
        ("5b. ALL cuts + 3 ViT [11,15,18]", no_b9_b20 - {12, 13, 14, 16, 17}, True, True),
        ("5c. ALL cuts + 4 ViT [11,13,16,18]", no_b9_b20 - {12, 14, 15, 17}, True, True),
        ("5d. Keep 8 ViT + Drop b9/20 + MLP2+FIXP", no_b9_b20, True, True),
    ]
    for label, kb, mr2, efix in configs:
        out = run_custom_variant(weights, img_pad, oh, ow, kb, mr2, efix, dec_skip_idx=0)
        d = (out - img_crop).abs().mean().item()
        print(f"{label:<38} | {psnr(out, ref):>11.2f} dB | {d:>11.5f}")


if __name__ == "__main__":
    main()
