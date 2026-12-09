#!/usr/bin/env python3
"""Quota-saving (~6 min on T4, <0.25 CU) native-1080p Block-wise Local Fitting & ViT Depth Benchmark.

Matches the exact methodology used to create CC_SMALL_FP8_EXPERIMENTAL.bin (local operator fitting
against Baseline76 with zero end-to-end catastrophic forgetting), at FULL NATIVE 1920x1200 resolution:
  1. Streams 16 diverse native-res frames from Google Drive teacher_cache (no 30GB copy needed, <2GB RAM).
  2. Fits all 18 Swin layers' NR_MLP_RATIO=2 (4C->2C) via closed-form Ridge lstsq + E4M3 STE AdamW.
  3. Fits Encoder C=32 (blocks 0,1,2) NR_FIXP + NR_VOMERGE via empirical E[P] + Ridge lstsq + E4M3 STE AdamW.
  4. Fits SplitSwin block 10 (absorbing dropped block 9) on native 1/32 feature maps with STE Q/K softmax.
  5. Benchmarks & fits 4 ViT bottleneck depths on native 1/64 maps (570 tokens @ 1920x1216):
       - ViT-3 [11,12,13]         (43L, 13.26 ms @ 1080p on 8060S)
       - ViT-4 [11,13,16,18]      (48L, 13.83 ms @ 1080p on 8060S — < 14 ms!)
       - ViT-5 [11,13,15,17,18]   (53L, 14.40 ms @ 1080p on 8060S)
       - ViT-8 [11..18] untouched (66L, 15.65 ms @ 1080p reference ceiling)
  6. Fits Decoder block 19+21 (absorbing dropped block 20) for each ViT candidate, evaluates all on the
     unseen full-res test image (--test-image), saves visual strips + exportable checkpoints!
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch import nn

from nr_io import EXP_SLOPE, load_nrmodel_as_weights, q8_exact, q8_ste, warp_history
from student_model import FIXP_C32_BLOCKS, StudentNRNet

os.environ.setdefault("DLSS5_TRITON", "0")
torch._dynamo.config.disable = True


def snr_db(pred: torch.Tensor, target: torch.Tensor) -> float:
    num = (target.float() ** 2).mean().item()
    den = ((pred.float() - target.float()) ** 2).mean().item()
    return 10.0 * math.log10(max(num, 1e-12) / max(den, 1e-12))


def psnr_db(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = F.mse_loss(a.float(), b.float()).item()
    return 10.0 * math.log10(1.0 / max(mse, 1e-10))


def pad_to_64(x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    _, _, h, w = x.shape
    ph, pw = ((h + 63) // 64) * 64, ((w + 63) // 64) * 64
    if (ph, pw) == (h, w):
        return x, h, w
    return F.pad(x, (0, pw - w, 0, ph - h), mode="reflect"), h, w


def ridge_solve(X: torch.Tensor, Y: torch.Tensor, lam: float = 1e-2) -> torch.Tensor:
    """Solve min_W ||X @ W^T - Y||_F^2 + lam ||W||_F^2 -> returns W [out_dim, in_dim] in float32."""
    Xf = X.float()
    Yf = Y.float()
    d = Xf.shape[1]
    A = Xf.t() @ Xf + lam * (Xf.shape[0] / max(d, 1)) * torch.eye(d, device=Xf.device, dtype=torch.float32)
    B = Xf.t() @ Yf
    Wt = torch.linalg.solve(A, B)
    return Wt.t().contiguous()


def build_baseline76(init_pack: Path, pw: int, ph: int, device: torch.device):
    """Build exact 76-layer CC_SMALL_FP8_EXPERIMENTAL reference net."""
    import dlssnr.layers.swin as swin_mod
    from dlssnr.model import NRNet
    from gen_teacher_cache import patch_preblock_temporal

    weights = load_nrmodel_as_weights(init_pack, network="small")
    net = NRNet(weights, pw, ph, network="small").to(device).eval()
    patch_preblock_temporal(net)

    fixp_ids: set[int] = set()
    for spec, layer in zip(net.plan, net.layers):
        if hasattr(layer, "params") and layer.params.channels == 32 and layer.params.heads == 1:
            rsum = float(layer.params.exp_bias[0].float().sum(dim=-1).mean().item())
            if 0.1 < rsum < 2.5:
                fixp_ids.add(id(layer.params))
    return net, fixp_ids


@torch.no_grad()
def base_swin_mlp_delta(params, qx: torch.Tensor, is_pre: bool) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Exact Baseline76 4C MLP delta on quantized tokens qx [N, C], plus per-head mid targets."""
    import dlssnr.layers.swin as swin_mod
    from dlssnr.quant import q8

    C, heads = params.channels, params.heads
    pre_act = torch.matmul(qx, q8(params.expand).t())
    h = swin_mod.activation(pre_act) if is_pre else F.relu(pre_act)
    qh = q8(h)
    mid_targets: list[torch.Tensor] = []
    if heads > 1:
        hd = C // heads
        hg = params.expand.shape[0] // heads
        qh_g = qh.view(-1, heads, hg)
        wm = q8(params.mid).view(heads, hd, hg)
        for g in range(heads):
            mid_targets.append(q8(torch.matmul(qh_g[:, g, :], wm[g].t())))
        mid_cat = torch.cat(mid_targets, dim=-1)
        out = torch.matmul(mid_cat, q8(params.contract).t())
    else:
        out = torch.matmul(qh, q8(params.contract).t())
    return out, mid_targets


@torch.no_grad()
def base_c32_attn(params, qy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Baseline76 C=32 (1-head) window attention on qy [Nwin, 64, 32] -> (prob [Nwin,64,64], ctx_out [Nwin,64,32])."""
    import dlssnr.layers.swin as swin_mod
    from dlssnr.quant import q8

    qkv = torch.matmul(qy, q8(params.qkv).t()).view(-1, 64, 3, 32)
    Q, K, V = qkv[:, :, 0, :].float(), qkv[:, :, 1, :].float(), qkv[:, :, 2, :]
    Q = q8(Q / torch.sqrt((Q * Q).sum(dim=-1, keepdim=True).clamp_min(swin_mod.NORM_FLOOR)) * float(params.head_scale[0]))
    K = q8(K / torch.sqrt((K * K).sum(dim=-1, keepdim=True).clamp_min(swin_mod.NORM_FLOOR)))
    logits = torch.einsum("nqd,nkd->nqk", Q, K)
    ramp = (logits * swin_mod.EXP_SLOPE + params.exp_bias[0].float().unsqueeze(0)).clamp(swin_mod.EXP_LOW, swin_mod.EXP_HIGH)
    pw = torch.exp2(32.0 * (ramp - 1.0) - 15.0)
    prob = q8(pw / pw.sum(dim=-1, keepdim=True).clamp_min(swin_mod.SUM_FLOOR))
    ctx = q8(torch.matmul(prob, q8(V)))
    out = torch.matmul(ctx, q8(params.out_proj).t())
    return prob, out


def fit_one_swin_mlp(base_params, stu_params, qx_all: torch.Tensor, is_pre: bool, steps: int = 500) -> tuple[float, float]:
    """Fit Student 2C ReLU MLP to Baseline76 4C MLP on [N, C] real tokens."""
    device = qx_all.device
    C, heads = base_params.channels, base_params.heads
    old_hg = (4 * C) // heads
    new_hg = (2 * C) // heads

    with torch.no_grad():
        target_delta, mid_targets = base_swin_mlp_delta(base_params, qx_all, is_pre=is_pre)
        expand_full = base_params.expand.detach().float()
        contract_init = base_params.contract.detach().float()
        mid_full = base_params.mid.detach().float() if base_params.mid is not None else None

        # 1. Importance selection + Closed-form Ridge lstsq initialization!
        n_sub = min(32768, qx_all.shape[0])
        qx_sub = qx_all[:n_sub]
        if heads == 1:
            imp = expand_full.norm(dim=1) * contract_init.norm(dim=0)
            keep = torch.topk(imp, k=new_hg, largest=True).indices.sort().values
            we_init = expand_full[keep].contiguous()
            h_sub = q8_exact(F.relu(qx_sub @ q8_exact(we_init).t()))
            wc_naive = contract_init[:, keep].contiguous()
            naive_pred = h_sub @ q8_exact(wc_naive).t()
            snr_before = snr_db(naive_pred, target_delta[:n_sub])
            wc_init = ridge_solve(h_sub, target_delta[:n_sub], lam=1e-2)
            wm_init = None
        else:
            hd = C // heads
            exp_chunks, mid_naive_chunks, mid_ridge_chunks = [], [], []
            for g in range(heads):
                e_g = expand_full[g * old_hg : (g + 1) * old_hg]
                m_g = mid_full[g * hd : (g + 1) * hd]
                imp = e_g.norm(dim=1) * m_g.norm(dim=0)
                keep = torch.topk(imp, k=new_hg, largest=True).indices.sort().values
                e_keep = e_g[keep].contiguous()
                exp_chunks.append(e_keep)
                mid_naive_chunks.append(m_g[:, keep])
                h_g = q8_exact(F.relu(qx_sub @ q8_exact(e_keep).t()))
                mid_ridge_chunks.append(ridge_solve(h_g, mid_targets[g][:n_sub], lam=1e-2))
            we_init = torch.cat(exp_chunks, dim=0).contiguous()
            wm_naive = torch.cat(mid_naive_chunks, dim=0).contiguous()
            wm_init = torch.cat(mid_ridge_chunks, dim=0).contiguous()
            wc_init = contract_init.clone()

            # Measure naive SNR before lstsq+SGD
            qh_n = q8_exact(F.relu(qx_sub @ q8_exact(we_init).t())).view(-1, heads, new_hg)
            mo_n = q8_exact(torch.einsum("nhk,hdk->nhd", qh_n, q8_exact(wm_naive).view(heads, hd, new_hg)).reshape(-1, C))
            snr_before = snr_db(mo_n @ q8_exact(wc_init).t(), target_delta[:n_sub])

    we = nn.Parameter(we_init.to(device))
    wc = nn.Parameter(wc_init.to(device))
    wm = nn.Parameter(wm_init.to(device)) if wm_init is not None else None
    params_list = [we, wc] + ([wm] if wm is not None else [])
    opt = torch.optim.AdamW(params_list, lr=2.5e-3, weight_decay=0.0)

    N = qx_all.shape[0]
    bs = min(8192, N)
    hd = C // heads
    for step in range(steps):
        prog = step / max(1, steps - 1)
        lr_cur = 1e-4 + (2.5e-3 - 1e-4) * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        q = q8_ste if step >= int(steps * 0.4) else (lambda t: t.clamp(-448.0, 448.0))

        idx = torch.randint(0, N, (bs,), device=device)
        xb = qx_all[idx]
        yb = target_delta[idx]

        qh = q(F.relu(xb @ q(we).t()))
        if wm is not None:
            mo = q(torch.einsum("nhk,hdk->nhd", qh.view(-1, heads, new_hg), q(wm).view(heads, hd, new_hg)).reshape(-1, C))
            pred = mo @ q(wc).t()
        else:
            pred = qh @ q(wc).t()

        loss = F.mse_loss(pred, yb) + 0.2 * F.l1_loss(pred, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params_list, 1.0)
        opt.step()

    with torch.no_grad():
        qh_f = q8_exact(F.relu(qx_sub @ q8_exact(we).t()))
        if wm is not None:
            mo_f = q8_exact(torch.einsum("nhk,hdk->nhd", qh_f.view(-1, heads, new_hg), q8_exact(wm).view(heads, hd, new_hg)).reshape(-1, C))
            pred_f = mo_f @ q8_exact(wc).t()
        else:
            pred_f = qh_f @ q8_exact(wc).t()
        snr_after = snr_db(pred_f, target_delta[:n_sub])

        stu_params.expand = nn.Parameter(we.detach().clone())
        stu_params.contract = nn.Parameter(wc.detach().clone())
        if wm is not None:
            stu_params.mid = nn.Parameter(wm.detach().clone())
    return snr_before, snr_after


def fit_one_c32_fixp(base_params, stu_params, qy_win: torch.Tensor, steps: int = 500) -> tuple[float, float]:
    """Fit Encoder C=32 NR_FIXP (P [64,64]) + NR_VOMERGE (W_vo [32,32]) on [Nwin, 64, 32] windows."""
    device = qy_win.device
    with torch.no_grad():
        prob_base, target_ctx = base_c32_attn(base_params, qy_win)
        # Measure old naive logits=0 init SNR
        naive_ctx = torch.matmul(q8_exact(stu_params.fixp_prob).unsqueeze(0), torch.matmul(qy_win, q8_exact(stu_params.w_vo).t()))
        snr_before = snr_db(naive_ctx, target_ctx)

        # Empirical E[P] + exact Ridge lstsq for W_vo!
        p_init = prob_base.mean(dim=0).contiguous()  # [64, 64]
        z = torch.matmul(q8_exact(p_init).unsqueeze(0), qy_win).reshape(-1, 32)
        wvo_init = ridge_solve(z, target_ctx.reshape(-1, 32), lam=1e-2)

    p_param = nn.Parameter(p_init.to(device))
    wvo_param = nn.Parameter(wvo_init.to(device))
    opt = torch.optim.AdamW([p_param, wvo_param], lr=3e-3, weight_decay=0.0)

    Nw = qy_win.shape[0]
    bs = min(512, Nw)
    for step in range(steps):
        prog = step / max(1, steps - 1)
        lr_cur = 1e-4 + (3e-3 - 1e-4) * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        q = q8_ste if step >= int(steps * 0.4) else (lambda t: t.clamp(-448.0, 448.0))

        idx = torch.randint(0, Nw, (bs,), device=device)
        yb_in = qy_win[idx]
        tb = target_ctx[idx]
        pred = torch.matmul(q(p_param).unsqueeze(0), torch.matmul(yb_in, q(wvo_param).t()))
        loss = F.mse_loss(pred, tb) + 0.2 * F.l1_loss(pred, tb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p_param, wvo_param], 1.0)
        opt.step()

    with torch.no_grad():
        pred_f = torch.matmul(q8_exact(p_param).unsqueeze(0), torch.matmul(qy_win, q8_exact(wvo_param).t()))
        snr_after = snr_db(pred_f, target_ctx)
        stu_params.fixp_prob = nn.Parameter(p_param.detach().clone())
        stu_params.w_vo = nn.Parameter(wvo_param.detach().clone())
    return snr_before, snr_after


@torch.no_grad()
def collect_native_activations(
    base_net,
    fixp_ids: set[int],
    frames_in: list[torch.Tensor],
    frames_hist: list[torch.Tensor | None],
    device: torch.device,
):
    """Stream 16 native 1920x1216 frames through Baseline76 once, collecting Swin tokens/windows & bottleneck maps."""
    import dlssnr.layers.pre_post as pre_post_mod
    import dlssnr.layers.swin as swin_mod
    from dlssnr.io import Controls
    from dlssnr.quant import q8
    from gen_teacher_cache import _run_net_streaming

    swin_tokens: dict[int, list[torch.Tensor]] = {b: [] for b in list(range(9)) + list(range(22, 31))}
    c32_windows: dict[int, list[torch.Tensor]] = {0: [], 1: [], 2: []}

    param_to_block: dict[int, int] = {}
    for spec, layer in zip(base_net.plan, base_net.layers):
        if hasattr(layer, "params"):
            param_to_block[id(layer.params)] = spec.block
    pre_id = id(base_net.layers[0].params)

    orig_swin_core = swin_mod.swin_core
    orig_swin_block = swin_mod.swin_block
    orig_pp_swin = pre_post_mod.swin_core

    def hook_swin(params, x: torch.Tensor, shift_x: int, shift_y: int, x_wide: torch.Tensor | None = None, accumulator: bool = False):
        blk = param_to_block[id(params)]
        is_fixp = id(params) in fixp_ids
        is_pre = id(params) == pre_id
        _, C, H, W = x.shape
        heads = params.heads
        tokens, grid = swin_mod._to_windows(x, shift_y, shift_x)
        res_tokens = swin_mod._to_windows(x_wide, shift_y, shift_x)[0] if (x_wide is not None and x_wide is not x) else tokens
        qx = q8(tokens)

        # Sample 8192 random tokens per frame for MLP fitting
        flat_qx = qx.reshape(-1, C)
        t_idx = torch.randint(0, flat_qx.shape[0], (min(8192, flat_qx.shape[0]),), device=flat_qx.device)
        swin_tokens[blk].append(flat_qx[t_idx].cpu().to(torch.float16))

        mlp_delta, _ = base_swin_mlp_delta(params, flat_qx, is_pre=is_pre)
        y = res_tokens * params.mlp_scale.view(1, 1, C) + mlp_delta.view_as(tokens)
        qy = q8(y)

        if blk in c32_windows:
            w_idx = torch.randint(0, qy.shape[0], (min(256, qy.shape[0]),), device=qy.device)
            c32_windows[blk].append(qy[w_idx].cpu().to(torch.float16))

        if is_fixp:
            p_mat = q8(params.exp_bias[0])
            w_vo = q8(params.qkv[64:96])
            ctx = torch.matmul(p_mat.unsqueeze(0), torch.matmul(qy, w_vo.t()))
            out_acc = y * params.attn_scale.view(1, 1, C) + ctx
        else:
            qkv = torch.matmul(qy, q8(params.qkv).t()).view(-1, 64, heads, 3, 32)
            Q, K, V = qkv[:, :, :, 0, :].float(), qkv[:, :, :, 1, :].float(), qkv[:, :, :, 2, :]
            Q = q8(Q / torch.sqrt((Q * Q).sum(dim=-1, keepdim=True).clamp_min(swin_mod.NORM_FLOOR)) * params.head_scale.float().view(1, 1, heads, 1))
            K = q8(K / torch.sqrt((K * K).sum(dim=-1, keepdim=True).clamp_min(swin_mod.NORM_FLOOR)))
            logits = torch.einsum("nqhd,nkhd->nhqk", Q, K)
            ramp = (logits * swin_mod.EXP_SLOPE + params.exp_bias.float().unsqueeze(0)).clamp(swin_mod.EXP_LOW, swin_mod.EXP_HIGH)
            pw = torch.exp2(32.0 * (ramp - 1.0) - 15.0)
            prob = q8(pw / pw.sum(dim=-1, keepdim=True).clamp_min(swin_mod.SUM_FLOOR)).to(V.dtype)
            ctx = q8(torch.einsum("nhqk,nkhd->nqhd", prob, q8(V)).reshape(-1, 64, C))
            out_acc = y * params.attn_scale.view(1, 1, C) + torch.matmul(ctx, q8(params.out_proj).t())

        out_map = swin_mod._from_windows(out_acc, grid, H, W)
        return (out_map, out_map) if accumulator else out_map

    # Identify layer indices for bottleneck checkpoints: b08l0, b10l3 (skip), b10l4 (vit_in), b18l4 (vit_out), b21l3 (dec_split_out)
    idx_map = {(s.block, s.layer): s.index for s in base_net.plan}
    i_b08 = idx_map[(8, 0)]
    i_b10_pool = idx_map[(10, 3)]
    i_b10_head = idx_map[(10, 4)]
    i_b18_end = idx_map[(18, 4)]
    i_b21_end = idx_map[(21, 3)]

    b08_list, b10_skip_list, b10_vit_list, b18_vit_list, b21_list = [], [], [], [], []
    keep_set = {i_b08, i_b10_pool, i_b10_head, i_b18_end, i_b21_end}
    controls = Controls()
    swin_mod.swin_core = hook_swin
    swin_mod.swin_block = hook_swin
    pre_post_mod.swin_core = hook_swin
    try:
        for f_idx, (inp, hist) in enumerate(zip(frames_in, frames_hist)):
            controls.seed = f_idx
            base_net.layers[0]._history_padded = hist.to(device) if hist is not None else None
            inp_d = inp.to(device)
            # Stream layer-by-layer and evict dead intermediates immediately (<2 GB VRAM on T4)
            outputs: dict[int, object] = {}
            base_net.layers[0].controls = controls
            for spec, layer in zip(base_net.plan, base_net.layers):
                i = spec.index
                sk = base_net.skip_source[i]
                sv = None if sk is None else outputs[sk]
                pv = outputs[i - 1] if i else None
                pv_main = pv[0] if isinstance(pv, tuple) else pv
                if spec.kind == "PreBlock":
                    outputs[i] = layer(inp_d)
                elif spec.kind == "PostBlock":
                    outputs[i] = layer(pv_main, sv[1], inp_d)
                elif spec.kind == "SplitFfwdProj":
                    outputs[i] = layer(pv)
                else:
                    if spec.kind == "DecInputUpsample" and isinstance(sv, tuple):
                        sv = sv[0]
                    outputs[i] = layer(pv_main, sv)
                for j in [j for j in list(outputs.keys()) if base_net.last_use[j] <= i and j != i and j not in keep_set]:
                    del outputs[j]

            b08_out = outputs[i_b08][0] if isinstance(outputs[i_b08], tuple) else outputs[i_b08]
            b10_sk = outputs[i_b10_pool][0]
            b10_vi = outputs[i_b10_head]
            b18_vo = outputs[i_b18_end]
            b21_o = outputs[i_b21_end]

            b08_list.append(b08_out.cpu().to(torch.float16))
            b10_skip_list.append(b10_sk.cpu().to(torch.float16))
            b10_vit_list.append(b10_vi.cpu().to(torch.float16))
            b18_vit_list.append(b18_vo.cpu().to(torch.float16))
            b21_list.append(b21_o.cpu().to(torch.float16))
            del outputs
            torch.cuda.empty_cache()
    finally:
        swin_mod.swin_core = orig_swin_core
        swin_mod.swin_block = orig_swin_block
        pre_post_mod.swin_core = orig_pp_swin
        base_net.layers[0]._history_padded = None

    return {
        "swin_tokens": {b: torch.cat(v, dim=0) for b, v in swin_tokens.items()},
        "c32_windows": {b: torch.cat(v, dim=0) for b, v in c32_windows.items()},
        "b08": torch.cat(b08_list, dim=0),
        "b10_skip": torch.cat(b10_skip_list, dim=0),
        "b10_vit": torch.cat(b10_vit_list, dim=0),
        "b18_vit": torch.cat(b18_vit_list, dim=0),
        "b21": torch.cat(b21_list, dim=0),
    }


def run_subchain(stu: StudentNRNet, start_block: int, end_block: int, x_in: torch.Tensor, ext_skips: dict[tuple[int, int], torch.Tensor]):
    """Run a contiguous range of blocks [start_block..end_block] inside StudentNRNet for fast local fitting."""
    outs: dict[int, object] = {}
    idx_by_bl = {(s.block, s.layer): s.index for s in stu.plan}
    for (b, l), val in ext_skips.items():
        if (b, l) in idx_by_bl:
            outs[idx_by_bl[(b, l)]] = val

    prev_val = x_in
    prev_kind = None
    last_pool_skip = None
    for spec, layer in zip(stu.plan, stu.layers):
        if spec.block < start_block or spec.block > end_block:
            continue
        i = spec.index
        sk = stu.skip_source[i]
        sv = None if sk is None else outs.get(sk)
        pv = prev_val
        if isinstance(pv, tuple) and spec.kind != "SplitFfwdProj":
            pv = pv[1] if prev_kind == "SplitProjPool" else pv[0]
        out = stu._run_layer(spec, layer, pv, sv, x_in, None, 0)
        outs[i] = out
        if spec.kind == "SplitProjPool":
            last_pool_skip = out[0]
        prev_val = out
        prev_kind = spec.kind
    final = prev_val[0] if isinstance(prev_val, tuple) else prev_val
    return final, last_pool_skip


def fit_b10_splitswin(stu: StudentNRNet, b08_x: torch.Tensor, tgt_skip: torch.Tensor, tgt_vit: torch.Tensor, device: torch.device, steps: int = 500):
    params = [p for s, l in zip(stu.plan, stu.layers) if s.block == 10 for p in l.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=4e-4, weight_decay=0.0)
    N = b08_x.shape[0]
    for step in range(steps):
        prog = step / max(1, steps - 1)
        lr_cur = 2e-5 + (4e-4 - 2e-5) * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        stu.qat = step >= int(steps * 0.65)
        f = random.randrange(N)
        xb = b08_x[f : f + 1].to(device, dtype=torch.float32)
        ts = tgt_skip[f : f + 1].to(device, dtype=torch.float32)
        tv = tgt_vit[f : f + 1].to(device, dtype=torch.float32)
        pred_vit, pred_skip = run_subchain(stu, 10, 10, xb, {})
        loss = F.l1_loss(pred_vit, tv) + F.l1_loss(pred_skip, ts) + 0.5 * (F.mse_loss(pred_vit, tv) + F.mse_loss(pred_skip, ts))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    stu.qat = True
    snrs = []
    stu_skips, stu_vits = [], []
    with torch.no_grad():
        for f in range(N):
            xb = b08_x[f : f + 1].to(device, dtype=torch.float32)
            tv = tgt_vit[f : f + 1].to(device, dtype=torch.float32)
            pv, ps = run_subchain(stu, 10, 10, xb, {})
            snrs.append(snr_db(pv, tv))
            stu_skips.append(ps.cpu().to(torch.float16))
            stu_vits.append(pv.cpu().to(torch.float16))
    return sum(snrs) / len(snrs), torch.cat(stu_skips, dim=0), torch.cat(stu_vits, dim=0)


def fit_vit_and_dec512(
    stu: StudentNRNet,
    vit_in: torch.Tensor,
    b10_skip: torch.Tensor,
    tgt_vit18: torch.Tensor,
    tgt_b21: torch.Tensor,
    device: torch.device,
    vit_steps: int = 700,
    dec_steps: int = 450,
) -> tuple[float, float]:
    N = vit_in.shape[0]
    vit_params = [p for s, l in zip(stu.plan, stu.layers) if 11 <= s.block <= 18 for p in l.parameters() if p.requires_grad]

    if vit_steps > 0 and vit_params:
        opt_v = torch.optim.AdamW(vit_params, lr=2.5e-4, weight_decay=0.0)
        for step in range(vit_steps):
            prog = step / max(1, vit_steps - 1)
            lr_cur = 1e-5 + (2.5e-4 - 1e-5) * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt_v.param_groups:
                pg["lr"] = lr_cur
            stu.qat = step >= int(vit_steps * 0.65)
            f = random.randrange(N)
            xv = vit_in[f : f + 1].to(device, dtype=torch.float32)
            tv = tgt_vit18[f : f + 1].to(device, dtype=torch.float32)
            pv, _ = run_subchain(stu, 11, 18, xv, {(10, 4): xv})
            # Fit both absolute representation and the ViT semantic residual (tv - xv)!
            loss = F.l1_loss(pv, tv) + 2.0 * F.l1_loss(pv - xv, tv - xv) + 0.5 * F.mse_loss(pv, tv)
            opt_v.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vit_params, 0.5)
            opt_v.step()

    stu.qat = True
    vit_outs = []
    vit_snrs = []
    with torch.no_grad():
        for f in range(N):
            xv = vit_in[f : f + 1].to(device, dtype=torch.float32)
            tv = tgt_vit18[f : f + 1].to(device, dtype=torch.float32)
            pv, _ = run_subchain(stu, 11, 18, xv, {(10, 4): xv})
            vit_snrs.append(snr_db(pv - xv, tv - xv))
            vit_outs.append(pv.cpu().to(torch.float16))
    vit_out_all = torch.cat(vit_outs, dim=0)

    # Fit Decoder C=512 (b19 DecInputUpsample + b21 SplitSwin absorbing dropped b20)
    dec_params = [p for s, l in zip(stu.plan, stu.layers) if s.block in (19, 21) for p in l.parameters() if p.requires_grad]
    opt_d = torch.optim.AdamW(dec_params, lr=4e-4, weight_decay=0.0)
    for step in range(dec_steps):
        prog = step / max(1, dec_steps - 1)
        lr_cur = 2e-5 + (4e-4 - 2e-5) * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt_d.param_groups:
            pg["lr"] = lr_cur
        stu.qat = step >= int(dec_steps * 0.65)
        f = random.randrange(N)
        vo = vit_out_all[f : f + 1].to(device, dtype=torch.float32)
        sk = b10_skip[f : f + 1].to(device, dtype=torch.float32)
        tb = tgt_b21[f : f + 1].to(device, dtype=torch.float32)
        pb, _ = run_subchain(stu, 19, 21, vo, {(10, 3): (sk, sk)})
        loss = F.l1_loss(pb, tb) + 0.5 * F.mse_loss(pb, tb)
        opt_d.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dec_params, 1.0)
        opt_d.step()

    stu.qat = True
    dec_snrs = []
    with torch.no_grad():
        for f in range(N):
            vo = vit_out_all[f : f + 1].to(device, dtype=torch.float32)
            sk = b10_skip[f : f + 1].to(device, dtype=torch.float32)
            tb = tgt_b21[f : f + 1].to(device, dtype=torch.float32)
            pb, _ = run_subchain(stu, 19, 21, vo, {(10, 3): (sk, sk)})
            dec_snrs.append(snr_db(pb, tb))
    return sum(vit_snrs) / len(vit_snrs), sum(dec_snrs) / len(dec_snrs)


@torch.no_grad()
def eval_on_test_image(stu: StudentNRNet, img_pad: torch.Tensor, orig_h: int, orig_w: int, iters: int = 3) -> torch.Tensor:
    stu.eval()
    stu.qat = True
    prev = None
    out = None
    for t in range(iters):
        out = stu(img_pad, history=prev, seed=t).float().clamp(0.0, 1.0)
        prev = out
    return out[:, :, :orig_h, :orig_w]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-pack", type=Path, required=True, help="CC_SMALL_FP8_EXPERIMENTAL.bin")
    ap.add_argument("--cache-dir", type=Path, required=True, help="Google Drive teacher_cache dir (only reads 8 bursts!)")
    ap.add_argument("--test-image", type=Path, required=True, help="Unseen full-res image (e.g. /content/input.png)")
    ap.add_argument("--teacher-pack", type=Path, default=None, help="Optional CC_SILVER_AARDWOLD.bin for final comparison")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-bursts", type=int, default=8, help="Stratified bursts to read (2 frames each = 16 native 1920x1200 frames)")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    t_start = time.time()

    # Load test image geometry first so calibration frames & test evaluation share exact (t_ph, t_pw)
    im_test = Image.open(args.test_image).convert("RGB")
    if im_test.width > 1920:
        im_test = im_test.resize((1920, max(64, int(round(im_test.height * 1920 / im_test.width)))), Image.Resampling.LANCZOS)
    test_t = torch.from_numpy(np.asarray(im_test, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    test_pad, test_h, test_w = pad_to_64(test_t)
    _, _, t_ph, t_pw = test_pad.shape

    # 1. Load 16 native-resolution frames (8 stratified bursts x 2 frames, matched to t_pw x t_ph)
    cache_files = sorted(args.cache_dir.glob("*.pt"))
    if not cache_files:
        raise SystemExit(f"No .pt files found in {args.cache_dir}")
    stride = max(1, len(cache_files) // args.num_bursts)
    picked = [cache_files[i * stride] for i in range(min(args.num_bursts, len(cache_files)))]
    print(f"[1/5] Loading {len(picked)} stratified bursts at NATIVE {t_pw}x{t_ph} from {args.cache_dir} ...")

    frames_in: list[torch.Tensor] = []
    frames_hist: list[torch.Tensor | None] = []
    target_hw = (t_ph, t_pw)
    for p in picked:
        d = torch.load(p, map_location="cpu", weights_only=False)
        inp_all = d["input"].float()
        mv_all = d["mv_px"].float()
        if target_hw is None:
            _, _, h0, w0 = inp_all.shape
            target_hw = (((h0 + 63) // 64) * 64, ((w0 + 63) // 64) * 64)
        ph, pw = target_hw

        def _norm_hw(x: torch.Tensor, is_mv: bool = False) -> torch.Tensor:
            _, _, ch, cw = x.shape
            if (ch, cw) != (ph, pw):
                if ch <= ph and cw <= pw and not is_mv:
                    return F.pad(x, (0, pw - cw, 0, ph - ch), mode="reflect")
                out = F.interpolate(x, size=(ph, pw), mode="bilinear" if is_mv else "area", align_corners=False if is_mv else None)
                if is_mv:
                    out = torch.stack([out[:, 0] * (pw / cw), out[:, 1] * (ph / ch)], dim=1)
                return out
            return x

        f0 = _norm_hw(inp_all[0:1])
        frames_in.append(f0.to(torch.float16))
        frames_hist.append(None)
        if inp_all.shape[0] >= 5:
            f3 = _norm_hw(inp_all[3:4])
            f4 = _norm_hw(inp_all[4:5])
            mv4 = _norm_hw(mv_all[4:5], is_mv=True)
            h4 = None if d["reset"][4] else warp_history(f3, mv4)
            frames_in.append(f4.to(torch.float16))
            frames_hist.append(h4.to(torch.float16) if h4 is not None else None)
        del d

    ph, pw = target_hw
    print(f"Prepared {len(frames_in)} native frames at {pw}x{ph} ({pw // 64}x{ph // 64} = {(pw // 64) * (ph // 64)} ViT tokens) in {time.time() - t_start:.1f}s")

    # 2. Stream Baseline76 once to collect Swin tokens/windows & bottleneck targets
    t1 = time.time()
    print(f"[2/5] Streaming Baseline76 across {len(frames_in)} native {pw}x{ph} frames ...")
    base_net, fixp_ids = build_baseline76(args.init_pack, pw, ph, device)
    acts = collect_native_activations(base_net, fixp_ids, frames_in, frames_hist, device)
    print(f"Collected activations in {time.time() - t1:.1f}s")

    # 3. Fit all 18 Swin layers (MLP 4C->2C + Encoder C=32 FIXP+VOMERGE) & SplitSwin b10 once!
    t2 = time.time()
    print("[3/5] Fitting 18 Swin blocks (Ridge lstsq + E4M3 STE) & SplitSwin block 10 ...")
    base_block_params = {s.block: l.params for s, l in zip(base_net.plan, base_net.layers) if hasattr(l, "params")}
    del base_net
    torch.cuda.empty_cache()

    # Build a 66-layer template Student (keeps all 8 ViT blocks 11..18, drops only 9 & 20) to hold shared Swin + b10 weights
    all_no_9_20 = set(range(31)) - {9, 20}
    template_stu = StudentNRNet(args.init_pack, crop_w=pw, crop_h=ph, grad_checkpoint=False, kept_blocks=all_no_9_20).to(device)
    stu_block_params = {s.block: l.params for s, l in zip(template_stu.plan, template_stu.layers) if hasattr(l, "params")}

    for blk in sorted(stu_block_params.keys()):
        qx_tok = acts["swin_tokens"][blk].to(device, dtype=torch.float32)
        sb, sa = fit_one_swin_mlp(base_block_params[blk], stu_block_params[blk], qx_tok, is_pre=(blk == 0), steps=450)
        msg = f"  Swin b{blk:02d} (C={stu_block_params[blk].channels:3d}) MLP 4C->2C SNR: {sb:5.2f} -> {sa:5.2f} dB"
        if blk in (0, 1, 2):
            qy_w = acts["c32_windows"][blk].to(device, dtype=torch.float32)
            fb, fa = fit_one_c32_fixp(base_block_params[blk], stu_block_params[blk], qy_w, steps=450)
            msg += f" | C32 FIXP SNR: {fb:5.2f} -> {fa:5.2f} dB"
        print(msg)

    del base_block_params
    torch.cuda.empty_cache()

    b10_snr, stu_b10_skip, stu_b10_vit = fit_b10_splitswin(
        template_stu, acts["b08"], acts["b10_skip"], acts["b10_vit"], device, steps=450
    )
    print(f"  SplitSwin b10 (absorbing dropped b09) SNR: {b10_snr:.2f} dB | Stage 3 done in {time.time() - t2:.1f}s")

    # 4. Benchmark & fit 4 ViT bottleneck depths on native 570-token maps!
    print(f"[4/5] Fitting & benchmarking ViT bottleneck depths on {pw // 64}x{ph // 64} ({(pw // 64) * (ph // 64)} tokens) ...")

    from infer_image import run_baseline_small_single, run_teacher_single
    out_base76 = run_baseline_small_single(args.init_pack, test_pad, device, iters=3)[:, :, :test_h, :test_w]
    out_teacher = None
    if args.teacher_pack is not None and args.teacher_pack.is_file():
        out_teacher = run_teacher_single(args.teacher_pack, test_pad, device, iters=3)[:, :, :test_h, :test_w]

    vit_candidates = [
        ("student43_vit3", [11, 12, 13], 13.26, 700),
        ("student48_vit4", [11, 13, 16, 18], 13.83, 700),
        ("student53_vit5", [11, 13, 15, 17, 18], 14.40, 700),
        ("student66_vit8", [11, 12, 13, 14, 15, 16, 17, 18], 15.65, 0),
    ]

    shared_by_bl = {(s.block, s.layer): copy.deepcopy(l.state_dict()) for s, l in zip(template_stu.plan, template_stu.layers)}
    del template_stu
    torch.cuda.empty_cache()

    results = []
    panels = [test_t, out_base76]
    panel_names = ["Input", "Base76(21.0ms)"]

    for tag, vit_blks, est_ms, v_steps in vit_candidates:
        tc = time.time()
        kb = (set(range(9)) | {10, 19, 21} | set(range(22, 31)) | set(vit_blks))
        cand = StudentNRNet(args.init_pack, crop_w=t_pw, crop_h=t_ph, grad_checkpoint=False, kept_blocks=kb).to(device)
        # Copy fitted Swin (0..8, 22..30) & b10 weights into candidate
        for s, l in zip(cand.plan, cand.layers):
            if s.block in (list(range(9)) + [10] + list(range(22, 31))):
                cur_sd = l.state_dict()
                src_sd = {k: v for k, v in shared_by_bl[(s.block, s.layer)].items() if k in cur_sd and cur_sd[k].shape == v.shape}
                l.load_state_dict(src_sd, strict=False)

        v_snr, d_snr = fit_vit_and_dec512(
            cand, stu_b10_vit, stu_b10_skip, acts["b18_vit"], acts["b21"], device, vit_steps=v_steps, dec_steps=450
        )
        out_img = eval_on_test_image(cand, test_pad, test_h, test_w, iters=3)
        p_base = psnr_db(out_img, out_base76)
        p_tea = psnr_db(out_img, out_teacher) if out_teacher is not None else float("nan")
        m_delta = float((out_img - test_t).abs().mean().item())
        results.append((tag, len(cand.plan), vit_blks, est_ms, v_snr, d_snr, p_base, p_tea, m_delta))
        print(
            f"  {tag} ({len(cand.plan)}L, ~{est_ms:.2f}ms) | ViT_dSNR={v_snr:.2f}dB Dec512_SNR={d_snr:.2f}dB | "
            f"vs Base76={p_base:.2f}dB | vs Teacher={p_tea:.2f}dB | mean|delta|={m_delta:.5f} ({time.time() - tc:.1f}s)"
        )

        ckpt_path = args.out_dir / f"{tag}.pt"
        torch.save({"step": v_steps, "stage": 3, "kept_blocks": sorted(kb), "state_dict": cand.state_dict()}, ckpt_path)
        Image.fromarray((out_img[0].detach().cpu().permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)).save(
            args.out_dir / f"{tag}.png"
        )
        panels.append(out_img)
        panel_names.append(f"{tag}({est_ms:.1f}ms)")
        del cand
        torch.cuda.empty_cache()

    if out_teacher is not None:
        panels.append(out_teacher)
        panel_names.append("Teacher70L")

    # 5. Summary Table & Comparison Strips
    print("\n================ [5/5] Unseen Full-Res Architecture Benchmark ================")
    in_vs_b = psnr_db(test_t, out_base76)
    in_vs_t = psnr_db(test_t, out_teacher) if out_teacher is not None else float("nan")
    b_vs_t = psnr_db(out_base76, out_teacher) if out_teacher is not None else float("nan")
    b_delta = float((out_base76 - test_t).abs().mean().item())
    t_delta = float((out_teacher - test_t).abs().mean().item()) if out_teacher is not None else float("nan")
    print(f"{'Model':<20} | {'8060S 1080p':>11} | {'vs Base76':>10} | {'vs Teacher':>10} | {'mean|delta|':>11}")
    print("-" * 74)
    print(f"{'Input (no NR)':<20} | {'0.00 ms':>11} | {in_vs_b:>7.2f} dB | {in_vs_t:>7.2f} dB | {0.0:>11.5f}")
    print(f"{'Baseline76 (Small)':<20} | {'21.00 ms':>11} | {'inf dB':>10} | {b_vs_t:>7.2f} dB | {b_delta:>11.5f}")
    for tag, n_lay, v_blks, ms, _, _, pb, pt, md in results:
        print(f"{f'{tag} ({n_lay}L)':<20} | {f'~{ms:.2f} ms':>11} | {pb:>7.2f} dB | {pt:>7.2f} dB | {md:>11.5f}")
    if out_teacher is not None:
        print(f"{'Teacher70L (Big)':<20} | {'42.20 ms':>11} | {b_vs_t:>7.2f} dB | {'inf dB':>10} | {t_delta:>11.5f}")

    def _save_strip(ts: list[torch.Tensor], out_p: Path):
        arrs = [(t[0].detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8) for t in ts]
        sep = np.full((arrs[0].shape[0], 4, 3), 255, dtype=np.uint8)
        parts = []
        for idx, a in enumerate(arrs):
            if idx > 0:
                parts.append(sep)
            parts.append(a)
        Image.fromarray(np.concatenate(parts, axis=1)).save(out_p)

    _save_strip(panels, args.out_dir / "arch_compare_full.png")
    ch, cw = min(768, test_h), min(768, test_w)
    cy, cx = max(0, (test_h - ch) // 3), max(0, (test_w - cw) // 2)
    _save_strip([p[:, :, cy : cy + ch, cx : cx + cw] for p in panels], args.out_dir / "arch_compare_face_crop.png")
    print(f"\nTotal time: {time.time() - t_start:.1f}s | Panels: {' | '.join(panel_names)}")
    print(f"Saved checkpoints & comparison PNGs to {args.out_dir}")


if __name__ == "__main__":
    main()
