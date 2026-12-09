#!/usr/bin/env python3
"""Stage B v2: Sequential Error-Compensating Block-wise Fitting + All-Bursts Native-1080p ViT Calibration.

Targets <= 14.0 - 14.5 ms @ native 1920x1080 on Radeon 8060S (gfx1151, 40 CU) with zero resolution scaling:
  1. Sequential Encoder Relay (b00 -> b01 -> ... -> b08) on 20 stratified native 1920x1216 frames:
     - Activation-weighted ReLU channel selection (sqrt(E[h^2]) * ||W_m||_2) instead of static L2 norm
     - Upstream error compensation: each Swin MLP & Attention fits (Y_base - scale * X_stu) on real X_stu
     - Pretrained-anchored Ridge ((A^T A + lam I) dW^T = A^T (B - A W_0^T)) on out_proj & resample
     - Strict monotonic exact-E4M3 SNR tracking (never accepts a step worse than init/ridge under q8_exact)
     - Branches cleanly at b07..08 into Pure (all Swin MLP=2) and Hybrid256 (C=256 kept at full MLP=4)
  2. All-Scenes Native Bottleneck Streaming (default 56 train bursts x 3 frames = 168 frames = 95,760 ViT tokens):
     - Streams 1 frame at a time (<2.5 GB VRAM, ~1.18 GB CPU RAM for all 168 bottleneck tensors)
     - Feeds TRUE Student b08 output into b10 -> ViT ([11,14,18] 3-ViT or [11,13,16,18] 4-ViT) -> b19 -> b21
     - Gradient accumulation (B=4) + pretrained weight anchor + joint end-to-end E4M3 QAT bottleneck polish
  3. Sequential Decoder Relay (b22 -> ... -> b30 PostBlock) + Direct Full-Res RGB & 3x Relighting Delta Alignment
  4. Evaluates on unseen full-res image + all 8 held-out validation bursts, and exports ready-to-run NRMODEL1 .bin packs.

Colab T4 (~18-22 min total, < 0.75 CU):
    PYTHONPATH=/content/dlssnr-pytorch python3 -u /content/dlssnr-rdna3/tools/step2/fit_sequential_v2.py \
        --init-pack /content/drive/MyDrive/dlssnr_step2/models/CC_SMALL_FP8_EXPERIMENTAL.bin \
        --cache-dir /content/drive/MyDrive/dlssnr_step2/teacher_cache \
        --test-image /content/input.png \
        --teacher-pack /content/drive/MyDrive/dlssnr_step2/models/CC_SILVER_AARDWOLD.bin \
        --out-dir /content/drive/MyDrive/dlssnr_step2/runs/seq_fit_v2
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

os.environ.setdefault("DLSS5_TRITON", "0")
os.environ.setdefault("DLSS5_COMPILE", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
torch._dynamo.config.disable = True

from export_nr_pack import export_student_to_nrmodel
from nr_io import load_nrmodel_as_weights, q8_exact, q8_ste, warp_history
import student_model as sm
from student_model import FIXP_C32_BLOCKS, StudentNRNet


def snr_db(pred: torch.Tensor, target: torch.Tensor) -> float:
    pf, tf = pred.float(), target.float()
    err = (pf - tf).pow(2).mean().clamp_min(1e-12)
    sig = tf.pow(2).mean().clamp_min(1e-12)
    return float(10.0 * torch.log10(sig / err).item())


def psnr_db(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = float((a.float() - b.float()).pow(2).mean().item())
    return 99.0 if mse < 1e-12 else 10.0 * math.log10(1.0 / mse)


def pad_to_64(x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    _, _, h, w = x.shape
    ph = ((h + 63) // 64) * 64
    pw = ((w + 63) // 64) * 64
    if (ph, pw) == (h, w):
        return x, h, w
    return F.pad(x, (0, pw - w, 0, ph - h), mode="reflect"), h, w


def ridge_solve(X: torch.Tensor, Y: torch.Tensor, lam: float = 1e-2, W0: torch.Tensor | None = None) -> torch.Tensor:
    """Solve Y ~= X @ W^T. If W0 [D_out, D_in] is provided, anchors null-space strictly to pretrained W0!"""
    Xf = X.float()
    Yf = Y.float()
    d = Xf.shape[1]
    reg = lam * (Xf.shape[0] / max(d, 1))
    A = Xf.t() @ Xf + reg * torch.eye(d, device=Xf.device, dtype=torch.float32)
    if W0 is not None:
        W0f = W0.float().to(Xf.device)
        R = Yf - Xf @ W0f.t()
        dWt = torch.linalg.solve(A, Xf.t() @ R)
        return (W0f + dWt.t()).contiguous()
    Wt = torch.linalg.solve(A, Xf.t() @ Yf)
    return Wt.t().contiguous()


def build_baseline76(init_pack: Path, pw: int, ph: int, device: torch.device):
    """Build exact 76-layer CC_SMALL_FP8_EXPERIMENTAL reference net."""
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
def base_swin_mlp_delta(params, qx: torch.Tensor, is_pre: bool) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Exact Baseline76 4C MLP delta on qx [N, C] -> (mlp_out [N, C], qh [N, 4C], per-head mid_targets)."""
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
    return out, qh, mid_targets


@torch.no_grad()
def base_swin_attn_out(params, qy: torch.Tensor, is_fixp: bool) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Exact Baseline76 window attention on qy [Nwin, 64, C] -> (prob_if_c32, attn_out [Nwin, 64, C])."""
    import dlssnr.layers.swin as swin_mod
    from dlssnr.quant import q8

    C, heads = params.channels, params.heads
    if is_fixp:
        p_mat = q8(params.exp_bias[0])
        w_vo = q8(params.qkv[64:96])
        out = torch.matmul(p_mat.unsqueeze(0), torch.matmul(qy, w_vo.t()))
        return p_mat.unsqueeze(0).expand(qy.shape[0], -1, -1), out

    qkv = torch.matmul(qy, q8(params.qkv).t()).view(-1, 64, heads, 3, 32)
    Q, K, V = qkv[:, :, :, 0, :].float(), qkv[:, :, :, 1, :].float(), qkv[:, :, :, 2, :]
    Q = q8(Q / torch.sqrt((Q * Q).sum(dim=-1, keepdim=True).clamp_min(swin_mod.NORM_FLOOR)) * params.head_scale.float().view(1, 1, heads, 1))
    K = q8(K / torch.sqrt((K * K).sum(dim=-1, keepdim=True).clamp_min(swin_mod.NORM_FLOOR)))
    logits = torch.einsum("nqhd,nkhd->nhqk", Q, K)
    ramp = (logits * swin_mod.EXP_SLOPE + params.exp_bias.float().unsqueeze(0)).clamp(swin_mod.EXP_LOW, swin_mod.EXP_HIGH)
    pw = torch.exp2(32.0 * (ramp - 1.0) - 15.0)
    prob = q8(pw / pw.sum(dim=-1, keepdim=True).clamp_min(swin_mod.SUM_FLOOR)).to(V.dtype)
    ctx = q8(torch.einsum("nhqk,nkhd->nqhd", prob, q8(V)).reshape(-1, 64, C))
    out = torch.matmul(ctx, q8(params.out_proj).t())
    return (prob[:, 0] if heads == 1 else None), out


@torch.no_grad()
def eval_stu_mlp_q8(we: torch.Tensor, wm: torch.Tensor | None, wc: torch.Tensor, qx: torch.Tensor, C: int, heads: int) -> torch.Tensor:
    hd = C // heads
    hg = we.shape[0] // heads
    qh = q8_exact(F.relu(qx @ q8_exact(we).t()))
    if wm is not None:
        mo = q8_exact(torch.einsum("nhk,hdk->nhd", qh.view(-1, heads, hg), q8_exact(wm).view(heads, hd, hg)).reshape(-1, C))
        return mo @ q8_exact(wc).t()
    return qh @ q8_exact(wc).t()


def fit_swin_mlp_compensated(
    base_params,
    stu_params,
    qx_base: torch.Tensor,
    qx_stu: torch.Tensor,
    target_mlp_delta: torch.Tensor,
    is_pre: bool,
    prune_to_2c: bool,
    steps: int = 1100,
) -> tuple[float, float]:
    """Fit Student Swin MLP (either 4C->2C pruned or 4C error-compensating) with monotonic q8_exact guard."""
    device = qx_stu.device
    C, heads = base_params.channels, base_params.heads
    hd = C // heads
    old_hg = (4 * C) // heads
    new_hg = ((2 * C) // heads) if prune_to_2c else old_hg
    n_eval = min(49152, qx_stu.shape[0])

    with torch.no_grad():
        _, qh_base, mid_targets = base_swin_mlp_delta(base_params, qx_base[:n_eval], is_pre=is_pre)
        expand_full = base_params.expand.detach().float().to(device)
        contract_full = base_params.contract.detach().float().to(device)
        mid_full = base_params.mid.detach().float().to(device) if base_params.mid is not None else None

        if not prune_to_2c:
            we_init = expand_full.clone()
            wm_init = mid_full.clone() if mid_full is not None else None
            wc_init = contract_full.clone()
            snr_before = snr_db(eval_stu_mlp_q8(we_init, wm_init, wc_init, qx_stu[:n_eval], C, heads), target_mlp_delta[:n_eval])
        elif heads == 1:
            # Activation-weighted RMS importance on real ReLU/SiLU activations!
            act_rms = qh_base.float().pow(2).mean(dim=0).sqrt()
            imp = act_rms * contract_full.norm(dim=0)
            keep = torch.topk(imp, k=new_hg, largest=True).indices.sort().values
            we_init = expand_full[keep].contiguous()
            wc_naive = contract_full[:, keep].contiguous()
            wm_init = None
            snr_before = snr_db(eval_stu_mlp_q8(we_init, None, wc_naive, qx_stu[:n_eval], C, 1), target_mlp_delta[:n_eval])
            qh_stu = q8_exact(F.relu(qx_stu[:n_eval] @ q8_exact(we_init).t()))
            wc_init = ridge_solve(qh_stu, target_mlp_delta[:n_eval], lam=1e-2, W0=wc_naive)
        else:
            exp_chunks, mid_naive_chunks, mid_ridge_chunks = [], [], []
            qh_stu_all = q8_exact(F.relu(qx_stu[:n_eval] @ q8_exact(expand_full).t()))
            for g in range(heads):
                e_g = expand_full[g * old_hg : (g + 1) * old_hg]
                m_g = mid_full[g * hd : (g + 1) * hd]
                act_rms = qh_base[:, g * old_hg : (g + 1) * old_hg].float().pow(2).mean(dim=0).sqrt()
                imp = act_rms * m_g.norm(dim=0)
                keep = torch.topk(imp, k=new_hg, largest=True).indices.sort().values
                e_keep = e_g[keep].contiguous()
                m_naive = m_g[:, keep].contiguous()
                exp_chunks.append(e_keep)
                mid_naive_chunks.append(m_naive)
                h_g_stu = qh_stu_all[:, g * old_hg : (g + 1) * old_hg][:, keep]
                # Initial per-head mid target solved with anchored Ridge around m_naive
                mid_ridge_chunks.append(ridge_solve(h_g_stu, mid_targets[g], lam=1e-2, W0=m_naive))
            we_init = torch.cat(exp_chunks, dim=0).contiguous()
            wm_naive = torch.cat(mid_naive_chunks, dim=0).contiguous()
            wm_init = torch.cat(mid_ridge_chunks, dim=0).contiguous()
            snr_before = snr_db(eval_stu_mlp_q8(we_init, wm_naive, contract_full, qx_stu[:n_eval], C, heads), target_mlp_delta[:n_eval])
            # Also solve contract W_c via anchored Ridge to absorb upstream (X_base - X_stu) error immediately!
            qh_r = q8_exact(F.relu(qx_stu[:n_eval] @ q8_exact(we_init).t())).view(-1, heads, new_hg)
            mo_r = q8_exact(torch.einsum("nhk,hdk->nhd", qh_r, q8_exact(wm_init).view(heads, hd, new_hg)).reshape(-1, C))
            wc_init = ridge_solve(mo_r, target_mlp_delta[:n_eval], lam=2e-2, W0=contract_full)

        best_we = we_init.clone()
        best_wm = wm_init.clone() if wm_init is not None else None
        best_wc = wc_init.clone()
        best_snr = snr_db(eval_stu_mlp_q8(best_we, best_wm, best_wc, qx_stu[:n_eval], C, heads), target_mlp_delta[:n_eval])

    actual_steps = steps if prune_to_2c else min(350, steps)
    max_lr = 4.5e-3 if prune_to_2c else 6e-4
    min_lr = 1.5e-4 if prune_to_2c else 3e-5
    anchor_w = 1e-4 if prune_to_2c else 5e-3

    we = nn.Parameter(best_we.clone())
    wc = nn.Parameter(best_wc.clone())
    wm = nn.Parameter(best_wm.clone()) if best_wm is not None else None
    params_list = [we, wc] + ([wm] if wm is not None else [])
    opt = torch.optim.AdamW(params_list, lr=max_lr, weight_decay=0.0)

    N = qx_stu.shape[0]
    bs = min(16384, N)
    for step in range(1, actual_steps + 1):
        prog = (step - 1) / max(1, actual_steps - 1)
        lr_cur = min_lr + (max_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        q = q8_ste if step >= int(actual_steps * 0.35) else (lambda t: t.clamp(-448.0, 448.0))

        idx = torch.randint(0, N, (bs,), device=device)
        xb = qx_stu[idx]
        yb = target_mlp_delta[idx]

        qh = q(F.relu(xb @ q(we).t()))
        if wm is not None:
            mo = q(torch.einsum("nhk,hdk->nhd", qh.view(-1, heads, new_hg), q(wm).view(heads, hd, new_hg)).reshape(-1, C))
            pred = mo @ q(wc).t()
        else:
            pred = qh @ q(wc).t()

        loss = F.mse_loss(pred, yb) + 0.25 * F.l1_loss(pred, yb)
        if anchor_w > 0.0:
            anc = (we - we_init).pow(2).mean() + (wc - wc_init).pow(2).mean()
            if wm is not None:
                anc = anc + (wm - wm_init).pow(2).mean()
            loss = loss + anchor_w * anc

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params_list, 1.0)
        opt.step()

        if step in (int(actual_steps * 0.6), int(actual_steps * 0.8), actual_steps):
            with torch.no_grad():
                cur_snr = snr_db(eval_stu_mlp_q8(we, wm, wc, qx_stu[:n_eval], C, heads), target_mlp_delta[:n_eval])
                if cur_snr > best_snr:
                    best_snr = cur_snr
                    best_we = we.detach().clone()
                    best_wc = wc.detach().clone()
                    if wm is not None:
                        best_wm = wm.detach().clone()

    with torch.no_grad():
        stu_params.expand = nn.Parameter(best_we)
        stu_params.contract = nn.Parameter(best_wc)
        if best_wm is not None:
            stu_params.mid = nn.Parameter(best_wm)
    return snr_before, best_snr


def fit_swin_attn_compensated(
    blk: int,
    stu_params,
    qy_stu_win: torch.Tensor,
    prob_base_mean: torch.Tensor | None,
    target_attn_ctx: torch.Tensor,
    steps_fixp: int = 800,
) -> tuple[float, float]:
    """Fit Attention output to (O_base - attn_scale * Y_stu) with strict monotonic q8_exact SNR tracking."""
    import dlssnr.layers.swin as swin_mod

    device = qy_stu_win.device
    C, heads = stu_params.channels, stu_params.heads

    if blk in FIXP_C32_BLOCKS:
        with torch.no_grad():
            p0 = stu_params.fixp_prob.detach().float().to(device)
            w0 = stu_params.w_vo.detach().float().to(device)
            pred0 = torch.matmul(q8_exact(p0).unsqueeze(0), torch.matmul(qy_stu_win, q8_exact(w0).t()))
            snr_before = snr_db(pred0, target_attn_ctx)

            best_p, best_w, best_snr = p0.clone(), w0.clone(), snr_before

            # Candidate init 1: keep current P0, anchored-Ridge update W_vo
            z0 = torch.matmul(q8_exact(p0).unsqueeze(0), qy_stu_win).reshape(-1, 32)
            w_r0 = ridge_solve(z0, target_attn_ctx.reshape(-1, 32), lam=2e-2, W0=w0)
            s_r0 = snr_db(torch.matmul(q8_exact(p0).unsqueeze(0), torch.matmul(qy_stu_win, q8_exact(w_r0).t())), target_attn_ctx)
            if s_r0 > best_snr:
                best_p, best_w, best_snr = p0.clone(), w_r0.clone(), s_r0

            # Candidate init 2 (for Encoder C=32 0,1,2): empirical E[P_base] + Ridge W_vo
            if prob_base_mean is not None:
                pe = prob_base_mean.to(device, dtype=torch.float32)
                ze = torch.matmul(q8_exact(pe).unsqueeze(0), qy_stu_win).reshape(-1, 32)
                we_r = ridge_solve(ze, target_attn_ctx.reshape(-1, 32), lam=1e-2)
                se = snr_db(torch.matmul(q8_exact(pe).unsqueeze(0), torch.matmul(qy_stu_win, q8_exact(we_r).t())), target_attn_ctx)
                if se > best_snr:
                    best_p, best_w, best_snr = pe.clone(), we_r.clone(), se

        p_anchor = best_p.clone()
        w_anchor = best_w.clone()
        p_param = nn.Parameter(best_p.clone())
        w_param = nn.Parameter(best_w.clone())
        max_lr = 3e-3 if blk in (0, 1, 2) else 1.2e-3
        anc_w = 1e-4 if blk in (0, 1, 2) else 5e-3
        n_steps = steps_fixp if blk in (0, 1, 2) else min(450, steps_fixp)
        opt = torch.optim.AdamW([p_param, w_param], lr=max_lr, weight_decay=0.0)
        Nw = qy_stu_win.shape[0]
        bs = min(512, Nw)

        for step in range(1, n_steps + 1):
            prog = (step - 1) / max(1, n_steps - 1)
            lr_cur = 8e-5 + (max_lr - 8e-5) * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr_cur
            q = q8_ste if step >= int(n_steps * 0.35) else (lambda t: t.clamp(-448.0, 448.0))
            idx = torch.randint(0, Nw, (bs,), device=device)
            yb_in = qy_stu_win[idx]
            tb = target_attn_ctx[idx]
            pred = torch.matmul(q(p_param).unsqueeze(0), torch.matmul(yb_in, q(w_param).t()))
            loss = F.mse_loss(pred, tb) + 0.2 * F.l1_loss(pred, tb) + anc_w * ((p_param - p_anchor).pow(2).mean() + (w_param - w_anchor).pow(2).mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p_param, w_param], 1.0)
            opt.step()

            if step in (int(n_steps * 0.6), int(n_steps * 0.8), n_steps):
                with torch.no_grad():
                    cur_s = snr_db(torch.matmul(q8_exact(p_param).unsqueeze(0), torch.matmul(qy_stu_win, q8_exact(w_param).t())), target_attn_ctx)
                    if cur_s > best_snr:
                        best_snr = cur_s
                        best_p = p_param.detach().clone()
                        best_w = w_param.detach().clone()

        stu_params.fixp_prob = nn.Parameter(best_p)
        stu_params.w_vo = nn.Parameter(best_w)
        return snr_before, best_snr

    # Multi-head dynamic attention (C=64 / 128 / 256): Pretrained-Anchored Ridge + E4M3 STE on out_proj [C, C]
    with torch.no_grad():
        wqkv = q8_exact(stu_params.qkv.detach().to(device))
        qkv = torch.matmul(qy_stu_win, wqkv.t()).view(-1, 64, heads, 3, 32)
        Q, K, V = qkv[:, :, :, 0, :].float(), qkv[:, :, :, 1, :].float(), qkv[:, :, :, 2, :]
        Q = q8_exact(Q / torch.sqrt((Q * Q).sum(dim=-1, keepdim=True).clamp_min(swin_mod.NORM_FLOOR)) * stu_params.head_scale.float().to(device).view(1, 1, heads, 1))
        K = q8_exact(K / torch.sqrt((K * K).sum(dim=-1, keepdim=True).clamp_min(swin_mod.NORM_FLOOR)))
        logits = torch.einsum("nqhd,nkhd->nhqk", Q, K)
        ramp = (logits * swin_mod.EXP_SLOPE + stu_params.exp_bias.float().to(device).unsqueeze(0)).clamp(swin_mod.EXP_LOW, swin_mod.EXP_HIGH)
        pw = torch.exp2(32.0 * (ramp - 1.0) - 15.0)
        prob = q8_exact(pw / pw.sum(dim=-1, keepdim=True).clamp_min(swin_mod.SUM_FLOOR))
        ctx_flat = q8_exact(torch.einsum("nhqk,nkhd->nqhd", prob, q8_exact(V)).reshape(-1, C))
        tgt_flat = target_attn_ctx.reshape(-1, C)

        wo_0 = stu_params.out_proj.detach().float().to(device)
        snr_before = snr_db(ctx_flat @ q8_exact(wo_0).t(), tgt_flat)
        best_wo, best_snr = wo_0.clone(), snr_before

        wo_r = ridge_solve(ctx_flat, tgt_flat, lam=5e-2, W0=wo_0)
        sr = snr_db(ctx_flat @ q8_exact(wo_r).t(), tgt_flat)
        if sr > best_snr:
            best_wo, best_snr = wo_r.clone(), sr

    wo_p = nn.Parameter(best_wo.clone())
    opt_o = torch.optim.AdamW([wo_p], lr=1e-3, weight_decay=0.0)
    N_tok = ctx_flat.shape[0]
    bs = min(16384, N_tok)
    for step in range(1, 251):
        lr_cur = 5e-5 + (1e-3 - 5e-5) * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / 249.0))
        opt_o.param_groups[0]["lr"] = lr_cur
        idx = torch.randint(0, N_tok, (bs,), device=device)
        cb, tb = ctx_flat[idx], tgt_flat[idx]
        pred = cb @ q8_ste(wo_p).t()
        loss = F.mse_loss(pred, tb) + 1e-2 * (wo_p - wo_0).pow(2).mean()
        opt_o.zero_grad(set_to_none=True)
        loss.backward()
        opt_o.step()

    with torch.no_grad():
        sf = snr_db(ctx_flat @ q8_exact(wo_p).t(), tgt_flat)
        if sf > best_snr:
            best_snr = sf
            best_wo = wo_p.detach().clone()
        stu_params.out_proj = nn.Parameter(best_wo)
    return snr_before, best_snr


class _StopAtSwinEntry(Exception):
    def __init__(self, x: torch.Tensor, x_wide: torch.Tensor | None):
        self.x = x
        self.x_wide = x_wide


@torch.no_grad()
def capture_stu_swin_entry(stu: StudentNRNet, spec, layer, pv, sv, img, hist, seed: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run Student layer prologue up to _student_swin_core entry and return exact (x, x_wide)."""
    orig_fn = sm._student_swin_core

    def trap(params, x, shift_x, shift_y, x_wide=None, qat=True, accumulator=False):
        raise _StopAtSwinEntry(x.detach(), x_wide.detach() if x_wide is not None else None)

    stu.qat = True
    sm._student_swin_core = trap
    try:
        stu._run_layer(spec, layer, pv, sv, img, hist, seed)
    except _StopAtSwinEntry as e:
        return e.x, e.x_wide
    finally:
        sm._student_swin_core = orig_fn
    raise RuntimeError(f"Layer {spec.block}.{spec.layer} ({spec.kind}) did not invoke _student_swin_core")


@torch.no_grad()
def step_base_swin_block(
    base_net,
    fixp_ids: set[int],
    spec,
    layer,
    x_base_list: list[torch.Tensor],
    skip_base_list: list[torch.Tensor] | None,
    inputs_f16: list[torch.Tensor],
    hists_f16: list[torch.Tensor | None],
    device: torch.device,
    tok_per_frame: int = 12288,
    win_per_frame: int = 256,
):
    """Advance Base76 through one Swin block across M frames, recording exact spatial sample indices & targets."""
    import dlssnr.layers.pre_post as pre_post_mod
    import dlssnr.layers.swin as swin_mod
    from dlssnr.io import Controls
    from dlssnr.quant import q8

    blk = spec.block
    is_pre = blk == 0
    is_fixp = id(layer.params) in fixp_ids
    controls = Controls()

    orig_sc = swin_mod.swin_core
    orig_sb = swin_mod.swin_block
    orig_pp = pre_post_mod.swin_core

    t_indices: list[torch.Tensor] = []
    w_indices: list[torch.Tensor] = []
    qx_base_samples: list[torch.Tensor] = []
    y_base_samples: list[torch.Tensor] = []
    o_base_win_samples: list[torch.Tensor] = []
    prob_sum: torch.Tensor | None = None
    prob_cnt = 0

    cur_f = [0]

    def hook_base(params, x: torch.Tensor, shift_x: int, shift_y: int, x_wide: torch.Tensor | None = None, accumulator: bool = False):
        nonlocal prob_sum, prob_cnt
        _, C, H, W = x.shape
        tokens, grid = swin_mod._to_windows(x, shift_y, shift_x)
        res_tokens = swin_mod._to_windows(x_wide, shift_y, shift_x)[0] if (x_wide is not None and x_wide is not x) else tokens
        qx = q8(tokens)
        flat_qx = qx.reshape(-1, C)
        flat_res = res_tokens.reshape(-1, C)

        mlp_delta, _, _ = base_swin_mlp_delta(params, flat_qx, is_pre=is_pre)
        y = res_tokens * params.mlp_scale.view(1, 1, C) + mlp_delta.view_as(tokens)
        flat_y = y.reshape(-1, C)

        # Deterministic spatial indices shared with Student on frame cur_f[0]
        nt = flat_qx.shape[0]
        ti = torch.randperm(nt, device=x.device)[: min(tok_per_frame, nt)]
        t_indices.append(ti.cpu())
        qx_base_samples.append(flat_qx[ti].cpu().to(torch.float16))
        y_base_samples.append(flat_y[ti].cpu().to(torch.float16))

        qy = q8(y)
        nw = qy.shape[0]
        wi = torch.randperm(nw, device=x.device)[: min(win_per_frame, nw)]
        w_indices.append(wi.cpu())

        prob_all, attn_delta = base_swin_attn_out(params, qy, is_fixp=is_fixp)
        if blk in (0, 1, 2) and prob_all is not None:
            p_mean = prob_all[wi].float().sum(dim=0)
            prob_sum = p_mean if prob_sum is None else (prob_sum + p_mean)
            prob_cnt += int(wi.numel())

        out_acc = y * params.attn_scale.view(1, 1, C) + attn_delta
        o_base_win_samples.append(out_acc[wi].cpu().to(torch.float16))

        out_map = swin_mod._from_windows(out_acc, grid, H, W)
        return (out_map, out_map) if accumulator else out_map

    next_base_list: list[torch.Tensor] = []
    body_skip_list: list[torch.Tensor] | None = [] if blk in (2, 4, 6, 8) else None

    swin_mod.swin_core = hook_base
    swin_mod.swin_block = hook_base
    pre_post_mod.swin_core = hook_base
    try:
        for f in range(len(inputs_f16)):
            cur_f[0] = f
            controls.seed = f
            base_net.layers[0].controls = controls
            if spec.kind == "PreBlock":
                inp_d = inputs_f16[f].to(device, dtype=torch.float32)
                base_net.layers[0]._history_padded = hists_f16[f].to(device, dtype=torch.float32) if hists_f16[f] is not None else None
                out = layer(inp_d)
                next_base_list.append(out[0].detach().cpu().to(torch.float16))
            elif spec.kind == "PostBlock":
                inp_d = inputs_f16[f].to(device, dtype=torch.float32)
                pv_d = x_base_list[f].to(device, dtype=torch.float32)
                sv_d = skip_base_list[f].to(device, dtype=torch.float32)
                out = layer(pv_d, sv_d, inp_d)
                next_base_list.append(out.detach().cpu().to(torch.float16))
            else:
                pv_d = x_base_list[f].to(device, dtype=torch.float32)
                sv_d = skip_base_list[f].to(device, dtype=torch.float32) if skip_base_list is not None else None
                out = layer(pv_d, sv_d)
                if isinstance(out, tuple):
                    next_base_list.append(out[0].detach().cpu().to(torch.float16))
                    if body_skip_list is not None:
                        body_skip_list.append(out[1].detach().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).cpu())
                else:
                    next_base_list.append(out.detach().cpu().to(torch.float16))
    finally:
        swin_mod.swin_core = orig_sc
        swin_mod.swin_block = orig_sb
        pre_post_mod.swin_core = orig_pp
        base_net.layers[0]._history_padded = None

    prob_mean = (prob_sum / max(1, prob_cnt)).cpu() if prob_sum is not None else None
    return {
        "next_base": next_base_list,
        "body_skip": body_skip_list,
        "t_indices": t_indices,
        "w_indices": w_indices,
        "qx_base": torch.cat(qx_base_samples, dim=0),
        "y_base": torch.cat(y_base_samples, dim=0),
        "o_base_win": torch.cat(o_base_win_samples, dim=0),
        "prob_mean": prob_mean,
    }


def fit_and_advance_stu_swin_block(
    stu: StudentNRNet,
    base_params,
    blk: int,
    base_info: dict,
    x_stu_list: list[torch.Tensor],
    skip_stu_list: list[torch.Tensor] | None,
    inputs_f16: list[torch.Tensor],
    hists_f16: list[torch.Tensor | None],
    device: torch.device,
    mlp_steps: int = 1100,
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None, str]:
    """Fit Student Swin block `blk` using actual incoming X_stu against Base76 targets, then advance X_stu."""
    import dlssnr.layers.swin as swin_mod

    spec, layer = next((s, l) for s, l in zip(stu.plan, stu.layers) if s.block == blk)
    C, heads = layer.params.channels, layer.params.heads
    prune_to_2c = C <= stu.mlp_ratio2_max_c

    # 1. Sample exact matched (qx_stu, res_stu, win_x_stu, win_res_stu) at Base76's spatial indices
    qx_stu_parts, res_stu_parts = [], []
    wx_stu_parts, wres_stu_parts = [], []
    with torch.no_grad():
        for f in range(len(inputs_f16)):
            inp_d = inputs_f16[f].to(device, dtype=torch.float32) if blk in (0, 30) else None
            hist_d = (hists_f16[f].to(device, dtype=torch.float32) if (blk == 0 and hists_f16[f] is not None) else None)
            pv_d = x_stu_list[f].to(device, dtype=torch.float32) if blk != 0 else None
            sv_raw = skip_stu_list[f].to(device, dtype=torch.float32) if skip_stu_list is not None else None
            sv_d = (None, sv_raw) if (blk == 30 and sv_raw is not None) else sv_raw

            xs, xws = capture_stu_swin_entry(stu, spec, layer, pv_d, sv_d, inp_d, hist_d, seed=f)
            tokens, _ = swin_mod._to_windows(xs, spec.shift_y, spec.shift_x)
            res_tokens = swin_mod._to_windows(xws, spec.shift_y, spec.shift_x)[0] if (xws is not None and xws is not xs) else tokens
            qx = q8_exact(tokens)

            ti = base_info["t_indices"][f].to(device)
            wi = base_info["w_indices"][f].to(device)
            qx_stu_parts.append(qx.reshape(-1, C)[ti].cpu().to(torch.float16))
            res_stu_parts.append(res_tokens.reshape(-1, C)[ti].cpu().to(torch.float16))
            wx_stu_parts.append(qx[wi].cpu().to(torch.float16))
            wres_stu_parts.append(res_tokens[wi].cpu().to(torch.float16))

    qx_stu = torch.cat(qx_stu_parts, dim=0).to(device, dtype=torch.float32)
    res_stu = torch.cat(res_stu_parts, dim=0).to(device, dtype=torch.float32)
    qx_base = base_info["qx_base"].to(device, dtype=torch.float32)
    y_base = base_info["y_base"].to(device, dtype=torch.float32)
    mlp_scale = layer.params.mlp_scale.detach().float().to(device).view(1, C)

    # Error-compensating MLP target: Y_base - mlp_scale * X_stu_res
    target_mlp_delta = y_base - res_stu * mlp_scale
    mlp_sb, mlp_sa = fit_swin_mlp_compensated(
        base_params, layer.params, qx_base, qx_stu, target_mlp_delta,
        is_pre=(blk == 0), prune_to_2c=prune_to_2c, steps=mlp_steps,
    )
    del qx_stu, res_stu, qx_base, y_base, target_mlp_delta

    # 2. Compute new Y_stu on sampled windows and fit Attention to (O_base_win - attn_scale * Y_stu_win)
    with torch.no_grad():
        wx_stu = torch.cat(wx_stu_parts, dim=0).to(device, dtype=torch.float32)     # [Nw, 64, C]
        wres_stu = torch.cat(wres_stu_parts, dim=0).to(device, dtype=torch.float32)  # [Nw, 64, C]
        mlp_win_delta = eval_stu_mlp_q8(
            layer.params.expand, layer.params.mid, layer.params.contract,
            wx_stu.reshape(-1, C), C, heads,
        ).view_as(wx_stu)
        y_stu_win = wres_stu * mlp_scale.view(1, 1, C) + mlp_win_delta
        qy_stu_win = q8_exact(y_stu_win)
        o_base_win = base_info["o_base_win"].to(device, dtype=torch.float32)
        attn_scale = layer.params.attn_scale.detach().float().to(device).view(1, 1, C)
        target_attn_ctx = o_base_win - y_stu_win * attn_scale
        del wx_stu, wres_stu, mlp_win_delta, y_stu_win, o_base_win

    prob_mean = base_info["prob_mean"].to(device) if base_info["prob_mean"] is not None else None
    att_sb, att_sa = fit_swin_attn_compensated(blk, layer.params, qy_stu_win, prob_mean, target_attn_ctx)
    del qy_stu_win, target_attn_ctx

    # 3. If SwinDown (blk in 2, 4, 6, 8), fit downsample `resample` with Pretrained-Anchored Ridge + true _run_layer SNR guard
    ds_msg = ""
    if blk in (2, 4, 6, 8) and hasattr(layer, "resample") and layer.resample is not None:
        with torch.no_grad():
            stu.qat = True
            pooled_samples, tgt_ds_samples = [], []
            init_outs = []
            for f in range(len(inputs_f16)):
                pv_d = x_stu_list[f].to(device, dtype=torch.float32)
                out_stu = stu._run_layer(spec, layer, pv_d, None, None, None, seed=f)
                init_outs.append(snr_db(out_stu[0].float(), base_info["next_base"][f].to(device, dtype=torch.float32)))
                body_stu = out_stu[1]
                pooled = F.avg_pool2d(body_stu.float(), 2, 2).permute(0, 2, 3, 1).reshape(-1, C)
                tgt_ds = base_info["next_base"][f].to(device, dtype=torch.float32).permute(0, 2, 3, 1).reshape(-1, 2 * C)
                n_pick = min(8192, pooled.shape[0])
                pi = torch.randperm(pooled.shape[0], device=device)[:n_pick]
                pooled_samples.append(pooled[pi])
                tgt_ds_samples.append(tgt_ds[pi])
            sb_true = sum(init_outs) / len(init_outs)
            P_all = torch.cat(pooled_samples, dim=0)
            T_all = torch.cat(tgt_ds_samples, dim=0)
            w_r0 = layer.resample.detach().float().to(device)
            wr_cand = None
            if w_r0.shape == (2 * C, C):
                wr_cand = ridge_solve(P_all, T_all, lam=5e-2, W0=w_r0)
            elif w_r0.shape == (C, 2 * C):
                wr_cand = ridge_solve(P_all, T_all, lam=5e-2, W0=w_r0.t()).t().contiguous()
            if wr_cand is not None:
                layer.resample = nn.Parameter(wr_cand)
                new_outs = []
                for f in range(len(inputs_f16)):
                    pv_d = x_stu_list[f].to(device, dtype=torch.float32)
                    o_new = stu._run_layer(spec, layer, pv_d, None, None, None, seed=f)
                    new_outs.append(snr_db(o_new[0].float(), base_info["next_base"][f].to(device, dtype=torch.float32)))
                sa_true = sum(new_outs) / len(new_outs)
                if sa_true > sb_true:
                    ds_msg = f" | DS SNR: {sb_true:.2f}->{sa_true:.2f}dB"
                else:
                    layer.resample = nn.Parameter(w_r0)
            del P_all, T_all

    # 4. If PostBlock (blk == 30), calibrate out_project [3, 32] directly against Base76 final RGB + true PSNR guard!
    rgb_msg = ""
    if blk == 30:
        with torch.no_grad():
            stu.qat = True
            feat_samples, delta_tgt_samples, weight_samples = [], [], []
            psnr_b_list = []
            for f in range(len(inputs_f16)):
                inp_d = inputs_f16[f].to(device, dtype=torch.float32)
                pv_d = x_stu_list[f].to(device, dtype=torch.float32)
                sv_d = (None, skip_stu_list[f].to(device, dtype=torch.float32))
                rgb_base = base_info["next_base"][f].to(device, dtype=torch.float32)
                rgb_init = stu._run_layer(spec, layer, pv_d, sv_d, inp_d, None, seed=f)
                psnr_b_list.append(psnr_db(rgb_init.clamp(0.0, 1.0), rgb_base.clamp(0.0, 1.0)))

                up = F.interpolate(pv_d, scale_factor=2, mode="nearest")
                mixed = up * layer.main_gain + sv_d[1] * layer.skip_gain
                out_feat = sm._student_swin_core(layer.params, mixed, spec.shift_x, spec.shift_y, qat=True, accumulator=False)
                feat_flat = out_feat.permute(0, 2, 3, 1).reshape(-1, 32)
                dtgt_flat = (4.0 * (rgb_base - inp_d)).permute(0, 2, 3, 1).reshape(-1, 3)
                dmag = (rgb_base - inp_d).abs().mean(dim=1).reshape(-1)
                w_pix = (1.0 + 3.0 * (dmag / dmag.mean().clamp_min(1e-4))).sqrt().unsqueeze(-1)
                n_pick = min(32768, feat_flat.shape[0])
                pi = torch.randperm(feat_flat.shape[0], device=device)[:n_pick]
                feat_samples.append(feat_flat[pi])
                delta_tgt_samples.append(dtgt_flat[pi])
                weight_samples.append(w_pix[pi])
            pb_mean = sum(psnr_b_list) / len(psnr_b_list)
            F_all = torch.cat(feat_samples, dim=0)
            D_all = torch.cat(delta_tgt_samples, dim=0)
            W_all = torch.cat(weight_samples, dim=0)
            p0 = layer.project.detach().float().to(device)
            p_new = ridge_solve(F_all * W_all, D_all * W_all, lam=2e-2, W0=p0)
            layer.project = nn.Parameter(p_new)
            psnr_a_list = []
            for f in range(len(inputs_f16)):
                inp_d = inputs_f16[f].to(device, dtype=torch.float32)
                pv_d = x_stu_list[f].to(device, dtype=torch.float32)
                sv_d = (None, skip_stu_list[f].to(device, dtype=torch.float32))
                rgb_base = base_info["next_base"][f].to(device, dtype=torch.float32)
                rgb_after = stu._run_layer(spec, layer, pv_d, sv_d, inp_d, None, seed=f)
                psnr_a_list.append(psnr_db(rgb_after.clamp(0.0, 1.0), rgb_base.clamp(0.0, 1.0)))
            pa_mean = sum(psnr_a_list) / len(psnr_a_list)
            if pa_mean > pb_mean:
                rgb_msg = f" | RGB_PSNR: {pb_mean:.2f}->{pa_mean:.2f}dB"
            else:
                layer.project = nn.Parameter(p0)
                rgb_msg = f" | RGB_PSNR: {pb_mean:.2f}dB"
            del F_all, D_all, W_all

    # 5. Advance X_stu across all M frames using exact quantized forward
    next_stu_list: list[torch.Tensor] = []
    body_skip_stu: list[torch.Tensor] | None = [] if blk in (2, 4, 6, 8) else None
    with torch.no_grad():
        stu.qat = True
        for f in range(len(inputs_f16)):
            inp_d = inputs_f16[f].to(device, dtype=torch.float32) if blk in (0, 30) else None
            hist_d = (hists_f16[f].to(device, dtype=torch.float32) if (blk == 0 and hists_f16[f] is not None) else None)
            pv_d = x_stu_list[f].to(device, dtype=torch.float32) if blk != 0 else None
            sv_raw = skip_stu_list[f].to(device, dtype=torch.float32) if skip_stu_list is not None else None
            sv_d = (None, sv_raw) if (blk == 30 and sv_raw is not None) else sv_raw

            out = stu._run_layer(spec, layer, pv_d, sv_d, inp_d, hist_d, seed=f)
            if blk == 0:
                next_stu_list.append(out[0].detach().cpu().to(torch.float16))
            elif isinstance(out, tuple):
                next_stu_list.append(out[0].detach().cpu().to(torch.float16))
                if body_skip_stu is not None:
                    body_skip_stu.append(out[1].detach().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).cpu())
            else:
                next_stu_list.append(out.detach().cpu().to(torch.float16))

        # Measure full-block feature map SNR against Base76!
        blk_snrs = [snr_db(ns.float(), nb.float()) for ns, nb in zip(next_stu_list, base_info["next_base"])]
        full_blk_snr = sum(blk_snrs) / len(blk_snrs)

    tag_mlp = "2C" if prune_to_2c else "4C"
    tag_att = "FIXP" if blk in FIXP_C32_BLOCKS else "OutProj"
    report = (
        f"  b{blk:02d} (C={C:3d}, MLP={tag_mlp}) | MLP: {mlp_sb:5.2f}->{mlp_sa:5.2f}dB | "
        f"{tag_att}: {att_sb:5.2f}->{att_sa:5.2f}dB{ds_msg}{rgb_msg} | BlockMap_SNR={full_blk_snr:5.2f}dB"
    )
    return next_stu_list, body_skip_stu, report


def run_subchain(stu: StudentNRNet, start_block: int, end_block: int, x_in: torch.Tensor, ext_skips: dict[tuple[int, int], object]):
    """Run contiguous blocks [start_block..end_block] inside StudentNRNet on [1, C, H, W]."""
    outs: dict[int, object] = {}
    idx_by_bl = {(s.block, s.layer): s.index for s in stu.plan}
    for (b, l), val in ext_skips.items():
        if (b, l) in idx_by_bl:
            outs[idx_by_bl[(b, l)]] = val

    prev_val = x_in
    prev_kind = None
    last_pool_skip = None
    last_vit_out = None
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
        if 11 <= spec.block <= 18 and spec.layer == 4:
            last_vit_out = out
        prev_val = out
        prev_kind = spec.kind
    final = prev_val[0] if isinstance(prev_val, tuple) else prev_val
    return final, last_pool_skip, last_vit_out


@torch.no_grad()
def stream_bottleneck_dataset(
    base_net,
    fixp_ids: set[int],
    stu_enc_pure: StudentNRNet,
    stu_enc_hyb: StudentNRNet,
    burst_files: list[Path],
    target_hw: tuple[int, int],
    frames_per_burst: int,
    device: torch.device,
):
    """Stream across all picked training bursts, storing ONLY 1/32 & 1/64 bottleneck maps (~1.1 GB CPU RAM)."""
    import dlssnr.layers.pre_post as pre_post_mod
    import dlssnr.layers.swin as swin_mod
    from dlssnr.io import Controls
    from dlssnr.quant import q8

    ph, pw = target_hw
    idx_map = {(s.block, s.layer): s.index for s in base_net.plan}
    i_b10_pool = idx_map[(10, 3)]
    i_b10_head = idx_map[(10, 4)]
    i_b18_end = idx_map[(18, 4)]
    i_b21_end = idx_map[(21, 3)]
    keep_set = {i_b10_pool, i_b10_head, i_b18_end, i_b21_end}

    pre_id = id(base_net.layers[0].params)
    orig_sc = swin_mod.swin_core
    orig_sb = swin_mod.swin_block
    orig_pp = pre_post_mod.swin_core

    def fast_base_swin(params, x, shift_x, shift_y, x_wide=None, accumulator=False):
        is_pre = id(params) == pre_id
        is_fixp = id(params) in fixp_ids
        if is_pre and not is_fixp:
            return orig_sb(params, x, shift_x, shift_y, x_wide=x_wide, accumulator=accumulator)
        _, C, H, W = x.shape
        tokens, grid = swin_mod._to_windows(x, shift_y, shift_x)
        res_tokens = swin_mod._to_windows(x_wide, shift_y, shift_x)[0] if (x_wide is not None and x_wide is not x) else tokens
        qx = q8(tokens)
        mlp_delta, _, _ = base_swin_mlp_delta(params, qx.reshape(-1, C), is_pre=is_pre)
        y = res_tokens * params.mlp_scale.view(1, 1, C) + mlp_delta.view_as(tokens)
        _, attn_delta = base_swin_attn_out(params, q8(y), is_fixp=is_fixp)
        out_acc = y * params.attn_scale.view(1, 1, C) + attn_delta
        out_map = swin_mod._from_windows(out_acc, grid, H, W)
        return (out_map, out_map) if accumulator else out_map

    def _norm_hw(x: torch.Tensor, is_mv: bool = False) -> torch.Tensor:
        _, _, ch, cw = x.shape
        if (ch, cw) == (ph, pw):
            return x
        if ch <= ph and cw <= pw and not is_mv:
            return F.pad(x, (0, pw - cw, 0, ph - ch), mode="reflect")
        out = F.interpolate(x, size=(ph, pw), mode="bilinear" if is_mv else "area", align_corners=False if is_mv else None)
        if is_mv:
            out = torch.stack([out[:, 0] * (pw / cw), out[:, 1] * (ph / ch)], dim=1)
        return out

    stu_enc_pure.qat = True
    stu_enc_hyb.qat = True
    b08_pure_list, b08_hyb_list = [], []
    b10_skip_list, b10_vit_list, b18_vit_list, b21_out_list = [], [], [], []
    controls = Controls()
    t0 = time.time()

    for b_idx, bp in enumerate(burst_files):
        d = torch.load(bp, map_location="cpu", weights_only=False)
        inp_all = d["input"]
        mv_all = d["mv_px"]
        resets = d["reset"]
        T = inp_all.shape[0]
        if frames_per_burst <= 1:
            t_picks = [0]
        elif frames_per_burst == 2:
            t_picks = [0, min(5, T - 1)]
        else:
            t_picks = sorted(list({0, min(3, T - 1), T - 1}))

        for t_idx in t_picks:
            inp_d = _norm_hw(inp_all[t_idx : t_idx + 1].to(device, dtype=torch.float32))
            if t_idx > 0 and not resets[t_idx]:
                prev_d = _norm_hw(inp_all[t_idx - 1 : t_idx].to(device, dtype=torch.float32))
                mv_d = _norm_hw(mv_all[t_idx : t_idx + 1].to(device, dtype=torch.float32), is_mv=True)
                hist_d = warp_history(prev_d, mv_d)
            else:
                hist_d = None

            seed = b_idx * 8 + t_idx
            # 1) Base76 up to b21l3 (stops before decoder C=256..32, saving ~45% compute!)
            swin_mod.swin_core = fast_base_swin
            swin_mod.swin_block = fast_base_swin
            pre_post_mod.swin_core = fast_base_swin
            try:
                controls.seed = seed
                base_net.layers[0].controls = controls
                base_net.layers[0]._history_padded = hist_d
                outs: dict[int, object] = {}
                for spec, layer in zip(base_net.plan, base_net.layers):
                    if spec.block > 21:
                        break
                    i = spec.index
                    sk = base_net.skip_source[i]
                    sv = None if sk is None else outs[sk]
                    pv = outs[i - 1] if i else None
                    pv_main = pv[0] if isinstance(pv, tuple) else pv
                    if spec.kind == "PreBlock":
                        outs[i] = layer(inp_d)
                    elif spec.kind == "SplitFfwdProj":
                        outs[i] = layer(pv)
                    else:
                        if spec.kind == "DecInputUpsample" and isinstance(sv, tuple):
                            sv = sv[0]
                        outs[i] = layer(pv_main, sv)
                    for j in [j for j in list(outs.keys()) if base_net.last_use[j] <= i and j != i and j not in keep_set]:
                        del outs[j]

                b10_skip_list.append(outs[i_b10_pool][0].detach().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).cpu())
                b10_vit_list.append(outs[i_b10_head].detach().to(torch.float16).cpu())
                b18_vit_list.append(outs[i_b18_end].detach().to(torch.float16).cpu())
                b21_out_list.append(outs[i_b21_end].detach().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).cpu())
                del outs
            finally:
                swin_mod.swin_core = orig_sc
                swin_mod.swin_block = orig_sb
                pre_post_mod.swin_core = orig_pp
                base_net.layers[0]._history_padded = None

            # 2) Run shared Student b00..b06 once, then branch b07..b08 for Pure (MLP=2) vs Hybrid256 (MLP=4)!
            cur = None
            for spec, layer in zip(stu_enc_pure.plan, stu_enc_pure.layers):
                if spec.block > 6:
                    break
                pv = cur[0] if isinstance(cur, tuple) else cur
                cur = stu_enc_pure._run_layer(spec, layer, pv, None, inp_d if spec.block == 0 else None, hist_d if spec.block == 0 else None, seed=seed)
            b06_next = cur[0] if isinstance(cur, tuple) else cur

            cp = b06_next
            for spec, layer in zip(stu_enc_pure.plan, stu_enc_pure.layers):
                if spec.block in (7, 8):
                    pv = cp[0] if isinstance(cp, tuple) else cp
                    cp = stu_enc_pure._run_layer(spec, layer, pv, None, None, None, seed=seed)
            b08_pure_list.append(cp[0].detach().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).cpu())

            ch_t = b06_next
            for spec, layer in zip(stu_enc_hyb.plan, stu_enc_hyb.layers):
                if spec.block in (7, 8):
                    pv = ch_t[0] if isinstance(ch_t, tuple) else ch_t
                    ch_t = stu_enc_hyb._run_layer(spec, layer, pv, None, None, None, seed=seed)
            b08_hyb_list.append(ch_t[0].detach().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).cpu())
            del inp_d, hist_d, b06_next, cp, ch_t

        del d
        if (b_idx + 1) % 10 == 0 or (b_idx + 1) == len(burst_files):
            print(f"    streamed {b_idx + 1}/{len(burst_files)} bursts ({len(b18_vit_list)} frames) in {time.time() - t0:.1f}s")

    torch.cuda.empty_cache()
    return {
        "b08_pure": torch.cat(b08_pure_list, dim=0),
        "b08_hyb": torch.cat(b08_hyb_list, dim=0),
        "b10_skip": torch.cat(b10_skip_list, dim=0),
        "b10_vit": torch.cat(b10_vit_list, dim=0),
        "b18_vit": torch.cat(b18_vit_list, dim=0),
        "b21_out": torch.cat(b21_out_list, dim=0),
    }


def fit_b10_splitswin(
    stu: StudentNRNet,
    stu_b08: torch.Tensor,
    tgt_skip: torch.Tensor,
    tgt_vit: torch.Tensor,
    device: torch.device,
    steps: int = 900,
    grad_acc: int = 4,
) -> tuple[float, torch.Tensor, torch.Tensor]:
    """Fit b10 SplitSwin on TRUE Student b08 output across all N frames with pretrained weight anchor."""
    params = [p for s, l in zip(stu.plan, stu.layers) if s.block == 10 for p in l.parameters() if p.requires_grad]
    anchors = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=4e-4, weight_decay=0.0)
    N = stu_b08.shape[0]
    n_eval = min(32, N)

    def _eval_snr() -> float:
        stu.qat = True
        vals = []
        with torch.no_grad():
            for f in range(n_eval):
                xb = stu_b08[f : f + 1].to(device, dtype=torch.float32)
                tv = tgt_vit[f : f + 1].to(device, dtype=torch.float32)
                pv, _, _ = run_subchain(stu, 10, 10, xb, {})
                vals.append(snr_db(pv, tv))
        return sum(vals) / len(vals)

    best_snr = _eval_snr()
    best_sd = {s.index: copy.deepcopy(l.state_dict()) for s, l in zip(stu.plan, stu.layers) if s.block == 10}

    for step in range(1, steps + 1):
        prog = (step - 1) / max(1, steps - 1)
        lr_cur = 2e-5 + (4e-4 - 2e-5) * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = lr_cur
        stu.qat = step >= int(steps * 0.45)

        opt.zero_grad(set_to_none=True)
        for _ in range(grad_acc):
            f = random.randrange(N)
            xb = stu_b08[f : f + 1].to(device, dtype=torch.float32)
            ts = tgt_skip[f : f + 1].to(device, dtype=torch.float32)
            tv = tgt_vit[f : f + 1].to(device, dtype=torch.float32)
            pv, ps, _ = run_subchain(stu, 10, 10, xb, {})
            loss = (F.l1_loss(pv, tv) + F.l1_loss(ps, ts) + 0.5 * (F.mse_loss(pv, tv) + F.mse_loss(ps, ts))) / grad_acc
            loss.backward()
        anc = sum((p - p0).pow(2).mean() for p, p0 in zip(params, anchors)) * 2e-3
        anc.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step in (int(steps * 0.65), int(steps * 0.85), steps):
            cs = _eval_snr()
            if cs > best_snr:
                best_snr = cs
                best_sd = {s.index: copy.deepcopy(l.state_dict()) for s, l in zip(stu.plan, stu.layers) if s.block == 10}

    for s, l in zip(stu.plan, stu.layers):
        if s.block == 10:
            l.load_state_dict(best_sd[s.index])

    stu.qat = True
    out_skips, out_vits = [], []
    with torch.no_grad():
        for f in range(N):
            xb = stu_b08[f : f + 1].to(device, dtype=torch.float32)
            pv, ps, _ = run_subchain(stu, 10, 10, xb, {})
            out_skips.append(ps.detach().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).cpu())
            out_vits.append(pv.detach().to(torch.float16).cpu())
    return best_snr, torch.cat(out_skips, dim=0), torch.cat(out_vits, dim=0)


def fit_bottleneck_vit_and_dec512(
    stu: StudentNRNet,
    stu_b08: torch.Tensor,
    stu_vit_in: torch.Tensor,
    stu_b10_skip: torch.Tensor,
    tgt_vit18: torch.Tensor,
    tgt_b21: torch.Tensor,
    device: torch.device,
    vit_steps: int = 1600,
    dec_steps: int = 800,
    joint_steps: int = 500,
    grad_acc: int = 4,
) -> tuple[float, float]:
    """Fit pruned ViT across 168 native frames (B=4 grad-accum + pretrained anchor), then b19+b21, then joint E4M3 QAT!"""
    N = stu_vit_in.shape[0]
    n_eval = min(32, N)

    # 1) Fit ViT blocks (11..18)
    vit_params = [p for s, l in zip(stu.plan, stu.layers) if 11 <= s.block <= 18 for p in l.parameters() if p.requires_grad]
    vit_anchors = [p.detach().clone() for p in vit_params]

    def _eval_vit_snr() -> float:
        stu.qat = True
        vals = []
        with torch.no_grad():
            for f in range(n_eval):
                xv = stu_vit_in[f : f + 1].to(device, dtype=torch.float32)
                tv = tgt_vit18[f : f + 1].to(device, dtype=torch.float32)
                pv, _, _ = run_subchain(stu, 11, 18, xv, {(10, 4): xv})
                vals.append(snr_db(pv - xv, tv - xv))
        return sum(vals) / len(vals)

    best_v_snr = _eval_vit_snr()
    best_v_sd = {s.index: copy.deepcopy(l.state_dict()) for s, l in zip(stu.plan, stu.layers) if 11 <= s.block <= 18}

    if vit_steps > 0 and vit_params:
        opt_v = torch.optim.AdamW(vit_params, lr=2.0e-4, weight_decay=0.0)
        for step in range(1, vit_steps + 1):
            prog = (step - 1) / max(1, vit_steps - 1)
            lr_cur = 1e-5 + (2.0e-4 - 1e-5) * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt_v.param_groups[0]["lr"] = lr_cur
            stu.qat = step >= int(vit_steps * 0.45)

            opt_v.zero_grad(set_to_none=True)
            for _ in range(grad_acc):
                f = random.randrange(N)
                xv = stu_vit_in[f : f + 1].to(device, dtype=torch.float32)
                tv = tgt_vit18[f : f + 1].to(device, dtype=torch.float32)
                pv, _, _ = run_subchain(stu, 11, 18, xv, {(10, 4): xv})
                loss = (F.l1_loss(pv, tv) + 2.0 * F.l1_loss(pv - xv, tv - xv) + 0.5 * F.mse_loss(pv, tv)) / grad_acc
                loss.backward()
            # Normalized anchor to pretrained ViT weights prevents unseen-scene drift!
            anc = sum((p - p0).pow(2).mean() / (p0.pow(2).mean().clamp_min(1e-6)) for p, p0 in zip(vit_params, vit_anchors)) * (3e-4 / len(vit_params))
            anc.backward()
            torch.nn.utils.clip_grad_norm_(vit_params, 0.5)
            opt_v.step()

            if step in (int(vit_steps * 0.6), int(vit_steps * 0.8), vit_steps):
                vs = _eval_vit_snr()
                if vs > best_v_snr:
                    best_v_snr = vs
                    best_v_sd = {s.index: copy.deepcopy(l.state_dict()) for s, l in zip(stu.plan, stu.layers) if 11 <= s.block <= 18}

        for s, l in zip(stu.plan, stu.layers):
            if 11 <= s.block <= 18:
                l.load_state_dict(best_v_sd[s.index])

    # Precompute ViT outputs for fast b19+b21 initialization
    stu.qat = True
    vit_outs = []
    with torch.no_grad():
        for f in range(N):
            xv = stu_vit_in[f : f + 1].to(device, dtype=torch.float32)
            pv, _, _ = run_subchain(stu, 11, 18, xv, {(10, 4): xv})
            vit_outs.append(pv.detach().to(torch.float16).cpu())
    vit_out_all = torch.cat(vit_outs, dim=0)

    # 2) Fit Decoder C=512 (b19 DecInputUpsample + b21 SplitSwin)
    dec_params = [p for s, l in zip(stu.plan, stu.layers) if s.block in (19, 21) for p in l.parameters() if p.requires_grad]
    dec_anchors = [p.detach().clone() for p in dec_params]
    opt_d = torch.optim.AdamW(dec_params, lr=4e-4, weight_decay=0.0)

    def _eval_e2e_b21_snr() -> tuple[float, float]:
        stu.qat = True
        v_s, d_s = [], []
        with torch.no_grad():
            for f in range(n_eval):
                xb = stu_b08[f : f + 1].to(device, dtype=torch.float32)
                xv_ref = stu_vit_in[f : f + 1].to(device, dtype=torch.float32)
                tv = tgt_vit18[f : f + 1].to(device, dtype=torch.float32)
                tb = tgt_b21[f : f + 1].to(device, dtype=torch.float32)
                pb, _, pvit = run_subchain(stu, 10, 21, xb, {})
                if pvit is not None:
                    v_s.append(snr_db(pvit - xv_ref, tv - xv_ref))
                d_s.append(snr_db(pb, tb))
        return (sum(v_s) / max(1, len(v_s))), (sum(d_s) / len(d_s))

    for step in range(1, dec_steps + 1):
        prog = (step - 1) / max(1, dec_steps - 1)
        lr_cur = 2e-5 + (4e-4 - 2e-5) * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt_d.param_groups[0]["lr"] = lr_cur
        stu.qat = step >= int(dec_steps * 0.45)

        opt_d.zero_grad(set_to_none=True)
        for _ in range(grad_acc):
            f = random.randrange(N)
            vo = vit_out_all[f : f + 1].to(device, dtype=torch.float32)
            sk = stu_b10_skip[f : f + 1].to(device, dtype=torch.float32)
            tb = tgt_b21[f : f + 1].to(device, dtype=torch.float32)
            pb, _, _ = run_subchain(stu, 19, 21, vo, {(10, 3): (sk, sk)})
            loss = (F.l1_loss(pb, tb) + 0.5 * F.mse_loss(pb, tb)) / grad_acc
            loss.backward()
        anc_d = sum((p - p0).pow(2).mean() for p, p0 in zip(dec_params, dec_anchors)) * 2e-3
        anc_d.backward()
        torch.nn.utils.clip_grad_norm_(dec_params, 1.0)
        opt_d.step()

    del vit_out_all

    # 3) Joint End-to-End Bottleneck QAT Polish (b10 -> ViT -> b19 -> b21 under exact E4M3 STE!)
    best_v_final, best_d_final = _eval_e2e_b21_snr()
    best_bot_sd = {s.index: copy.deepcopy(l.state_dict()) for s, l in zip(stu.plan, stu.layers) if 10 <= s.block <= 21}

    if joint_steps > 0:
        bot_params = [p for s, l in zip(stu.plan, stu.layers) if 10 <= s.block <= 21 for p in l.parameters() if p.requires_grad]
        opt_j = torch.optim.AdamW(bot_params, lr=6e-5, weight_decay=0.0)
        stu.qat = True
        for step in range(1, joint_steps + 1):
            prog = (step - 1) / max(1, joint_steps - 1)
            opt_j.param_groups[0]["lr"] = 8e-6 + (6e-5 - 8e-6) * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt_j.zero_grad(set_to_none=True)
            for _ in range(grad_acc):
                f = random.randrange(N)
                xb = stu_b08[f : f + 1].to(device, dtype=torch.float32)
                tv = tgt_vit18[f : f + 1].to(device, dtype=torch.float32)
                tb = tgt_b21[f : f + 1].to(device, dtype=torch.float32)
                pb, _, pvit = run_subchain(stu, 10, 21, xb, {})
                loss = F.l1_loss(pb, tb) + 0.5 * F.mse_loss(pb, tb)
                if pvit is not None:
                    loss = loss + 0.35 * F.l1_loss(pvit, tv)
                (loss / grad_acc).backward()
            torch.nn.utils.clip_grad_norm_(bot_params, 0.5)
            opt_j.step()

            if step in (int(joint_steps * 0.5), joint_steps):
                vf, df = _eval_e2e_b21_snr()
                if df > best_d_final:
                    best_v_final, best_d_final = vf, df
                    best_bot_sd = {s.index: copy.deepcopy(l.state_dict()) for s, l in zip(stu.plan, stu.layers) if 10 <= s.block <= 21}

        for s, l in zip(stu.plan, stu.layers):
            if 10 <= s.block <= 21:
                l.load_state_dict(best_bot_sd[s.index])

    return best_v_final, best_d_final


@torch.no_grad()
def eval_on_image(stu: StudentNRNet, img_pad: torch.Tensor, orig_h: int, orig_w: int, iters: int = 3) -> torch.Tensor:
    stu.eval()
    stu.qat = True
    prev = None
    out = None
    for t in range(iters):
        out = stu(img_pad, history=prev, seed=t).float().clamp(0.0, 1.0)
        prev = out
    return out[:, :, :orig_h, :orig_w]


@torch.no_grad()
def eval_on_val_bursts(
    candidates: list[tuple[str, StudentNRNet]],
    init_pack: Path,
    val_files: list[Path],
    target_hw: tuple[int, int],
    device: torch.device,
) -> dict[str, tuple[float, float]]:
    """Evaluate all candidates against Baseline76 on the 8 held-out multi-game validation bursts at native res."""
    import dlssnr.layers.pre_post as pre_post_mod
    import dlssnr.layers.swin as swin_mod
    from dlssnr.io import Controls
    from dlssnr.quant import q8
    from gen_teacher_cache import _run_net_streaming

    ph, pw = target_hw
    base_net, fixp_ids = build_baseline76(init_pack, pw, ph, device)
    pre_id = id(base_net.layers[0].params)
    orig_sc, orig_sb, orig_pp = swin_mod.swin_core, swin_mod.swin_block, pre_post_mod.swin_core

    def val_base_swin(params, x, shift_x, shift_y, x_wide=None, accumulator=False):
        is_pre = id(params) == pre_id
        is_fixp = id(params) in fixp_ids
        if is_pre and not is_fixp:
            return orig_sb(params, x, shift_x, shift_y, x_wide=x_wide, accumulator=accumulator)
        _, C, H, W = x.shape
        tokens, grid = swin_mod._to_windows(x, shift_y, shift_x)
        res_tokens = swin_mod._to_windows(x_wide, shift_y, shift_x)[0] if (x_wide is not None and x_wide is not x) else tokens
        qx = q8(tokens)
        mlp_delta, _, _ = base_swin_mlp_delta(params, qx.reshape(-1, C), is_pre=is_pre)
        y = res_tokens * params.mlp_scale.view(1, 1, C) + mlp_delta.view_as(tokens)
        _, attn_delta = base_swin_attn_out(params, q8(y), is_fixp=is_fixp)
        out_acc = y * params.attn_scale.view(1, 1, C) + attn_delta
        out_map = swin_mod._from_windows(out_acc, grid, H, W)
        return (out_map, out_map) if accumulator else out_map

    scores: dict[str, list[tuple[float, float]]] = {name: [] for name, _ in candidates}
    scores["Input"] = []
    controls = Controls()

    for vp in val_files:
        d = torch.load(vp, map_location="cpu", weights_only=False)
        inp = d["input"][-1:].float()
        _, _, h0, w0 = inp.shape
        if (h0, w0) != (ph, pw):
            inp = F.interpolate(inp, size=(ph, pw), mode="area")
        inp_d = inp.to(device)

        swin_mod.swin_core = val_base_swin
        swin_mod.swin_block = val_base_swin
        pre_post_mod.swin_core = val_base_swin
        try:
            prev_b = None
            ref = None
            for t in range(2):
                controls.seed = t
                base_net.layers[0]._history_padded = prev_b
                ref = _run_net_streaming(base_net, inp_d, controls).float().clamp(0.0, 1.0)
                prev_b = ref
            base_net.layers[0]._history_padded = None
        finally:
            swin_mod.swin_core = orig_sc
            swin_mod.swin_block = orig_sb
            pre_post_mod.swin_core = orig_pp

        base_d = float((ref - inp_d).abs().mean().item())
        scores["Input"].append((psnr_db(inp_d, ref), 0.0))
        for name, stu in candidates:
            pred = eval_on_image(stu, inp_d, ph, pw, iters=2)
            stu_d = float((pred - inp_d).abs().mean().item())
            scores[name].append((psnr_db(pred, ref), stu_d / max(base_d, 1e-6)))
        del d, inp_d, ref
        torch.cuda.empty_cache()

    del base_net
    torch.cuda.empty_cache()
    return {
        k: (sum(x[0] for x in v) / len(v), sum(x[1] for x in v) / len(v))
        for k, v in scores.items()
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-pack", type=Path, required=True, help="CC_SMALL_FP8_EXPERIMENTAL.bin")
    ap.add_argument("--cache-dir", type=Path, required=True, help="Google Drive teacher_cache dir")
    ap.add_argument("--test-image", type=Path, required=True, help="Unseen full-res image (e.g. /content/input.png)")
    ap.add_argument("--teacher-pack", type=Path, default=None, help="Optional CC_SILVER_AARDWOLD.bin")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--s1-bursts", type=int, default=10, help="Stratified bursts for full-res Swin relay (2 frames each = 20 frames)")
    ap.add_argument("--vit-bursts", type=int, default=40, help="Stratified train bursts for native ViT/SplitSwin fit (3 frames each = 120 frames)")
    ap.add_argument("--frames-per-burst", type=int, default=3)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    t_start = time.time()

    # 0. Match geometry to native test image (1920x1200 -> padded 1920x1216)
    im_test = Image.open(args.test_image).convert("RGB")
    if im_test.width > 1920:
        im_test = im_test.resize((1920, max(64, int(round(im_test.height * 1920 / im_test.width)))), Image.Resampling.LANCZOS)
    test_t = torch.from_numpy(np.asarray(im_test, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    test_pad, test_h, test_w = pad_to_64(test_t)
    _, _, ph, pw = test_pad.shape

    all_files = sorted(args.cache_dir.glob("*.pt"))
    if not all_files:
        raise SystemExit(f"No .pt files found in {args.cache_dir}")
    val_files = [p for i, p in enumerate(all_files) if len(all_files) >= 10 and (i % 10 == 9)] or all_files[-1:]
    val_set = set(val_files)
    train_files = [p for p in all_files if p not in val_set] or all_files

    def _pick_stratified(files: list[Path], k: int) -> list[Path]:
        if k >= len(files):
            return list(files)
        return [files[int(round(i * (len(files) - 1) / max(1, k - 1)))] for i in range(k)]

    s1_picked = _pick_stratified(train_files, args.s1_bursts)
    vit_picked = _pick_stratified(train_files, args.vit_bursts)

    print(
        f"[1/5] Preparing {len(s1_picked)*2} full-res frames ({pw}x{ph}) for Swin sequential relay "
        f"(76 train / {len(val_files)} held-out val bursts) ..."
    )

    def _norm_hw(x: torch.Tensor, is_mv: bool = False) -> torch.Tensor:
        _, _, ch, cw = x.shape
        if (ch, cw) == (ph, pw):
            return x
        if ch <= ph and cw <= pw and not is_mv:
            return F.pad(x, (0, pw - cw, 0, ph - ch), mode="reflect")
        out = F.interpolate(x, size=(ph, pw), mode="bilinear" if is_mv else "area", align_corners=False if is_mv else None)
        if is_mv:
            out = torch.stack([out[:, 0] * (pw / cw), out[:, 1] * (ph / ch)], dim=1)
        return out

    s1_inputs: list[torch.Tensor] = []
    s1_hists: list[torch.Tensor | None] = []
    with torch.no_grad():
        for p in s1_picked:
            d = torch.load(p, map_location="cpu", weights_only=False)
            inp_all = d["input"]
            mv_all = d["mv_px"]
            f0 = _norm_hw(inp_all[0:1].to(device, dtype=torch.float32))
            s1_inputs.append(f0.to(torch.float16).cpu())
            s1_hists.append(None)
            if inp_all.shape[0] >= 5:
                f3 = _norm_hw(inp_all[3:4].to(device, dtype=torch.float32))
                f4 = _norm_hw(inp_all[4:5].to(device, dtype=torch.float32))
                mv4 = _norm_hw(mv_all[4:5].to(device, dtype=torch.float32), is_mv=True)
                h4 = None if d["reset"][4] else warp_history(f3, mv4).to(torch.float16).cpu()
                s1_inputs.append(f4.to(torch.float16).cpu())
                s1_hists.append(h4)
            del d
    torch.cuda.empty_cache()
    M = len(s1_inputs)
    print(f"  Loaded {M} full-res frames ({pw}x{ph}) in {time.time() - t_start:.1f}s")

    # =========================================================================
    # PHASE 1: Sequential Error-Compensating Encoder Relay (b00 -> b08)
    # =========================================================================
    t1 = time.time()
    print(f"\n[2/5] Phase 1: Sequential Error-Compensating Encoder Relay (b00 -> b08) across {M} frames ...")
    base_net, fixp_ids = build_baseline76(args.init_pack, pw, ph, device)
    base_by_blk = {s.block: (s, l) for s, l in zip(base_net.plan, base_net.layers)}

    enc_blocks_template = set(range(9)) | {10, 11, 14, 18, 19, 21} | set(range(22, 31))
    stu_enc_pure = StudentNRNet(
        args.init_pack, crop_w=pw, crop_h=ph, grad_checkpoint=False,
        kept_blocks=enc_blocks_template, mlp_ratio2_max_c=256,
    ).to(device)
    stu_enc_hyb = StudentNRNet(
        args.init_pack, crop_w=pw, crop_h=ph, grad_checkpoint=False,
        kept_blocks=enc_blocks_template, mlp_ratio2_max_c=128,
    ).to(device)

    x_base_cur: list[torch.Tensor] = []
    x_stu_shared: list[torch.Tensor] = []
    base_skips: dict[int, list[torch.Tensor]] = {}
    stu_skips_shared: dict[int, list[torch.Tensor]] = {}

    # Shared blocks b00 .. b06 (identical between Pure and Hybrid256!)
    for blk in range(7):
        b_spec, b_layer = base_by_blk[blk]
        b_info = step_base_swin_block(base_net, fixp_ids, b_spec, b_layer, x_base_cur, None, s1_inputs, s1_hists, device)
        if b_info["body_skip"] is not None:
            base_skips[blk] = b_info["body_skip"]
        x_stu_shared, stu_sk, rep = fit_and_advance_stu_swin_block(
            stu_enc_pure, b_layer.params, blk, b_info, x_stu_shared, None, s1_inputs, s1_hists, device,
        )
        if stu_sk is not None:
            stu_skips_shared[blk] = stu_sk
        # Copy identical fitted b00..06 weights into stu_enc_hyb
        src_l = next(l for s, l in zip(stu_enc_pure.plan, stu_enc_pure.layers) if s.block == blk)
        dst_l = next(l for s, l in zip(stu_enc_hyb.plan, stu_enc_hyb.layers) if s.block == blk)
        dst_l.load_state_dict(copy.deepcopy(src_l.state_dict()))
        x_base_cur = b_info["next_base"]
        del b_info
        print(rep)

    # Branch b07 -> b08: Pure (C=256 MLP=2) vs Hybrid256 (C=256 MLP=4)
    x_stu_pure = list(x_stu_shared)
    x_stu_hyb = [t.clone() for t in x_stu_shared]
    del x_stu_shared
    stu_skip_b08_pure: list[torch.Tensor] = []
    stu_skip_b08_hyb: list[torch.Tensor] = []

    for blk in (7, 8):
        b_spec, b_layer = base_by_blk[blk]
        b_info = step_base_swin_block(base_net, fixp_ids, b_spec, b_layer, x_base_cur, None, s1_inputs, s1_hists, device)
        if b_info["body_skip"] is not None:
            base_skips[blk] = b_info["body_skip"]

        x_stu_pure, sk_p, rep_p = fit_and_advance_stu_swin_block(
            stu_enc_pure, b_layer.params, blk, b_info, x_stu_pure, None, s1_inputs, s1_hists, device,
        )
        x_stu_hyb, sk_h, rep_h = fit_and_advance_stu_swin_block(
            stu_enc_hyb, b_layer.params, blk, b_info, x_stu_hyb, None, s1_inputs, s1_hists, device,
        )
        if blk == 8:
            assert sk_p is not None and sk_h is not None
            stu_skip_b08_pure = sk_p
            stu_skip_b08_hyb = sk_h
        x_base_cur = b_info["next_base"]
        del b_info
        print(rep_p + "  [Pure43]")
        print(rep_h + "  [Hybrid256]")

    # Also advance Base76 on the 20 s1 frames through b09..b21 once so Phase 4 Decoder Relay has exact x_base_b21!
    print(f"  Advancing Base76 through bottleneck (b09..b21) on {M} relay frames ...")
    x_base_b21: list[torch.Tensor] = []
    with torch.no_grad():
        idx_map = {(s.block, s.layer): s.index for s in base_net.plan}
        i_b08 = idx_map[(8, 0)]
        i_b21 = idx_map[(21, 3)]
        for f in range(M):
            outs_b: dict[int, object] = {i_b08: (x_base_cur[f].to(device, dtype=torch.float32), None)}
            for spec, layer in zip(base_net.plan, base_net.layers):
                if spec.block < 9 or spec.block > 21:
                    continue
                i = spec.index
                sk = base_net.skip_source[i]
                sv = None if sk is None else outs_b[sk]
                pv = outs_b[i - 1]
                pv_main = pv[0] if isinstance(pv, tuple) else pv
                if spec.kind == "SplitFfwdProj":
                    outs_b[i] = layer(pv)
                else:
                    if spec.kind == "DecInputUpsample" and isinstance(sv, tuple):
                        sv = sv[0]
                    outs_b[i] = layer(pv_main, sv)
            x_base_b21.append(outs_b[i_b21].detach().cpu().to(torch.float16))
            del outs_b
    del x_base_cur
    torch.cuda.empty_cache()
    print(f"  Encoder relay done in {time.time() - t1:.1f}s")

    # =========================================================================
    # PHASE 2: Stream All-Scenes Bottleneck Dataset (168 Native Frames)
    # =========================================================================
    t2 = time.time()
    print(
        f"\n[3/5] Phase 2: Streaming {len(vit_picked)} train bursts x {args.frames_per_burst} frames "
        f"({pw // 64}x{ph // 64} = {(pw // 64)*(ph // 64)} ViT tokens/frame) ..."
    )
    bot_data = stream_bottleneck_dataset(
        base_net, fixp_ids, stu_enc_pure, stu_enc_hyb,
        vit_picked, (ph, pw), args.frames_per_burst, device,
    )
    N_bot = bot_data["b18_vit"].shape[0]
    print(
        f"  Collected {N_bot} native frames = {N_bot * (pw // 64) * (ph // 64):,} ViT tokens "
        f"in {time.time() - t2:.1f}s"
    )

    # Fit b10 SplitSwin once for Pure encoder and once for Hybrid256 encoder
    t3 = time.time()
    print("\n[4/5] Phase 3 & 4: Fitting Bottleneck (b10 -> ViT -> b19 -> b21) + Sequential Decoder Relay (b22 -> b30) ...")
    b10_snr_pure, b10_sk_pure, b10_vi_pure = fit_b10_splitswin(
        stu_enc_pure, bot_data["b08_pure"], bot_data["b10_skip"], bot_data["b10_vit"], device, steps=900,
    )
    b10_snr_hyb, b10_sk_hyb, b10_vi_hyb = fit_b10_splitswin(
        stu_enc_hyb, bot_data["b08_hyb"], bot_data["b10_skip"], bot_data["b10_vit"], device, steps=900,
    )
    print(f"  b10 SplitSwin SNR | Pure={b10_snr_pure:.2f}dB | Hybrid256={b10_snr_hyb:.2f}dB")

    # Pre-run Base76 Decoder (b22 -> b30) once on the M=20 s1 frames, saving per-block base_info to CPU!
    print(f"  Recording Base76 Decoder (b22 -> b30) targets across {M} full-res frames ...")
    base_dec_infos: dict[int, dict] = {}
    xb_dec = x_base_b21
    dec_skip_map = {22: 8, 24: 6, 26: 4, 28: 2}
    for blk in range(22, 31):
        b_spec, b_layer = base_by_blk[blk]
        if blk in dec_skip_map:
            sk_list = base_skips.pop(dec_skip_map[blk])
        elif blk == 30:
            # Recompute Base76 PreBlock full-res skip on the fly (saves 1.5 GB CPU RAM!)
            sk_list = []
            from dlssnr.io import Controls
            c_tmp = Controls()
            with torch.no_grad():
                for f in range(M):
                    c_tmp.seed = f
                    base_net.layers[0].controls = c_tmp
                    base_net.layers[0]._history_padded = s1_hists[f].to(device, dtype=torch.float32) if s1_hists[f] is not None else None
                    o0 = base_net.layers[0](s1_inputs[f].to(device, dtype=torch.float32))
                    sk_list.append(o0[1].detach().cpu().to(torch.float16))
                base_net.layers[0]._history_padded = None
        else:
            sk_list = None

        b_info = step_base_swin_block(base_net, fixp_ids, b_spec, b_layer, xb_dec, sk_list, s1_inputs, s1_hists, device)
        xb_dec = b_info["next_base"]
        base_dec_infos[blk] = b_info
        del sk_list

    base_params_dec = {blk: copy.deepcopy(base_by_blk[blk][1].params.cpu()) for blk in range(22, 31)}
    del base_net, base_by_blk, xb_dec, base_skips
    torch.cuda.empty_cache()

    # Candidate definitions (all native 1920x1080!)
    candidates_spec = [
        ("seq43_pure",      [11, 14, 18],     256, 14.10, "CC_SMALL_FP8_SEQ43_PURE.bin"),
        ("seq43_hybrid256", [11, 14, 18],     128, 14.52, "CC_SMALL_FP8_SEQ43_HYBRID256.bin"),
        ("seq48_hybrid256", [11, 13, 16, 18], 128, 15.12, "CC_SMALL_FP8_SEQ48_HYBRID256.bin"),
    ]

    enc_sd_pure = {(s.block, s.layer): copy.deepcopy(l.state_dict()) for s, l in zip(stu_enc_pure.plan, stu_enc_pure.layers) if s.block <= 10}
    enc_sd_hyb = {(s.block, s.layer): copy.deepcopy(l.state_dict()) for s, l in zip(stu_enc_hyb.plan, stu_enc_hyb.layers) if s.block <= 10}
    del stu_enc_pure, stu_enc_hyb
    torch.cuda.empty_cache()

    fitted_models: list[tuple[str, StudentNRNet, float, Path]] = []
    summary_rows = []

    for tag, vit_blks, max_c, est_ms, bin_name in candidates_spec:
        tc = time.time()
        is_pure = max_c == 256
        print(f"\n--- Candidate: {tag} (ViT={vit_blks}, mlp2_max_c={max_c}, ~{est_ms:.2f} ms @ 1080p) ---")
        kb = set(range(9)) | {10, 19, 21} | set(range(22, 31)) | set(vit_blks)
        cand = StudentNRNet(
            args.init_pack, crop_w=pw, crop_h=ph, grad_checkpoint=False,
            kept_blocks=kb, mlp_ratio2_max_c=max_c,
        ).to(device)

        src_enc = enc_sd_pure if is_pure else enc_sd_hyb
        for s, l in zip(cand.plan, cand.layers):
            if s.block <= 10:
                l.load_state_dict(copy.deepcopy(src_enc[(s.block, s.layer)]))

        # 3A) Fit Bottleneck (ViT + b19/b21 + joint QAT) on all native frames
        v_snr, d_snr = fit_bottleneck_vit_and_dec512(
            cand,
            bot_data["b08_pure"] if is_pure else bot_data["b08_hyb"],
            b10_vi_pure if is_pure else b10_vi_hyb,
            b10_sk_pure if is_pure else b10_sk_hyb,
            bot_data["b18_vit"],
            bot_data["b21_out"],
            device,
            vit_steps=1400,
            dec_steps=700,
            joint_steps=400,
            grad_acc=2,
        )
        print(f"  Bottleneck E2E QAT | ViT_dSNR={v_snr:.2f}dB | b21_SNR={d_snr:.2f}dB")

        # 3B) Compute actual Student b21 outputs on the M=20 full-res relay frames
        xs_cur: list[torch.Tensor] = []
        xb08_s1 = x_stu_pure if is_pure else x_stu_hyb
        with torch.no_grad():
            cand.qat = True
            for f in range(M):
                pb21, _, _ = run_subchain(cand, 10, 21, xb08_s1[f].to(device, dtype=torch.float32), {})
                xs_cur.append(pb21.detach().cpu().to(torch.float16))

        # 3C) Sequential Error-Compensating Decoder Relay (b22 -> b30 PostBlock RGB)
        for blk in range(22, 31):
            if blk == 22:
                sk_stu = stu_skip_b08_pure if is_pure else stu_skip_b08_hyb
            elif blk in dec_skip_map:
                sk_stu = stu_skips_shared[dec_skip_map[blk]]
            elif blk == 30:
                # Recompute Student PreBlock full-res skip on the fly (0 RAM overhead!)
                sk_stu = []
                s0, l0 = cand.plan[0], cand.layers[0]
                with torch.no_grad():
                    cand.qat = True
                    for f in range(M):
                        inp_d = s1_inputs[f].to(device, dtype=torch.float32)
                        hist_d = s1_hists[f].to(device, dtype=torch.float32) if s1_hists[f] is not None else None
                        o0 = cand._run_layer(s0, l0, None, None, inp_d, hist_d, seed=f)
                        sk_stu.append(o0[1].detach().cpu().to(torch.float16))
            else:
                sk_stu = None

            bp_gpu = base_params_dec[blk].to(device)
            xs_cur, _, rep_d = fit_and_advance_stu_swin_block(
                cand, bp_gpu, blk, base_dec_infos[blk], xs_cur, sk_stu, s1_inputs, s1_hists, device,
            )
            del bp_gpu
            if blk == 30:
                del sk_stu
            print(rep_d)

        del xs_cur
        ckpt_dict = {
            "step": 1600,
            "stage": 4,
            "kept_blocks": sorted(kb),
            "mlp_ratio2_max_c": max_c,
            "state_dict": {k: v.detach().cpu() for k, v in cand.state_dict().items()},
        }
        ckpt_p = args.out_dir / f"{tag}.pt"
        torch.save(ckpt_dict, ckpt_p)
        bin_p = args.out_dir / bin_name
        export_student_to_nrmodel(args.init_pack, ckpt_dict, bin_p)
        print(f"  Finished & exported {tag} -> {bin_p.name} in {time.time() - tc:.1f}s")
        fitted_models.append((tag, cand, est_ms, bin_p))
        summary_rows.append((tag, len(cand.plan), max_c, est_ms, v_snr, d_snr))

    del bot_data, base_dec_infos, base_params_dec, s1_inputs, s1_hists, stu_skips_shared
    torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 5: Unseen Full-Res Image + 8 Held-Out Validation Bursts Benchmark
    # =========================================================================
    print("\n[5/5] Evaluating on Unseen Test Image & 8 Held-Out Validation Bursts ...")
    from infer_image import run_baseline_small_single, run_teacher_single

    out_base76 = run_baseline_small_single(args.init_pack, test_pad, device, iters=3)[:, :, :test_h, :test_w]
    out_teacher = None
    if args.teacher_pack is not None and args.teacher_pack.is_file():
        out_teacher = run_teacher_single(args.teacher_pack, test_pad, device, iters=3)[:, :, :test_h, :test_w]

    val_summary = eval_on_val_bursts([(t, m) for t, m, _, _ in fitted_models], args.init_pack, val_files, (ph, pw), device)

    panels = [test_t, out_base76]
    panel_names = ["Input", "Base76(20.8ms)"]

    in_vs_b = psnr_db(test_t, out_base76)
    in_vs_t = psnr_db(test_t, out_teacher) if out_teacher is not None else float("nan")
    b_vs_t = psnr_db(out_base76, out_teacher) if out_teacher is not None else float("nan")
    b_delta = float((out_base76 - test_t).abs().mean().item())
    t_delta = float((out_teacher - test_t).abs().mean().item()) if out_teacher is not None else float("nan")

    print("\n================ [Final Native-1080p Sequential Fit Benchmark] ================")
    print(
        f"{'Model':<22} | {'8060S 1080p':>11} | {'Unseen vs Base76':>16} | {'Unseen vs Teach':>15} | "
        f"{'mean|delta|':>11} | {'8-Val vs Base76':>15}"
    )
    print("-" * 106)
    print(
        f"{'Input (no NR)':<22} | {'0.00 ms':>11} | {in_vs_b:>13.2f} dB | {in_vs_t:>12.2f} dB | "
        f"{0.0:>11.5f} | {val_summary['Input'][0]:>12.2f} dB"
    )
    print(
        f"{'Baseline76 (Small)':<22} | {'20.80 ms':>11} | {'inf dB':>16} | {b_vs_t:>12.2f} dB | "
        f"{b_delta:>11.5f} | {'inf dB':>15}"
    )

    for (tag, cand, est_ms, _), (_, n_lay, _, _, _, _) in zip(fitted_models, summary_rows):
        out_img = eval_on_image(cand, test_pad, test_h, test_w, iters=3)
        Image.fromarray((out_img[0].detach().cpu().permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)).save(
            args.out_dir / f"{tag}.png"
        )
        pb = psnr_db(out_img, out_base76)
        pt = psnr_db(out_img, out_teacher) if out_teacher is not None else float("nan")
        md = float((out_img - test_t).abs().mean().item())
        vp, vdr = val_summary[tag]
        print(
            f"{f'{tag} ({n_lay}L)':<22} | {f'~{est_ms:.2f} ms':>11} | {pb:>13.2f} dB | {pt:>12.2f} dB | "
            f"{md:>11.5f} | {vp:>7.2f}dB({vdr:.2f}x)"
        )
        panels.append(out_img)
        panel_names.append(f"{tag}({est_ms:.1f}ms)")

    if out_teacher is not None:
        print(
            f"{'Teacher70L (Big)':<22} | {'42.20 ms':>11} | {b_vs_t:>13.2f} dB | {'inf dB':>15} | "
            f"{t_delta:>11.5f} | {'-':>15}"
        )
        panels.append(out_teacher)
        panel_names.append("Teacher70L")

    def _save_strip(ts: list[torch.Tensor], out_p: Path):
        arrs = [(t[0].detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8) for t in ts]
        sep = np.full((arrs[0].shape[0], 4, 3), 255, dtype=np.uint8)
        parts = []
        for idx, a in enumerate(arrs):
            if idx > 0:
                parts.append(sep)
            parts.append(a)
        Image.fromarray(np.concatenate(parts, axis=1)).save(out_p)

    _save_strip(panels, args.out_dir / "seq_compare_full.png")
    ch, cw = min(768, test_h), min(768, test_w)
    cy, cx = max(0, (test_h - ch) // 3), max(0, (test_w - cw) // 2)
    _save_strip([p[:, :, cy : cy + ch, cx : cx + cw] for p in panels], args.out_dir / "seq_compare_face_crop.png")

    print(f"\nTotal wall time: {time.time() - t_start:.1f}s | Panels: {' | '.join(panel_names)}")
    print(f"Saved checkpoints, .bin packs, and PNG strips to {args.out_dir}")


if __name__ == "__main__":
    main()
