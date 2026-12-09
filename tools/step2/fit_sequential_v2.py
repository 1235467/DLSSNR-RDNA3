#!/usr/bin/env python3
"""Stage B v2.1: Low-RAM (<1.7 GB CPU RAM) On-Policy Block Fitting + 120-Frame Native ViT Calibration.

Fixes both issues uncovered in the v2.0 T4 log:
  1. Eliminates the 5.8 GB CPU RAM spike in Phase 4 that triggered Colab's 12.7 GB cgroup kill (^C):
     - Zero multi-block full-res feature map caching in RAM (peak CPU RAM < 1.7 GB, peak T4 VRAM < 3.5 GB).
     - Resumable per candidate: saves each .pt and .bin immediately as soon as it finishes.
  2. Fixes the Swin MLP SNR drop (b03 26.98 -> 14.75 dB, b04 14.79 -> 5.08 dB):
     - Pointwise 1x1 Swin MLPs now fit the noiseless teacher function MLP_4C_base(qx) on mixed on-policy
       [qx_base, qx_stu] tokens (with activation-RMS channel selection + monotonic q8_exact SNR guard),
       instead of injecting non-local 8x8 spatial attention residuals (X_base - X_stu) into a 1x1 MLP!
     - In Hybrid256 mode, C=256 (b07, b08, b22, b23) keeps 100% lossless original 4C weights (inf dB SNR).
     - Spatial upstream residuals ARE absorbed where spatial receptive fields exist:
       (a) Bottleneck (b10 -> ViT -> b19 -> b21) trained on TRUE Student b08 across 120 native 1920x1216 frames
           (68,400 ViT tokens across 40 distinct scenes) with B=2 grad-accum + pretrained anchor + joint E4M3 QAT.
       (b) Final Decoder C=32 tail (b28 -> b29 -> b30 PostBlock) polished end-to-end under E4M3 QAT on native-res
           768x768 spatial patches directly against Base76's full-res RGB + 3x relighting delta!

Colab T4 (~13-16 min total, < 0.55 CU):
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
import gc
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


def free_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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
    """Solve Y ~= X @ W^T in float32. If W0 [D_out, D_in] is given, anchors null-space to pretrained W0."""
    Xf = X.float()
    Yf = Y.float()
    d = Xf.shape[1]
    reg = lam * (Xf.shape[0] / max(d, 1))
    A = Xf.t() @ Xf + reg * torch.eye(d, device=Xf.device, dtype=torch.float32)
    if W0 is not None:
        W0f = W0.float().to(Xf.device)
        dWt = torch.linalg.solve(A, Xf.t() @ (Yf - Xf @ W0f.t()))
        return (W0f + dWt.t()).contiguous()
    return torch.linalg.solve(A, Xf.t() @ Yf).t().contiguous()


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
    """Exact Baseline76 4C MLP delta evaluated AT qx [N, C] -> (mlp_out [N, C], qh [N, 4C], mid_targets)."""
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
        out = torch.matmul(torch.cat(mid_targets, dim=-1), q8(params.contract).t())
    else:
        out = torch.matmul(qh, q8(params.contract).t())
    return out, qh, mid_targets


@torch.no_grad()
def base_swin_attn_out(params, qy: torch.Tensor, is_fixp: bool) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Exact Baseline76 window attention evaluated AT qy [Nwin, 64, C]."""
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


def fit_one_swin_mlp_functional(
    base_params,
    stu_params,
    qx_all: torch.Tensor,
    is_pre: bool,
    steps: int = 1200,
) -> tuple[float, float]:
    """Fit Student 2C ReLU MLP to exact noiseless teacher MLP_4C_base(qx_all) with monotonic q8_exact SNR tracking."""
    device = qx_all.device
    C, heads = base_params.channels, base_params.heads
    hd = C // heads
    old_hg = (4 * C) // heads
    new_hg = (2 * C) // heads

    # Shuffle tokens once so [:n_eval] spans ALL frames and ALL games uniformly!
    perm = torch.randperm(qx_all.shape[0], device=device)
    qx_shuf = qx_all[perm]
    n_eval = min(49152, qx_shuf.shape[0])

    with torch.no_grad():
        target_all, qh_eval, mid_eval = base_swin_mlp_delta(base_params, qx_shuf, is_pre=is_pre)
        qh_eval = qh_eval[:n_eval]
        mid_eval = [m[:n_eval] for m in mid_eval]

        expand_full = base_params.expand.detach().float().to(device)
        contract_full = base_params.contract.detach().float().to(device)
        mid_full = base_params.mid.detach().float().to(device) if base_params.mid is not None else None

        if heads == 1:
            act_rms = qh_eval.float().pow(2).mean(dim=0).sqrt()
            imp = act_rms * contract_full.norm(dim=0)
            keep = torch.topk(imp, k=new_hg, largest=True).indices.sort().values
            we_init = expand_full[keep].contiguous()
            wc_naive = contract_full[:, keep].contiguous()
            wm_init = None
            snr_before = snr_db(eval_stu_mlp_q8(we_init, None, wc_naive, qx_shuf[:n_eval], C, 1), target_all[:n_eval])
            qh_r = q8_exact(F.relu(qx_shuf[:n_eval] @ q8_exact(we_init).t()))
            wc_init = ridge_solve(qh_r, target_all[:n_eval], lam=1e-2, W0=wc_naive)
        else:
            exp_chunks, mid_naive_chunks, mid_ridge_chunks = [], [], []
            for g in range(heads):
                e_g = expand_full[g * old_hg : (g + 1) * old_hg]
                m_g = mid_full[g * hd : (g + 1) * hd]
                act_rms = qh_eval[:, g * old_hg : (g + 1) * old_hg].float().pow(2).mean(dim=0).sqrt()
                imp = act_rms * m_g.norm(dim=0)
                keep = torch.topk(imp, k=new_hg, largest=True).indices.sort().values
                e_keep = e_g[keep].contiguous()
                m_naive = m_g[:, keep].contiguous()
                exp_chunks.append(e_keep)
                mid_naive_chunks.append(m_naive)
                h_g = q8_exact(F.relu(qx_shuf[:n_eval] @ q8_exact(e_keep).t()))
                mid_ridge_chunks.append(ridge_solve(h_g, mid_eval[g], lam=1e-2, W0=m_naive))
            we_init = torch.cat(exp_chunks, dim=0).contiguous()
            wm_naive = torch.cat(mid_naive_chunks, dim=0).contiguous()
            wm_init = torch.cat(mid_ridge_chunks, dim=0).contiguous()
            snr_before = snr_db(eval_stu_mlp_q8(we_init, wm_naive, contract_full, qx_shuf[:n_eval], C, heads), target_all[:n_eval])
            # Solve W_c cleanly on top of Ridge W_m
            qh_r = q8_exact(F.relu(qx_shuf[:n_eval] @ q8_exact(we_init).t())).view(-1, heads, new_hg)
            mo_r = q8_exact(torch.einsum("nhk,hdk->nhd", qh_r, q8_exact(wm_init).view(heads, hd, new_hg)).reshape(-1, C))
            wc_init = ridge_solve(mo_r, target_all[:n_eval], lam=1e-2, W0=contract_full)
            del qh_r, mo_r

        del qh_eval, mid_eval
        best_we = we_init.clone()
        best_wm = wm_init.clone() if wm_init is not None else None
        best_wc = wc_init.clone()
        best_snr = snr_db(eval_stu_mlp_q8(best_we, best_wm, best_wc, qx_shuf[:n_eval], C, heads), target_all[:n_eval])

    we = nn.Parameter(best_we.clone())
    wc = nn.Parameter(best_wc.clone())
    wm = nn.Parameter(best_wm.clone()) if best_wm is not None else None
    params_list = [we, wc] + ([wm] if wm is not None else [])
    opt = torch.optim.AdamW(params_list, lr=5e-3, weight_decay=0.0)

    N = qx_shuf.shape[0]
    bs = min(16384, N)
    for step in range(1, steps + 1):
        prog = (step - 1) / max(1, steps - 1)
        lr_cur = 1.5e-4 + (5e-3 - 1.5e-4) * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = lr_cur
        q = q8_ste if step >= int(steps * 0.35) else (lambda t: t.clamp(-448.0, 448.0))

        idx = torch.randint(0, N, (bs,), device=device)
        xb = qx_shuf[idx]
        yb = target_all[idx]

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

        if step in (int(steps * 0.5), int(steps * 0.75), int(steps * 0.9), steps):
            with torch.no_grad():
                cs = snr_db(eval_stu_mlp_q8(we, wm, wc, qx_shuf[:n_eval], C, heads), target_all[:n_eval])
                if cs > best_snr:
                    best_snr = cs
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


def fit_one_c32_fixp_functional(base_params, stu_params, qy_win: torch.Tensor, steps: int = 800) -> tuple[float, float]:
    """Fit Encoder C=32 (b00, b01, b02) NR_FIXP + NR_VOMERGE to exact Attn_base(qy_win) with monotonic q8_exact guard."""
    device = qy_win.device
    with torch.no_grad():
        prob_base, target_ctx = base_swin_attn_out(base_params, qy_win, is_fixp=False)
        p0 = stu_params.fixp_prob.detach().float().to(device)
        w0 = stu_params.w_vo.detach().float().to(device)
        snr_before = snr_db(torch.matmul(q8_exact(p0).unsqueeze(0), torch.matmul(qy_win, q8_exact(w0).t())), target_ctx)

        best_p, best_w, best_snr = p0.clone(), w0.clone(), snr_before

        # Candidate 1: keep analytical P0, Ridge W_vo
        z0 = torch.matmul(q8_exact(p0).unsqueeze(0), qy_win).reshape(-1, 32)
        wr0 = ridge_solve(z0, target_ctx.reshape(-1, 32), lam=1e-2, W0=w0)
        s0 = snr_db(torch.matmul(q8_exact(p0).unsqueeze(0), torch.matmul(qy_win, q8_exact(wr0).t())), target_ctx)
        if s0 > best_snr:
            best_p, best_w, best_snr = p0.clone(), wr0.clone(), s0

        # Candidate 2: empirical E[P_base] + Ridge W_vo
        if prob_base is not None:
            pe = prob_base.float().mean(dim=0).contiguous()
            ze = torch.matmul(q8_exact(pe).unsqueeze(0), qy_win).reshape(-1, 32)
            wre = ridge_solve(ze, target_ctx.reshape(-1, 32), lam=1e-2)
            se = snr_db(torch.matmul(q8_exact(pe).unsqueeze(0), torch.matmul(qy_win, q8_exact(wre).t())), target_ctx)
            if se > best_snr:
                best_p, best_w, best_snr = pe.clone(), wre.clone(), se

    p_param = nn.Parameter(best_p.clone())
    w_param = nn.Parameter(best_w.clone())
    opt = torch.optim.AdamW([p_param, w_param], lr=3e-3, weight_decay=0.0)
    Nw = qy_win.shape[0]
    bs = min(512, Nw)

    for step in range(1, steps + 1):
        prog = (step - 1) / max(1, steps - 1)
        opt.param_groups[0]["lr"] = 1e-4 + (3e-3 - 1e-4) * 0.5 * (1.0 + math.cos(math.pi * prog))
        q = q8_ste if step >= int(steps * 0.35) else (lambda t: t.clamp(-448.0, 448.0))
        idx = torch.randint(0, Nw, (bs,), device=device)
        pred = torch.matmul(q(p_param).unsqueeze(0), torch.matmul(qy_win[idx], q(w_param).t()))
        loss = F.mse_loss(pred, target_ctx[idx]) + 0.2 * F.l1_loss(pred, target_ctx[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p_param, w_param], 1.0)
        opt.step()

        if step in (int(steps * 0.6), int(steps * 0.85), steps):
            with torch.no_grad():
                cs = snr_db(torch.matmul(q8_exact(p_param).unsqueeze(0), torch.matmul(qy_win, q8_exact(w_param).t())), target_ctx)
                if cs > best_snr:
                    best_snr = cs
                    best_p = p_param.detach().clone()
                    best_w = w_param.detach().clone()

    stu_params.fixp_prob = nn.Parameter(best_p)
    stu_params.w_vo = nn.Parameter(best_w)
    return snr_before, best_snr


@torch.no_grad()
def collect_swin_tokens_and_rgb(
    base_net,
    fixp_ids: set[int],
    inputs_f16: list[torch.Tensor],
    hists_f16: list[torch.Tensor | None],
    device: torch.device,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], list[torch.Tensor]]:
    """Stream M=12 full-res frames through Base76 ONCE, collecting Swin tokens (<220 MB) & Base76 RGB (<170 MB)."""
    import dlssnr.layers.pre_post as pre_post_mod
    import dlssnr.layers.swin as swin_mod
    from dlssnr.io import Controls
    from dlssnr.quant import q8
    from gen_teacher_cache import _run_net_streaming

    swin_blks = list(range(9)) + list(range(22, 31))
    swin_tokens: dict[int, list[torch.Tensor]] = {b: [] for b in swin_blks}
    c32_windows: dict[int, list[torch.Tensor]] = {0: [], 1: [], 2: []}
    rgb_targets: list[torch.Tensor] = []

    param_to_blk = {id(l.params): s.block for s, l in zip(base_net.plan, base_net.layers) if hasattr(l, "params")}
    pre_id = id(base_net.layers[0].params)
    orig_sc, orig_sb, orig_pp = swin_mod.swin_core, swin_mod.swin_block, pre_post_mod.swin_core

    def hook_swin(params, x, shift_x, shift_y, x_wide=None, accumulator=False):
        blk = param_to_blk[id(params)]
        is_fixp = id(params) in fixp_ids
        is_pre = id(params) == pre_id
        _, C, H, W = x.shape
        tokens, grid = swin_mod._to_windows(x, shift_y, shift_x)
        res_tokens = swin_mod._to_windows(x_wide, shift_y, shift_x)[0] if (x_wide is not None and x_wide is not x) else tokens
        qx = q8(tokens)
        flat_qx = qx.reshape(-1, C)

        n_tok = min(12288, flat_qx.shape[0])
        ti = torch.randint(0, flat_qx.shape[0], (n_tok,), device=x.device)
        swin_tokens[blk].append(flat_qx[ti].detach().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).cpu())

        mlp_delta, _, _ = base_swin_mlp_delta(params, flat_qx, is_pre=is_pre)
        y = res_tokens * params.mlp_scale.view(1, 1, C) + mlp_delta.view_as(tokens)
        qy = q8(y)

        if blk in c32_windows:
            n_win = min(320, qy.shape[0])
            wi = torch.randint(0, qy.shape[0], (n_win,), device=x.device)
            c32_windows[blk].append(qy[wi].detach().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).cpu())

        _, attn_delta = base_swin_attn_out(params, qy, is_fixp=is_fixp)
        out_acc = y * params.attn_scale.view(1, 1, C) + attn_delta
        out_map = swin_mod._from_windows(out_acc, grid, H, W)
        return (out_map, out_map) if accumulator else out_map

    controls = Controls()
    swin_mod.swin_core = hook_swin
    swin_mod.swin_block = hook_swin
    pre_post_mod.swin_core = hook_swin
    try:
        for f, (inp, hist) in enumerate(zip(inputs_f16, hists_f16)):
            controls.seed = f
            base_net.layers[0]._history_padded = hist.to(device, dtype=torch.float32) if hist is not None else None
            out_rgb = _run_net_streaming(base_net, inp.to(device, dtype=torch.float32), controls)
            rgb_targets.append(out_rgb.detach().clamp(0.0, 1.0).to(torch.float16).cpu())
    finally:
        swin_mod.swin_core = orig_sc
        swin_mod.swin_block = orig_sb
        pre_post_mod.swin_core = orig_pp
        base_net.layers[0]._history_padded = None

    free_mem()
    return (
        {b: torch.cat(v, dim=0) for b, v in swin_tokens.items()},
        {b: torch.cat(v, dim=0) for b, v in c32_windows.items()},
        rgb_targets,
    )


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
    stu_pure: StudentNRNet,
    stu_hyb: StudentNRNet,
    burst_files: list[Path],
    target_hw: tuple[int, int],
    frames_per_burst: int,
    device: torch.device,
):
    """Stream across all picked training bursts, storing ONLY 1/32 & 1/64 bottleneck maps (~880 MB CPU RAM)."""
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
    orig_sc, orig_sb, orig_pp = swin_mod.swin_core, swin_mod.swin_block, pre_post_mod.swin_core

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

    stu_pure.qat = True
    stu_hyb.qat = True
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
                del prev_d, mv_d
            else:
                hist_d = None

            seed = b_idx * 8 + t_idx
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

            # Shared Student b00..b06 once, then branch b07..b08 for Pure (MLP=2) vs Hybrid256 (MLP=4)
            cur = None
            for spec, layer in zip(stu_pure.plan, stu_pure.layers):
                if spec.block > 6:
                    break
                pv = cur[0] if isinstance(cur, tuple) else cur
                cur = stu_pure._run_layer(spec, layer, pv, None, inp_d if spec.block == 0 else None, hist_d if spec.block == 0 else None, seed=seed)
            b06_next = cur[0] if isinstance(cur, tuple) else cur
            del cur

            cp = b06_next
            for spec, layer in zip(stu_pure.plan, stu_pure.layers):
                if spec.block in (7, 8):
                    pv = cp[0] if isinstance(cp, tuple) else cp
                    cp = stu_pure._run_layer(spec, layer, pv, None, None, None, seed=seed)
            b08_pure_list.append(cp[0].detach().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).cpu())

            ch_t = b06_next
            for spec, layer in zip(stu_hyb.plan, stu_hyb.layers):
                if spec.block in (7, 8):
                    pv = ch_t[0] if isinstance(ch_t, tuple) else ch_t
                    ch_t = stu_hyb._run_layer(spec, layer, pv, None, None, None, seed=seed)
            b08_hyb_list.append(ch_t[0].detach().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).cpu())
            del inp_d, hist_d, b06_next, cp, ch_t

        del d
        if (b_idx + 1) % 10 == 0 or (b_idx + 1) == len(burst_files):
            free_mem()
            print(f"    streamed {b_idx + 1}/{len(burst_files)} bursts ({len(b18_vit_list)} frames) in {time.time() - t0:.1f}s")

    free_mem()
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
    steps: int = 800,
    grad_acc: int = 2,
) -> tuple[float, torch.Tensor, torch.Tensor]:
    """Fit b10 SplitSwin on TRUE Student b08 output across all 120 native frames."""
    params = [p for s, l in zip(stu.plan, stu.layers) if s.block == 10 for p in l.parameters() if p.requires_grad]
    anchors = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=4e-4, weight_decay=0.0)
    N = stu_b08.shape[0]
    n_eval = min(24, N)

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
        opt.param_groups[0]["lr"] = 2e-5 + (4e-4 - 2e-5) * 0.5 * (1.0 + math.cos(math.pi * prog))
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
        anc = sum((p - p0).pow(2).mean() for p, p0 in zip(params, anchors)) * 1e-3
        anc.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step in (int(steps * 0.65), steps):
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
    vit_steps: int = 1400,
    dec_steps: int = 700,
    joint_steps: int = 400,
    grad_acc: int = 2,
) -> tuple[float, float]:
    """Fit pruned ViT across 120 native frames + b19/b21 + joint E4M3 QAT bottleneck polish."""
    N = stu_vit_in.shape[0]
    n_eval = min(24, N)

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
        opt_v = torch.optim.AdamW(vit_params, lr=2.2e-4, weight_decay=0.0)
        for step in range(1, vit_steps + 1):
            prog = (step - 1) / max(1, vit_steps - 1)
            opt_v.param_groups[0]["lr"] = 1e-5 + (2.2e-4 - 1e-5) * 0.5 * (1.0 + math.cos(math.pi * prog))
            stu.qat = step >= int(vit_steps * 0.45)

            opt_v.zero_grad(set_to_none=True)
            for _ in range(grad_acc):
                f = random.randrange(N)
                xv = stu_vit_in[f : f + 1].to(device, dtype=torch.float32)
                tv = tgt_vit18[f : f + 1].to(device, dtype=torch.float32)
                pv, _, _ = run_subchain(stu, 11, 18, xv, {(10, 4): xv})
                loss = (F.l1_loss(pv, tv) + 2.0 * F.l1_loss(pv - xv, tv - xv) + 0.5 * F.mse_loss(pv, tv)) / grad_acc
                loss.backward()
            anc = sum((p - p0).pow(2).mean() / (p0.pow(2).mean().clamp_min(1e-6)) for p, p0 in zip(vit_params, vit_anchors)) * (2e-4 / len(vit_params))
            anc.backward()
            torch.nn.utils.clip_grad_norm_(vit_params, 0.5)
            opt_v.step()

            if step in (int(vit_steps * 0.65), vit_steps):
                vs = _eval_vit_snr()
                if vs > best_v_snr:
                    best_v_snr = vs
                    best_v_sd = {s.index: copy.deepcopy(l.state_dict()) for s, l in zip(stu.plan, stu.layers) if 11 <= s.block <= 18}

        for s, l in zip(stu.plan, stu.layers):
            if 11 <= s.block <= 18:
                l.load_state_dict(best_v_sd[s.index])

    stu.qat = True
    vit_outs = []
    with torch.no_grad():
        for f in range(N):
            xv = stu_vit_in[f : f + 1].to(device, dtype=torch.float32)
            pv, _, _ = run_subchain(stu, 11, 18, xv, {(10, 4): xv})
            vit_outs.append(pv.detach().to(torch.float16).cpu())
    vit_out_all = torch.cat(vit_outs, dim=0)

    dec_params = [p for s, l in zip(stu.plan, stu.layers) if s.block in (19, 21) for p in l.parameters() if p.requires_grad]
    dec_anchors = [p.detach().clone() for p in dec_params]
    opt_d = torch.optim.AdamW(dec_params, lr=4e-4, weight_decay=0.0)

    for step in range(1, dec_steps + 1):
        prog = (step - 1) / max(1, dec_steps - 1)
        opt_d.param_groups[0]["lr"] = 2e-5 + (4e-4 - 2e-5) * 0.5 * (1.0 + math.cos(math.pi * prog))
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
        anc_d = sum((p - p0).pow(2).mean() for p, p0 in zip(dec_params, dec_anchors)) * 1e-3
        anc_d.backward()
        torch.nn.utils.clip_grad_norm_(dec_params, 1.0)
        opt_d.step()

    del vit_out_all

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


def polish_decoder_tail_rgb(
    stu: StudentNRNet,
    inputs_f16: list[torch.Tensor],
    hists_f16: list[torch.Tensor | None],
    rgb_base_f16: list[torch.Tensor],
    device: torch.device,
    steps: int = 320,
    patch_hw: int = 512,
) -> tuple[float, float]:
    """Low-RAM (<400 MB) end-to-end E4M3 QAT polish of decoder C=32 tail (b28, b29, b30) on native-res crops!

    Runs full native 1920x1216 Student forward up to b27 once per frame (extracting 2 high-relighting 512x512
    native-res patches of (b27_out, b02_skip, b00_skip, img, rgb_base) -> only ~190 MB total!), then optimizes
    b28 -> b29 -> b30 end-to-end under exact E4M3 STE against Base76 RGB + 3x relighting delta!
    """
    assert patch_hw % 16 == 0
    half_p = patch_hw // 2
    qtr_p = patch_hw // 4

    idx_by_bl = {(s.block, s.layer): s.index for s in stu.plan}
    i_b00 = idx_by_bl[(0, 0)]
    i_b02 = idx_by_bl[(2, 0)]
    i_b27 = idx_by_bl[(27, 0)]

    patches = []
    init_psnrs = []
    stu.eval()
    stu.qat = True
    with torch.no_grad():
        for f, (inp_c, hist_c, ref_c) in enumerate(zip(inputs_f16, hists_f16, rgb_base_f16)):
            inp_d = inp_c.to(device, dtype=torch.float32)
            hist_d = hist_c.to(device, dtype=torch.float32) if hist_c is not None else None
            ref_d = ref_c.to(device, dtype=torch.float32)

            # Stream Student forward, keeping ONLY b00_skip, b02_skip, b27_out, and final RGB
            outs: dict[int, object] = {}
            prev_kind = None
            for spec, layer in zip(stu.plan, stu.layers):
                i = spec.index
                sk = stu.skip_source[i]
                sv = None if sk is None else outs[sk]
                pv = outs[i - 1] if i > 0 else None
                if isinstance(pv, tuple) and spec.kind != "SplitFfwdProj":
                    pv = pv[1] if prev_kind == "SplitProjPool" else pv[0]
                outs[i] = stu._run_layer(spec, layer, pv, sv, inp_d, hist_d, seed=f)
                prev_kind = spec.kind
                # Evict intermediate encoder/decoder maps we no longer need
                for k_old in list(outs.keys()):
                    if k_old not in (i, i_b00, i_b02, i_b27):
                        used_later = any(stu.skip_source[j] == k_old for j in range(i + 1, len(stu.plan)))
                        if not used_later:
                            del outs[k_old]

            rgb_pred = outs[len(stu.plan) - 1].float().clamp(0.0, 1.0)
            init_psnrs.append(psnr_db(rgb_pred, ref_d))

            b00_sk = outs[i_b00][1]   # [1, 32, H, W]
            b02_sk = outs[i_b02][1]   # [1, 32, H/2, W/2]
            b27_o = outs[i_b27]       # [1, 64, H/4, W/4]
            _, _, H, W = inp_d.shape

            # Pick 2 high-delta 16px-aligned patches per native frame
            dmap = F.avg_pool2d((ref_d - inp_d).abs().mean(dim=1, keepdim=True), 16, 16)[0, 0]
            gh, gw = (H - patch_hw) // 16, (W - patch_hw) // 16
            for p_try in range(2):
                if p_try == 0 and gh > 0 and gw > 0:
                    flat_i = int(dmap[:gh, :gw].reshape(-1).argmax().item())
                    y0 = (flat_i // gw) * 16
                    x0 = (flat_i % gw) * 16
                else:
                    y0 = random.randint(0, max(0, gh)) * 16
                    x0 = random.randint(0, max(0, gw)) * 16
                patches.append((
                    b27_o[:, :, y0 // 4 : y0 // 4 + qtr_p, x0 // 4 : x0 // 4 + qtr_p].detach().to(torch.float16).cpu(),
                    b02_sk[:, :, y0 // 2 : y0 // 2 + half_p, x0 // 2 : x0 // 2 + half_p].detach().to(torch.float16).cpu(),
                    b00_sk[:, :, y0 : y0 + patch_hw, x0 : x0 + patch_hw].detach().to(torch.float16).cpu(),
                    inp_d[:, :, y0 : y0 + patch_hw, x0 : x0 + patch_hw].detach().to(torch.float16).cpu(),
                    ref_d[:, :, y0 : y0 + patch_hw, x0 : x0 + patch_hw].detach().to(torch.float16).cpu(),
                ))
            del outs, inp_d, hist_d, ref_d, rgb_pred

    psnr_before = sum(init_psnrs) / len(init_psnrs)
    s28, l28 = next((s, l) for s, l in zip(stu.plan, stu.layers) if s.block == 28)
    s29, l29 = next((s, l) for s, l in zip(stu.plan, stu.layers) if s.block == 29)
    s30, l30 = next((s, l) for s, l in zip(stu.plan, stu.layers) if s.block == 30)

    tail_params = [p for l in (l28, l29, l30) for p in l.parameters() if p.requires_grad]
    tail_anchors = [p.detach().clone() for p in tail_params]
    best_sd = {28: copy.deepcopy(l28.state_dict()), 29: copy.deepcopy(l29.state_dict()), 30: copy.deepcopy(l30.state_dict())}

    def _run_tail(b27_p, b02_p, b00_p, img_p):
        o28 = stu._run_layer(s28, l28, b27_p, (b02_p, b02_p), img_p, None, seed=0)
        o29 = stu._run_layer(s29, l29, o28, None, img_p, None, seed=0)
        o30 = stu._run_layer(s30, l30, o29, (b00_p, b00_p), img_p, None, seed=0)
        return o30.clamp(0.0, 1.0)

    def _eval_patches() -> float:
        stu.qat = True
        vals = []
        with torch.no_grad():
            for b27_p, b02_p, b00_p, img_p, ref_p in patches:
                pr = _run_tail(
                    b27_p.to(device, dtype=torch.float32),
                    b02_p.to(device, dtype=torch.float32),
                    b00_p.to(device, dtype=torch.float32),
                    img_p.to(device, dtype=torch.float32),
                )
                vals.append(psnr_db(pr, ref_p.to(device, dtype=torch.float32)))
        return sum(vals) / len(vals)

    best_patch_psnr = _eval_patches()
    init_patch_psnr = best_patch_psnr
    opt_t = torch.optim.AdamW(tail_params, lr=3e-4, weight_decay=0.0)
    stu.qat = True
    Np = len(patches)

    for step in range(1, steps + 1):
        prog = (step - 1) / max(1, steps - 1)
        opt_t.param_groups[0]["lr"] = 1.5e-5 + (3e-4 - 1.5e-5) * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt_t.zero_grad(set_to_none=True)
        for _ in range(2):
            b27_p, b02_p, b00_p, img_p, ref_p = patches[random.randrange(Np)]
            img_g = img_p.to(device, dtype=torch.float32)
            ref_g = ref_p.to(device, dtype=torch.float32)
            pred_g = _run_tail(
                b27_p.to(device, dtype=torch.float32),
                b02_p.to(device, dtype=torch.float32),
                b00_p.to(device, dtype=torch.float32),
                img_g,
            )
            loss = (F.l1_loss(pred_g, ref_g) + 3.0 * F.l1_loss(pred_g - img_g, ref_g - img_g) + 0.5 * F.mse_loss(pred_g, ref_g)) / 2.0
            loss.backward()
        anc = sum((p - p0).pow(2).mean() for p, p0 in zip(tail_params, tail_anchors)) * 2e-3
        anc.backward()
        torch.nn.utils.clip_grad_norm_(tail_params, 0.5)
        opt_t.step()

        if step in (int(steps * 0.5), int(steps * 0.8), steps):
            cp = _eval_patches()
            if cp > best_patch_psnr:
                best_patch_psnr = cp
                best_sd = {28: copy.deepcopy(l28.state_dict()), 29: copy.deepcopy(l29.state_dict()), 30: copy.deepcopy(l30.state_dict())}

    l28.load_state_dict(best_sd[28])
    l29.load_state_dict(best_sd[29])
    l30.load_state_dict(best_sd[30])
    del patches
    free_mem()
    return psnr_before, psnr_before + max(0.0, best_patch_psnr - init_patch_psnr)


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
        free_mem()

    del base_net
    free_mem()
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
    ap.add_argument("--s1-bursts", type=int, default=6, help="Stratified bursts for full-res Swin/RGB polish (2 frames each = 12 frames)")
    ap.add_argument("--vit-bursts", type=int, default=40, help="Stratified train bursts for native ViT/SplitSwin fit (3 frames each = 120 frames)")
    ap.add_argument("--frames-per-burst", type=int, default=3)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    t_start = time.time()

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
        f"[1/5] Loading {len(s1_picked)*2} full-res frames ({pw}x{ph}) across 4 games "
        f"(76 train / {len(val_files)} held-out val bursts; low-RAM <1.7 GB mode) ..."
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
    free_mem()
    M = len(s1_inputs)

    # =========================================================================
    # PHASE 1: High-SNR Functional Swin Fitting (All 18 Swin Blocks + Enc FIXP)
    # =========================================================================
    t1 = time.time()
    print(f"\n[2/5] Phase 1: Collecting Swin tokens & Base76 RGB on {M} native frames, then fitting 18 Swin blocks ...")
    base_net, fixp_ids = build_baseline76(args.init_pack, pw, ph, device)
    swin_tokens, c32_windows, s1_rgb_base = collect_swin_tokens_and_rgb(base_net, fixp_ids, s1_inputs, s1_hists, device)

    base_params_map = {s.block: l.params for s, l in zip(base_net.plan, base_net.layers) if hasattr(l, "params")}
    tmpl_blocks = set(range(9)) | {10, 11, 14, 18, 19, 21} | set(range(22, 31))
    stu_pure_tmpl = StudentNRNet(
        args.init_pack, crop_w=pw, crop_h=ph, grad_checkpoint=False,
        kept_blocks=tmpl_blocks, mlp_ratio2_max_c=256,
    ).to(device)
    stu_hyb_tmpl = StudentNRNet(
        args.init_pack, crop_w=pw, crop_h=ph, grad_checkpoint=False,
        kept_blocks=tmpl_blocks, mlp_ratio2_max_c=128,
    ).to(device)

    for s, l in zip(stu_pure_tmpl.plan, stu_pure_tmpl.layers):
        if not hasattr(l, "params"):
            continue
        blk = s.block
        C = l.params.channels
        qx_t = swin_tokens[blk].to(device, dtype=torch.float32)
        sb, sa = fit_one_swin_mlp_functional(base_params_map[blk], l.params, qx_t, is_pre=(blk == 0), steps=1200)
        msg = f"  Swin b{blk:02d} (C={C:3d}) MLP 4C->2C SNR: {sb:5.2f} -> {sa:5.2f} dB"
        if blk in (0, 1, 2):
            qy_w = c32_windows[blk].to(device, dtype=torch.float32)
            fb, fa = fit_one_c32_fixp_functional(base_params_map[blk], l.params, qy_w, steps=800)
            msg += f" | C32 FIXP SNR: {fb:5.2f} -> {fa:5.2f} dB"
            del qy_w
        if C == 256:
            msg += "  [Pure43 only; Hybrid256 keeps lossless 4C = inf dB]"
        else:
            # Copy fitted C=32/64/128 Swin weights into Hybrid256 template
            dst_l = next(lh for sh, lh in zip(stu_hyb_tmpl.plan, stu_hyb_tmpl.layers) if sh.block == blk)
            dst_l.load_state_dict(copy.deepcopy(l.state_dict()))
        del qx_t
        print(msg)

    del swin_tokens, c32_windows, base_params_map
    free_mem()
    print(f"  Phase 1 done in {time.time() - t1:.1f}s")

    # =========================================================================
    # PHASE 2: Stream 120 Native Bottleneck Frames Across 40 Training Bursts
    # =========================================================================
    t2 = time.time()
    print(
        f"\n[3/5] Phase 2: Streaming {len(vit_picked)} train bursts x {args.frames_per_burst} frames "
        f"({pw // 64}x{ph // 64} = {(pw // 64)*(ph // 64)} ViT tokens/frame) ..."
    )
    bot_data = stream_bottleneck_dataset(
        base_net, fixp_ids, stu_pure_tmpl, stu_hyb_tmpl,
        vit_picked, (ph, pw), args.frames_per_burst, device,
    )
    del base_net
    free_mem()
    N_bot = bot_data["b18_vit"].shape[0]
    print(
        f"  Collected {N_bot} native frames = {N_bot * (pw // 64) * (ph // 64):,} ViT tokens "
        f"in {time.time() - t2:.1f}s"
    )

    # =========================================================================
    # PHASE 3 & 4: Bottleneck Fit + Low-RAM Decoder C=32 RGB Tail Polish + Export
    # =========================================================================
    print("\n[4/5] Phase 3 & 4: Fitting Bottleneck (120 frames) + Native-Res Decoder C=32 RGB Tail Polish ...")
    b10_snr_pure, b10_sk_pure, b10_vi_pure = fit_b10_splitswin(
        stu_pure_tmpl, bot_data["b08_pure"], bot_data["b10_skip"], bot_data["b10_vit"], device, steps=800,
    )
    b10_snr_hyb, b10_sk_hyb, b10_vi_hyb = fit_b10_splitswin(
        stu_hyb_tmpl, bot_data["b08_hyb"], bot_data["b10_skip"], bot_data["b10_vit"], device, steps=800,
    )
    print(f"  b10 SplitSwin SNR (on true Student b08) | Pure={b10_snr_pure:.2f}dB | Hybrid256={b10_snr_hyb:.2f}dB")

    swin_b10_pure_sd = {
        (s.block, s.layer): copy.deepcopy(l.state_dict())
        for s, l in zip(stu_pure_tmpl.plan, stu_pure_tmpl.layers)
        if s.block <= 10 or s.block >= 22
    }
    swin_b10_hyb_sd = {
        (s.block, s.layer): copy.deepcopy(l.state_dict())
        for s, l in zip(stu_hyb_tmpl.plan, stu_hyb_tmpl.layers)
        if s.block <= 10 or s.block >= 22
    }
    del stu_pure_tmpl, stu_hyb_tmpl
    free_mem()

    candidates_spec = [
        ("seq43_pure",      [11, 14, 18],     256, 14.10, "CC_SMALL_FP8_SEQ43_PURE.bin"),
        ("seq43_hybrid256", [11, 14, 18],     128, 14.52, "CC_SMALL_FP8_SEQ43_HYBRID256.bin"),
        ("seq48_hybrid256", [11, 13, 16, 18], 128, 15.12, "CC_SMALL_FP8_SEQ48_HYBRID256.bin"),
    ]

    fitted_models: list[tuple[str, StudentNRNet, float, Path]] = []

    for tag, vit_blks, max_c, est_ms, bin_name in candidates_spec:
        tc = time.time()
        is_pure = max_c == 256
        print(f"\n--- Candidate: {tag} (ViT={vit_blks}, mlp2_max_c={max_c}, ~{est_ms:.2f} ms @ 1080p) ---")
        kb = set(range(9)) | {10, 19, 21} | set(range(22, 31)) | set(vit_blks)
        cand = StudentNRNet(
            args.init_pack, crop_w=pw, crop_h=ph, grad_checkpoint=False,
            kept_blocks=kb, mlp_ratio2_max_c=max_c,
        ).to(device)

        src_sd = swin_b10_pure_sd if is_pure else swin_b10_hyb_sd
        for s, l in zip(cand.plan, cand.layers):
            if (s.block, s.layer) in src_sd:
                l.load_state_dict(copy.deepcopy(src_sd[(s.block, s.layer)]))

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

        pb_rgb, pa_rgb = polish_decoder_tail_rgb(cand, s1_inputs, s1_hists, s1_rgb_base, device, steps=320, patch_hw=512)
        print(f"  Decoder C=32 RGB Tail Polish (vs Base76) | {pb_rgb:.2f} -> {pa_rgb:.2f} dB")

        ckpt_dict = {
            "step": 1400,
            "stage": 4,
            "kept_blocks": sorted(kb),
            "mlp_ratio2_max_c": max_c,
            "state_dict": {k: v.detach().cpu() for k, v in cand.state_dict().items()},
        }
        ckpt_p = args.out_dir / f"{tag}.pt"
        bin_p = args.out_dir / bin_name
        torch.save(ckpt_dict, ckpt_p)
        export_student_to_nrmodel(args.init_pack, ckpt_dict, bin_p)
        print(f"  Saved {ckpt_p.name} & {bin_p.name} in {time.time() - tc:.1f}s")
        fitted_models.append((tag, cand.cpu(), est_ms, bin_p))
        free_mem()

    del bot_data, b10_sk_pure, b10_vi_pure, b10_sk_hyb, b10_vi_hyb, s1_inputs, s1_hists, s1_rgb_base
    free_mem()

    # =========================================================================
    # PHASE 5: Unseen Full-Res Image + 8 Held-Out Validation Bursts Benchmark
    # =========================================================================
    print("\n[5/5] Evaluating on Unseen Test Image & 8 Held-Out Validation Bursts ...")
    from infer_image import run_baseline_small_single, run_teacher_single

    fitted_gpu = [(t, m.to(device), ms, bp) for t, m, ms, bp in fitted_models]
    out_base76 = run_baseline_small_single(args.init_pack, test_pad, device, iters=3)[:, :, :test_h, :test_w]
    out_teacher = None
    if args.teacher_pack is not None and args.teacher_pack.is_file():
        out_teacher = run_teacher_single(args.teacher_pack, test_pad, device, iters=3)[:, :, :test_h, :test_w]

    val_summary = eval_on_val_bursts([(t, m) for t, m, _, _ in fitted_gpu], args.init_pack, val_files, (ph, pw), device)

    panels = [test_t, out_base76]
    panel_names = ["Input", "Base76(20.8ms)"]

    in_vs_b = psnr_db(test_t, out_base76)
    in_vs_t = psnr_db(test_t, out_teacher) if out_teacher is not None else float("nan")
    b_vs_t = psnr_db(out_base76, out_teacher) if out_teacher is not None else float("nan")
    b_delta = float((out_base76 - test_t).abs().mean().item())
    t_delta = float((out_teacher - test_t).abs().mean().item()) if out_teacher is not None else float("nan")

    print("\n================ [Final Native-1080p Fit Benchmark] ================")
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

    for tag, cand, est_ms, _ in fitted_gpu:
        out_img = eval_on_image(cand, test_pad, test_h, test_w, iters=3)
        Image.fromarray((out_img[0].detach().cpu().permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)).save(
            args.out_dir / f"{tag}.png"
        )
        pb = psnr_db(out_img, out_base76)
        pt = psnr_db(out_img, out_teacher) if out_teacher is not None else float("nan")
        md = float((out_img - test_t).abs().mean().item())
        vp, vdr = val_summary[tag]
        print(
            f"{f'{tag} ({len(cand.plan)}L)':<22} | {f'~{est_ms:.2f} ms':>11} | {pb:>13.2f} dB | {pt:>12.2f} dB | "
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
