#!/usr/bin/env python3
"""Trainable 43-layer pruned Student built directly on dlssnr-pytorch's NRNet.

Exact architecture locked in Step 0 / M0.5 (13.26 ms GPU @ 1080p on Radeon 8060S):
  - Kept blocks: 0..8, 10, 11..13 (ViT 3 blocks), 19, 21, 22..30 (43 layers total)
  - Dropped blocks: 9 (enc C=512), 14..18 (5 ViT blocks), 20 (dec C=512)
  - Swin C=32/64/128/256 MLP: NR_MLP_RATIO=2 (4C -> 2C), ReLU (NR_SACT=1)
  - All 6 C=32 blocks (0, 1, 2, 28, 29, 30): NR_FIXP=1 + NR_VOMERGE=1
      P: learnable [64, 64] fixed probability table
      W_vo: learnable [32, 32] merged V*Wo projection stored in qkv[64:96]
"""
from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as grad_ckpt

from nr_io import E4M3_MAX, EXP_OFFSET, EXP_SLOPE, load_nrmodel_as_weights, q8_ste


def _clamp_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Keep unnormalized 43-layer activations inside the E4M3 range [-448, 448] without rounding."""
    return x.clamp(-E4M3_MAX, E4M3_MAX)

# Disable Triton/torch.compile inside dlssnr-pytorch so PyTorch autograd + grad_ckpt + STE QAT work cleanly
os.environ.setdefault("DLSS5_TRITON", "0")
torch._dynamo.config.disable = True
os.environ.setdefault("DLSS5_COMPILE", "0")

KEPT_BLOCKS = {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 19, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30}
FIXP_C32_BLOCKS = {0, 1, 2, 28, 29, 30}
DECODER_FIXP_BLOCKS = {28, 29, 30}  # already NR_FIXP + NR_VOMERGE in CC_SMALL_FP8_EXPERIMENTAL.bin


def _promote_buffers_to_params(module: nn.Module, skip_names: set[str] | None = None) -> None:
    """Convert float buffers on a module tree to trainable nn.Parameters."""
    skip = skip_names or set()
    for sub in module.modules():
        for name, buf in list(sub._buffers.items()):
            if buf is None or name in skip or not buf.is_floating_point():
                continue
            del sub._buffers[name]
            sub.register_parameter(name, nn.Parameter(buf.detach().clone().float()))


def _prune_swin_mlp_ratio2(params) -> None:
    """Head-symmetric L2-norm channel pruning: hidden 4C -> 2C (per-head 128 -> 64)."""
    C = params.channels
    heads = params.heads
    old_hg = (4 * C) // heads  # 128
    new_hg = (2 * C) // heads  # 64

    expand = params.expand.detach().float()      # [4C, C]
    contract = params.contract.detach().float()  # [C, C] if heads>1 else [32, 128]
    mid = params.mid.detach().float() if params.mid is not None else None  # [C, 128]

    if heads == 1:
        # C=32: importance = ||expand[h,:]||_2 * ||contract[:,h]||_2
        imp = expand.norm(dim=1) * contract.norm(dim=0)
        keep = torch.topk(imp, k=new_hg, largest=True, sorted=False).indices.sort().values
        params.expand = nn.Parameter(expand[keep].contiguous())
        params.contract = nn.Parameter(contract[:, keep].contiguous())
    else:
        hd = C // heads
        exp_chunks = []
        mid_chunks = []
        for g in range(heads):
            e_g = expand[g * old_hg : (g + 1) * old_hg]        # [128, C]
            m_g = mid[g * hd : (g + 1) * hd]                   # [hd, 128]
            imp = e_g.norm(dim=1) * m_g.norm(dim=0)
            keep = torch.topk(imp, k=new_hg, largest=True, sorted=False).indices.sort().values
            exp_chunks.append(e_g[keep])
            mid_chunks.append(m_g[:, keep])
        params.expand = nn.Parameter(torch.cat(exp_chunks, dim=0).contiguous())
        params.mid = nn.Parameter(torch.cat(mid_chunks, dim=0).contiguous())


def _init_c32_fixp_vomerge(params, block: int) -> None:
    """Attach learnable fixp_prob [64, 64] and w_vo [32, 32] for NR_FIXP + NR_VOMERGE C=32 blocks."""
    qkv = params.qkv.detach().float()          # [96, 32]
    out_proj = params.out_proj.detach().float()  # [32, 32]
    exp_bias = params.exp_bias.detach().float()  # [1, 64, 64]

    if block in DECODER_FIXP_BLOCKS:
        # CC_SMALL_FP8_EXPERIMENTAL already stores trained P in exp_bias and W_vo in qkv[64:96]
        prob = exp_bias[0].clone()
        w_vo = qkv[64:96].clone()
    else:
        # Encoder C=32 (blocks 0, 1, 2): derive initial row-stochastic P from the exact exponent ramp
        # 2^(32 * (clamp(exp_bias, 1.03125, 1.5693359375) - 1) - 15), and exact merge W_vo = out_proj @ W_v
        ramp = exp_bias[0].clamp(1.03125, 1.5693359375)
        w = torch.exp2(32.0 * (ramp - 1.0) - 15.0)
        prob = (w / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)).contiguous()
        w_vo = (out_proj @ qkv[64:96]).contiguous()

    params.fixp_prob = nn.Parameter(prob)
    params.w_vo = nn.Parameter(w_vo)
    # Keep qkv / out_proj frozen (dead under NR_FIXP + NR_VOMERGE)
    params.qkv.requires_grad_(False)
    params.out_proj.requires_grad_(False)
    params.exp_bias.requires_grad_(False)
    params.head_scale.requires_grad_(False)


def _student_swin_core(params, x: torch.Tensor, shift_x: int, shift_y: int,
                       x_wide: torch.Tensor | None = None,
                       qat: bool = False, accumulator: bool = False):
    """Differentiable Swin block body matching step0-bench (NR_MLP_RATIO=2, ReLU, NR_FIXP+NR_VOMERGE on C=32)."""
    from dlssnr.layers.swin import (
        EXP_HIGH, EXP_LOW, HEAD_DIM, NORM_FLOOR, SUM_FLOOR, TOKENS, _from_windows, _to_windows,
    )

    q = q8_ste if qat else _clamp_e4m3
    _, C, H, W = x.shape
    heads = params.heads
    tokens, grid = _to_windows(x, shift_y, shift_x)  # [Nwin, 64, C]
    if x_wide is not None and x_wide is not x:
        res_tokens, _ = _to_windows(x_wide, shift_y, shift_x)
    else:
        res_tokens = tokens
    qx = q(tokens)

    # --- Stage 1: MLP with ReLU (NR_SACT=1) and NR_MLP_RATIO=2 ---
    we = q(params.expand)
    h = F.relu(torch.matmul(qx, we.t()))
    qh = q(h)
    if heads > 1:
        hd = C // heads
        hg = we.shape[0] // heads
        # Block-diagonal middle projection per head
        qh_g = qh.view(-1, TOKENS, heads, hg)
        wm = q(params.mid).view(heads, hd, hg)
        mid_out = torch.einsum("nthk,hdk->nthd", qh_g, wm).reshape(-1, TOKENS, C)
        wc = q(params.contract)
        mlp_out = torch.matmul(q(mid_out), wc.t())
    else:
        wc = q(params.contract)
        mlp_out = torch.matmul(qh, wc.t())

    y = res_tokens * params.mlp_scale.view(1, 1, C) + mlp_out

    # --- Stage 2: Window Attention ---
    qy = q(y)
    if hasattr(params, "fixp_prob"):
        # NR_FIXP=1 + NR_VOMERGE=1: out = ars * y + P @ (q(y) @ W_vo^T)
        p_mat = q(params.fixp_prob)
        v_proj = torch.matmul(qy, q(params.w_vo).t())  # [Nwin, 64, 32]
        ctx = torch.matmul(p_mat.unsqueeze(0), v_proj)
        out_acc = y * params.attn_scale.view(1, 1, C) + ctx
    else:
        # Standard multi-head attention (C=64/128/256)
        wqkv = q(params.qkv)
        qkv = torch.matmul(qy, wqkv.t()).view(-1, TOKENS, heads, 3, HEAD_DIM)
        Q, K, V = qkv[:, :, :, 0, :], qkv[:, :, :, 1, :], qkv[:, :, :, 2, :]
        # L2-normalized Q/K and exact exponent ramp in fp32:
        # dlssnr swin.py bit-shift ((ramp_f16 & 0x3FF) << 5) == 2^(32 * (ramp - 1.0) - 15.0)
        norm_floor = max(float(NORM_FLOOR), 1e-6)
        sum_floor = max(float(SUM_FLOOR), 1e-6)
        Qf = Q.float()
        Kf = K.float()
        Qf = Qf / torch.sqrt((Qf * Qf).sum(dim=-1, keepdim=True) + norm_floor)
        Kf = Kf / torch.sqrt((Kf * Kf).sum(dim=-1, keepdim=True) + norm_floor)
        Qf = q(Qf * params.head_scale.float().view(1, 1, heads, 1))
        Kf = q(Kf)
        # [Nwin, heads, 64, 64]
        logits = torch.einsum("nqhd,nkhd->nhqk", Qf, Kf)
        ramp = (logits * EXP_SLOPE + params.exp_bias.float().unsqueeze(0)).clamp(EXP_LOW, EXP_HIGH)
        prob_w = torch.exp2(32.0 * (ramp - 1.0) - 15.0)
        prob = q(prob_w / prob_w.sum(dim=-1, keepdim=True).clamp_min(sum_floor)).to(V.dtype)
        V = q(V)
        ctx = torch.einsum("nhqk,nkhd->nqhd", prob, V).reshape(-1, TOKENS, C)
        out_acc = y * params.attn_scale.view(1, 1, C) + torch.matmul(q(ctx), q(params.out_proj).t())

    out_map = _from_windows(out_acc, grid, H, W)
    if accumulator:
        return out_map, out_map
    return out_map


class StudentNRNet(nn.Module):
    """Differentiable pruned Student (default 43L, or configurable kept_blocks) ready for distillation & NRMODEL1 export."""

    def __init__(
        self,
        init_pack: str | Path,
        crop_w: int = 512,
        crop_h: int = 512,
        grad_checkpoint: bool = True,
        kept_blocks: set[int] | None = None,
        mlp_ratio2_max_c: int = 256,
    ):
        super().__init__()
        from dlssnr.model import NRNet

        self.kept_blocks = set(KEPT_BLOCKS if kept_blocks is None else kept_blocks)
        self.mlp_ratio2_max_c = int(mlp_ratio2_max_c)
        weights = load_nrmodel_as_weights(init_pack, network="small")
        full = NRNet(weights, crop_w, crop_h, network="small")

        # 1. Filter plan & layers to self.kept_blocks
        kept_specs, kept_layers = [], []
        for spec, layer in zip(full.plan, full.layers):
            if spec.block in self.kept_blocks:
                kept_specs.append(spec)
                kept_layers.append(layer)

        # Re-index kept specs cleanly (LayerSpec is a frozen dataclass)
        reindexed_specs = []
        for new_idx, (spec, layer) in enumerate(zip(kept_specs, kept_layers)):
            updates = {"index": new_idx}
            if spec.kind == "DecInputUpsample":
                updates["skip_block"] = 10
            new_spec = dataclasses.replace(spec, **updates)
            reindexed_specs.append(new_spec)
            if hasattr(layer, "spec"):
                layer.spec = new_spec

        self.plan = reindexed_specs
        self.layers = nn.ModuleList(kept_layers)
        self.skip_source = self._build_skip_sources()
        self.grad_checkpoint = grad_checkpoint
        self.qat = False

        # 2. Strip @torch.no_grad() from dlssnr-pytorch layer forwards so autograd flows end-to-end
        for sub in self.modules():
            fn = type(sub).forward
            while hasattr(fn, "__wrapped__"):
                fn = fn.__wrapped__
            if fn is not type(sub).forward:
                sub.forward = fn.__get__(sub, type(sub))

        # 3. Promote exportable weight buffers to trainable nn.Parameters
        _promote_buffers_to_params(
            self,
            skip_names={
                "_noise", "lift", "expand_in", "expand_hidden", "contract",
                "exp_bias", "head_scale", "bias", "scale", "temperature",
            },
        )
        for spec, layer in zip(self.plan, self.layers):
            if hasattr(layer, "params"):
                if layer.params.channels <= self.mlp_ratio2_max_c:
                    _prune_swin_mlp_ratio2(layer.params)
                if spec.block in FIXP_C32_BLOCKS:
                    _init_c32_fixp_vomerge(layer.params, spec.block)

        # Keep controls handy
        from dlssnr.io import Controls
        self.controls = Controls()

        # Discover EVERY module attribute across dlssnr.* that aliases q8/round8 or swin_core/swin_block,
        # plus ViT / SplitSwin non-differentiable bit-shift exponentials
        import dlssnr.layers.split_swin as _ss_mod
        import dlssnr.layers.swin as _swin_mod
        import dlssnr.layers.vit as _vit_mod
        import dlssnr.quant as _quant_mod
        self._orig_q8 = _quant_mod.q8
        self._orig_swin_core = _swin_mod.swin_core
        self._orig_swin_block = _swin_mod.swin_block
        self._vit_mod = _vit_mod
        self._orig_vit_exp = _vit_mod._approximate_exp
        self._ss_cls = _ss_mod.SplitQKVAttn
        self._orig_ss_exp = _ss_mod.SplitQKVAttn.__dict__["exponential"]
        self._q8_targets: list[tuple[object, str, object]] = []
        self._swin_targets: list[tuple[object, str, object]] = []
        for mod_name, mod in list(sys.modules.items()):
            if mod is None or not (mod_name == "dlssnr" or mod_name.startswith("dlssnr.")):
                continue
            for attr_name, attr_val in list(vars(mod).items()):
                if attr_val is self._orig_q8 or (attr_name in ("q8", "round8") and callable(attr_val)):
                    self._q8_targets.append((mod, attr_name, attr_val))
                elif attr_val is self._orig_swin_core or attr_val is self._orig_swin_block or (
                    attr_name in ("swin_core", "swin_block") and callable(attr_val)
                ):
                    self._swin_targets.append((mod, attr_name, attr_val))

    def _build_skip_sources(self) -> list[int | None]:
        index = {(s.block, s.layer): s.index for s in self.plan}
        sorted_vit = sorted(b for b in self.kept_blocks if 11 <= b <= 18)
        prev_vit = {b: (10 if idx_v == 0 else sorted_vit[idx_v - 1]) for idx_v, b in enumerate(sorted_vit)}
        sources: list[int | None] = []
        for s in self.plan:
            src = None
            if s.kind in ("SplitProj", "SplitProjPool", "SplitFinalHead"):
                src = index[s.block, 1 if s.kind != "SplitFinalHead" else 3]
            elif s.kind == "VitFfnContract":
                src = index[prev_vit[s.block], 4]
            elif s.kind == "VitProjection":
                src = index[s.block, 1]
            elif s.skip_block >= 0:
                src = index[s.skip_block, 3 if s.kind == "DecInputUpsample" else 0]
            sources.append(src)
        return sources

    def _run_layer(self, spec, layer, prev, skip_val, image, history, seed: int):
        # Route every swin_core/swin_block, q8/round8, and ViT/SplitSwin softmax exponential through STE/differentiable ops
        qat_flag = self.qat
        new_swin_core = lambda p, x, sx, sy, x_wide=None, accumulator=False: _student_swin_core(
            p, x, sx, sy, x_wide=x_wide, qat=qat_flag, accumulator=accumulator
        )
        new_q8 = q8_ste if qat_flag else _clamp_e4m3

        vit_mod = self._vit_mod
        orig_vit_exp = self._orig_vit_exp

        def diff_vit_exp(logits: torch.Tensor) -> torch.Tensor:
            y = (logits.float() * vit_mod._EXP_SLOPE + vit_mod._EXP_OFFSET).clamp(vit_mod._EXP_LOW, vit_mod._EXP_HIGH)
            smooth = torch.exp2(16.0 * (y - 1.0) - 15.0).to(logits.dtype)
            with torch.no_grad():
                exact = orig_vit_exp(logits)
            return smooth + (exact.to(smooth.dtype) - smooth).detach()

        orig_ss_exp = self._orig_ss_exp

        @classmethod
        def diff_ss_exp(cls, logits: torch.Tensor) -> torch.Tensor:
            y = (logits.float() * cls.EXP_SLOPE + cls.EXP_OFFSET).clamp(cls.EXP_LOW, cls.EXP_HIGH)
            smooth = torch.exp2(32.0 * (y - 1.0) - 15.0)
            with torch.no_grad():
                exact = orig_ss_exp.__func__(cls, logits)
            return smooth + (exact - smooth).detach()

        for mod, attr, _ in self._swin_targets:
            setattr(mod, attr, new_swin_core)
        for mod, attr, _ in self._q8_targets:
            setattr(mod, attr, new_q8)
        vit_mod._approximate_exp = diff_vit_exp
        setattr(self._ss_cls, "exponential", diff_ss_exp)

        try:
            if spec.kind == "PreBlock":
                from dlssnr.layers.pre_post import CONSTANT_FEATURE, _centred_colour

                layer.controls.seed = seed
                _, _, h, w = image.shape
                colour = _centred_colour(image)
                hist = _centred_colour(history) if history is not None else colour
                noise = layer.noise(h, w, image.device).to(colour.dtype)
                konst = torch.full((1, 1, h, w), float(CONSTANT_FEATURE), device=image.device, dtype=colour.dtype)
                zeros = torch.zeros((1, 1, h, w), device=image.device, dtype=colour.dtype)
                cond = (
                    torch.tensor(layer.controls.conditioning(), device=image.device)
                    .to(torch.float16)
                    .to(colour.dtype)
                    .view(1, 5, 1, 1)
                    .expand(1, 5, h, w)
                )
                feats = torch.cat([noise, konst, colour, hist, cond, zeros], dim=1)
                lifted = torch.einsum("ck,bkhw->bchw", layer.lift.to(feats.dtype), feats)
                wide, acc = _student_swin_core(layer.params, lifted, spec.shift_x, spec.shift_y, qat=qat_flag, accumulator=True)
                pooled = F.avg_pool2d(acc, 2, 2)
                return pooled, (q8_ste(wide) if qat_flag else _clamp_e4m3(wide))
            elif spec.kind == "PostBlock":
                up = F.interpolate(prev, scale_factor=2, mode="nearest")
                mixed = up * layer.main_gain + skip_val[1] * layer.skip_gain
                out_feat = _student_swin_core(layer.params, mixed, spec.shift_x, spec.shift_y, qat=qat_flag, accumulator=False)
                delta = torch.einsum("oc,bchw->bohw", layer.project, out_feat)
                return image + 0.25 * delta
            elif spec.kind == "SplitFfwdProj":
                return layer(prev)
            else:
                if spec.kind == "DecInputUpsample" and isinstance(skip_val, tuple):
                    skip_val = skip_val[0]
                return layer(prev, skip_val)
        finally:
            for mod, attr, orig in self._swin_targets:
                setattr(mod, attr, orig)
            for mod, attr, orig in self._q8_targets:
                setattr(mod, attr, orig)
            vit_mod._approximate_exp = orig_vit_exp
            setattr(self._ss_cls, "exponential", orig_ss_exp)

    def forward(self, image: torch.Tensor, history: torch.Tensor | None = None, seed: int = 0) -> torch.Tensor:
        """Forward pass on [1, 3, H, W] (H, W divisible by 64) -> [1, 3, H, W] in [0, 1]."""
        outputs: dict[int, object] = {}
        prev_kind = None
        for spec, layer in zip(self.plan, self.layers):
            i = spec.index
            skip = self.skip_source[i]
            skip_val = None if skip is None else outputs[skip]
            prev = outputs[i - 1] if i > 0 else None
            if isinstance(prev, tuple) and spec.kind != "SplitFfwdProj":
                # SplitProjPool returns (projection_1_32, pooled_1_64); SplitFinalHead wants pooled (tuple[1])!
                prev = prev[1] if prev_kind == "SplitProjPool" else prev[0]

            if self.grad_checkpoint and self.training:
                if not isinstance(prev, tuple) and spec.kind not in ("PreBlock", "SwinDown", "SplitProjPool", "SplitFfwd"):
                    out = grad_ckpt(
                        self._run_layer, spec, layer, prev, skip_val, image, history, seed,
                        use_reentrant=False,
                    )
                else:
                    out = self._run_layer(spec, layer, prev, skip_val, image, history, seed)
            else:
                out = self._run_layer(spec, layer, prev, skip_val, image, history, seed)
            outputs[i] = out
            prev_kind = spec.kind

        final = outputs[len(self.plan) - 1]
        if isinstance(final, tuple):
            final = final[0]
        return final.clamp(0.0, 1.0)
