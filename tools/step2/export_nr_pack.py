#!/usr/bin/env python3
"""Export a trained 43-layer Student checkpoint directly to an NRMODEL1 .bin pack.

Compatible with step0-bench / M0.5 shaders (--experimental --mlp-ratio 2 + 6x C=32 NR_FIXP/NR_VOMERGE):
  - Drops unused blocks 9, 14..18, 20
  - Quantizes all trained E4M3 weights to exact uint8 float8_e4m3fn bytes
  - Writes NR_MLP_RATIO=2 shapes (mlp_expand [2C,C], mlp_mid [C,64], mlp_contract [C,C] or [32,64])
  - Encodes all 6 C=32 NR_FIXP tables into swizzled FP16 attn_pos_bias.bin
    (bias = (P - 1.30078125) / 0.044921875) and writes merged W_vo into qkv[64:96]

Usage:
    PYTHONPATH=/path/to/dlssnr-pytorch python3 export_nr_pack.py \
        --base-pack /path/to/CC_SMALL_FP8_EXPERIMENTAL.bin \
        --ckpt /path/to/runs/student43/student_final.pt \
        --out /path/to/CC_SMALL_FP8_PRUNED43.bin
"""
from __future__ import annotations

import argparse
import re
import struct
from pathlib import Path

import torch

from nr_io import (
    encode_e4m3_bytes,
    encode_f16_bytes,
    read_nrmodel_entries,
    swizzle_probs_to_bias_f16,
    swizzle_vit_qkv,
)
from student_model import FIXP_C32_BLOCKS, KEPT_BLOCKS, StudentNRNet

_BLOCK_RE = re.compile(r"block(\d+)\.layer(\d+)\.layer(?:\.([^.]+))?\.bin$")


def _dir_prefix(block: int) -> str:
    if block == 0:
        return "unpacked-preblock"
    if block == 30:
        return "unpacked-postblock"
    if block in (9, 10, 19, 20, 21):
        return "unpacked-splitswin"
    if 11 <= block <= 18:
        return "unpacked-vit"
    return "unpacked"


def _entry_name(block: int, layer: int, tensor_name: str) -> str:
    return f"{_dir_prefix(block)}/block{block}.layer{layer}.layer.{tensor_name}.bin"


def _pack_nrmodel1(entries: dict[str, bytes], out_path: Path) -> None:
    names = sorted(entries.keys())
    header = bytearray(b"NRMODEL1" + struct.pack("<II", len(names), 0))
    for n in names:
        header += struct.pack("<I", len(n.encode("utf-8"))) + n.encode("utf-8") + b"\0" * 16
    off = (len(header) + 255) // 256 * 256
    index = bytearray(b"NRMODEL1" + struct.pack("<II", len(names), 0))
    offsets = []
    for n in names:
        b = entries[n]
        offsets.append(off)
        index += struct.pack("<I", len(n.encode("utf-8"))) + n.encode("utf-8") + struct.pack("<QQ", off, len(b))
        off = (off + len(b) + 255) // 256 * 256
    assert len(index) == len(header)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(index)
        for o, n in zip(offsets, names):
            f.seek(o)
            f.write(entries[n])
    print(f"Wrote {out_path}: {len(names)} entries, {out_path.stat().st_size / 2**20:.2f} MiB")


def export_student_to_nrmodel(base_pack: Path, ckpt_or_path: dict | Path, out_path: Path) -> None:
    # 1. Load checkpoint first so we know kept_blocks & mlp_ratio2_max_c
    ckpt = (
        torch.load(ckpt_or_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt_or_path, (str, Path))
        else ckpt_or_path
    )
    kept_blocks = set(ckpt.get("kept_blocks", KEPT_BLOCKS))
    mlp_ratio2_max_c = int(ckpt.get("mlp_ratio2_max_c", 256))

    # 2. Start from kept-block entries in base pack (preserves untouched metadata/scalars)
    base_entries = read_nrmodel_entries(base_pack)
    out_entries: dict[str, bytes] = {}
    for name, raw in base_entries.items():
        m = _BLOCK_RE.search(name)
        if m and int(m.group(1)) not in kept_blocks:
            continue
        out_entries[name] = raw

    def _set_existing(key: str, val: bytes) -> None:
        if key not in out_entries:
            raise KeyError(f"Export attempted to write non-existent NRMODEL1 entry: {key}")
        out_entries[key] = val

    # 3. Load trained Student checkpoint
    model = StudentNRNet(
        base_pack,
        crop_w=512,
        crop_h=512,
        grad_checkpoint=False,
        kept_blocks=kept_blocks,
        mlp_ratio2_max_c=mlp_ratio2_max_c,
    )
    model_sd = model.state_dict()
    filtered = {k: v for k, v in ckpt["state_dict"].items() if k in model_sd and model_sd[k].shape == v.shape}
    model.load_state_dict(filtered, strict=False)

    # 4. Overwrite trained tensors in NRMODEL1 format
    for spec, layer in zip(model.plan, model.layers):
        b, l = spec.block, spec.layer

        # Swin-family layers (PreBlock, PostBlock, SwinPlain/Down/Up)
        if hasattr(layer, "params"):
            p = layer.params
            _set_existing(_entry_name(b, l, "mlp_expand"), encode_e4m3_bytes(p.expand))
            _set_existing(_entry_name(b, l, "mlp_contract"), encode_e4m3_bytes(p.contract))
            if p.mid is not None:
                _set_existing(_entry_name(b, l, "mlp_mid"), encode_e4m3_bytes(p.mid))

            if b in FIXP_C32_BLOCKS:
                # NR_VOMERGE: write merged W_vo [32, 32] into V rows (64..96) of qkv.bin
                qkv_full = p.qkv.detach().clone()
                qkv_full[64:96, :] = p.w_vo.detach()
                _set_existing(_entry_name(b, l, "qkv"), encode_e4m3_bytes(qkv_full))
                # NR_FIXP: encode P [64, 64] into swizzled FP16 attn_pos_bias.bin
                _set_existing(_entry_name(b, l, "attn_pos_bias"), swizzle_probs_to_bias_f16(p.fixp_prob))
            else:
                _set_existing(_entry_name(b, l, "qkv"), encode_e4m3_bytes(p.qkv))
                _set_existing(_entry_name(b, l, "attn_out_proj"), encode_e4m3_bytes(p.out_proj))

            # Residual scales (preserve 8-entry zero prefix if present in base)
            rs_key = _entry_name(b, l, "residual_scale")
            if rs_key in out_entries:
                rs_orig = torch.frombuffer(bytearray(out_entries[rs_key]), dtype=torch.float16).clone()
                start = 8 if (rs_orig.numel() >= 8 and bool((rs_orig[:8] == 0).all())) else 0
                rs_orig[start : start + p.channels] = p.mlp_scale.detach().cpu().to(torch.float16)
                _set_existing(rs_key, rs_orig.numpy().tobytes())
            ars_key = _entry_name(b, l, "attn_residual_scale")
            if ars_key in out_entries:
                ars_orig = torch.frombuffer(bytearray(out_entries[ars_key]), dtype=torch.float16).clone()
                ars_orig[: p.channels] = p.attn_scale.detach().cpu().to(torch.float16)
                _set_existing(ars_key, ars_orig.numpy().tobytes())

        # Resample projection & upsample_gain on SwinDown / SwinUp
        if hasattr(layer, "resample") and layer.resample is not None:
            _set_existing(_entry_name(b, l, "resample"), encode_e4m3_bytes(layer.resample))
        if hasattr(layer, "gain") and layer.gain is not None and hasattr(layer, "params"):
            ug_key = _entry_name(b, l, "upsample_gain")
            if ug_key in out_entries:
                ug_orig = torch.frombuffer(bytearray(out_entries[ug_key]), dtype=torch.float16).clone()
                n_ug = min(ug_orig.numel(), layer.gain.numel())
                ug_orig[:n_ug] = layer.gain.detach().cpu().reshape(-1)[-n_ug:].to(torch.float16)
                _set_existing(ug_key, ug_orig.numpy().tobytes())

        # PostBlock gains & RGB projection
        if spec.kind == "PostBlock":
            _set_existing(_entry_name(b, l, "main_gain"), encode_f16_bytes(layer.main_gain.reshape(-1)))
            _set_existing(_entry_name(b, l, "skip_gain"), encode_f16_bytes(layer.skip_gain.reshape(-1)))
            op_key = _entry_name(b, l, "out_project")
            op_orig = torch.frombuffer(bytearray(out_entries[op_key]), dtype=torch.float16).clone().reshape(16, 32)
            op_orig[:3, :] = layer.project.detach().cpu().to(torch.float16)
            _set_existing(op_key, op_orig.numpy().tobytes())

        # SplitSwin & ViT & Decoder linear weights
        if spec.kind == "VitQKV":
            inv_key = f"inventory/weights/block{b}.layer{l}.layer.bin"
            w = layer.matmul.weight.detach()
            if inv_key in out_entries:
                hdr = out_entries[inv_key][:128]
                _set_existing(inv_key, swizzle_vit_qkv(hdr, encode_e4m3_bytes(w)))
            else:
                c = w.shape[1]
                _set_existing(_entry_name(b, l, "q"), encode_e4m3_bytes(w[0:c]))
                _set_existing(_entry_name(b, l, "k"), encode_e4m3_bytes(w[c : 2 * c]))
                _set_existing(_entry_name(b, l, "v"), encode_e4m3_bytes(w[2 * c : 3 * c]))
        elif hasattr(layer, "matmul") and hasattr(layer.matmul, "weight"):
            _set_existing(_entry_name(b, l, "weight"), encode_e4m3_bytes(layer.matmul.weight))
        elif hasattr(layer, "weight") and isinstance(layer.weight, torch.Tensor):
            # SplitSwin projections store transposed weight [K, N] -> transpose back to [N, K]
            _set_existing(_entry_name(b, l, "weight"), encode_e4m3_bytes(layer.weight.t()))

        for gattr in ("gain", "skip_weight"):
            gval = getattr(layer, gattr, None)
            if isinstance(gval, torch.Tensor) and not hasattr(layer, "params"):
                gkey = _entry_name(b, l, "skip_weight")
                if gkey in out_entries:
                    _set_existing(gkey, encode_f16_bytes(gval.reshape(-1)))
                break

        if spec.kind in ("SplitQKVAttn", "SplitAttn"):
            _set_existing(_entry_name(b, l, "qkv"), encode_e4m3_bytes(layer.qkv.t()))

    _pack_nrmodel1(out_entries, out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-pack", type=Path, required=True, help="Base CC_SMALL_FP8_EXPERIMENTAL.bin")
    ap.add_argument("--ckpt", type=Path, required=True, help="Trained student_final.pt checkpoint")
    ap.add_argument("--out", type=Path, required=True, help="Output pruned NRMODEL1 .bin pack")
    args = ap.parse_args()
    export_student_to_nrmodel(args.base_pack, args.ckpt, args.out)


if __name__ == "__main__":
    main()
