#!/usr/bin/env python3
"""Verify end-to-end backward gradient flow across all 43 StudentNRNet layers."""
from __future__ import annotations

import argparse
from pathlib import Path
import torch

from student_model import StudentNRNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-pack", type=Path, required=True)
    args = ap.parse_args()

    m = StudentNRNet(args.init_pack, 512, 512, grad_checkpoint=True).cuda().train()
    print("Patched q8/round8 targets:", [(mod.__name__, attr) for mod, attr, _ in m._q8_targets])
    print("Patched swin_core targets:", [(mod.__name__, attr) for mod, attr, _ in m._swin_targets])

    x = torch.rand(1, 3, 512, 512, device="cuda")
    m.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y = m(x)
    y.float().mean().backward()

    n_req = sum(1 for p in m.parameters() if p.requires_grad)
    n_got = sum(1 for p in m.parameters() if p.requires_grad and p.grad is not None and float(p.grad.abs().sum().item()) > 0.0)
    vit_got = sum(
        1 for spec, layer in zip(m.plan, m.layers)
        if spec.block in (11, 12, 13)
        and any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in layer.parameters() if p.requires_grad)
    )
    vit_tot = sum(1 for spec in m.plan if spec.block in (11, 12, 13))
    print(f"[Grad-Flow Check] trainable tensors with non-zero grad: {n_got}/{n_req} | ViT layers with grad: {vit_got}/{vit_tot}")

    dead = [
        f"L{spec.index:02d}(b{spec.block:02d}l{spec.layer}:{spec.kind})"
        for spec, layer in zip(m.plan, m.layers)
        if any(p.requires_grad for p in layer.parameters())
        and not any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in layer.parameters() if p.requires_grad)
    ]
    print(f"Dead layers ({len(dead)}): {dead}")


if __name__ == "__main__":
    main()
