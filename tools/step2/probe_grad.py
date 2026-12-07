#!/usr/bin/env python3
"""Quick 5-second diagnostic to trace backward grad flow with grad_checkpoint=False vs True."""
from __future__ import annotations

import argparse
from pathlib import Path
import torch

from student_model import StudentNRNet


def test_mode(init_pack: Path, grad_ckpt: bool, use_bf16: bool):
    m = StudentNRNet(init_pack, 512, 512, grad_checkpoint=grad_ckpt).cuda().train()
    x = torch.rand(1, 3, 512, 512, device="cuda")
    m.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        y = m(x)
    loss = y.float().mean()
    loss.backward()

    got_layers = []
    dead_layers = []
    for spec, layer in zip(m.plan, m.layers):
        req = [p for p in layer.parameters() if p.requires_grad]
        if not req:
            continue
        has_grad = any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in req)
        tag = f"L{spec.index:02d}(b{spec.block:02d}l{spec.layer}:{spec.kind})"
        (got_layers if has_grad else dead_layers).append(tag)

    print(f"\n=== grad_ckpt={grad_ckpt} bf16={use_bf16} ===")
    print(f"Layers WITH grad ({len(got_layers)}): {got_layers[:8]}{' ...' if len(got_layers) > 8 else ''}")
    print(f"Layers DEAD grad ({len(dead_layers)}): {dead_layers[:10]}{' ...' if len(dead_layers) > 10 else ''}")
    if dead_layers:
        # Print PostBlock main_gain / skip_gain and L41 output grad
        post = m.layers[-1]
        print(f"PostBlock main_gain={post.main_gain.detach().abs().mean().item():.6f}, skip_gain={post.skip_gain.detach().abs().mean().item():.6f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-pack", type=Path, required=True)
    args = ap.parse_args()
    test_mode(args.init_pack, grad_ckpt=False, use_bf16=False)
    test_mode(args.init_pack, grad_ckpt=True, use_bf16=True)


if __name__ == "__main__":
    main()
