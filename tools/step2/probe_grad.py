#!/usr/bin/env python3
"""Trace exact grad_fn and gradient magnitudes entering PostBlock and L41."""
from __future__ import annotations

import argparse
import inspect
from pathlib import Path
import torch

from student_model import StudentNRNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-pack", type=Path, required=True)
    args = ap.parse_args()

    m = StudentNRNet(args.init_pack, 512, 512, grad_checkpoint=False).cuda().train()
    x = torch.rand(1, 3, 512, 512, device="cuda")
    m.zero_grad(set_to_none=True)

    outs = {}
    for spec, layer in zip(m.plan, m.layers):
        i = spec.index
        skip = m.skip_source[i]
        sv = None if skip is None else outs[skip]
        pv = outs[i - 1] if i > 0 else None
        if isinstance(pv, tuple) and spec.kind != "SplitFfwdProj":
            pv = pv[0]
        out = m._run_layer(spec, layer, pv, sv, x, None, 0)
        if isinstance(out, tuple):
            for t in out:
                if torch.is_tensor(t) and t.requires_grad:
                    t.retain_grad()
        elif torch.is_tensor(out) and out.requires_grad:
            out.retain_grad()
        outs[i] = out

    y = outs[len(m.plan) - 1].clamp(0.0, 1.0)
    loss = y.float().mean()
    loss.backward()

    for i in [0, 1, 14, 28, 34, 40, 41, 42]:
        spec = m.plan[i]
        o = outs[i]
        t = o[0] if isinstance(o, tuple) else o
        g = None if t.grad is None else float(t.grad.abs().sum().item())
        print(f"L{i:02d} b{spec.block:02d}l{spec.layer} {spec.kind:<16} grad_fn={t.grad_fn} | out.grad.abs.sum={g}")

    print("\n--- L41 source ---")
    print(inspect.getsource(type(m.layers[41])))


if __name__ == "__main__":
    main()
