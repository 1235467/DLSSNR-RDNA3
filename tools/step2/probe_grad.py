#!/usr/bin/env python3
"""Quick 5-second diagnostic to trace requires_grad across all 43 StudentNRNet layers."""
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
    outs = {}
    first_dead = None
    for spec, layer in zip(m.plan, m.layers):
        i = spec.index
        skip = m.skip_source[i]
        sv = None if skip is None else outs[skip]
        pv = outs[i - 1] if i > 0 else None
        if isinstance(pv, tuple) and spec.kind != "SplitFfwdProj":
            pv = pv[0]
        out = m._run_layer(spec, layer, pv, sv, x, None, 0)
        outs[i] = out
        rg = [t.requires_grad for t in out] if isinstance(out, tuple) else out.requires_grad
        print(f"L{i:02d} b{spec.block:02d}l{spec.layer} {spec.kind:<18} requires_grad={rg}")
        if first_dead is None and (rg is False or (isinstance(rg, list) and not all(rg))):
            first_dead = (spec, layer)

    if first_dead is not None:
        spec, layer = first_dead
        print(f"\n--- FIRST DEAD LAYER: {spec.kind} ({type(layer)}) ---")
        print(inspect.getsource(type(layer)))

    import dlssnr.quant as qm
    print("\n--- dlssnr.quant ---")
    print(inspect.getsource(qm))


if __name__ == "__main__":
    main()
