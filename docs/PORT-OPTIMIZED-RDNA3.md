# Porting CC_SILVER_AARDWOLD_OPTIMIZED to RDNA3: what it takes

An estimate, not a plan of record: what upstream's `CC_SILVER_AARDWOLD_OPTIMIZED` (0.0.8.3, see the main
README) would need in `linux/shaders/rdna3/`, how much of its speed survives on RX 7000, and where the
risk is. Read with [PORT-STATUS.md](PORT-STATUS.md): that network is RDNA4-only on this branch today.

The numbers below come from the two trees as they are, not from a build of a ported version.

## What the network is made of

Four optimizations; the first four bullets of upstream's description are the ones that are always on
("Quality"). The Optimized layers' int4 tiers are an overlay on top (last section).

| Optimization | What it saves | Where it lands in `linux/shaders/rdna3/` |
| --- | --- | --- |
| `NR_SACT=1` | the Swin MLP activation becomes ReLU (every `fswin_t` pipeline but the pre block's), with MLP weights fitted to reproduce the original's outputs | `nr_act_horner` and `nr_act_horner_b` in `fswin_t.comp`; every path (f16, f32, packed) goes through them |
| `NR_FIXP=1` | a decoder layer's window attention reads one fitted 64x64 probability table instead of QK^T + bias + exp + softmax + normalise | the `pb` build in the C=32 body of `include/fswin_body.glsl`; the table is already written by the host (see below) |
| `NR_VOMERGE=1` | a one-head layer's V and output projections become one matrix; the f32 context is added to the residual instead of being projected | the context store in `fswin_body.glsl` (the PV product) and stage 6 (the output projection) |
| `NR_CONSTH=1` | the C=512 attention heads whose P is 1/64 for every input skip their Q and K projections, the QK^T and the softmax; the result is bit-identical | `attn.comp`'s QKV macros, for the shipping QKSWAP + WPAIR + KOFF shape, plus `include/attn_v_epi.glsl` |

Only `NR_CONSTH` is bit-identical. `NR_SACT` and `NR_FIXP` are fitted approximations, and
`NR_VOMERGE` is exact in real arithmetic (`P (V Wo) = (P V) Wo`) but not bit-exact in the arithmetic this
build runs: its merged V and output weights are fitted at install, and the f32 context is added to the
residual instead of being projected, so the e4m3 quantisation between the context and the projection and
the f32 accumulation order change. It needs its own golden and PSNR/SSIM like the other two; nothing here
is EXACT against `CC_SILVER_AARDWOLD` except `NR_CONSTH`.

`NR_CONSTH` is ported: commit `502ad4f`, 173 of 256 constant heads on the big model, 4K `attn` 9.209 →
5.455 ms (−41 %), frame −4.4 / −3.5 / −3.0 % (three-run median), the small model 0 of 64. The estimate
below is kept as it was written, before the port.

## Per kernel

Effort assumes one engineer who already knows this codebase, with the card available.

### `NR_SACT` - half a day, no risk

Two functions, six lines, identical to RDNA4's. The RDNA3 tree has no `NR_SACT` branch in either today
(`fswin_t.comp`, `nr_act_horner` / `nr_act_horner_b`), and both are the only place an activation is
applied, so the copy is exact. Nothing to tune: it removes instructions and keeps the same shape.

The one thing to check is that the fitted MLP weights (`linux/data/optimized/dlssnr-optimized.delta`) are
arch-neutral. They are: the delta is fitted against the FP8 weights of `CC_SILVER_AARDWOLD`, and the RDNA3
build reproduces the FP8 network's e4m3 values bit for bit, which is the same argument the int4 tables
rest on.

### `NR_FIXP` - two to three days, low risk

The RDNA4 body reads the table into the `pb` fragments in place of the softmax's output; the change is six
lines plus the `#error` guard. RDNA3 forked that section (f16, f32 and packed variants, `NR_QBATCH_ON`,
`NR_QUANT_PAIRED`), so it is six lines in two or three places rather than one.

The host is already done and does not care which architecture it is: `nr_graph.cpp` writes the table after
the bias at `b_off + 16384` for the pipelines `fixed-attention.txt` lists, and `build_network.py` writes
that list from the overlay. The RDNA3 build would need only the overlay entry.

Registers go down, not up: the softmax's `pq` accumulators disappear. That is the direction the C=32 body
needs (it is the family that reaches about 50 % of matrix peak, and its cost is VALU, not MMA).

### `NR_VOMERGE` - two to three days, the one real risk

The identity is exact on paper and not in the arithmetic: the install fits the V and output weights into
one matrix, and the f32 context is added to the residual instead of going through the output projection,
so both the e4m3 quantisation between the context and the projection and the f32 accumulation order
change. Treat it as a new golden (PSNR/SSIM against NVIDIA), not as an EXACT change; only `NR_CONSTH`
keeps the base network's output.

Mechanically it is the same change as RDNA4's: keep the context in `nr_ctxf[NR_MF][NR_CF]` across stage 6
and add it to the residual instead of projecting it. The cost is that `nr_ctxf` is 8 accumulators a
token tile held live through the output projection - on RDNA4 that is 64 VGPRs; on RDNA3 the same data,
but the tree's own history says this is exactly the shape that spills: an f16 fragment takes eight VGPRs,
RDNA4's FP8 fragment took four, and the RDNA4 tile shapes "sat at the 256-VGPR limit and spilled hundreds
of scratch instructions each" before the port reduced them.

So the RDNA3 version has to be checked in the ISA (`RADV_DEBUG=shaders`, VGPRs and spills per wave) before
it can be called done, and it may need the two-wave C=32 body split differently. The saving is one 32x32
projection per merged layer; if it costs occupancy it is a loss. This is why it goes last.

### `NR_CONSTH` - ported (`502ad4f`); the estimate was three to five days, medium risk

`attn.comp` on RDNA4 gets a V-only variant of the QKV macros (`NR_QKV_LOOP_V`, `NR_QLOADS_V`,
`NR_QM_IV`, ...) and `attn_v_epi.glsl`, the V half of the QKV epilogue. The RDNA3 `attn.comp` is the same
file with a different shipping shape: `NR_ATTN_QKSWAP`, `NR_ATTN_WPAIR` (the host's N-pair weight layout,
which needs its own fragment loads) and `NR_ATTN_KOFF` are all on, and `NR_ATTN_I4` adds a third form.
Each form needs its own V-only macro set; the epilogue is nearly identical between the trees, so
`attn_v_epi.glsl` can be copied and diffed rather than rewritten.

The host side is free: `nr_graph.cpp` proves each head constant from the bias (`all bias + 1.2|s| + 0.05 <=
-6.25`) and marks the scale slot, and `const-heads.txt` is written by `build_network.py` for any arch.

Risk is the branch: a per-head predicate inside a four-wave kernel is what ACO turns into phi copies. It
needs the same VGPR check as `NR_VOMERGE`, but the gain is larger - it removes whole MMAs.

## What survives on RDNA3

Three effects move the percentage away from RDNA4's, which for the four kernels alone (its Quality level)
is 5.60 -> 4.89 ms at 1080p, 9.70 -> 8.44 at 1440p and 21.89 -> 18.77 at 4K: 12.7 to 14.3 %. (The int4
tiers take that to about 23 %: 5.60 -> 4.20, 21.89 -> 16.90.)

- **VALU savings shrink by the frame-time ratio.** The RDNA3 frame is about 2.6 times RDNA4's (56 ms
  against 21.9 ms at 4K), so the same absolute VALU saving is a 2.6 times smaller share. `NR_SACT` is
  almost all VALU.
- **MMA savings grow.** On RDNA3 a WMMA is about 36 cycles of SIMD time and does not overlap VALU, so
  removing MMAs (`NR_FIXP`, `NR_CONSTH`) saves more wall time per multiply than on RDNA4. `NR_VOMERGE`
  is in between: one projection a layer, with a register risk.
- **The overlays are tuned for RDNA4.** The optimized int4 overlay builds the C=256 Swin runs with
  `NR_EXPAND_GROUP=2`; this branch's int4 network uses 1 there, because an f16 fragment is twice an FP8 one
  and the wider group spilled (700 scratch instructions remain in the two 256-thread runs as it is). Every
  affected pipeline (the C=32/64/128/256 families, `attn`, the ViT GEMMs) needs its own tile-shape pass,
  and tile shapes are where this branch's time went.

Expectation, to be measured rather than assumed: **5 to 8 % of the RDNA3 frame** for the four together,
with the split shifted toward `NR_CONSTH` and `NR_FIXP`. For scale, the 4K frame is 56 ms: 9.6 ms C=256,
8.6 C=128, 8.0 C=64, 17.5 C=32 and the image blocks, 11 ViT/C=512. `NR_SACT` reaches up to about 43 ms of that
(the four Swin run families; the pre block keeps its own activation), `NR_FIXP` three decoder layers of
the 17.5 ms, `NR_CONSTH` part of the 11 ms.

## The int4 tiers (Optimized layers Balanced / Performance / Ultra Performance)

Not needed for Quality, and mostly already here: `NR_SWI4`, `NR_SWQ4`, `NR_I4`, `NR_ATTN_I4` and
`NR_I4_MMA2` all exist in the RDNA3 tree, with its own `pipelines-int4.json`, `int4-qkv.txt` and
`hs-pipelines.txt` machinery. What is missing:

- `NR_SWI4_ROT=8`, the 8-point Walsh-Hadamard rotation of the int4 expansion's input, about fifteen lines;
  the RDNA3 packing splits the lane's sixteen values into `lo_`/`hi_` halves already, and the rotation
  runs inside one 8-channel run, so it should drop in without cross-lane work.
- the Performance level's fixed attention on the pre block and encoder blocks 1, 3 and 4, which needs the
  `routes` suffixes (`fswin32e`, `fswin32nhe`) and the host's `block-routes.txt` (already arch-neutral);
- the per-pipeline tuning pass above, and one golden a level.

Its weights are the same files as RDNA4's: `linux/data/optimized/dlssnr-optimized.delta` for the FP8
layers (the "performance/" entries included), the int4 tables in `linux/data/int4` and `int4-ultra`
(calibrated on the FP8 network, whose values the RDNA3 build reproduces).

## Cost

One engineer, the card available, no other work:

| Stage | Time |
| --- | --- |
| `NR_SACT` | 0.5 day |
| `NR_FIXP` | 2 to 3 days |
| `NR_CONSTH` | done in `502ad4f` |
| `NR_VOMERGE` | 2 to 3 days |
| overlays, `NR_SWI4_ROT`, packaging and install (`-rdna3`, a fourth network or replacing int4 mixed) | 4 to 6 days |
| goldens and tuning on the card | 2 to 3 weeks, iterative |
| **Quality level** | **3 to 4 weeks** (CONSTH already done) |
| **all four levels** | **5 to 6 weeks** |

That is why the port-gap list put this last: it is the largest single item, larger than
`CC_SMALL_FP8_EXPERIMENTAL`, which reuses the decoder-layer machinery this one extends.

## Order

1. `NR_SACT` alone, behind its own overlay entry, measured on the card. It is half a day, cannot regress,
   and says at once whether RDNA3's VALU is as exposed as the C=32 port's history suggests.
2. `NR_FIXP`, same way.
3. `NR_CONSTH` is done in `502ad4f`; the rest starts at `NR_SACT`.
4. `NR_VOMERGE` last: it is the one that can lose to register pressure, and by then the other three are
   banked.

Each as a separate `add` in its own overlay file, so a level can be dropped without reworking the others,
and each with its own golden: the picture is not `CC_SILVER_AARDWOLD`'s by design, so there is nothing to
be EXACT against. The base network stays untouched, so its golden cannot regress.

## Verification

- Every change: `python3 linux/test/check_rdna3.py --model CC_SILVER_AARDWOLD.bin` must stay **EXACT**
  for the base network (it is not touched), and the new level needs a fresh golden and a PSNR/SSIM run
  against NVIDIA's frames - the RDNA4 numbers to beat are in the main README.
- `NR_CONSTH` claims bit-identity with the full computation. Prove it: build the same network with and
  without `const-heads.txt` and compare the frames; they must be identical.
- `NR_VOMERGE` is only worth keeping if the ISA shows no new spills and the frame is faster. The
  compressed work is one 32x32 projection a merged layer.
- Timing: the per-frame GPU time over many frames, several runs, clocks held, the GPU idle before each
  (the branch's own rule); a single fastest run is not a result.
