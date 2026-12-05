# Optimizing the Radeon 8060S: what was tried

The 8060S (gfx1151, 40 CU, Mesa 26.3.0, about 210 GB/s of LPDDR5X) on 2026-12-05, up to `a905b7d`.
Every number is the network's own time, `linux/test/check_rdna3.py --perf 50`, ten or three runs with
twenty seconds between them. All three frames stayed EXACT and every layer hash identical unless a line
says otherwise. The small model was checked at each step as well; the int4 check's failure predates this
work (the same 41.81 / 42.17 / 42.85 dB against NVIDIA with the dynamic helper on `eacd906`).

## Where it ended

| stage | commit | 1080p | 1440p | 4K | 4K profile sum |
| --- | --- | --- | --- | --- | --- |
| baseline | `4fd3c08` | 48.1 ms | 86.9 ms | 205.9 ms | 190.70 ms |
| `NR_CONSTH` constant heads | `502ad4f` | 46.0 | 83.9 | 199.8 | 186.17 |
| C=32 activations in 8 bits | `a7185c9` | 44.0 | 76.3 | 179.4 | 171.63 |
| persistent MLP streamed through the middle product | `a905b7d` | **42.3** | **74.0** | **171.8** | 164.54 |
| total | | **−12.1 %** | **−14.8 %** | **−16.6 %** | **−13.7 %** |

The small model's baseline was 28.6 / 46.8 / 110.8 ms; it shares every shader change. At `a905b7d` it is
25.4 / 42.6 / 102.3 ms (three-run medians), −11.2 / −9.0 / −7.7 % against that baseline; with
`NR_PROJW_MIN_TOKENS=640` and the C=32 `ACT_ALT`/`ACT8` alignment below, its 1080p profile sum drops
from 24.452 to 24.173 ms (single-run `--perf 20`: 24.6 / 40.2 / 93.3 ms). At 1080p the small model's
~624 GFLOPs alone need ~10.5 ms of pure WMMA at 59.4 TFLOPS peak, plus ~5–6.5 ms of software
e4m3/activation VALU on the same SIMD32 pipe, putting 15 ms below the zero-stall bit-exact floor.

At 1080p the remaining time is 19.56 ms in the six persistent C=64/128/256 Swin kernels (46.2 %),
13.95 ms in the six C=32 kernels including the image pre/post blocks (32.9 %), and 8.86 ms in the ViT,
attention and MLP GEMMs (20.9 %). 23 ms is 75 % of the matrix peak at 1080p; the persistent and ViT
matrix work alone is already 28.4 ms, so the road to 23 ms is matrix utilization first, then the
non-matrix C=32 image work.

## What paid

| change | commit | effect |
| --- | --- | --- |
| `NR_CONSTH`: the host proves which C=512 attention heads have P = 1/64 for every input; those heads skip Q/K projection, QK^T and softmax | `502ad4f` | 173 of 256 heads constant on the big model; 4K `attn` 9.209 → 5.455 ms (−41 %); frame −4.4 / −3.5 / −3.0 %. The small model has 0 of 64 constant heads. |
| C=32 activations as 1-byte e4m3: six pipelines, a per-key table, `coherent` | `a7185c9` | profile 186.17 → 171.63 ms (−7.8 %); pre −13.7 %, post −10.8 %, `32nh` −6.1 %. VALU rises 10–28 %, the bytes each access moves halve: the kernels were on the memory side, not the ALU side. |
| the persistent MLP's hidden fragment streams into the middle product instead of living in 32 fragments | `a905b7d` | scratch 235/269/272/227/272/275 → 42/73/78/37/76/81; the six kernels −13.0 % against the rest of the frame; frame −3.9 / −3.0 / −4.2 %. |
| `NR_ACT_ALT=7`: the C=32 activation's Horner steps with the FMA operands swapped | `32a2b43` | profile −1.7 %; pre −4.3 %, post −4.8 %, `32nh` −3.2 %. |
| `NR_PROJW_MIN_TOKENS=640` (1080p ViT contraction/projection on `gemmprojw`) + `NR_ACT_ALT=7` on `fswindsp32nh`/`fswinfusedup32{,nh}` + `NR_ACT8=1` on `fswinfusedup32` | `817ee21` | 1080p ViT sum −0.23 ms on small (4.912 → 4.683 ms; profile 24.452 → 24.173 ms) and −0.22 ms on big (4.928 → 4.709 ms); 1440p/4K already used `gemmprojw`. Both models EXACT, layers identical. |
| `NR_ACT_ALT=7` on the six persistent C=64/128/256 pipelines + vectorized `uint[]` L1-cached `NR_ACT8` wired in `NrSession::build()` (excluding `fswinimagepost32`) | `307506c` | Big 4K profile 164.54 → 160.05 ms (−4.5 ms); big `--perf 20`: 41.8 / 71.4 / 162.0 ms; small `--perf 20`: 24.4 / 40.6 / 93.5 ms (1080p profile ~23.8–24.0 ms). Both models EXACT, layers identical. |
| paired `nr_e4m3_round_pair` in `gemm1x1.comp` epilogue + `gemmvact` `NR_KFRAG=4` | this commit | Halves epilogue quantise VALU across all `gemm1x1` pipelines (`gemmvact` −0.08 ms, `gemmprojw` −0.04 ms); small 1080p profile ~23.5 ms (`--perf 20`: 24.5 / 40.1 / 92.2 ms); big `--perf 20`: 42.2 / 71.0 / 164.4 ms. Both models EXACT, layers identical. |
| the e4m3 clamp dropped where the value is bounded, plus the code encoder and the byte tile helpers | `ea55ec4`, `faf3270`, `4b5805d` | fewer instructions; the speed is in the noise on the big model, and the helpers are the base the 8-bit activations are built on (tile test: 0 of 512 A, 0 of 512 B, 0 of 256 accumulator stores and loads). |

## What did not pay

| attempt | result |
| --- | --- |
| `NR_A_LDSV` / `NR_B_LDSV` cooperative gemm loads | each gemm +21 to +36 % (extra `ds` instructions); the whole patch slower |
| `NR_YOUNG_CUS=40` for 40 CUs | the C=128 pipelines +17 to +26 %; 64 and 96 also neutral or worse |
| the report's "3-line" 8-bit weight unpack | not in this tree: no `nr_e4m3_unpack4_s8`, and `NR_XPIPE` is an `#error` |
| `NR_EXPAND_GROUP=2` / `=8` | 2 is 1.6 to 2.3 times slower; 8 is refused (2 or 4 only) |
| C=32 `NR_FWAVES=4` / `=1` | 4 is refused by the fused-image path; 1 was already measured at −0.15 % of the frame |
| `vitattn` `NR_VWAVES=2` | +10 to +13 % |
| `vitattn` `NR_QT=48` / `=64` | 48 neutral; 64 makes `vitattn` 7.5 % faster but that is 0.05 % of the frame, not worth the host+shader pair |
| `NR_STRAG=1` / `=3` | 1 is refused; 3 is about −1 %, inside the noise |
| 8-bit activations in a persistent kernel (diagnostic) | `fswinpds64` 14.141 → 15.449 ms (+9.2 %), scratch unchanged: those kernels are held by tile reuse and latency, not by bytes |
| 8-bit ViT/C=512 weights (`NR_WGT_RAW8`) | `gemmvact` +64 %, `gemmprojc` +80 %, `gemmprojw` +149 %, frame +7 %: the unpack is dearer than the bytes saved |
| four byte reads packed into a u32 before `decode4` | ACO does not merge the reads; vmem +40 and `32nh` slower |
| packed 16-bit for the C=32 image blocks | the ISA has 0 to 16 packed ops against 9 to 12 % scalar f16; the weight is f32 arithmetic, cndmask and scheduling, so the direction does not exist here |
| persistent `NR_EXPAND_GROUP`, `NR_FWAVES`, `NR_EXPAND_KLOOP`, `NR_PERSIST_ONE` | all negative or noise; only the source-level stream (`a905b7d`) paid |
| the int4 check | identical 41.81 / 42.17 / 42.85 dB before and after this work, so its failure is the dynamic helper or its golden, not these changes |
| C=64 LDS occupancy (16/18/20/24/32 KB pads) | 18 KB +17.7 %, 20 KB +20.8 %, 24 KB +33.4 %: 256 VGPR already caps C=64 at the same 4 waves/SIMD as 16 KB, so halving LDS would not raise it and the 8 KB rewrite's +64 VGPR could only make it worse |
| pre/post one wave and `NR_IMGOUT_REGS=0` | `NR_FWAVES=1` +44 % (pre) and +52 % (post); `NR_IMGOUT_REGS=0` +10 %; the image I/O is at most 0.13 ms, the 7 ms is the C=32 body at 104 ns a window |
| u32 decode packing | 8 % fewer instructions and no time: the C=32 body runs at 27 % issue, so instruction count is not the limit |
| VGPR diet for a fifth C=32 wave | live set 224–240, 204 unreachable; best 224–232 is still four waves; the 64-VGPR QK accumulator would need online softmax, which changes the bits |
| ViT GEMMs | already 60–80 % of their issue budget on the matrix pipe; the headroom in expand and QKV is the activation/quantise epilogue, fixed by EXACT |
| `vitattn` fifth wave | reachable at 129 VGPR and 7 waves, but 6–14 % slower: each wave re-reads K/V for its 16 queries |
| `attn`'s 117 spills | the previous head's epilogue is kept across the next head's QKV; the ceiling is 0.1–0.2 ms at 4K (0.12 % of the frame) and the fix is a pipelining restructure |
| `NR_PERSIST_WG_64/128/256` tuned for 40 CU & `NR_REMAP_VIT=0/1/2/4` | ABAB flat within 10 us; mismatched ViT remap stalls tile-chained consumers |
| 8-bit `NR_ACT8` on `fswinimagepost32` | `fswinimagepreds32nh` saves 0.05 ms writing 8-bit, but `fswinimagepost32` loses 0.16 ms decoding 64 bytes/lane (VALU/latency bound); excluded from `act8` |

## What the changes rest on

- **The per-key table.** At plan build every output key records its writer and every reader the host can
  see. A key is 1-byte only if the writer writes bytes and every known reader reads bytes; an unknown
  consumer falls back to f16. That is what lets the big model run its whole C=32 chain in bytes while the
  small model's C=32-to-C=64 skips, whose readers the host cannot see, stay f16.
- **`coherent` on the byte view.** Without it the 4K frame differed between two runs of the same input:
  a byte write was not visible across a dispatch the way the f16 twin's is.
- **The flag in the offset.** `in8`/`out8` ride in the low two bits of `pc.o_off`, which is 256-byte
  aligned; the push constant stays at 80/128 rather than growing past Vulkan's guaranteed 128.
- **The stream.** `NR_MID_STREAM` only moves where the hidden fragment lives; VGPR and LDS are unchanged
  and the frame is bit-identical.

## Closed

Every line that was still open when this record was first written has since been measured and closed:
the C=64 LDS occupancy (the VGPR ceiling matches the LDS one), the image pre/post path (the image I/O
is 0.13 ms; the rest is the C=32 body), the VGPR diet for a fifth C=32 wave (204 is unreachable without
changing the arithmetic), the ViT GEMMs and both ViT attention candidates.

What is left is latency, not throughput: the C=32 body issues at about 27 % of its budget with the live
set at 224–240 VGPR, and the waves that would hide it are capped by the same 256 VGPR. Reaching 23 ms at
1080p means changing the arithmetic (online softmax, approximate activations) or the architecture, both
outside this branch's EXACT rule. The 12 to 17 % in the table at the top is what strict bit-exactness
buys on this card.

## Optional non-exact: `CC_SMALL_FP8_EXPERIMENTAL`

Ported to `linux/shaders/rdna3/` (`NR_SACT=1`, `NR_FIXP=1`, `NR_VOMERGE=1`, `pipelines-experimental.json`,
`fswin32nhd`), optional alongside the bit-exact default models (`CC_SMALL_FP8` and `CC_SILVER_AARDWOLD` stay
EXACT). On the 8060S:

- 1080p GPU profile: **~20.8–21.5 ms** (`--perf 20` wall **22.0 ms**; down from ~23.5 ms profile / 24.5 ms
  wall on the exact small model): `fswinimagepost32` 3.36 → **2.05 ms** (−39 %, 48 → 32 WMMA, 92 → 60 DS),
  `fswinfusedup32` 0.92 → **0.61 ms** (192 VGPR, 5 waves/SIMD), `fswin32nhd` 0.81 → **0.51 ms** (192 VGPR,
  5 waves/SIMD), persistent C=64/128/256 −0.79 ms; 0 spills on all three `NR_FIXP` + `NR_VOMERGE` pipelines.
- Quality vs NVIDIA (`310.9.16`): 1080p **45.70 dB** / SSIM 0.99541, 1440p **45.85 dB** / SSIM 0.99502,
  4K **46.90 dB** / SSIM 0.99564 (deterministic across runs).
- For reference, a local-only test of `NR_QUANT_F16_ONLY=1` (dropping software e4m3 rounding) only reached
  22.56 ms profile (23.1 ms wall) while dropping PSNR to 38.43 / 35.61 / 35.74 dB.
