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

The small model's baseline was 28.6 / 46.8 / 110.8 ms; it shares every shader change.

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

## Next

The `fswinpds64`/`fswinpup64` pair reaches about 44 % of the matrix peak, held by LDS occupancy (8 KB a
wave, four waves a SIMD, both 64-token buffers live in the same stage). That is the largest matrix gap
left. Next after it is the C=32 image pre/post path, about 7 ms at 1080p of work that is not matrix.
