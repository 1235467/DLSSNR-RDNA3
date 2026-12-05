# Where the 8060S spends its time: 4K profile and 1080p ISA

The default network (`CC_SILVER_AARDWOLD`, the 310.9.16 DLL's `CC_SILVER_AARDWOLD.bin`) on a Radeon
8060S (gfx1151, Ryzen AI MAX+ 395, Mesa 26.3.0), commit `4fd3c08`, 2026-12-05. Read with the 8060S
section of [README-RDNA3.md](../README-RDNA3.md), which has the ten-run baseline these numbers explain.

The command is the one the README gives, plus the two analysis switches:

```bash
python3 linux/test/check_rdna3.py --model CC_SILVER_AARDWOLD.bin --perf --profile --isa
```

`--profile` times every kernel at 4K after three warmup passes, over ten repeats. `--isa` reads the
instruction mix, peak VGPRs and spills of every pipeline at 1080p through `RADV_DEBUG=shaders`. The
measured run used `--skip-build` after the build.

`--perf` with its default 20 passes read 1080p 47.6 ms, 1440p 83.1 ms and 4K 188.6 ms. That run started
cold (42 °C) and the 4K window is short, so 188.6 ms is about 8 % below the ten-run median
(205.9 ms); compare kernel numbers, not that total, with the README.

## 4K profile

| family/kernel | C | n | us each | ms | share |
| --- | --- | --- | --- | --- | --- |
| CCTinlayoutFusedSwin8H/fswinpup256 | 256 | 1 | 16370.2 | 16.370 | 8.6 % |
| CCTinlayoutFusedSwin8H/fswinpds256 | 256 | 1 | 16152.5 | 16.153 | 8.5 % |
| CCTinlayoutFusedPostBlockSwin1H/fswinimagepost32 | 3 | 1 | 15587.4 | 15.587 | 8.2 % |
| CCTinlayoutFusedPreBlockSwin1H/fswinimagepreds32nh | 3 | 1 | 15270.4 | 15.270 | 8.0 % |
| CCTinlayoutFusedSwin2H/fswinpds64 | 64 | 1 | 15136.0 | 15.136 | 7.9 % |
| CCTinlayoutFusedSwin2H/fswinpup64 | 64 | 1 | 14540.2 | 14.540 | 7.6 % |
| CCTinlayoutFusedSwin1H/fswin32nh | 32 | 4 | 3524.6 | 14.098 | 7.4 % |
| CCTinlayoutFusedSwin4H/fswinpup128 | 128 | 1 | 13698.3 | 13.698 | 7.2 % |
| CCTinlayoutFusedSwin4H/fswinpds128 | 128 | 1 | 13193.4 | 13.193 | 6.9 % |
| CCVit1DAttention/vitattn | 1024 | 8 | 1185.4 | 9.483 | 5.0 % |
| CCSplitSwin16HQKVAttn/attn | 512 | 16 | 575.6 | 9.209 | 4.8 % |
| CCTinlayoutFusedSwin1H/fswin32 | 32 | 2 | 3522.5 | 7.045 | 3.7 % |
| CCVit1DFfnContract/gemmprojw | 1024 | 8 | 690.1 | 5.521 | 2.9 % |
| CCSplitSwin16HFfwd/ffwd3w | 512 | 16 | 320.3 | 5.125 | 2.7 % |
| CCVit1DFfnExpand/gemmvact | 1024 | 8 | 617.2 | 4.938 | 2.6 % |
| CCTinlayoutFusedSwin1H/fswindsp32nh | 32 | 1 | 3970.5 | 3.971 | 2.1 % |
| CCTinlayoutFusedSwin1H/fswinfusedup32nh | 32 | 1 | 3209.2 | 3.209 | 1.7 % |
| CCVit1DQKV/gemmvqkvnorm | 1024 | 8 | 384.4 | 3.075 | 1.6 % |
| CCSplitSwin16HFfwdProj/gemmprojc | 512 | 16 | 130.7 | 2.091 | 1.1 % |
| CCSplitSwin16HProj/gemmprojc | 512 | 15 | 126.0 | 1.891 | 1.0 % |
| CCVit1DProjection/gemmprojw | 1024 | 7 | 91.3 | 0.639 | 0.3 % |
| CCSplitSwin16HProjPool/gemmpool | 512 | 1 | 168.0 | 0.168 | 0.1 % |
| CCSplitSwin16HFinalHead/gemmnores | 512 | 1 | 97.4 | 0.097 | 0.1 % |
| CCDecInputUpsample/gemmvqkvs | 512 | 1 | 86.0 | 0.086 | 0.0 % |
| CCVit1DProjection/gemmprojt | 1024 | 1 | 64.4 | 0.064 | 0.0 % |
| CCDecInputUpsample/decups | 512 | 1 | 42.9 | 0.043 | 0.0 % |
| **sum of the dispatches** | | **123** | | **190.701** | |

By family:

| family | ms | share |
| --- | --- | --- |
| C=256 persistent (pup, pds) | 32.5 | 17.1 % |
| C=128 persistent (pup, pds) | 26.9 | 14.1 % |
| C=64 persistent (pup, pds) | 29.7 | 15.6 % |
| C=32 layers and the image pre/post blocks | 59.2 | 31.0 % |
| ViT and C=512 | 42.4 | 22.2 % |

The two image blocks alone are 30.9 ms (16.2 %), about what both C=256 runs take together (32.5 ms).
The mix is the same as the RX 7900 XTX's in [README-RDNA3.md](../README-RDNA3.md), and every family is
3.1 to 3.9 times its time there: the 8060S is slower by the ratio of the two cards' matrix throughput,
not by a different shape of the network.

## 1080p ISA

| kernel | instr | wmma | valu | salu | ds | vmem | scratch | vgpr | valu/wmma |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| noisefield | 109 | 0 | 82 | 26 | 0 | 1 | 0 | 18 | 82.0 |
| fswinimagepreds32nh | 3539 | 75 | 2470 | 671 | 134 | 189 | 0 | 256 | 32.9 |
| fswin32nh | 3012 | 71 | 2065 | 575 | 124 | 177 | 0 | 256 | 29.1 |
| fswindsp32nh | 3761 | 76 | 2436 | 907 | 140 | 202 | 0 | 256 | 32.1 |
| fswinpds64 | 35210 | 977 | 23799 | 6453 | 2359 | 1387 | 235 | 256 | 24.4 |
| fswinpds128 | 38526 | 1496 | 24925 | 6511 | 3525 | 1800 | 269 | 256 | 16.7 |
| fswinpds256 | 41225 | 1572 | 25855 | 6873 | 4661 | 1992 | 272 | 256 | 16.4 |
| ffwd3 | 1383 | 64 | 665 | 383 | 90 | 181 | 0 | 256 | 10.4 |
| gemmprojc | 1113 | 64 | 508 | 396 | 0 | 145 | 0 | 192 | 7.9 |
| attn | 2521 | 112 | 1279 | 695 | 170 | 181 | 84 | 256 | 11.4 |
| gemmpool | 1062 | 32 | 612 | 278 | 0 | 140 | 0 | 256 | 19.1 |
| gemmnores | 910 | 32 | 479 | 271 | 0 | 128 | 0 | 192 | 15.0 |
| gemmvact | 1288 | 16 | 814 | 366 | 0 | 92 | 0 | 184 | 50.9 |
| gemmproj | 1102 | 64 | 424 | 413 | 0 | 201 | 0 | 192 | 6.6 |
| gemmvqkvnorms | 1976 | 24 | 982 | 813 | 0 | 157 | 0 | 256 | 40.9 |
| vitattn | 1910 | 39 | 1212 | 466 | 0 | 193 | 0 | 256 | 31.1 |
| gemmprojt | 1633 | 64 | 489 | 879 | 0 | 201 | 0 | 192 | 7.6 |
| gemmvqkvs | 624 | 64 | 282 | 118 | 0 | 160 | 0 | 192 | 4.4 |
| decups | 230 | 0 | 135 | 87 | 0 | 8 | 0 | 256 | 135.0 |
| fswinpup256 | 40810 | 1441 | 26447 | 6277 | 4469 | 1901 | 275 | 256 | 18.4 |
| fswinpup128 | 42104 | 1650 | 27382 | 6760 | 3605 | 2435 | 272 | 256 | 16.6 |
| fswinpup64 | 37596 | 1091 | 25303 | 6501 | 2614 | 1860 | 227 | 256 | 23.2 |
| fswinfusedup32nh | 3527 | 78 | 2326 | 763 | 148 | 212 | 0 | 256 | 29.8 |
| fswin32 | 3024 | 71 | 2097 | 555 | 124 | 177 | 0 | 256 | 29.5 |
| fswinimagepost32 | 3589 | 72 | 2517 | 720 | 124 | 156 | 0 | 256 | 35.0 |

Seven of the 25 pipelines spill, and all of them are persistent C=64/128/256 runs or `attn`: 84
instructions in `attn`, 227 to 235 in the C=64 pair, 269 to 272 in the C=128 pair, and 272 to 275 in the
C=256 pair. The C=32 kernels and the image pre/post blocks do not spill. Eighteen pipelines sit at 256
VGPRs; the GEMMs are the ones below it.

The C=32 kernels carry 29 to 35 vector instructions a WMMA, the persistent runs 16 to 24, and the
image blocks 32 to 35, so the pre/post blocks pay as much in vector work per matrix instruction as the
Swin layers do. That is where the 59.2 ms of the C=32 plus image families goes, and it is the largest
single target on this card.
