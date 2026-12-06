# Step 2: distillation

The six scripts that turn Step 1's 4K bursts (`linux/src/core/nr_burst_capture.hpp`) into the 43-layer
Student's NRMODEL1 pack for the pruning shaders.

| script | role |
| --- | --- |
| `nr_io.py` | the shared I/O: NRMODEL1 pack read/write, burst decode (8 frames of colour and motion), the 5-tap history warp, E4M3 encode, and the fixed-probability table's bias swizzle |
| `pack_lossless.py` | bit-exact compression of Step 1's bursts: SDR 8-bit through `libx264rgb -qp 0`, HDR and motion through byte shuffle, temporal uint8 delta and zstd; `--verify` checks every byte |
| `gen_teacher_cache.py` | runs the 4K `CC_SILVER_AARDWOLD` teacher autoregressively over a burst, with the temporal history in PreBlock channels 7..9, and Lanczos-resizes the 4K output to the 2K target and the 4K input to the 1080p Student |
| `student_model.py` | the trainable 43-layer Student on `dlssnr-pytorch`: blocks 0..8, 10..13, 19, 21..30; MLP 4C to 2C; ReLU; the six C=32 blocks (0, 1, 2, 28, 29, 30) with a learnable 64x64 probability table and a merged V and output projection |
| `train_distill.py` | three-stage full-network-unfrozen distillation: 60 % spatial, 25 % temporal BPTT, 15 % E4M3 STE QAT |
| `export_nr_pack.py` | writes the trained checkpoint as an NRMODEL1 pack for the shaders: drops blocks 9, 14..18 and 20, quantises E4M3, writes the `NR_MLP_RATIO=2` shapes, the six fixed tables and the merged `W_vo` in the V rows of `qkv` |

The pipeline is: `pack_lossless.py` on the bursts, `gen_teacher_cache.py` on a cloud GPU, then
`train_distill.py`, then `export_nr_pack.py`. The exported pack is what the `step0-bench` branch's
`--experimental --mlp-ratio 2` shaders run.

## Requirements

Python 3.10 or newer with numpy, Pillow and torch; `dlssnr-pytorch` on `PYTHONPATH` (the companion
implementation, which reads the same NRMODEL1 packs); ffmpeg with `libx264rgb` for the SDR lossless path,
and `zstd` (or the `zstandard` module) for the HDR and motion path; `lpips` is optional.

```sh
PYTHONPATH=/path/to/dlssnr-pytorch python3 tools/step2/gen_teacher_cache.py \
    --teacher-pack CC_SILVER_AARDWOLD.bin --bursts-dir ~/nr_bursts --out-dir ~/teacher_cache \
    --input-scale 0.5 --target-scale 0.6666667
PYTHONPATH=/path/to/dlssnr-pytorch python3 tools/step2/train_distill.py \
    --init-pack CC_SMALL_FP8_EXPERIMENTAL.bin --cache-dir ~/teacher_cache \
    --out-dir ~/runs/student43 --total-steps 20000 --crop 512
PYTHONPATH=/path/to/dlssnr-pytorch python3 tools/step2/export_nr_pack.py \
    --base-pack CC_SMALL_FP8_EXPERIMENTAL.bin --ckpt ~/runs/student43/student_final.pt \
    --out CC_SMALL_FP8_PRUNED43.bin
```

The compression is only a storage step: no frame is dropped and no pixel is resampled, so a packed burst
decompresses to the captured bytes. `--verify` decompresses every frame and compares it.
