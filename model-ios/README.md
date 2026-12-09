# model-ios: EfficientViT-SAM → Core ML for the MISO iPhone app

This folder holds the iOS export work. It is separate from `model/`, which teammates use.
It uses the vendored `efficientvit/` repo without modifying it.

## Setup

```sh
pip install -r model-ios/requirements.txt
mkdir -p model-ios/checkpoints
curl -L -o model-ios/checkpoints/efficientvit_sam_l0.pt \
  https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/efficientvit_sam_l0.pt
```

`checkpoints/` and `exports/` are gitignored. The FP32 L0 export is about 140 MB.

## Scripts

| Script | Runs on | What it does |
|---|---|---|
| `convert_coreml.py` | Linux or macOS | Writes `exports/<model>-<variant>/` containing `ImageEncoder.mlpackage`, `MaskDecoder.mlpackage`, `model_config.json`, and `io_spec.txt`. Options: `--precision fp16`, `--model efficientvit-sam-l1`, `--checkpoint`, `--compress --variant NAME` (store a compressed checkpoint's weights as real int8/int4), `--eps` (attention eps). The app offers every export in this folder. |
| `build_variants.py` | Linux or macOS | Rebuilds the team's compressed weights (`model/compress.py` on the `tracey` branch, final INT8 and INT4-mixed recipes) into `checkpoints/variants/`, checks them against the recorded recipes, and with `--export` converts them. |
| `make_fixture.py` | Linux or macOS | Runs the app's pre- and post-processing in PyTorch and compares masks with `EfficientViTSamPredictor`. Writes test fixtures to `fixtures/<image>/`. |
| `benchmark/` | Mac + iPhone | On-device version of the team's GPU benchmark (100 COCO images, 262 prompts). See `benchmark/README.md`. |
| `diagnose_fp16.py` | `export`: any OS; `run`: **macOS only** | Finds where the FP16 encoder goes wrong. `export` writes `debug/` (encoder probes with an output after every block and each attention denominator, FP16 and FP32, plus PyTorch reference values). `run` executes them on CPU, GPU, Neural Engine and all, and prints the error per layer and per chip. |
| `validate_coreml.py` | **macOS only** | Runs the `.mlpackage` files and reports embedding error, mask IoU against PyTorch, and median encoder and decoder latency. Option: `--compute-units all\|cpu\|gpu\|ane`. |

## Results so far (Linux, 2 Dec 2026)

- L0 converts at both FP32 (encoder 118 MB, decoder 24 MB) and FP16 (59 MB and 12 MB).
- Core ML has no bicubic resize, so the converter replaces the encoder neck's 3 bicubic
  upsamples with exact constant matrix multiplications. The largest embedding difference
  from the original is 7.9e-07.
- On the bundled orange photo, the app pipeline matches the official predictor: mask IoU is
  1.0000 against best-of-3 for a tap on the orange, a box around it, and a background tap.
- Not yet measured: running the Core ML models. That needs a Mac (`validate_coreml.py`)
  and the iPhone.

## Compressed variants (team recipes)

`model/compress.py` (Tracey, `tracey` branch) writes fake-quantized weights: every encoder
weight is rounded to its int8 / int4 grid but saved as float, so the `.pt` is the same
139 MB as the original. The `.pt` files are not in git. To rebuild and export them:

```sh
git fetch origin tracey && git worktree add ../miso-tracey origin/tracey   # once
python3 model-ios/build_variants.py --team-repo ../miso-tracey --export
```

| Variant | Recipe | Core ML encoder + decoder |
|---|---|---|
| `int8` (`l0_int8_final`) | BN folded, int8 per channel, bias correction, layers ≤150k weights kept fp16 | 32 + 12 MB |
| `int4mixed` (`l0_int4mixed_final`) | as above, int4 per block of 16, the 20 most sensitive layers int8 | 27 + 12 MB |

Rebuilt here on 2 Dec 2026: both match the recorded recipes exactly, and Tracey's
`check.py` gives the same embedding error as her results (int8 0.0153, int4mixed 0.0527;
mask agreement with the original 96.0% and 92.3%). `convert_coreml.py --compress` stores
the 34 on-grid layers as real int8 (and 14 as int4 for int4mixed); decompressing them
gives back the original values (max change 1e-3 of the layer's max, i.e. fp16 rounding).
Compute is FP16. The prompt encoder and mask decoder are not compressed.

FP16 note: LiteMLA's attention divides by a sum plus eps. MIT's default eps (1e-15) is 0 in
FP16, so on the Neural Engine the division can become 0/0, and the first FP16 / INT8 / INT4
exports gave broken masks on the iPhone (FP32 was fine). Tracey's fix on `main` sets eps to
1e-4 in the vendored `efficientvit/` (97% agreement in her FP16 simulation), and
`convert_coreml.py` uses the repo's value. FP16-compute exports now run the whole encoder in
FP16 with eps 1e-4 and the mask decoder in FP32. `--fp32-attention` keeps the attention in FP32
instead (an earlier attempt, which did not fix the phone on its own). `int8-fp32` and
`int4mixed-fp32` store the compressed weights but compute in FP32; they work on the iPhone.

Root cause (`diagnose_fp16.py run` on an M-series Mac, 3 Dec 2026): FP16 is fine on the CPU and
GPU (GPU embedding error 3%, mask IoU 1.000 vs PyTorch) and fails only on the **Neural Engine**
(embedding error 147%, tap-on-orange IoU 0.10). The error is already 4× the GPU's after the first
stage-3 MBConv block and grows through every later block, so it is not the attention eps. The
app therefore runs FP16-compute models on CPU + GPU by default (the benchmark can still pick the
Neural Engine).

## Contract the Swift provider must follow

These values are also in `model_config.json`.

1. **Encoder input:** resize the photo so its long side is **512**. Place it at the top-left
   of a 512×512 RGB canvas filled with the mean colour (124, 116, 104). Pass the raw 0–255
   pixels (the model does the normalization) to input `image`. The output is
   `image_embeddings` with shape 1×256×64×64. Cache it per photo.
2. **Prompt frame is 1024, not 512.** Multiply prompt coordinates in original pixels by
   `1024 / max(width, height)`.
3. **Two prompt slots** (`point_coords` 1×2×2 and `point_labels` 1×2):
   - tap: `[(x, y) label 1, (0, 0) label -1]`
   - box: `[(x0, y0) label 2, (x1, y1) label 3]`
4. **Decoder output:** `masks` is a 1×1×256×256 logits grid covering the 1024×1024 prompt
   frame. Upsample it to 1024×1024 (bilinear), crop to the resized photo
   (`round(h·s)` × `round(w·s)`), resize to the original size, and treat logits > 0 as the
   object. `iou_predictions` is the model's own quality score for the mask.

## Next steps

- Run `convert_coreml.py` on a Mac, then `validate_coreml.py`. The Xcode project
  already references both packages in `exports/efficientvit-sam-l0-fp32/` and
  compiles them into the app automatically. No manual model setup in Xcode is
  needed. `ios/README.md` under "Live Core ML" has the steps. The Swift provider
  implements the contract above.
- For compression experiments, try FP16, then `coremltools.optimize` palettization and
  quantization. Record size, IoU, and latency for each.
