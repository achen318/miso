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
| `convert_coreml.py` | Linux or macOS | Writes `exports/<model>-<precision>/` containing `ImageEncoder.mlpackage`, `MaskDecoder.mlpackage`, `model_config.json`, and `io_spec.txt`. Options: `--precision fp16` and `--model efficientvit-sam-l1`. |
| `make_fixture.py` | Linux or macOS | Runs the app's pre- and post-processing in PyTorch and compares masks with `EfficientViTSamPredictor`. Writes test fixtures to `fixtures/<image>/`. |
| `benchmark/` | Mac + iPhone | On-device version of the team's GPU benchmark (100 COCO images, 262 prompts). See `benchmark/README.md`. |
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
