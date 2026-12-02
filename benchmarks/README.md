# Benchmarks

Development-machine benchmark for EfficientViT-SAM-L0 and its compressed variants,
following Section 3 of our project proposal. 

## What it measures

| Metric | Definition |
|---|---|
| Accuracy | Mean IoU over prompted objects vs. COCO ground-truth masks (the authors' protocol), split by prompt type and COCO size (small < 32², medium < 96², large) |
| Agreement | IoU between a run's masks and the FP32 baseline's masks on identical prompts; isolates conversion/compression effects from accuracy |
| Initial latency | `set_image` (preprocessing + image encoder) + decoder + overlay render, for a new image. The `set_image` part is also reported separately |
| Cached latency | Decoder + overlay render for an additional prompt on an already-encoded image |
| Size | Parameter count; FP32 weight size; estimated compressed size (params × bits/weight); on-disk checkpoint size and SHA-256 |
| Memory | CUDA peak allocated tensor memory (includes weights; CUDA only) |

Latencies are medians (with p95) after untimed warm-up of both prompt types. Image file
decoding is excluded. The overlay is a NumPy stand-in, not the app's rendering pipeline.

## Protocol

- **Subset:** 100 COCO val2017 images (seed 0), up to 3 non-crowd objects per image.
- **Prompts:** each object gets a point or box prompt at random (seeded). Boxes are the
  ground-truth boxes; points are the authors' first `Clicker` click (deepest interior point
  of the ground-truth mask). Point prompts are therefore oracle prompts, not simulated user clicks.
- **Mask choice:** 3 candidate masks, keep the highest predicted IoU (as in the authors' eval).
- **Fixed test set:** all of the above is saved in `results/manifest.json` and reused by every
  run, so every variant sees identical images, objects, and prompts.
- **Same-session rule:** for comparable latency, the baseline and all variants are run
  back-to-back on the same node; agreement uses that session's FP32 baseline as reference.

## Setup

Requires the `efficientvit/` repo in this project (found automatically), the L0 checkpoint in
`efficientvit/assets/checkpoints/efficientvit_sam/`, COCO val2017 images plus
`instances_val2017.json`, and `pip install lvis` (imported by the authors' `sam_eval_utils`).

## Running (from `miso/`)

```bash
# FP32 baseline (also the agreement reference)
python benchmarks/benchmark_efficientvit_sam_model.py \
  --image_root <coco>/val2017 --annotation_json_file <coco>/annotations/instances_val2017.json \
  --tag l0_fp32<_optional_name>

# A compressed variant
python benchmarks/benchmark_efficientvit_sam_model.py \
  --image_root <coco>/val2017 --annotation_json_file <coco>/annotations/instances_val2017.json \
  --weight_url model/variants/l0_int8_final.pt --weight_bits 8 --tag l0_int8<_optional_name> \
  --reference benchmarks/results/l0_fp32<_optional_name>_cuda_fp32/masks.npz

# Results table
python benchmarks/collect_results.py <optional_name>
```

Each run writes `results/<tag>_<device>_<precision>/` containing `summary.json`,
`per_object.json`, and `masks.npz` (not committed; regenerate with the baseline command).

## Sanity checks against the paper

Using the authors' evaluation script on the full COCO val2017 set (NVIDIA L40S):

- Detected-box prompts (ViTDet): **45.7 mAP**, matching the published 45.7.
- Ground-truth box prompts: **78.5 mIoU** (small 74.2 / medium 80.8 / large 82.7).

## Results

| Run | Host | Precision | mIoU all | Point | Box | Agree mean | Agree min | Agree ≥99% | Initial (ms) | Cached (ms) | Est. size (MiB) | CUDA peak (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| l0_fp32_node3510 | – | fp32 | 66.90 | 55.31 | 79.04 | – | – | – | 11.90 | 3.56 | 132.7 | 223.0 |
| l0_fp16_node3510 | – | fp16-autocast | 66.87 | 55.29 | 78.99 | 98.94 | 71.56 | 77.86 | 13.34 | 4.38 | 66.4 | 185.5 |
| l0_int8_node3510 | – | fp32 | 66.48 | 54.13 | 79.40 | 97.53 | 1.19 | 75.19 | 12.21 | 3.62 | 33.2 | 223.0 |
| l0_int4mixed_node3510 | – | fp32 | 66.48 | 54.43 | 79.09 | 94.39 | 1.03 | 51.91 | 12.04 | 3.61 | – | 223.0 |

Hardware: NVIDIA L40S (48 GB), PyTorch 2.14.1, CUDA 13.0.

## Notes and limitations

- Low-bit variants are simulated in PyTorch (weights stored as FP32), so on the GPU their
  latency and checkpoint size do not reflect real savings; accuracy and agreement do. Real
  size and speed come from the Core ML models on the iPhone.
- `--fp16` is CUDA autocast (mixed precision), not a pure-FP16 model, and does not reproduce
  FP16 behavior on the Neural Engine.
- At batch size 1 the L40S is overhead-bound, so GPU latencies say little about the iPhone.