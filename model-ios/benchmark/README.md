# iPhone benchmark (Core ML on device)

Runs the team's GPU benchmark (`benchmarks/benchmark_efficientvit_sam_model.py`) on the
iPhone with the same 100 COCO val2017 images, the same 262 seeded prompts (134 points,
128 boxes) and the same metrics. Everything runs inside the MISO app; results are shown
on screen and can be exported as a zip in the GPU run format.

## Files

| File | What it is |
|---|---|
| `prepare_testset.py` | Builds `testset/` from `benchmarks/data/` and the GPU FP32 run. |
| `testset/testset.json` | Committed. Prompts, COCO ground-truth masks and GPU FP32 masks (run-length encoded), plus a SHA-256 of every image's decoded pixels. |
| `testset/images/*.png` | Gitignored, about 45 MB. Lossless copies of the 100 JPGs as PIL decodes them, so the phone sees the same pixels as the GPU script. |
| `iphone_results.py` | Imports a zip exported from the app, re-verifies every number from the masks, and prints GPU and iPhone runs in one table. |
| `results/<run>/` | Imported iPhone runs: `summary.json`, `per_object.json`, `masks.npz`, `timings.json`. |
| `test_benchmark.py` | `python3 -m pytest model-ios/benchmark/test_benchmark.py -q` |

## Run it (Mac + iPhone 17)

1. From the repository root, create the PNGs (no COCO download needed):
   `python3 model-ios/benchmark/prepare_testset.py`
   `python3 ios/scripts/validate_project.py` should then report the test set as bundled.
2. In Xcode, set the run configuration to **Release**: Product › Scheme › Edit Scheme ›
   Run › Build Configuration › Release. Debug builds don't optimize the mask code and the
   app flags them.
3. Phone: plugged in, cool, Low Power Mode off. Build and run MISO, then **before
   segmenting anything** open the top-left menu › **Run benchmark**. A fresh launch keeps
   the memory numbers clean.
4. Leave Compute units on **All** for the main result. Tap **Run benchmark**. It takes a
   few minutes; the screen stays awake. Results appear on screen.
5. **Save / Export** shares a zip (Save to Files, Mail, etc.). **Copy summary** copies the
   text summary and a Markdown table row.
6. Other models: every export in `model-ios/exports/` is bundled. Pick one with the
   **Model** picker on the benchmark screen (FP32, FP16, INT8, INT4 mixed). The default run
   name follows it (`l0_fp16`, `l0_int8`, ...). The first run of a model compiles it on the
   phone (reported as "On-device compile", not counted in latency). For clean memory
   numbers, relaunch the app between models.
7. On the Mac:
   ```sh
   python3 model-ios/benchmark/iphone_results.py import ~/Downloads/l0_fp32_iphone_coreml-all.zip
   python3 model-ios/benchmark/iphone_results.py import ~/Downloads/l0_fp16_iphone_coreml-all.zip
   python3 model-ios/benchmark/iphone_results.py import ~/Downloads/l0_int8_iphone_coreml-all.zip
   python3 model-ios/benchmark/iphone_results.py agree l0_fp16_iphone_coreml-all l0_fp32_iphone_coreml-all
   python3 model-ios/benchmark/iphone_results.py agree l0_int8_iphone_coreml-all l0_fp32_iphone_coreml-all
   python3 model-ios/benchmark/iphone_results.py table
   ```
   `import` fails if any IoU or summary number the app reported does not match its masks.

Re-export the models with the current `convert_coreml.py` so they carry `precision`
metadata. Older exports still work; the app then infers the precision from the model size
and says so.

## Same as the GPU benchmark

- Images, objects, prompts and size buckets (read from the team's manifest).
- IoU definition (empty union = 1.0), mIoU groups (all, point, box, small, medium, large).
- Mask choice: the exported decoder picks one of SAM's mask outputs the same way the
  official predictor does (`make_fixture.py` measured mask IoU 1.0 against it in PyTorch).
- Protocol: 5 warm-up rounds on one point and one box prompt; initial latency = 3 runs per
  image with the embedding cache cleared, measured until the first mask is rendered;
  cached latency = 3 runs per object on the already-encoded image. The accuracy mask is the
  last cached run. Image decoding is excluded, as in the GPU script.
- Latency = median and p95 (NumPy linear percentiles).
- Agreement = IoU of each iPhone mask with the GPU FP32 run's mask (mean, median, min,
  share ≥ 0.99).

## Different from the GPU benchmark

- Runtime: Core ML (Neural Engine / GPU / CPU chosen by Core ML with **All**), not PyTorch CUDA.
- The rendered overlay is a Core Graphics 50% green blend into a new bitmap instead of the
  NumPy blend.
- Size = compiled Core ML models on disk, not an estimate from parameter count.
- Memory = the app's iOS memory footprint (before load, after load, max sampled during the
  run, and the process peak since launch), not CUDA peak allocated. These are not directly
  comparable with the GPU number.
- Also recorded: model load time (first load includes Core ML's on-device compilation),
  per-stage medians (encoder incl. preprocessing, decoder, postprocess, overlay), thermal
  state and Low Power Mode.
