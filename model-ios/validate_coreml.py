"""Compare the converted Core ML packages with the PyTorch fixtures. Requires macOS.

    python model-ios/make_fixture.py                    # once, any OS
    python model-ios/validate_coreml.py                 # FP32 exports
    python model-ios/validate_coreml.py --exports model-ios/exports/efficientvit-sam-l0-fp16

Reports encoder embedding error, per-prompt mask IoU against PyTorch, and
median latency for the encoder (first mask) and decoder (cached prompts).
"""

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _efficientvit_import import REPO_ROOT  # noqa: E402
from make_fixture import iou, low_res_to_mask  # noqa: E402

import coremltools as ct  # noqa: E402

UNITS = {"all": ct.ComputeUnit.ALL, "cpu": ct.ComputeUnit.CPU_ONLY, "gpu": ct.ComputeUnit.CPU_AND_GPU,
         "ane": ct.ComputeUnit.CPU_AND_NE}


def timed(fn, runs: int) -> tuple[dict, float]:
    out = fn()  # warm-up (includes on-device compilation)
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - start) * 1000)
    return out, float(np.median(times))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exports", default="model-ios/exports/efficientvit-sam-l0-fp32")
    parser.add_argument("--fixture", default="model-ios/fixtures/ReferencePhoto")
    parser.add_argument("--compute-units", default="all", choices=sorted(UNITS))
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()
    if platform.system() != "Darwin":
        raise SystemExit("Core ML prediction needs macOS. Run this on a Mac.")

    exports = os.path.join(REPO_ROOT, args.exports)
    fixture = os.path.join(REPO_ROOT, args.fixture)
    cfg = json.load(open(os.path.join(exports, "model_config.json")))
    meta = json.load(open(os.path.join(fixture, "prompts.json")))
    W, H = meta["size"]

    units = UNITS[args.compute_units]
    encoder = ct.models.MLModel(os.path.join(exports, "ImageEncoder.mlpackage"), compute_units=units)
    decoder = ct.models.MLModel(os.path.join(exports, "MaskDecoder.mlpackage"), compute_units=units)

    enc_in = Image.open(os.path.join(fixture, "encoder_input.png")).convert("RGB")
    out, enc_ms = timed(lambda: encoder.predict({"image": enc_in}), args.runs)
    emb = out["image_embeddings"].astype(np.float32)
    ref = np.load(os.path.join(fixture, "embeddings.npy"))
    print(f"{cfg['model']} {cfg['precision']} on {args.compute_units}")
    print(f"encoder: {enc_ms:.1f} ms median | embedding max abs err {np.abs(emb - ref).max():.3e}, "
          f"mean {np.abs(emb - ref).mean():.3e}")

    for p in meta["prompts"]:
        feed = {"image_embeddings": emb,
                "point_coords": np.array(p["point_coords"], dtype=np.float32),
                "point_labels": np.array(p["point_labels"], dtype=np.float32)}
        out, dec_ms = timed(lambda: decoder.predict(feed), args.runs)
        mask = low_res_to_mask(torch.from_numpy(out["masks"].astype(np.float32)), (H, W), cfg["prompt_input_size"])
        torch_mask = np.array(Image.open(os.path.join(fixture, f"mask_{p['name']}.png"))) > 127
        print(f"{p['name']:>14}: decoder {dec_ms:.1f} ms median | mask IoU vs PyTorch {iou(mask, torch_mask):.4f} | "
              f"predicted IoU {float(out['iou_predictions'].ravel()[0]):.3f} (PyTorch {p['iou_prediction']:.3f})")


if __name__ == "__main__":
    main()
