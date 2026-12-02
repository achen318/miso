"""Baseline benchmark for EfficientViT-SAM: latency, peak GPU memory, model size.

Run from the miso/ folder:
    python benchmarks/bench.py --precision fp32
    python benchmarks/bench.py --precision fp16
Results are printed and saved as JSON in benchmarks/results/.
"""

import argparse
import contextlib
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
EVIT_ROOT = os.path.join(os.path.dirname(HERE), "efficientvit")
sys.path.append(EVIT_ROOT)

from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor  # noqa: E402
from efficientvit.sam_model_zoo import create_efficientvit_sam_model  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="efficientvit-sam-l0")
    p.add_argument("--weight_url", default=None)
    p.add_argument("--image_dir", default=os.path.join(EVIT_ROOT, "assets", "fig"))
    p.add_argument("--precision", default="fp32", choices=["fp32", "fp16"])
    p.add_argument("--warmup", type=int, default=5, help="untimed runs per image per stage")
    p.add_argument("--runs", type=int, default=20, help="timed runs per image per stage")
    p.add_argument("--out", default=None)
    return p.parse_args()


def load_images(image_dir):
    paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        paths += glob.glob(os.path.join(image_dir, ext))
    paths = sorted(paths)
    if not paths:
        sys.exit(f"No images found in {image_dir}")
    return paths, [np.array(Image.open(p).convert("RGB")) for p in paths]


def sync():
    torch.cuda.synchronize()


def timeit(fn, warmup, runs):
    for _ in range(warmup):
        fn()
    sync()
    out = []
    for _ in range(runs):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


def summarize(ms):
    a = np.asarray(ms)
    return {
        "median_ms": float(np.median(a)),
        "p95_ms": float(np.percentile(a, 95)),
        "mean_ms": float(a.mean()),
        "n": int(a.size),
    }


def main():
    args = parse_args()
    assert torch.cuda.is_available(), "This benchmark needs a CUDA GPU."
    device = torch.device("cuda")

    weight_url = args.weight_url or os.path.join(
        EVIT_ROOT, "assets", "checkpoints", "efficientvit_sam", args.model.replace("-", "_") + ".pt"
    )
    model = create_efficientvit_sam_model(args.model, True, weight_url).to(device).eval()
    pred = EfficientViTSamPredictor(model)

    def nparams(m):
        return sum(p.numel() for p in m.parameters())

    def nbytes(m):
        return sum(p.numel() * p.element_size() for p in m.parameters())

    size = {
        "params_total_M": nparams(model) / 1e6,
        "params_encoder_M": nparams(model.image_encoder) / 1e6,
        "params_prompt_and_decoder_M": (nparams(model.prompt_encoder) + nparams(model.mask_decoder)) / 1e6,
        "param_bytes_MB": nbytes(model) / 1e6,
        "checkpoint_file_MB": os.path.getsize(weight_url) / 1e6,
    }

    def amp():
        if args.precision == "fp16":
            return torch.autocast("cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    def preprocess(img):
        return model.transform(img).unsqueeze(0).to(device)

    def encode(x):
        with torch.inference_mode(), amp():
            model.image_encoder(x)

    def set_image(img):
        with amp():
            pred.set_image(img)

    paths, imgs = load_images(args.image_dir)
    stages = ["preprocess", "encoder", "set_image_total", "predict_point", "predict_box"]
    res = {k: [] for k in stages}

    torch.cuda.reset_peak_memory_stats()
    weights_mem_mb = torch.cuda.memory_allocated() / 1e6

    for img in imgs:
        h, w = img.shape[:2]
        point = np.array([[w // 2, h // 2]])
        label = np.array([1])
        box = np.array([w // 4, h // 4, 3 * w // 4, 3 * h // 4])

        res["preprocess"] += timeit(lambda: preprocess(img), args.warmup, args.runs)
        x = preprocess(img)
        res["encoder"] += timeit(lambda: encode(x), args.warmup, args.runs)
        res["set_image_total"] += timeit(lambda: set_image(img), args.warmup, args.runs)

        set_image(img)  # cache the embedding, then time only the decoder side
        res["predict_point"] += timeit(
            lambda: _predict(pred, amp, point_coords=point, point_labels=label), args.warmup, args.runs
        )
        res["predict_box"] += timeit(lambda: _predict(pred, amp, box=box), args.warmup, args.runs)

    peak_mem_mb = torch.cuda.max_memory_allocated() / 1e6
    summary = {k: summarize(v) for k, v in res.items()}
    initial_median = summary["set_image_total"]["median_ms"] + summary["predict_point"]["median_ms"]

    print(f"\nModel: {args.model}  precision: {args.precision}  GPU: {torch.cuda.get_device_name(0)}")
    print(f"Images: {[os.path.basename(p) for p in paths]}  (warmup={args.warmup}, runs/image={args.runs})\n")
    print(f"{'stage':<18}{'median ms':>12}{'p95 ms':>12}{'mean ms':>12}")
    for k in stages:
        s = summary[k]
        print(f"{k:<18}{s['median_ms']:>12.2f}{s['p95_ms']:>12.2f}{s['mean_ms']:>12.2f}")
    print(f"\ninitial latency (set_image_total + predict_point, medians): {initial_median:.2f} ms")
    print(f"cached latency (predict_point / predict_box medians): "
          f"{summary['predict_point']['median_ms']:.2f} / {summary['predict_box']['median_ms']:.2f} ms")
    print(f"GPU memory: weights {weights_mem_mb:.1f} MB, peak during inference {peak_mem_mb:.1f} MB (PyTorch allocator)")
    print(f"params: total {size['params_total_M']:.2f}M, encoder {size['params_encoder_M']:.2f}M, "
          f"prompt+decoder {size['params_prompt_and_decoder_M']:.2f}M; "
          f"param bytes {size['param_bytes_MB']:.1f} MB, checkpoint file {size['checkpoint_file_MB']:.1f} MB")

    out = args.out or os.path.join(HERE, "results", f"{args.model}_{args.precision}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(
            {
                "model": args.model,
                "precision": args.precision,
                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "images": [os.path.basename(p) for p in paths],
                "warmup": args.warmup,
                "runs_per_image": args.runs,
                "latency": summary,
                "initial_latency_median_ms": initial_median,
                "gpu_memory_MB": {"weights": weights_mem_mb, "peak": peak_mem_mb},
                "size": size,
            },
            f,
            indent=2,
        )
    print(f"\nSaved {out}")


def _predict(pred, amp, **kwargs):
    with amp():
        pred.predict(multimask_output=True, **kwargs)


if __name__ == "__main__":
    main()
    