"""
Project benchmark for EfficientViT-SAM (6.5940 proposal, Sec. 3).

On a fixed, seeded COCO subset (the "manifest"), measures:
  accuracy    mean IoU over prompted objects vs. COCO ground-truth masks
              (the authors' protocol), split by prompt type and COCO size bucket
  agreement   IoU vs. a reference run's masks (--reference), e.g. the FP32 baseline
  latency     initial = set_image (preprocess + encoder) + decoder + overlay
              cached  = decoder + overlay, with the image embedding already cached
              Image file decode is excluded. The NumPy overlay is a stand-in for
              rendering, not the app's real rendering pipeline.
  size        parameters, FP32 weight size, optional estimated size at --weight_bits,
              on-disk checkpoint size and SHA-256
  memory      CUDA peak allocated tensor memory (includes weights; CUDA only)

Notes
  - Point prompts are the authors' first Clicker click (deepest interior point of the
    ground-truth mask): an oracle prompt, not a simulated user click.
  - --fp16 uses CUDA autocast (mixed precision). It is not equivalent to a pure-FP16
    Core ML model.
  - Requires the efficientvit repo; sam_eval_utils also needs `pip install lvis`.

Run with plain python (no torchrun needed), from any directory.
"""
import argparse
import contextlib
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from tqdm import tqdm

MANIFEST_VERSION = 2
SMALL_MAX, MEDIUM_MAX = 32**2, 96**2  # COCO size buckets (pixel area)


# ----------------------------------------------------------------------------- setup


def resolve_efficientvit_root(arg):
    """Find the efficientvit repo: --efficientvit_root, the script's own location,
    or an installed (pip install -e) package."""

    def is_root(path):
        return os.path.isdir(os.path.join(path, "efficientvit")) and os.path.isdir(
            os.path.join(path, "applications", "efficientvit_sam")
        )

    if arg:
        root = os.path.abspath(os.path.expanduser(arg))
        if not is_root(root):
            sys.exit(f"--efficientvit_root {root} does not look like the efficientvit repo")
        return root

    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(os.path.dirname(here), "efficientvit"),  # miso/benchmarks/ -> miso/efficientvit
        os.path.join(os.getcwd(), "efficientvit"),            # run from miso/
        os.path.dirname(os.path.dirname(here)),               # old location inside efficientvit/applications/
    ]
    try:
        import efficientvit

        candidates.append(os.path.dirname(os.path.dirname(os.path.abspath(efficientvit.__file__))))
    except ImportError:
        pass
    for root in candidates:
        if is_root(root):
            return root
    sys.exit("Could not locate the efficientvit repo. Pass --efficientvit_root /path/to/efficientvit")


def pick_device(name):
    if name:
        dev = torch.device(name)
    elif torch.cuda.is_available():
        dev = torch.device("cuda")
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            sys.exit("CUDA requested but not available")
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(dev)
    if dev.type == "mps" and not torch.backends.mps.is_available():
        sys.exit("MPS requested but not available")
    return dev


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()


def hardware_name(dev):
    if dev.type == "cuda":
        return torch.cuda.get_device_name(dev)
    if platform.system() == "Darwin":
        try:
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# -------------------------------------------------------------------------- manifest


def build_manifest(coco, image_root, num_images, max_objects, seed, Clicker):
    """Seeded subset: images, target objects, and a point or box prompt for each."""
    rng = random.Random(seed)
    img_ids = sorted(coco.getImgIds())
    rng.shuffle(img_ids)
    images = []
    for img_id in img_ids:
        info = coco.loadImgs(img_id)[0]
        if not os.path.exists(os.path.join(image_root, info["file_name"])):
            continue  # lets image_root point at a subset folder
        anns = [a for a in coco.loadAnns(coco.getAnnIds(imgIds=img_id, iscrowd=False)) if a["area"] >= 1]
        if not anns:
            continue
        rng.shuffle(anns)
        objects = []
        for a in anns[:max_objects]:
            prompt_type = rng.choice(["point", "box"])
            if prompt_type == "box":
                x, y, w, h = a["bbox"]
                prompt = [x, y, x + w, y + h]
            else:
                gt = coco.annToMask(a).astype(bool)
                clicker = Clicker(gt_mask=gt)
                clicker.make_next_click(np.zeros_like(gt))
                row, col = clicker.clicks_list[-1].coords
                prompt = [int(col), int(row)]  # (x, y)
            objects.append({"ann_id": a["id"], "prompt_type": prompt_type, "prompt": prompt})
        images.append({"image_id": img_id, "file_name": info["file_name"], "objects": objects})
        if len(images) == num_images:
            break
    return images


def load_or_build_manifest(args, coco, ann_sha256, Clicker):
    meta = {
        "version": MANIFEST_VERSION,
        "seed": args.seed,
        "num_images": args.num_images,
        "max_objects": args.max_objects,
        "annotation_sha256": ann_sha256,
    }
    path = os.path.abspath(os.path.expanduser(args.manifest or os.path.join(args.bench_dir, "manifest.json")))

    if os.path.exists(path):
        data = json.load(open(path))
        if isinstance(data, list):  # written by the first version of this script
            print(f"Warning: {path} is an old-format manifest with no metadata; using it without validation.")
            return data, path, None
        mismatched = {k: {"manifest": data["meta"].get(k), "requested": v} for k, v in meta.items() if data["meta"].get(k) != v}
        if mismatched:
            sys.exit(
                f"Manifest {path} was built with different settings:\n{json.dumps(mismatched, indent=2)}\n"
                "Rerun with the manifest's settings, or pass a new --manifest path."
            )
        print(f"Loaded manifest: {path}")
        return data["images"], path, data["meta"]

    images = build_manifest(coco, args.image_root, args.num_images, args.max_objects, args.seed, Clicker)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump({"meta": meta, "images": images}, open(path, "w"), indent=1)
    print(f"Built manifest: {path}")
    return images, path, meta


# --------------------------------------------------------------------------- helpers


def predict(predictor, obj):
    """Same mask choice as the authors' eval: 3 candidates, keep highest predicted IoU."""
    if obj["prompt_type"] == "box":
        masks, scores, _ = predictor.predict(
            point_coords=None, point_labels=None, box=np.array(obj["prompt"]), multimask_output=True
        )
    else:
        masks, scores, _ = predictor.predict(
            point_coords=np.array([obj["prompt"]]), point_labels=np.array([1]), box=None, multimask_output=True
        )
    return masks[scores.argmax()]


def render_overlay(image, mask):
    """Stand-in for the app's rendering step (CPU NumPy blend)."""
    out = image.copy()
    out[mask] = (0.5 * out[mask] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
    return out


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union > 0 else 1.0


def size_bucket(area):
    return "small" if area < SMALL_MAX else "medium" if area < MEDIUM_MAX else "large"


def ms_stats(times):
    if not times:
        return {"median": None, "p95": None, "n": 0}
    t = np.array(times) * 1000
    return {"median": float(np.median(t)), "p95": float(np.percentile(t, 95)), "n": len(t)}


def print_summary(s, out_dir):
    pct = lambda v: "n/a" if v is None else f"{v * 100:.2f}"
    num = lambda v, f: "n/a" if v is None else f.format(v)
    lat = lambda d: "n/a" if d["median"] is None else f"{d['median']:7.2f} ms   (p95 {d['p95']:.2f} ms, n={d['n']})"
    acc = s["accuracy"]
    a = lambda k: f"{pct(acc[k]['miou']):>6}   (n={acc[k]['n']})"
    r, c, z, lt = s["run"], s["counts"], s["size"], s["latency_ms"]

    est = "n/a (pass --weight_bits)"
    if z["weight_bits"] is not None:
        est = f"{z['estimated_MiB']:.1f} MiB at {z['weight_bits']:g} bits/weight"

    sections = [
        ("Setup", [
            ("Run", r["tag"]),
            ("Model", r["model"]),
            ("Hardware", f"{r['hardware']}  [{r['device']}, {r['precision']}]"),
            ("PyTorch / CUDA", f"{r['torch']} / {r['cuda'] or 'n/a'}"),
            ("Images / objects", f"{c['images']} / {c['objects']}  ({c['point']} point, {c['box']} box)"),
        ]),
        ("Accuracy (mean IoU over objects, %)", [
            ("All", a("all")), ("Point", a("point")), ("Box", a("box")),
            ("Small", a("small")), ("Medium", a("medium")), ("Large", a("large")),
        ]),
    ]
    g = s["agreement"]
    if g is not None:
        frac = "n/a" if g["frac_ge_0.99"] is None else f"{g['frac_ge_0.99'] * 100:.1f}%"
        sections.append(("Agreement vs. reference (IoU, %)", [
            ("Mean", pct(g["mean_iou"])),
            ("Min", pct(g["min_iou"])),
            ("Objects >= 99%", f"{frac}  (n={g['n']}, unmatched {g['unmatched']})"),
        ]))
    sections += [
        ("Latency (median)", [
            ("Initial", lat(lt["initial"])),
            ("  set_image part", lat(lt["initial_set_image"])),
            ("Cached", lat(lt["cached"])),
        ]),
        ("Size & memory", [
            ("Parameters", num(z["params_M"], "{:.1f} M")),
            ("FP32 weights", num(z["fp32_weights_MiB"], "{:.1f} MiB")),
            ("Est. compressed", est),
            ("Checkpoint file", num(z["checkpoint_file_MiB"], "{:.1f} MiB")),
            ("CUDA peak alloc.", num(s["memory"]["cuda_peak_allocated_MiB"], "{:.1f} MiB")),
        ]),
    ]

    width = 64
    print("\n" + "=" * width)
    print(" EfficientViT-SAM benchmark".center(width))
    print("=" * width)
    for title, rows in sections:
        print(f"\n {title}")
        print(" " + "-" * (width - 2))
        for label, value in rows:
            print(f"   {label:<20}{value}")
    print("\n" + "=" * width)
    print(f" Saved to: {out_dir}/")
    print("=" * width + "\n")


# ------------------------------------------------------------------------------ main


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="efficientvit-sam-l0")
    p.add_argument("--weight_url", default=None, help="local checkpoint path (default: the repo's assets folder)")
    p.add_argument("--efficientvit_root", default=None, help="path to the efficientvit repo (auto-detected if omitted)")
    p.add_argument("--image_root", required=True)
    p.add_argument("--annotation_json_file", required=True)
    p.add_argument("--num_images", type=int, default=100)
    p.add_argument("--max_objects", type=int, default=3, help="target objects per image")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None, help="cuda, cuda:N, mps, or cpu (auto if omitted)")
    p.add_argument("--fp16", action="store_true", help="CUDA autocast (mixed precision)")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=3, help="initial-latency runs per image")
    p.add_argument("--cached_repeats", type=int, default=3, help="cached-latency runs per object")
    p.add_argument("--weight_bits", type=float, default=None, help="bits per weight, for an estimated compressed size")
    p.add_argument("--reference", default=None, help="masks.npz from a reference run, for agreement")
    p.add_argument("--tag", default=None, help="name for this run (default: model name)")
    p.add_argument("--bench_dir", default=None, help="where the manifest and run folders go (default: results/ next to this script)")
    p.add_argument("--manifest", default=None, help="default: <bench_dir>/manifest.json")
    p.add_argument("--out_dir", default=None, help="default: <bench_dir>/<tag>_<device>_<precision>")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    args.bench_dir = args.bench_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

    for name in ("num_images", "max_objects", "repeats", "cached_repeats"):
        if getattr(args, name) < 1:
            p.error(f"--{name} must be >= 1")
    if args.warmup < 0:
        p.error("--warmup must be >= 0")
    if args.weight_bits is not None and args.weight_bits <= 0:
        p.error("--weight_bits must be > 0")

    root = resolve_efficientvit_root(args.efficientvit_root)
    sys.path.insert(0, root)
    sys.path.insert(0, os.path.join(root, "applications", "efficientvit_sam"))
    from sam_eval_utils import Clicker  # same click rule as the authors' point eval
    from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor
    from efficientvit.sam_model_zoo import create_efficientvit_sam_model

    dev = pick_device(args.device)
    use_fp16 = args.fp16 and dev.type == "cuda"
    if args.fp16 and not use_fp16:
        print("Warning: --fp16 is only applied on CUDA; running in FP32.")
    precision = "fp16-autocast" if use_fp16 else "fp32"
    tag = args.tag or args.model

    out_dir = os.path.abspath(os.path.expanduser(
        args.out_dir or os.path.join(args.bench_dir, f"{tag}_{dev.type}_{precision}")
    ))
    if os.path.exists(os.path.join(out_dir, "summary.json")) and not args.overwrite:
        sys.exit(f"{out_dir} already has results. Use a different --tag or --out_dir, or pass --overwrite.")
    os.makedirs(out_dir, exist_ok=True)

    ckpt = os.path.abspath(os.path.expanduser(args.weight_url)) if args.weight_url else os.path.join(
        root, "assets", "checkpoints", "efficientvit_sam", args.model.replace("-", "_") + ".pt"
    )
    if not os.path.isfile(ckpt):
        sys.exit(f"Checkpoint not found: {ckpt}")

    image_root = os.path.abspath(os.path.expanduser(args.image_root))
    ann_file = os.path.abspath(os.path.expanduser(args.annotation_json_file))
    args.image_root = image_root
    coco = COCO(ann_file)

    manifest, manifest_path, manifest_meta = load_or_build_manifest(args, coco, file_sha256(ann_file), Clicker)
    if not manifest:
        sys.exit("Manifest is empty: no usable images found under --image_root.")
    if any(not e["objects"] for e in manifest):
        sys.exit("Manifest contains images with no objects.")
    missing = [e["file_name"] for e in manifest if not os.path.exists(os.path.join(image_root, e["file_name"]))]
    if missing:
        sys.exit(f"{len(missing)} manifest images are missing from {image_root}, e.g. {missing[0]}")

    ref, ref_keys, ref_path = None, set(), None
    if args.reference:
        ref_path = os.path.abspath(os.path.expanduser(args.reference))
        ref = np.load(ref_path)
        ref_keys = set(ref.files)

    model = create_efficientvit_sam_model(args.model, True, ckpt).to(dev).eval()
    predictor = EfficientViTSamPredictor(model)

    load = lambda e: np.array(Image.open(os.path.join(image_root, e["file_name"])).convert("RGB"))
    amp = (lambda: torch.autocast("cuda", dtype=torch.float16)) if use_fp16 else contextlib.nullcontext

    # Warm up one point prompt and one box prompt (untimed)
    warm = []
    for want in ("point", "box"):
        for e in manifest:
            o = next((o for o in e["objects"] if o["prompt_type"] == want), None)
            if o is not None:
                warm.append((load(e), o))
                break

    set_image_times, init_times, cached_times, results, masks_out = [], [], [], [], {}
    with torch.inference_mode(), amp():
        for _ in range(args.warmup):
            for img, o in warm:
                predictor.set_image(img)
                predict(predictor, o)
        sync(dev)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)

        for entry in tqdm(manifest):
            image = load(entry)  # file decode is excluded from timing

            # Initial latency: new image -> first mask rendered
            for _ in range(args.repeats):
                sync(dev)
                t0 = time.perf_counter()
                predictor.set_image(image)
                sync(dev)
                t1 = time.perf_counter()
                mask = predict(predictor, entry["objects"][0])
                render_overlay(image, mask)
                sync(dev)
                t2 = time.perf_counter()
                set_image_times.append(t1 - t0)
                init_times.append(t2 - t0)

            # Cached latency + accuracy: prompts on the already-encoded image
            for obj in entry["objects"]:
                for _ in range(args.cached_repeats):
                    sync(dev)
                    t0 = time.perf_counter()
                    mask = predict(predictor, obj)
                    render_overlay(image, mask)
                    sync(dev)
                    cached_times.append(time.perf_counter() - t0)

                ann = coco.loadAnns(obj["ann_id"])[0]
                gt = coco.annToMask(ann).astype(bool)
                key = f"{entry['image_id']}_{obj['ann_id']}"
                result = {
                    "image_id": entry["image_id"],
                    "ann_id": obj["ann_id"],
                    "category_id": ann["category_id"],
                    "prompt_type": obj["prompt_type"],
                    "area": ann["area"],
                    "size": size_bucket(ann["area"]),
                    "iou": iou(mask, gt),
                }
                if ref is not None:
                    ok = key in ref_keys and ref[key].shape == mask.shape
                    result["agreement_iou"] = iou(mask, ref[key]) if ok else None
                results.append(result)
                masks_out[key] = mask

    # ---------------------------------------------------------------- summary
    def miou(pred):
        v = [r["iou"] for r in results if pred(r)]
        return {"miou": float(np.mean(v)) if v else None, "n": len(v)}

    accuracy = {
        "all": miou(lambda r: True),
        "point": miou(lambda r: r["prompt_type"] == "point"),
        "box": miou(lambda r: r["prompt_type"] == "box"),
        "small": miou(lambda r: r["size"] == "small"),
        "medium": miou(lambda r: r["size"] == "medium"),
        "large": miou(lambda r: r["size"] == "large"),
    }

    agreement = None
    if ref is not None:
        vals = [r["agreement_iou"] for r in results if r.get("agreement_iou") is not None]
        agreement = {
            "reference": ref_path,
            "n": len(vals),
            "unmatched": len(results) - len(vals),
            "mean_iou": float(np.mean(vals)) if vals else None,
            "median_iou": float(np.median(vals)) if vals else None,
            "min_iou": float(np.min(vals)) if vals else None,
            "frac_ge_0.99": float(np.mean(np.array(vals) >= 0.99)) if vals else None,
        }

    params = sum(p.numel() for p in model.parameters())
    summary = {
        "run": {
            "tag": tag,
            "model": args.model,
            "precision": precision,
            "device": str(dev),
            "hardware": hardware_name(dev),
            "os": platform.platform(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "command": " ".join(sys.argv),
        },
        "config": {
            "manifest": manifest_path,
            "manifest_meta": manifest_meta,
            "image_root": image_root,
            "annotation_json_file": ann_file,
            "checkpoint": ckpt,
            "efficientvit_root": root,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "cached_repeats": args.cached_repeats,
        },
        "counts": {
            "images": len(manifest),
            "objects": len(results),
            "point": accuracy["point"]["n"],
            "box": accuracy["box"]["n"],
        },
        "accuracy": accuracy,
        "agreement": agreement,
        "latency_ms": {
            "initial": ms_stats(init_times),
            "initial_set_image": ms_stats(set_image_times),
            "cached": ms_stats(cached_times),
        },
        "size": {
            "params_M": params / 1e6,
            "fp32_weights_MiB": params * 4 / 2**20,
            "weight_bits": args.weight_bits,
            "estimated_MiB": params * args.weight_bits / 8 / 2**20 if args.weight_bits else None,
            "checkpoint_file_MiB": os.path.getsize(ckpt) / 2**20,
            "checkpoint_sha256": file_sha256(ckpt),
        },
        "memory": {
            "cuda_peak_allocated_MiB": torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else None,
        },
    }

    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    json.dump(results, open(os.path.join(out_dir, "per_object.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(out_dir, "masks.npz"), **masks_out)
    print_summary(summary, out_dir)


if __name__ == "__main__":
    main()