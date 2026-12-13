"""Build the iPhone benchmark test set from the team's GPU benchmark data.

    # Full build (needs COCO instances_val2017.json; downloads it if --download is given)
    python model-ios/benchmark/prepare_testset.py --annotation_json_file <coco>/annotations/instances_val2017.json

    # Images only (no COCO needed): regenerate the PNGs from the committed testset.json.
    # Run this on the Mac before building the app in Xcode.
    python model-ios/benchmark/prepare_testset.py

Inputs (read-only, owned by the team):
  benchmarks/data/manifest.json   seeded images, objects, and prompts
  benchmarks/data/images/*.jpg    the 100 COCO val2017 images
  benchmarks/results/l0_fp32_node3510_cuda_fp32/masks.npz   GPU FP32 masks (agreement reference)

Outputs (model-ios/benchmark/testset/):
  testset.json   committed. Prompts, COCO ground-truth masks and reference masks
                 (run-length encoded), areas, size buckets, and a SHA-256 of every
                 image's decoded RGB pixels.
  images/*.png   gitignored. Each image decoded with PIL .convert("RGB"), exactly as
                 the GPU benchmark loads it, saved losslessly so the phone sees
                 identical pixels. No EXIF is written, so no orientation is applied.

Mask RLE: row-major runs over height x width, alternating 0-runs and 1-runs,
starting with a (possibly empty) 0-run. Counts sum to width * height.
"""

import argparse
import hashlib
import json
import os
import sys
import urllib.request
import zipfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
TEAM_BENCHMARKS = os.path.join(REPO_ROOT, "benchmarks")

TESTSET_VERSION = 1
DEFAULT_OUT = os.path.join(HERE, "testset")
DEFAULT_REFERENCE = os.path.join(REPO_ROOT, "benchmarks", "results", "l0_fp32_node3510_cuda_fp32")
COCO_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
# Settings copied from the GPU runs' summary.json "config" so both protocols match.
SETTINGS = {"warmup": 5, "repeats": 3, "cached_repeats": 3}


def rle_encode(mask: np.ndarray) -> list[int]:
    flat = np.asarray(mask, dtype=bool).ravel()
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    bounds = np.concatenate([[0], change, [flat.size]])
    counts = np.diff(bounds).tolist()
    if flat.size and flat[0]:
        counts = [0] + counts
    return [int(c) for c in counts]


def rle_decode(counts: list[int], height: int, width: int) -> np.ndarray:
    if sum(counts) != height * width:
        raise ValueError(f"RLE covers {sum(counts)} pixels, expected {height * width}")
    values = np.zeros(len(counts), dtype=bool)
    values[1::2] = True
    return np.repeat(values, counts).reshape(height, width)


def load_rgb(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))  # same call as the GPU benchmark


def rgb_sha256(rgb: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()).hexdigest()


def download_annotations(dest_dir: str) -> str:
    os.makedirs(dest_dir, exist_ok=True)
    path = os.path.join(dest_dir, "annotations", "instances_val2017.json")
    if os.path.exists(path):
        return path
    zip_path = os.path.join(dest_dir, "annotations_trainval2017.zip")
    print(f"Downloading {COCO_ANN_URL} (about 250 MB) ...")
    urllib.request.urlretrieve(COCO_ANN_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extract("annotations/instances_val2017.json", dest_dir)
    os.remove(zip_path)
    return path


def write_images(testset: dict, image_root: str, out_dir: str) -> None:
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    for entry in testset["images"]:
        src = os.path.join(image_root, entry["file_name"])
        if not os.path.exists(src):
            sys.exit(f"Missing benchmark image: {src}")
        rgb = load_rgb(src)
        if rgb.shape[:2] != (entry["height"], entry["width"]) or rgb_sha256(rgb) != entry["rgb_sha256"]:
            sys.exit(f"{src} does not match testset.json (different pixels). Rebuild with --annotation_json_file.")
        Image.fromarray(rgb).save(os.path.join(img_dir, entry["png"]), compress_level=9)
    print(f"Wrote {len(testset['images'])} PNGs to {img_dir}")


def build(args) -> dict:
    # The team's definitions (same size buckets and IoU as the GPU benchmark). Imported
    # here because that module needs torch, tqdm and pycocotools; images-only mode does not.
    sys.path.insert(0, TEAM_BENCHMARKS)
    from benchmark_efficientvit_sam_model import MEDIUM_MAX, SMALL_MAX, file_sha256, iou, size_bucket
    from pycocotools.coco import COCO

    manifest_doc = json.load(open(args.manifest))
    meta, images = manifest_doc["meta"], manifest_doc["images"]
    ann_sha = file_sha256(args.annotation_json_file)
    if ann_sha != meta["annotation_sha256"]:
        sys.exit(f"{args.annotation_json_file} is not the annotation file the manifest was built from "
                 f"(sha256 {ann_sha} != {meta['annotation_sha256']}).")
    coco = COCO(args.annotation_json_file)

    ref_masks, ref_info = None, None
    if args.reference:
        ref_masks = np.load(os.path.join(args.reference, "masks.npz"))
        ref_summary = json.load(open(os.path.join(args.reference, "summary.json")))
        ref_per_object = {f"{r['image_id']}_{r['ann_id']}": r for r in
                          json.load(open(os.path.join(args.reference, "per_object.json")))}
        if ref_summary["config"].get("manifest_meta") != meta:
            sys.exit("The reference run used a different manifest.")
        ref_info = {
            "tag": ref_summary["run"]["tag"],
            "folder": os.path.relpath(args.reference, REPO_ROOT),
            "precision": ref_summary["run"]["precision"],
            "hardware": ref_summary["run"]["hardware"],
            "accuracy": ref_summary["accuracy"],
            "latency_ms": ref_summary["latency_ms"],
        }

    out_images, checked = [], 0
    for entry in images:
        src = os.path.join(args.image_root, entry["file_name"])
        if not os.path.exists(src):
            sys.exit(f"Missing benchmark image: {src}")
        rgb = load_rgb(src)
        h, w = rgb.shape[:2]
        info = coco.loadImgs(entry["image_id"])[0]
        if (info["height"], info["width"]) != (h, w):
            sys.exit(f"{src} is {w}x{h} but COCO says {info['width']}x{info['height']}")
        objects = []
        for obj in entry["objects"]:
            ann = coco.loadAnns(obj["ann_id"])[0]
            gt = coco.annToMask(ann).astype(bool)
            record = {
                "ann_id": obj["ann_id"],
                "category_id": ann["category_id"],
                "prompt_type": obj["prompt_type"],
                "prompt": obj["prompt"],
                "area": ann["area"],
                "size": size_bucket(ann["area"]),
                "gt_rle": rle_encode(gt),
            }
            if ref_masks is not None:
                key = f"{entry['image_id']}_{obj['ann_id']}"
                if key not in ref_masks.files or ref_masks[key].shape != (h, w):
                    sys.exit(f"Reference masks.npz has no {h}x{w} mask for {key}")
                ref = ref_masks[key]
                record["reference_rle"] = rle_encode(ref)
                # The decoded GT must reproduce the reference run's own per-object IoU.
                expected = ref_per_object[key]["iou"]
                if abs(iou(ref, gt) - expected) > 1e-9:
                    sys.exit(f"Ground truth for {key} does not reproduce the GPU IoU ({iou(ref, gt)} vs {expected}).")
                checked += 1
            objects.append(record)
        out_images.append({
            "image_id": entry["image_id"],
            "file_name": entry["file_name"],
            "png": os.path.splitext(entry["file_name"])[0] + ".png",
            "width": w,
            "height": h,
            "rgb_sha256": rgb_sha256(rgb),
            "objects": objects,
        })

    if ref_masks is not None:
        print(f"Checked {checked} ground-truth masks against the reference run's per-object IoU.")
    return {
        "version": TESTSET_VERSION,
        "manifest": os.path.relpath(args.manifest, REPO_ROOT),
        "manifest_meta": meta,
        "image_root": os.path.relpath(args.image_root, REPO_ROOT),
        "settings": SETTINGS,
        "size_buckets": {"small_max": SMALL_MAX, "medium_max": MEDIUM_MAX},
        "reference": ref_info,
        "counts": {
            "images": len(out_images),
            "objects": sum(len(e["objects"]) for e in out_images),
            "point": sum(o["prompt_type"] == "point" for e in out_images for o in e["objects"]),
            "box": sum(o["prompt_type"] == "box" for e in out_images for o in e["objects"]),
        },
        "images": out_images,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--annotation_json_file", help="COCO instances_val2017.json; omit to only regenerate images")
    p.add_argument("--download", action="store_true", help="download COCO annotations into model-ios/coco/ if needed")
    p.add_argument("--manifest", default=os.path.join(REPO_ROOT, "benchmarks", "data", "manifest.json"))
    p.add_argument("--image_root", default=os.path.join(REPO_ROOT, "benchmarks", "data", "images"))
    p.add_argument("--reference", default=DEFAULT_REFERENCE, help="GPU run folder with masks.npz; '' for none")
    p.add_argument("--out_dir", default=DEFAULT_OUT)
    args = p.parse_args()
    for name in ("manifest", "image_root", "out_dir"):
        setattr(args, name, os.path.abspath(os.path.expanduser(getattr(args, name))))
    args.reference = os.path.abspath(os.path.expanduser(args.reference)) if args.reference else None

    if args.download and not args.annotation_json_file:
        args.annotation_json_file = download_annotations(os.path.join(REPO_ROOT, "model-ios", "coco"))

    testset_path = os.path.join(args.out_dir, "testset.json")
    if args.annotation_json_file:
        testset = build(args)
        os.makedirs(args.out_dir, exist_ok=True)
        with open(testset_path, "w") as f:
            json.dump(testset, f, separators=(",", ":"))
        print(f"Wrote {testset_path} ({os.path.getsize(testset_path) / 2**20:.2f} MiB): "
              f"{testset['counts']['images']} images, {testset['counts']['objects']} objects")
    else:
        if not os.path.exists(testset_path):
            sys.exit(f"{testset_path} not found. Pass --annotation_json_file (or --download) to build it.")
        testset = json.load(open(testset_path))
        args.image_root = os.path.join(REPO_ROOT, testset["image_root"])
    write_images(testset, args.image_root, args.out_dir)


if __name__ == "__main__":
    main()
