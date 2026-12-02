"""Accuracy evaluation of EfficientViT-SAM variants on a fixed COCO val2017 subset.

Reuses the repo's Clicker and iou (applications/efficientvit_sam/sam_eval_utils.py).
Every variant sees exactly the same images, objects and prompts:
  - images/objects are sampled once with a fixed seed
  - each object is randomly assigned a point prompt or a box prompt (50/50, same seed)
  - point prompt = the repo's first click (deepest interior point of the ground-truth mask)
  - box prompt   = the COCO ground-truth box
Reported per variant: mIoU vs COCO ground truth (overall, by object size, by prompt type)
and "agreement" = IoU against the fp32 baseline's masks on identical inputs.
IoU values are in percent (0-100), like the repo's eval script.

Setup (once, on the cluster):
    mkdir -p ~/data/coco && cd ~/data/coco
    wget http://images.cocodataset.org/zips/val2017.zip
    wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip
    unzip -q val2017.zip && unzip -q annotations_trainval2017.zip

Run from miso/:
    python benchmarks/eval_miou.py --coco_root ~/data/coco --num_images 100
"""

import argparse
import contextlib
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_util
from pycocotools.coco import COCO

HERE = os.path.dirname(os.path.abspath(__file__))
EVIT_ROOT = os.path.join(os.path.dirname(HERE), "efficientvit")
sys.path.append(EVIT_ROOT)
sys.path.append(os.path.join(EVIT_ROOT, "applications", "efficientvit_sam"))

from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor  # noqa: E402
from efficientvit.sam_model_zoo import create_efficientvit_sam_model  # noqa: E402
from sam_eval_utils import Clicker, iou  # noqa: E402


# ----------------------------------------------------------------------------
# Variants. To add a new one (fake-quantized, pruned, ...), write a function that
# takes a freshly loaded model and returns (model, amp_context_factory), and
# register it in VARIANTS.
# ----------------------------------------------------------------------------
def variant_fp32(model):
    return model, contextlib.nullcontext


def variant_fp16(model):
    # autocast, as the repo does; the attention layer still runs its math in fp32 internally
    return model, lambda: torch.autocast("cuda", dtype=torch.float16)


VARIANTS = {"fp32": variant_fp32, "fp16": variant_fp16}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--coco_root", required=True, help="folder containing val2017/ and annotations/")
    p.add_argument("--model", default="efficientvit-sam-l0")
    p.add_argument("--weight_url", default=None)
    p.add_argument("--variants", nargs="+", default=["fp32", "fp16"], choices=list(VARIANTS))
    p.add_argument("--num_images", type=int, default=100)
    p.add_argument("--max_objs_per_image", type=int, default=5)
    p.add_argument("--min_area", type=float, default=1.0, help="skip objects with COCO area below this")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    return p.parse_args()


def ann_to_mask(ann, h, w):
    seg = ann["segmentation"]
    if isinstance(seg, list):
        rle = mask_util.merge(mask_util.frPyObjects(seg, h, w))
    elif isinstance(seg["counts"], list):
        rle = mask_util.frPyObjects(seg, h, w)
    else:
        rle = seg
    return mask_util.decode(rle) > 0


def build_subset(coco, num_images, max_objs, min_area, seed):
    """Sample images, objects and prompts once. Returns a list of per-object dicts."""
    rng = np.random.RandomState(seed)
    img_ids = rng.permutation(sorted(coco.getImgIds()))
    items = []
    n_images = 0
    for img_id in img_ids:
        if n_images >= num_images:
            break
        img_id = int(img_id)
        info = coco.imgs[img_id]
        h, w = info["height"], info["width"]
        anns = [
            a for a in coco.loadAnns(coco.getAnnIds(imgIds=[img_id])) if a["iscrowd"] == 0 and a["area"] >= min_area
        ]
        anns = sorted(anns, key=lambda a: a["id"])
        if len(anns) > max_objs:
            keep = rng.choice(len(anns), size=max_objs, replace=False)
            anns = [anns[i] for i in sorted(keep)]
        kept = 0
        for ann in anns:
            gt = ann_to_mask(ann, h, w)
            if not gt.any():
                continue
            prompt = "box" if rng.rand() < 0.5 else "point"
            clicker = Clicker(gt_mask=gt)
            clicker.make_next_click(np.zeros_like(gt))
            cy, cx = clicker.clicks_list[-1].coords
            x, y, bw, bh = ann["bbox"]
            items.append(
                {
                    "image_id": img_id,
                    "file_name": info["file_name"],
                    "ann_id": ann["id"],
                    "area": ann["area"],
                    "prompt": prompt,
                    "point": [int(cx), int(cy)],
                    "box": [x, y, x + bw, y + bh],
                }
            )
            kept += 1
        if kept:
            n_images += 1
    return items


def size_bucket(area):
    if area < 32**2:
        return "small"
    if area > 96**2:
        return "large"
    return "medium"


def mean_or_none(vals):
    return float(np.mean(vals)) if len(vals) else None


def summarize(records):
    out = {"n_objects": len(records), "all": mean_or_none([r["iou"] for r in records])}
    for b in ("small", "medium", "large"):
        out[b] = mean_or_none([r["iou"] for r in records if size_bucket(r["area"]) == b])
    for pt in ("point", "box"):
        out[pt] = mean_or_none([r["iou"] for r in records if r["prompt"] == pt])
    agree = [r["agreement"] for r in records if r.get("agreement") is not None]
    out["agreement_with_fp32"] = mean_or_none(agree)
    return out


def run_variant(name, args, weight_url, coco, items, img_dir, baseline_rles):
    model = create_efficientvit_sam_model(args.model, True, weight_url).cuda().eval()
    model, amp = VARIANTS[name](model)
    pred = EfficientViTSamPredictor(model)

    by_image = {}
    for it in items:
        by_image.setdefault(it["image_id"], []).append(it)

    records, rles = [], {}
    for img_id, objs in by_image.items():
        info = coco.imgs[img_id]
        h, w = info["height"], info["width"]
        img = np.array(Image.open(os.path.join(img_dir, info["file_name"])).convert("RGB"))
        with amp():
            pred.set_image(img)
        for o in objs:
            ann = coco.anns[o["ann_id"]]
            gt = ann_to_mask(ann, h, w)
            with amp():
                if o["prompt"] == "point":
                    masks, scores, _ = pred.predict(
                        point_coords=np.array([o["point"]]), point_labels=np.array([1]), multimask_output=True
                    )
                else:
                    masks, scores, _ = pred.predict(box=np.array(o["box"]), multimask_output=True)
            m = masks[scores.argmax()]
            rec = {"area": o["area"], "prompt": o["prompt"], "iou": iou(m, gt)}
            rle = mask_util.encode(np.asfortranarray(m.astype(np.uint8)))
            rles[o["ann_id"]] = rle
            if baseline_rles is None:
                rec["agreement"] = 100.0  # this run is the baseline itself
            else:
                base = mask_util.decode(baseline_rles[o["ann_id"]]) > 0
                rec["agreement"] = iou(m, base)
            records.append(rec)
    del model, pred
    torch.cuda.empty_cache()
    return summarize(records), rles


def fmt(v):
    return "     n/a" if v is None else f"{v:8.2f}"


def main():
    args = parse_args()
    assert torch.cuda.is_available(), "This evaluation needs a CUDA GPU."
    coco_root = os.path.expanduser(args.coco_root)
    img_dir = os.path.join(coco_root, "val2017")
    ann_file = os.path.join(coco_root, "annotations", "instances_val2017.json")
    for path in (img_dir, ann_file):
        if not os.path.exists(path):
            sys.exit(f"Not found: {path}")

    weight_url = args.weight_url or os.path.join(
        EVIT_ROOT, "assets", "checkpoints", "efficientvit_sam", args.model.replace("-", "_") + ".pt"
    )
    variants = list(args.variants)
    if "fp32" in variants:
        variants.remove("fp32")
    variants = ["fp32"] + variants  # fp32 always first: it is the agreement baseline

    coco = COCO(ann_file)
    items = build_subset(coco, args.num_images, args.max_objs_per_image, args.min_area, args.seed)
    n_img = len({it["image_id"] for it in items})
    n_point = sum(it["prompt"] == "point" for it in items)
    print(f"\nSubset: {n_img} images, {len(items)} objects ({n_point} point, {len(items) - n_point} box), seed={args.seed}")

    results_dir = os.path.join(HERE, "results")
    os.makedirs(results_dir, exist_ok=True)
    subset_path = os.path.join(results_dir, f"eval_subset_seed{args.seed}_n{args.num_images}.json")
    with open(subset_path, "w") as f:
        json.dump(items, f)
    print(f"Saved subset manifest: {subset_path}")

    summaries, baseline_rles = {}, None
    for name in variants:
        print(f"Running {name} ...")
        summaries[name], rles = run_variant(name, args, weight_url, coco, items, img_dir, baseline_rles)
        if name == "fp32":
            baseline_rles = rles

    print(f"\nModel: {args.model}  GPU: {torch.cuda.get_device_name(0)}  (IoU in %)")
    print(f"{'variant':<10}{'mIoU':>8}{'small':>8}{'medium':>8}{'large':>8}{'point':>8}{'box':>8}{'agree':>8}{'n':>6}")
    for name in variants:
        s = summaries[name]
        print(
            f"{name:<10}{fmt(s['all'])}{fmt(s['small'])}{fmt(s['medium'])}{fmt(s['large'])}"
            f"{fmt(s['point'])}{fmt(s['box'])}{fmt(s['agreement_with_fp32'])}{s['n_objects']:>6}"
        )

    out = args.out or os.path.join(results_dir, f"eval_{args.model}.json")
    with open(out, "w") as f:
        json.dump(
            {
                "model": args.model,
                "gpu": torch.cuda.get_device_name(0),
                "seed": args.seed,
                "num_images": n_img,
                "num_objects": len(items),
                "summaries": summaries,
            },
            f,
            indent=2,
        )
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
    