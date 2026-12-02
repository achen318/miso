"""
Label-free check of a compressed variant against the original fp32 model.
No COCO needed: it compares the variant's outputs to the original's on the same inputs.

Run from miso/ (GPU if available, else CPU):
  python model/check.py ref [--images DIR]          once: run the original, save its outputs
  python model/check.py eval original --fp16sim     the original with a phone-like fp16 encoder
  python model/check.py eval model/variants/int8.pt
  python model/check.py sweep                       per-layer sensitivity to int4 (for 'mixed')
  python model/check.py sweep --kind prune          per-layer sensitivity to 50% pruning

Inputs: the repo's 5 sample photos (+ every image in --images, e.g. your phone photos),
each with 9 point prompts (3x3 grid) and 3 box prompts.

What 'eval' reports:
  embedding error   ||e_variant - e_original|| / ||e_original|| of the encoder output,
                    averaged over images. Most sensitive signal; good for ranking.
  agreement         IoU between the variant's mask and the original's, per prompt.
                    Rule of thumb: >=97% essentially lossless, 90-97% probably fine
                    (confirm with COCO mIoU later), <90% likely >10 points of mIoU lost.
  NaN / inf         any non-finite value in the embedding = broken (e.g. fp16 overflow).
Each eval appends a row to model/results/results.csv (your report table).
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compress import (EVIT_DIR, REPO_DIR, RESULTS_DIR, encoder_layers, fake_quant_, fold_bn, load_model,
                      prune_)

from efficientvit.models.efficientvit import sam as sam_mod
from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor
from efficientvit.models.nn.ops import LiteMLA, UpSampleLayer

REF_DIR = os.path.join(REPO_DIR, "model", "check_ref")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# ---------------------------------------------------------------- inputs
def list_images(extra_dir=None):
    dirs = [os.path.join(EVIT_DIR, "assets", "fig")] + ([os.path.expanduser(extra_dir)] if extra_dir else [])
    files = []
    for d in dirs:
        files += [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith(IMAGE_EXTS)]
    return files


def load_image(path, max_side=2048):
    img = Image.open(path).convert("RGB")
    if max(img.size) > max_side:  # big phone photos: shrink so masks stay small
        img.thumbnail((max_side, max_side))
    return np.array(img)


def prompts_for(h, w):
    pts = [("point", [round(fx * w), round(fy * h)]) for fy in (0.25, 0.5, 0.75) for fx in (0.25, 0.5, 0.75)]
    boxes = [(0.25, 0.25, 0.75, 0.75), (0.05, 0.2, 0.5, 0.9), (0.5, 0.1, 0.95, 0.8)]
    pts += [("box", [round(a * w), round(b * h), round(c * w), round(d * h)]) for a, b, c, d in boxes]
    return pts


# ---------------------------------------------------------------- running the model
def _relu_linear_att_fp16(self, qkv):
    """LiteMLA attention WITHOUT the repo's upcast to fp32, i.e. what an fp16 Neural
    Engine would compute. Note 'out + self.eps' with eps=1e-15 adds 0 in fp16."""
    B, _, H, W = qkv.shape
    qkv = qkv.reshape(B, -1, 3 * self.dim, H * W)
    q, k, v = qkv[:, :, : self.dim], qkv[:, :, self.dim : 2 * self.dim], qkv[:, :, 2 * self.dim :]
    q, k = self.kernel_func(q), self.kernel_func(k)
    q = q * LiteMLA.att_scale  # scales numerator AND denominator: same result, but out of fp16's tiny range
    v = F.pad(v, (0, 0, 0, 1), mode="constant", value=1)
    out = torch.matmul(torch.matmul(v, k.transpose(-1, -2)), q)
    out = out[:, :, :-1] / (out[:, :, -1:] + self.eps)
    return out.reshape(B, -1, H, W)


class Runner:
    def __init__(self, model, device, fp16sim=False, att_fp32=False, att_scale=1.0):
        self.model = model.to(device).eval()
        self.device = device
        self.fp16sim = fp16sim
        LiteMLA.att_scale = att_scale
        if fp16sim:
            # Phone-like: encoder weights AND math in fp16, attention not upcast (unless
            # att_fp32: keep the repo's fp32 attention, to measure the rest of the network).
            # The decoder stays fp32 here (all the known fp16 risks are in the encoder).
            if not att_fp32:
                LiteMLA.relu_linear_att = _relu_linear_att_fp16
            if not getattr(UpSampleLayer, "_fp16sim", False):  # repo upcasts resize to fp32 and keeps it
                orig_forward = UpSampleLayer.forward
                UpSampleLayer.forward = lambda self_, x: orig_forward(self_, x).to(x.dtype)
                UpSampleLayer._fp16sim = True
            self.model.image_encoder.half()
        self.predictor = EfficientViTSamPredictor(self.model)

    @torch.inference_mode()
    def embed(self, image):
        """Encoder output for one image; also leaves it cached in the predictor."""
        p, m = self.predictor, self.model
        p.reset_image()
        p.original_size = image.shape[:2]
        p.input_size = sam_mod.ResizeLongestSide.get_preprocess_shape(*image.shape[:2], long_side_length=m.image_size[0])
        x = m.transform(image).unsqueeze(0).to(self.device)
        if self.fp16sim:
            x = x.half()
        feats = m.image_encoder(x).float()
        p.features = feats
        p.is_image_set = True
        return feats

    @torch.inference_mode()
    def mask(self, kind, prompt):
        """Same rule as the authors' eval: 3 candidates, keep the highest predicted IoU."""
        if kind == "box":
            masks, scores, _ = self.predictor.predict(box=np.array(prompt), multimask_output=True)
        else:
            masks, scores, _ = self.predictor.predict(
                point_coords=np.array([prompt]), point_labels=np.array([1]), multimask_output=True
            )
        return masks[scores.argmax()]


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union > 0 else 1.0


def pick_device(name):
    return name or ("cuda" if torch.cuda.is_available() else "cpu")


def load_ref():
    meta_path = os.path.join(REF_DIR, "meta.json")
    if not os.path.exists(meta_path):
        raise SystemExit("No reference yet. Run first:  python model/check.py ref")
    meta = json.load(open(meta_path))
    emb = np.load(os.path.join(REF_DIR, "embeddings.npz"))
    masks = np.load(os.path.join(REF_DIR, "masks.npz"))
    return meta, emb, masks


# ---------------------------------------------------------------- commands
def cmd_ref(args):
    device = pick_device(args.device)
    runner = Runner(load_model(), device)
    files = list_images(args.images)
    os.makedirs(REF_DIR, exist_ok=True)
    embs, masks, meta = {}, {}, {"device": device, "images": []}
    for i, f in enumerate(files):
        img = load_image(f)
        embs[f"img{i}"] = runner.embed(img).cpu().numpy()
        prompts = prompts_for(*img.shape[:2])
        for j, (kind, pr) in enumerate(prompts):
            masks[f"img{i}_{j}"] = runner.mask(kind, pr)
        meta["images"].append({"key": f"img{i}", "path": f, "prompts": prompts})
        print(f"  {os.path.basename(f):30s} {img.shape[1]}x{img.shape[0]}  {len(prompts)} prompts")
    np.savez(os.path.join(REF_DIR, "embeddings.npz"), **embs)
    np.savez_compressed(os.path.join(REF_DIR, "masks.npz"), **masks)
    json.dump(meta, open(os.path.join(REF_DIR, "meta.json"), "w"), indent=1)
    print(f"\nReference saved to {REF_DIR}/ ({len(files)} images, {len(masks)} prompts, {device}).")
    print("Sanity check:  python model/check.py eval original   (should give 100% agreement)\n")


def emb_error(e, ref):
    e, ref = e.astype(np.float64), ref.astype(np.float64)
    if not np.isfinite(e).all():
        return float("nan")
    return float(np.linalg.norm(e - ref) / np.linalg.norm(ref))


def cmd_eval(args):
    meta, ref_emb, ref_masks = load_ref()
    device = pick_device(args.device)
    weights = None if args.variant == "original" else args.variant
    model = load_model(weights, eps=args.eps)
    runner = Runner(model, device, fp16sim=args.fp16sim, att_fp32=args.att_fp32, att_scale=args.att_scale)

    errs, nonfinite, rows = [], 0, []
    t0 = time.time()
    for im in meta["images"]:
        img = load_image(im["path"])
        e = runner.embed(img).cpu().numpy()
        nonfinite += int((~np.isfinite(e)).sum())
        errs.append(emb_error(e, ref_emb[im["key"]]))
        for j, (kind, pr) in enumerate(im["prompts"]):
            key = f"{im['key']}_{j}"
            rows.append((kind, iou(runner.mask(kind, pr), ref_masks[key]), key))

    ag = lambda t=None: float(np.mean([r[1] for r in rows if t is None or r[0] == t]))
    worst = min(rows, key=lambda r: r[1])
    sidecar = os.path.splitext(args.variant)[0] + ".json"
    size = json.load(open(sidecar)) if weights and os.path.exists(sidecar) else None
    name = "original" if weights is None else os.path.splitext(os.path.basename(args.variant))[0]
    tag = (name + (" [fp16sim]" if args.fp16sim else "") + (" [att_fp32]" if args.att_fp32 else "")
           + (f" [att_scale={args.att_scale:g}]" if args.att_scale != 1.0 else "")
           + (f" [eps={args.eps:g}]" if args.eps is not None else ""))
    res = {
        "variant": tag,
        "emb_rel_err_mean": float(np.mean(errs)),
        "emb_rel_err_max": float(np.max(errs)),
        "nonfinite_values": nonfinite,
        "agreement_all": ag(),
        "agreement_point": ag("point"),
        "agreement_box": ag("box"),
        "agreement_worst": worst[1],
        "stored_MB": size["stored_MB"] if size else None,
        "stored_MB_if_sparse": size["stored_MB_if_sparse"] if size else None,
        "encoder_sparsity": size["encoder_weight_sparsity"] if size else None,
    }

    a = res["agreement_all"]
    verdict = ("BROKEN (NaN/inf in the embedding)" if nonfinite else
               "essentially lossless" if a >= 0.97 else
               "probably fine, confirm with COCO mIoU later" if a >= 0.90 else
               "likely too lossy (>10 mIoU points at risk)")
    print(f"\n=== {tag}  ({device}, {len(meta['images'])} images, {len(rows)} prompts, {time.time() - t0:.0f}s)")
    print(f"  embedding error     mean {res['emb_rel_err_mean']:.4f}   max {res['emb_rel_err_max']:.4f}")
    print(f"  NaN/inf values      {nonfinite}")
    print(f"  agreement (IoU)     all {a:.2%}   point {res['agreement_point']:.2%}   box {res['agreement_box']:.2%}")
    print(f"  worst prompt        {worst[1]:.2%}  ({worst[2]}, {worst[0]})")
    if size:
        line = f"  stored size (est.)  {size['stored_MB']:.1f} MB   (fp16 original {size['reference_fp16_MB']:.1f} MB)"
        if size["encoder_weight_sparsity"] > 0.01:
            line += f"   if sparse: {size['stored_MB_if_sparse']:.1f} MB, sparsity {size['encoder_weight_sparsity']:.0%}"
        print(line)
    print(f"  verdict             {verdict}\n")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "results.csv")
    new = not os.path.exists(out)
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res))
        if new:
            w.writeheader()
        w.writerow(res)


@torch.no_grad()
def cmd_sweep(args):
    """Damage ONE layer at a time (int4, or pruning), measure the embedding error."""
    meta, ref_emb, _ = load_ref()
    device = pick_device(args.device)
    model = load_model()
    fold_bn(model)
    runner = Runner(model, device)
    images = [(im["key"], load_image(im["path"])) for im in meta["images"][: args.max_images]]

    def score():
        return float(np.mean([emb_error(runner.embed(img).cpu().numpy(), ref_emb[k]) for k, img in images]))

    base = score()
    layers = encoder_layers(model, skip_depthwise=args.kind == "prune")
    ranking = []
    for i, (name, m) in enumerate(layers):
        orig = m.weight.detach().clone()
        if args.kind == "quant":
            fake_quant_(m.weight, args.bits, args.block or None)
        else:
            prune_(m.weight, args.sparsity)
        err = score()
        m.weight.copy_(orig)
        ranking.append({"layer": name + ".weight", "emb_rel_err": err, "params": m.weight.numel()})
        print(f"  [{i + 1:2d}/{len(layers)}] {err:.4f}  {name}")
    ranking.sort(key=lambda r: -r["emb_rel_err"])

    tag = f"quant{args.bits}_b{args.block}" if args.kind == "quant" else f"prune{int(args.sparsity * 100)}"
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, f"sensitivity_{tag}.json")
    json.dump({"kind": tag, "baseline_after_fold": base, "ranking": ranking}, open(out, "w"), indent=1)
    print(f"\nBaseline (folded, nothing damaged): {base:.6f}")
    print("Most sensitive layers:")
    for r in ranking[:12]:
        print(f"  {r['emb_rel_err']:.4f}  {r['params'] / 1e6:6.3f}M  {r['layer']}")
    print(f"\nSaved {out}\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("ref")
    r.add_argument("--images", default=None, help="extra folder of photos (e.g. phone photos)")
    e = sub.add_parser("eval")
    e.add_argument("variant", help="path to a variant .pt, or 'original'")
    e.add_argument("--fp16sim", action="store_true", help="encoder in true fp16, attention not upcast")
    e.add_argument("--eps", type=float, default=None, help="override LiteMLA eps (default 1e-15)")
    e.add_argument("--att_fp32", action="store_true", help="with --fp16sim: keep attention in fp32 (control)")
    e.add_argument("--att_scale", type=float, default=1.0, help="with --fp16sim: multiply q by this in attention")
    s = sub.add_parser("sweep")
    s.add_argument("--kind", choices=["quant", "prune"], default="quant")
    s.add_argument("--bits", type=int, default=4)
    s.add_argument("--block", type=int, default=32)
    s.add_argument("--sparsity", type=float, default=0.5)
    s.add_argument("--max_images", type=int, default=5, help="images used per measurement")
    args = p.parse_args()
    {"ref": cmd_ref, "eval": cmd_eval, "sweep": cmd_sweep}[args.cmd](args)


if __name__ == "__main__":
    main()