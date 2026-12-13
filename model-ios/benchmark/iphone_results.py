"""Import, verify and tabulate iPhone benchmark runs exported from the MISO app.

    # 1. Import a zip shared from the app (Run benchmark > Save / Export).
    python3 model-ios/benchmark/iphone_results.py import ~/Downloads/l0_fp32_iphone_coreml-all.zip

    # 2. Optional: agreement of an FP16 run with the iPhone FP32 run (instead of the GPU).
    python3 model-ios/benchmark/iphone_results.py agree l0_fp16_iphone_coreml-all l0_fp32_iphone_coreml-all

    # 3. One table with the team's GPU runs and the iPhone runs.
    python3 model-ios/benchmark/iphone_results.py table

`import` unpacks the run into model-ios/benchmark/results/<run>/, converts masks/*.png
into masks.npz (same keys and layout as the GPU runs: "<image_id>_<ann_id>" -> bool HxW),
and recomputes every IoU and summary number from the masks against testset.json to check
the app's arithmetic. The team's benchmarks/ folder is only read, never written.
"""
import argparse
import glob
import json
import os
import shutil
import sys
import tempfile
import zipfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from prepare_testset import rle_decode  # noqa: E402

RESULTS = os.path.join(HERE, "results")
TESTSET = os.path.join(HERE, "testset", "testset.json")
GPU_RESULTS = os.path.join(REPO_ROOT, "benchmarks", "results")
GROUPS = ["all", "point", "box", "small", "medium", "large"]
TOL = 1e-6


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Same definition as benchmarks/benchmark_efficientvit_sam_model.py."""
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def mean(values):
    return float(np.mean(values)) if values else None


def accuracy(records):
    def group(pred):
        vals = [r["iou"] for r in records if pred(r)]
        return {"miou": mean(vals), "n": len(vals)}
    return {
        "all": group(lambda r: True),
        "point": group(lambda r: r["prompt_type"] == "point"),
        "box": group(lambda r: r["prompt_type"] == "box"),
        "small": group(lambda r: r["size"] == "small"),
        "medium": group(lambda r: r["size"] == "medium"),
        "large": group(lambda r: r["size"] == "large"),
    }


def agreement(masks, reference, keys, reference_path):
    vals = [iou(masks[k], reference[k]) for k in keys if k in reference]
    return {
        "reference": os.path.relpath(reference_path, REPO_ROOT),
        "n": len(vals),
        "unmatched": len(keys) - len(vals),
        "mean_iou": mean(vals),
        "median_iou": float(np.median(vals)) if vals else None,
        "min_iou": float(np.min(vals)) if vals else None,
        "frac_ge_0.99": float(np.mean(np.array(vals) >= 0.99)) if vals else None,
    }


def load_testset():
    if not os.path.exists(TESTSET):
        sys.exit(f"{TESTSET} not found.")
    return json.load(open(TESTSET))


def close(a, b):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= TOL


def find_run_dir(root):
    hits = [os.path.dirname(p) for p in glob.glob(os.path.join(root, "**", "summary.json"), recursive=True)]
    if len(hits) != 1:
        sys.exit(f"Expected one summary.json in the export, found {len(hits)}.")
    return hits[0]


def cmd_import(args):
    testset = load_testset()
    with tempfile.TemporaryDirectory() as tmp:
        if os.path.isdir(args.export):
            src = args.export
        else:
            with zipfile.ZipFile(args.export) as z:
                z.extractall(tmp)
            src = find_run_dir(tmp)
        summary = json.load(open(os.path.join(src, "summary.json")))
        per_object = json.load(open(os.path.join(src, "per_object.json")))
        name = args.name or os.path.basename(os.path.normpath(src))
        dest = os.path.join(RESULTS, name)
        if os.path.exists(dest):
            if not args.overwrite:
                sys.exit(f"{dest} exists. Pass --overwrite to replace it.")
            shutil.rmtree(dest)
        os.makedirs(dest)
        for f in ("summary.json", "per_object.json", "timings.json", "results_row.md", "summary.txt"):
            if os.path.exists(os.path.join(src, f)):
                shutil.copy(os.path.join(src, f), dest)

        if summary["config"]["manifest_meta"] != testset["manifest_meta"]:
            sys.exit("The run used a different manifest than testset.json.")

        # Masks -> masks.npz, recomputing IoU vs COCO ground truth from the masks themselves.
        records = {f"{r['image_id']}_{r['ann_id']}": r for r in per_object}
        masks, problems = {}, []
        for entry in testset["images"]:
            h, w = entry["height"], entry["width"]
            for obj in entry["objects"]:
                key = f"{entry['image_id']}_{obj['ann_id']}"
                png = os.path.join(src, "masks", f"{key}.png")
                if not os.path.exists(png) or key not in records:
                    problems.append(f"{key}: missing mask or per-object record")
                    continue
                m = np.array(Image.open(png).convert("L")) > 127
                if m.shape != (h, w):
                    problems.append(f"{key}: mask is {m.shape[1]}x{m.shape[0]}, expected {w}x{h}")
                    continue
                masks[key] = m
                gt = rle_decode(obj["gt_rle"], h, w)
                value = iou(m, gt)
                if not close(value, records[key]["iou"]):
                    problems.append(f"{key}: IoU {value:.6f} from the mask, app reported {records[key]['iou']:.6f}")
        np.savez_compressed(os.path.join(dest, "masks.npz"), **masks)

        recomputed = accuracy(list(records.values()))
        for g in GROUPS:
            got, ours = summary["accuracy"][g], recomputed[g]
            if got["n"] != ours["n"] or not close(got["miou"], ours["miou"]):
                problems.append(f"accuracy[{g}]: app {got}, recomputed {ours}")

        ref = testset.get("reference")
        if ref and summary.get("agreement"):
            ref_path = os.path.join(REPO_ROOT, ref["folder"], "masks.npz")
            if os.path.exists(ref_path):
                again = agreement(masks, np.load(ref_path), list(masks), ref_path)
                for k in ("n", "mean_iou", "min_iou", "frac_ge_0.99"):
                    if not close(summary["agreement"].get(k), again[k]):
                        problems.append(f"agreement[{k}]: app {summary['agreement'].get(k)}, recomputed {again[k]}")

    run = summary["run"]
    print(f"Imported {name} -> {os.path.relpath(dest, REPO_ROOT)}")
    print(f"  {run['hardware']}, {run['os']}, {run['precision']}, compute {run.get('coreml_compute_units')}, build {run.get('build')}")
    print(f"  {len(masks)} masks; mIoU all {pct(summary['accuracy']['all']['miou'])}")
    if run.get("build") == "debug":
        print("  WARNING: Debug build. Latency is not reportable; re-run with a Release build.")
    if problems:
        print(f"VERIFY FAILED ({len(problems)} problems):")
        for p in problems[:20]:
            print("  " + p)
        sys.exit(1)
    print("VERIFIED: every IoU, the accuracy groups and the GPU agreement match the exported masks.")


def cmd_agree(args):
    run_dir = os.path.join(RESULTS, args.run)
    ref_dir = args.reference if os.path.isdir(args.reference) else os.path.join(RESULTS, args.reference)
    masks = np.load(os.path.join(run_dir, "masks.npz"))
    ref_path = os.path.join(ref_dir, "masks.npz")
    result = agreement(masks, np.load(ref_path), list(masks.files), ref_path)
    result["reference_tag"] = json.load(open(os.path.join(ref_dir, "summary.json")))["run"]["tag"]
    out = os.path.join(run_dir, f"agreement_vs_{os.path.basename(os.path.normpath(ref_dir))}.json")
    json.dump(result, open(out, "w"), indent=2)
    print(f"Agreement of {args.run} with {result['reference_tag']}: mean {pct(result['mean_iou'])}, "
          f"min {pct(result['min_iou'])}, ≥99% {pct(result['frac_ge_0.99'])} (n={result['n']})")
    print(f"Wrote {os.path.relpath(out, REPO_ROOT)}")


def pct(v):
    return "–" if v is None else f"{v * 100:.2f}"


def ms(d):
    return "–" if not d or d.get("median") is None else f"{d['median']:.2f}"


def cmd_table(args):
    rows = []
    for path in sorted(glob.glob(os.path.join(GPU_RESULTS, "*", "summary.json"))) + \
            sorted(glob.glob(os.path.join(RESULTS, "*", "summary.json"))):
        s = json.load(open(path))
        if "run" not in s or args.filter not in s["run"]["tag"]:
            continue
        r, a, g, lt = s["run"], s["accuracy"], s.get("agreement"), s["latency_ms"]
        iphone = r.get("host") == "iPhone"
        size = s["size"].get("coreml_compiled_MiB") if iphone else s["size"].get("estimated_MiB")
        if size is None and not iphone and "fp32" in r["precision"]:
            size = s["size"].get("fp32_weights_MiB")
        mem = s["memory"].get("ios_footprint_sampled_max_MiB") if iphone else s["memory"].get("cuda_peak_allocated_MiB")
        rows.append([
            os.path.basename(os.path.dirname(path)), r["hardware"],
            r["precision"] + (f" ({r.get('coreml_compute_units')})" if iphone else ""),
            pct(a["all"]["miou"]), pct(a["point"]["miou"]), pct(a["box"]["miou"]),
            pct(g["mean_iou"]) if g else "–", pct(g["min_iou"]) if g else "–",
            pct(g.get("frac_ge_0.99")) if g else "–",
            ms(lt["initial"]), ms(lt.get("initial_set_image")), ms(lt["cached"]),
            "–" if size is None else f"{size:.1f}", "–" if mem is None else f"{mem:.1f}",
        ])
    if not rows:
        sys.exit("No matching runs found.")
    header = ["Run", "Hardware", "Precision", "mIoU all", "Point", "Box", "Agree mean", "Agree min",
              "Agree ≥99%", "Initial (ms)", "Set image (ms)", "Cached (ms)", "Size (MiB)", "Peak mem (MiB)"]
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join(["---"] * len(header)) + "|")
    for row in rows:
        print("| " + " | ".join(row) + " |")
    print("\nGPU: size = weights MiB (FP32 or --weight_bits estimate), memory = CUDA peak allocated.")
    print("iPhone: size = compiled Core ML models, memory = max app footprint sampled during the run.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("import", help="unpack and verify an exported run")
    i.add_argument("export", help="zip shared from the app, or an unzipped run folder")
    i.add_argument("--name", help="results folder name (default: the run name in the zip)")
    i.add_argument("--overwrite", action="store_true")
    a = sub.add_parser("agree", help="agreement of one imported run with another run")
    a.add_argument("run")
    a.add_argument("reference", help="imported run name or any run folder with masks.npz")
    t = sub.add_parser("table", help="print GPU and iPhone runs as one Markdown table")
    t.add_argument("filter", nargs="?", default="")
    args = p.parse_args()
    {"import": cmd_import, "agree": cmd_agree, "table": cmd_table}[args.cmd](args)


if __name__ == "__main__":
    main()
