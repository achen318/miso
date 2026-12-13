"""Print a Markdown table of benchmark runs saved in benchmarks/results/.

Reads each run's summary.json (written by benchmark_efficientvit_sam_model.py).
Does not run any benchmarks and does not write any files; it only prints.

Usage (from miso/):
    python benchmarks/collect_results.py             # all runs
    python benchmarks/collect_results.py node3510    # only runs whose tag contains "node3510"

Runs inside results/archive/ are ignored (only results/<run>/summary.json is read).
All variants share the L0 architecture (34.8M parameters, 132.7 MiB at FP32), so those
values are not repeated per row; see each run's summary.json for full details.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FILTER = sys.argv[1] if len(sys.argv) > 1 else ""


def pct(v):
    return "–" if v is None else f"{v * 100:.2f}"


def ms(d):
    return "–" if d.get("median") is None else f"{d['median']:.2f}"


def size_mib(summary):
    """Estimated size if --weight_bits was given; FP32 size for the original checkpoint; else unknown."""
    z = summary["size"]
    if z.get("estimated_MiB") is not None:
        return f"{z['estimated_MiB']:.1f}"
    original = "assets/checkpoints/efficientvit_sam" in summary["config"]["checkpoint"]
    if original and "fp32" in summary["run"]["precision"]:
        return f"{z['fp32_weights_MiB']:.1f}"
    return "–"


def peak_mib(summary):
    v = summary["memory"].get("cuda_peak_allocated_MiB")
    return "–" if v is None else f"{v:.1f}"


rows = []
for path in sorted(glob.glob(os.path.join(HERE, "results", "*", "summary.json"))):
    s = json.load(open(path))
    if "run" not in s:  # old-format summary from the first script version
        continue
    if FILTER not in s["run"]["tag"]:
        continue
    r, a, g, lt = s["run"], s["accuracy"], s["agreement"], s["latency_ms"]
    rows.append([
        r["tag"],
        r.get("host", "–"),
        r["precision"],
        pct(a["all"]["miou"]),
        pct(a["point"]["miou"]),
        pct(a["box"]["miou"]),
        pct(g["mean_iou"]) if g else "–",
        pct(g["min_iou"]) if g else "–",
        pct(g.get("frac_ge_0.99")) if g else "–",
        ms(lt["initial"]),
        ms(lt["cached"]),
        size_mib(s),
        peak_mib(s),
    ])

if not rows:
    sys.exit(f"No matching runs found in {os.path.join(HERE, 'results')}" + (f" for '{FILTER}'" if FILTER else ""))

header = ["Run", "Host", "Precision", "mIoU all", "Point", "Box",
          "Agree mean", "Agree min", "Agree ≥99%", "Initial (ms)", "Cached (ms)",
          "Est. size (MiB)", "CUDA peak (MiB)"]
print("| " + " | ".join(header) + " |")
print("|" + "|".join(["---"] * len(header)) + "|")
for row in rows:
    print("| " + " | ".join(row) + " |")