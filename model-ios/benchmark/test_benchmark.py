"""Tests for the iPhone benchmark tooling (no phone needed).

    python3 -m pytest model-ios/benchmark/test_benchmark.py -q

Builds a fake app export from the GPU FP32 run's own masks, then checks that
iphone_results.py imports it, rebuilds masks.npz, and verifies every number.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from iphone_results import accuracy, agreement, iou  # noqa: E402
from prepare_testset import rle_decode, rle_encode  # noqa: E402

TESTSET = json.load(open(os.path.join(HERE, "testset", "testset.json")))
REF_DIR = os.path.join(REPO_ROOT, TESTSET["reference"]["folder"])


def test_rle_roundtrip_and_layout():
    rng = np.random.default_rng(0)
    for shape in [(1, 1), (3, 5), (17, 9)]:
        m = rng.random(shape) > 0.5
        assert (rle_decode(rle_encode(m), *shape) == m).all()
    assert rle_encode(np.array([[0, 1, 1], [1, 0, 0]])) == [1, 3, 2]
    assert rle_encode(np.array([[1, 1], [0, 1]])) == [0, 2, 1, 1]


def test_testset_matches_team_manifest():
    manifest = json.load(open(os.path.join(REPO_ROOT, "benchmarks", "data", "manifest.json")))
    assert TESTSET["manifest_meta"] == manifest["meta"]
    assert [e["image_id"] for e in TESTSET["images"]] == [e["image_id"] for e in manifest["images"]]
    for ours, theirs in zip(TESTSET["images"], manifest["images"]):
        assert [(o["ann_id"], o["prompt_type"], o["prompt"]) for o in ours["objects"]] == \
               [(o["ann_id"], o["prompt_type"], o["prompt"]) for o in theirs["objects"]]
    assert TESTSET["counts"] == {"images": 100, "objects": 262, "point": 134, "box": 128}
    assert TESTSET["settings"] == {"warmup": 5, "repeats": 3, "cached_repeats": 3}


def test_gt_reproduces_gpu_accuracy():
    ref = np.load(os.path.join(REF_DIR, "masks.npz"))
    records = []
    for e in TESTSET["images"]:
        for o in e["objects"]:
            key = f"{e['image_id']}_{o['ann_id']}"
            gt = rle_decode(o["gt_rle"], e["height"], e["width"])
            records.append({"iou": iou(ref[key], gt), "prompt_type": o["prompt_type"], "size": o["size"]})
    ours = accuracy(records)
    for g, v in TESTSET["reference"]["accuracy"].items():
        assert ours[g]["n"] == v["n"]
        assert abs(ours[g]["miou"] - v["miou"]) < 1e-9


def make_export(tmp_path, tamper=False):
    """An export shaped exactly like BenchmarkExport.swift writes, using the GPU masks."""
    ref = np.load(os.path.join(REF_DIR, "masks.npz"))
    run = tmp_path / "l0_fp32_iphone_coreml-all"
    (run / "masks").mkdir(parents=True)
    per_object = []
    for e in TESTSET["images"]:
        for o in e["objects"]:
            key = f"{e['image_id']}_{o['ann_id']}"
            m = ref[key]
            Image.fromarray(m.astype(np.uint8) * 255).save(run / "masks" / f"{key}.png")
            gt = rle_decode(o["gt_rle"], e["height"], e["width"])
            per_object.append({"image_id": e["image_id"], "ann_id": o["ann_id"], "category_id": o["category_id"],
                               "prompt_type": o["prompt_type"], "area": o["area"], "size": o["size"],
                               "iou": iou(m, gt), "agreement_iou": 1.0, "predicted_iou": 0.9})
    if tamper:
        per_object[0]["iou"] += 0.01
    acc = accuracy(per_object)
    summary = {
        "run": {"tag": "l0_fp32", "precision": "fp32", "hardware": "iPhone18,1", "host": "iPhone",
                "os": "iOS 26.1", "coreml_compute_units": "all", "build": "release"},
        "config": {"manifest_meta": TESTSET["manifest_meta"], "checkpoint": "Core ML"},
        "accuracy": acc,
        "agreement": {"n": len(per_object), "unmatched": 0, "mean_iou": 1.0, "median_iou": 1.0,
                      "min_iou": 1.0, "frac_ge_0.99": 1.0},
        "latency_ms": {"initial": {"median": 40.0, "p95": 50.0, "n": 300},
                       "initial_set_image": {"median": 30.0, "p95": 35.0, "n": 300},
                       "cached": {"median": 8.0, "p95": 9.0, "n": 786}},
        "size": {"estimated_MiB": None, "coreml_compiled_MiB": 141.5},
        "memory": {"cuda_peak_allocated_MiB": None, "ios_footprint_sampled_max_MiB": 400.0},
    }
    (run / "summary.json").write_text(json.dumps(summary))
    (run / "per_object.json").write_text(json.dumps(per_object))
    return run


def run_tool(*args, results):
    env = dict(os.environ, PYTHONPATH=HERE)
    code = ("import sys, iphone_results as r; r.RESULTS = sys.argv[1]; sys.argv = ['x'] + sys.argv[2:]; r.main()")
    return subprocess.run([sys.executable, "-c", code, str(results), *args], capture_output=True, text=True, env=env)


@pytest.mark.skipif(not os.path.exists(os.path.join(REF_DIR, "masks.npz")), reason="GPU reference masks not present")
def test_import_verifies_and_tabulates(tmp_path):
    export = make_export(tmp_path / "export")
    results = tmp_path / "results"
    out = run_tool("import", str(export), results=results)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "VERIFIED" in out.stdout
    npz = np.load(results / export.name / "masks.npz")
    assert len(npz.files) == 262 and npz[npz.files[0]].dtype == bool

    table = run_tool("table", results=results)
    assert table.returncode == 0, table.stderr
    assert "l0_fp32_node3510_cuda_fp32" in table.stdout and export.name in table.stdout

    agree = run_tool("agree", export.name, REF_DIR, results=results)
    assert agree.returncode == 0, agree.stderr
    data = json.load(open(results / export.name / "agreement_vs_l0_fp32_node3510_cuda_fp32.json"))
    assert data["mean_iou"] == 1.0 and data["n"] == 262


@pytest.mark.skipif(not os.path.exists(os.path.join(REF_DIR, "masks.npz")), reason="GPU reference masks not present")
def test_import_rejects_wrong_iou(tmp_path):
    export = make_export(tmp_path / "export", tamper=True)
    out = run_tool("import", str(export), results=tmp_path / "results")
    assert out.returncode == 1
    assert "VERIFY FAILED" in out.stdout


def test_agreement_definition():
    a = {"k": np.array([[1, 1], [0, 0]], bool), "j": np.ones((2, 2), bool)}
    b = {"k": np.array([[1, 0], [0, 0]], bool)}
    r = agreement(a, b, ["k", "j"], os.path.join(REPO_ROOT, "x"))
    assert r["n"] == 1 and r["unmatched"] == 1 and r["mean_iou"] == 0.5
