"""Find where the FP16 image encoder goes wrong, layer by layer and per compute unit.

Step 1 (Linux or macOS, needs the checkpoint):
    python model-ios/diagnose_fp16.py export
  writes model-ios/debug/:
    Probe-fp16.mlpackage   the plain L0 encoder, all FP16 compute, with extra outputs after every
                           backbone block, the neck, the final LayerNorm, and each attention block's
                           denominator (den = sum over tokens of relu(k)·relu(q)).
    Probe-fp32.mlpackage   the same with FP32 compute (control).
    reference.npz          the same tensors from PyTorch FP32 on the fixture photo.

Step 2 (macOS only, the copied model-ios/debug/ folder is enough, no checkpoint needed):
    python model-ios/diagnose_fp16.py run
  runs both probes on cpu, gpu, ane and all, and prints, for every tap, the relative error against
  PyTorch and the number of NaN/inf values. The first row where the FP16 error jumps (and the unit it
  happens on) is the layer to fix. It also prints the plain fp16 export's embedding error and mask IoU
  per unit, to check the probe reproduces the failure (extra outputs can change how Core ML splits
  the model between chips).
"""

import argparse
import json
import os
import platform
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _efficientvit_import import REPO_ROOT  # noqa: E402

DEBUG_DIR = os.path.join(REPO_ROOT, "model-ios", "debug")
FIXTURE = os.path.join(REPO_ROOT, "model-ios", "fixtures", "ReferencePhoto")
UNIT_NAMES = ["cpu", "gpu", "ane", "all"]


def export(eps: float | None) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image

    import coremltools as ct
    from convert_coreml import NormalizedEncoder, load_sam, make_upsampling_coreml_friendly, set_attention_eps
    from efficientvit.models.nn.ops import LiteMLA

    sam = load_sam("efficientvit-sam-l0", "model-ios/checkpoints/efficientvit_sam_l0.pt")
    if eps is not None:
        set_attention_eps(sam, eps)
    lite_eps = sorted({m.eps for m in sam.modules() if isinstance(m, LiteMLA)})
    taps: list = []
    names: list[str] = []

    def attention(self, qkv):  # same math as ops.py relu_linear_att, but records the denominator
        B, _, H, W = qkv.shape
        qkv = qkv.reshape(B, -1, 3 * self.dim, H * W)
        q, k, v = qkv[:, :, : self.dim], qkv[:, :, self.dim: 2 * self.dim], qkv[:, :, 2 * self.dim:]
        q, k = self.kernel_func(q), self.kernel_func(k)
        v = F.pad(v, (0, 0, 0, 1), mode="constant", value=1)
        out = torch.matmul(torch.matmul(v, k.transpose(-1, -2)), q)
        taps.append(out[:, :, -1:])
        out = out[:, :, :-1] / (out[:, :, -1:] + self.eps)
        return out.reshape(B, -1, H, W)

    def record(module):
        module.register_forward_hook(lambda m, i, o: taps.append(o))

    enc = sam.image_encoder
    for s, stage in enumerate(enc.backbone.stages):
        for b, block in enumerate(stage.op_list):
            record(block)
            names.append(f"s{s}_b{b}")
    for i, op in enumerate(enc.neck.input_ops):
        record(op)
        names.append(f"neck_in{i}")
    for i, op in enumerate(enc.neck.middle.op_list):
        record(op)
        names.append(f"neck_mid{i}")
    record(enc.neck.output_ops[0])
    names.append("neck_out")

    for m in sam.modules():
        if isinstance(m, LiteMLA):
            m.relu_linear_att = attention.__get__(m)

    class Probe(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = NormalizedEncoder(sam)

        def forward(self, image):
            taps.clear()
            out = self.encoder(image)
            return tuple(taps) + (out,)

    probe = Probe().eval()
    image = np.array(Image.open(os.path.join(FIXTURE, "encoder_input.png")).convert("RGB"))
    x = torch.from_numpy(image).permute(2, 0, 1)[None].float()
    with torch.no_grad():
        make_upsampling_coreml_friendly(sam)
        probe(x)  # build interpolation matrices outside the trace
        # Tap order: each attention denominator is recorded just before its block's output.
        order, ai, ni = [], 0, 0
        outs = probe(x)
        shapes = [tuple(t.shape) for t in outs[:-1]]
        for shape in shapes:
            if len(shape) == 4 and shape[2] == 1:  # denominator: (B, heads, 1, tokens)
                order.append(f"att{ai}_den")
                ai += 1
            else:
                order.append(names[ni])
                ni += 1
        order.append("image_embeddings")
        traced = torch.jit.trace(probe, x, check_trace=False)
        ref = [t.numpy() for t in traced(x)]
    assert len(order) == len(ref), (len(order), len(ref))

    os.makedirs(DEBUG_DIR, exist_ok=True)
    np.savez_compressed(os.path.join(DEBUG_DIR, "reference.npz"), **dict(zip(order, ref)))
    with open(os.path.join(DEBUG_DIR, "taps.json"), "w") as f:
        json.dump({"taps": order, "attention_eps": lite_eps}, f, indent=1)
    print(f"{len(order)} taps; LiteMLA eps {lite_eps}")
    for name, r in zip(order, ref):
        print(f"  {name:>16} {str(r.shape):>22}  max|x| {np.abs(r).max():9.3g}  min|x| {np.abs(r).min():9.3g}")

    for precision, cp in (("fp16", ct.precision.FLOAT16), ("fp32", ct.precision.FLOAT32)):
        print(f"converting Probe-{precision}...")
        ml = ct.convert(
            traced,
            inputs=[ct.ImageType(name="image", shape=x.shape, color_layout=ct.colorlayout.RGB, scale=1.0)],
            outputs=[ct.TensorType(name=n, dtype=np.float32) for n in order],
            minimum_deployment_target=ct.target.iOS17,
            compute_precision=cp,
        )
        ml.save(os.path.join(DEBUG_DIR, f"Probe-{precision}.mlpackage"))
    print(f"Wrote {DEBUG_DIR}. Copy the folder to the Mac (same place) and run: python model-ios/diagnose_fp16.py run")


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    a = np.nan_to_num(a.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def run() -> None:
    if platform.system() != "Darwin":
        raise SystemExit("Core ML prediction needs macOS. Run this on a Mac.")
    import coremltools as ct
    import torch
    from PIL import Image

    from make_fixture import iou, low_res_to_mask

    units = {"cpu": ct.ComputeUnit.CPU_ONLY, "gpu": ct.ComputeUnit.CPU_AND_GPU,
             "ane": ct.ComputeUnit.CPU_AND_NE, "all": ct.ComputeUnit.ALL}
    ref = dict(np.load(os.path.join(DEBUG_DIR, "reference.npz")))
    taps = json.load(open(os.path.join(DEBUG_DIR, "taps.json")))["taps"]
    image = Image.open(os.path.join(FIXTURE, "encoder_input.png")).convert("RGB")
    print(f"macOS {platform.mac_ver()[0]}, {platform.machine()}")

    results = {}
    for precision in ("fp32", "fp16"):
        for u in UNIT_NAMES:
            model = ct.models.MLModel(os.path.join(DEBUG_DIR, f"Probe-{precision}.mlpackage"), compute_units=units[u])
            out = model.predict({"image": image})
            results[(precision, u)] = {n: np.asarray(out[n], dtype=np.float32).reshape(ref[n].shape) for n in taps}

    cols = [(p, u) for p in ("fp32", "fp16") for u in UNIT_NAMES]
    print("\nRelative error vs PyTorch FP32 (‖coreml − torch‖ / ‖torch‖); '!N' = N NaN/inf values")
    print(f"{'tap':>16} " + " ".join(f"{p + '-' + u:>12}" for p, u in cols))
    for n in taps:
        cells = []
        for c in cols:
            v = results[c][n]
            bad = int((~np.isfinite(v)).sum())
            cells.append(f"{rel_err(v, ref[n]):8.2e}" + (f"!{bad}" if bad else "").ljust(4))
        print(f"{n:>16} " + " ".join(f"{c:>12}" for c in cells))

    print("\nAttention denominators (FP16 normal range starts at 6.1e-5):")
    for n in [t for t in taps if t.endswith("_den")]:
        r = ref[n]
        line = f"  {n}: torch min {r.min():.2e}"
        for u in UNIT_NAMES:
            v = results[("fp16", u)][n]
            line += f" | fp16-{u} min {np.nanmin(v):.2e}, zeros {int((v == 0).sum())}"
        print(line)

    # Does the plain fp16 export (the one the app uses) fail here too?
    exports = os.path.join(REPO_ROOT, "model-ios", "exports")
    dec_path = os.path.join(exports, "efficientvit-sam-l0-fp32", "MaskDecoder.mlpackage")
    meta = json.load(open(os.path.join(FIXTURE, "prompts.json")))
    W, H = meta["size"]
    if os.path.exists(dec_path):
        decoder = ct.models.MLModel(dec_path, compute_units=ct.ComputeUnit.CPU_ONLY)

        def mask_ious(emb):
            vals = []
            for p in meta["prompts"]:
                out = decoder.predict({"image_embeddings": emb,
                                       "point_coords": np.array(p["point_coords"], dtype=np.float32),
                                       "point_labels": np.array(p["point_labels"], dtype=np.float32)})
                mask = low_res_to_mask(torch.from_numpy(out["masks"].astype(np.float32)), (H, W), 1024)
                torch_mask = np.array(Image.open(os.path.join(FIXTURE, f"mask_{p['name']}.png"))) > 127
                vals.append(f"{p['name']} {iou(mask, torch_mask):.3f}")
            return ", ".join(vals)

        print("\nMask IoU vs PyTorch (decoder: FP32 on CPU)")
        for u in UNIT_NAMES:
            print(f"  probe fp16 encoder on {u:>3}: {mask_ious(results[('fp16', u)]['image_embeddings'])}")
        enc16 = os.path.join(exports, "efficientvit-sam-l0-fp16", "ImageEncoder.mlpackage")
        if os.path.exists(enc16):
            for u in UNIT_NAMES:
                emb = np.asarray(ct.models.MLModel(enc16, compute_units=units[u]).predict({"image": image})
                                 ["image_embeddings"], dtype=np.float32)
                print(f"  app fp16 encoder on {u:>3}: embedding rel err {rel_err(emb, ref['image_embeddings']):.2e}; "
                      f"{mask_ious(emb)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--eps", type=float, help="LiteMLA eps (default: the vendored repo's value)")
    sub.add_parser("run")
    args = p.parse_args()
    export(args.eps) if args.cmd == "export" else run()


if __name__ == "__main__":
    main()
