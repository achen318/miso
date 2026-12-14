"""
Where does the phone-style fp16 encoder go wrong? Run from miso/:
  python model/diag_fp16.py                    # repo default eps=1e-15
  python model/diag_fp16.py --eps 1e-4 --att_scale 64

For each image: NaN/inf count in the embedding and the first layer whose output is non-finite.
For each attention block (LiteMLA), on the fp16 values:
  max|qkv|     largest input value
  max|num|     largest numerator (fp16 overflows above 65504)
  den==0       denominators that are exactly zero (-> 0/0 = NaN when eps rounds to 0)
  den<6e-5     denominators below fp16's normal range (low precision)
  den p1/p50   1st percentile and median of the nonzero denominators
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check import Runner, list_images, load_image
from compress import load_model

from efficientvit.models.nn.ops import LiteMLA

stats = []


def att_debug(self, qkv):
    B, _, H, W = qkv.shape
    qkv = qkv.reshape(B, -1, 3 * self.dim, H * W)
    q, k, v = qkv[:, :, : self.dim], qkv[:, :, self.dim : 2 * self.dim], qkv[:, :, 2 * self.dim :]
    q, k = self.kernel_func(q), self.kernel_func(k)
    q = q * LiteMLA.att_scale
    v = F.pad(v, (0, 0, 0, 1), mode="constant", value=1)
    out = torch.matmul(torch.matmul(v, k.transpose(-1, -2)), q)
    num, den = out[:, :, :-1], out[:, :, -1:]

    def fmax(t):
        t = t.float().abs()
        t = t[torch.isfinite(t)]
        return t.max().item() if t.numel() else float("nan")

    d = den.float().flatten()
    d_nz = d[torch.isfinite(d) & (d != 0)]
    q_ = lambda p: torch.quantile(d_nz[:100000], p).item() if d_nz.numel() else float("nan")
    stats.append({
        "name": self._name, "tokens": H * W, "qkv": fmax(qkv), "num": fmax(num),
        "nonfinite_in": int((~torch.isfinite(qkv)).sum()), "nonfinite_out": int((~torch.isfinite(out)).sum()),
        "den0": int((d == 0).sum()), "den_small": int(((d != 0) & (d.abs() < 6.1e-5)).sum()), "den_n": d.numel(),
        "p1": q_(0.01), "p50": q_(0.5),
    })
    out = num / (den + self.eps)
    return out.reshape(B, -1, H, W)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eps", type=float, default=None)
    p.add_argument("--att_scale", type=float, default=1.0)
    p.add_argument("--weights", default=None, help="variant .pt (default: original)")
    args = p.parse_args()

    model = load_model(args.weights, eps=args.eps)
    runner = Runner(model, "cuda" if torch.cuda.is_available() else "cpu", fp16sim=True, att_scale=args.att_scale)
    LiteMLA.relu_linear_att = att_debug
    for n, m in model.image_encoder.named_modules():
        if isinstance(m, LiteMLA):
            m._name = n.replace("backbone.stages.", "s").replace(".context_module.main", "")

    first_bad = {}

    def hook(name):
        def f(mod, inp, out):
            if torch.is_tensor(out) and "x" not in first_bad and not torch.isfinite(out).all():
                first_bad["x"] = name
        return f

    for n, m in model.image_encoder.named_modules():
        if n:
            m.register_forward_hook(hook(n))

    print(f"eps={model.image_encoder.backbone.stages[4].op_list[1].context_module.main.eps:g}  att_scale={args.att_scale:g}")
    for path in list_images():
        stats.clear()
        first_bad.clear()
        e = runner.embed(load_image(path))
        print(f"\n{os.path.basename(path)}: NaN/inf in embedding = {int((~torch.isfinite(e)).sum())}, "
              f"first bad layer = {first_bad.get('x', 'none')}")
        for s in stats:
            print(f"  {s['name']:14s} max|qkv|={s['qkv']:8.2f} max|num|={s['num']:9.3g} bad_in={s['nonfinite_in']:7d} "
                  f"bad_out={s['nonfinite_out']:7d} den==0: {s['den0']:5d}/{s['den_n']}  den<6e-5: {s['den_small']:5d}  "
                  f"den p1={s['p1']:.2e} p50={s['p50']:.2e}")


if __name__ == "__main__":
    main()