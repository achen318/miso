"""
Make compressed EfficientViT-SAM-L0 variants (MIT 6.5940 project).

Every recipe loads the original checkpoint, changes weight VALUES only (same layer names,
same shapes), and saves a plain state_dict to model/variants/<name>.pt. So a variant loads
anywhere the repo takes --weight_url: the demo, export_encoder.py / export_decoder.py, and
the benchmark. A <name>.json next to it records the recipe and the estimated stored size.

Only the image encoder is compressed (88% of the parameters). The prompt encoder and mask
decoder are counted at fp16, which is what Core ML stores by default.

Recipes (run from miso/):
  python model/compress.py fold                       BatchNorm folded into the convs (lossless)
  python model/compress.py int8                       fold + int8 per-channel weights
  python model/compress.py int4 --block 32            fold + int4 per-block weights, every layer
  python model/compress.py mixed --keep8 10           int4, but the 10 most sensitive layers at int8
                                                      (needs: python model/check.py sweep)
  python model/compress.py prune --sparsity 0.5       fold + magnitude pruning (per layer)
  python model/compress.py prune --sparsity 0.5 --then int8
  python model/compress.py prune --sparsity 0.5 --keep16 10 --fp16_small 150000 --bias_correct
                                                      (protected layers are not pruned)
  python model/compress.py inspect                    why are some layers fragile? (no file saved)

Options for int8 / int4 / mixed:
  --bias_correct    after quantizing each layer, measure the average error it adds to each
                    output channel (on calibration images) and subtract it through the bias
  --keep16 N        leave the N most sensitive layers (from the sweep) unquantized
  --fp16_small N    leave every layer with <= N weights unquantized (cheap: small layers
                    are a tiny share of the size but include the sensitive stem convs)
  --calib DIR       calibration images (default: 4 repo images NOT used by check.py)

Check any result with:  python model/check.py eval model/variants/<name>.pt
"""
import argparse
import json
import os
import sys

import torch
import torch.nn as nn

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # miso/
EVIT_DIR = os.path.join(REPO_DIR, "efficientvit")
sys.path.insert(0, EVIT_DIR)

from efficientvit.models.nn.ops import ConvLayer, LiteMLA
from efficientvit.sam_model_zoo import create_efficientvit_sam_model

DEFAULT_CKPT = os.path.join(EVIT_DIR, "assets", "checkpoints", "efficientvit_sam", "efficientvit_sam_l0.pt")
VARIANT_DIR = os.path.join(REPO_DIR, "model", "variants")
RESULTS_DIR = os.path.join(REPO_DIR, "model", "results")
SCALE_BITS = 16  # each quantization scale is stored as fp16
SENS_DEFAULT = os.path.join(RESULTS_DIR, "sensitivity_quant4_b32.json")
# Calibration images: deliberately NOT the 5 photos check.py evaluates on.
CALIB_DEFAULT = [
    os.path.join(EVIT_DIR, "assets", "diffusion_scaling_up.jpg"),
    os.path.join(EVIT_DIR, "assets", "uvit_2b_imagenet_512px.png"),
    os.path.join(EVIT_DIR, "assets", "dc_ae_diffusion_example.png"),
    os.path.join(REPO_DIR, "ios", "MISO", "Resources", "ReferencePhoto.png"),
]

# Ampere/Ada GPUs run "fp32" convolutions in TF32 (~3 significant digits) by default.
# That hides small differences and adds noise, so force real fp32 everywhere.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


def load_model(weight_path=None, eps=None):
    """Load L0 (original checkpoint by default) on the CPU, in eval mode.

    eps: if given, overrides LiteMLA's eps (default 1e-15, which is 0 in fp16). It is a
    code constant, not a weight, so it is NOT saved in the .pt files.
    """
    model = create_efficientvit_sam_model("efficientvit-sam-l0", True, weight_path or DEFAULT_CKPT).eval()
    if eps is not None:
        for m in model.modules():
            if isinstance(m, LiteMLA):
                m.eps = eps
    return model


def encoder_layers(model, skip_depthwise=False):
    """(full name, module) for every conv / linear layer in the image encoder."""
    out = []
    for name, m in model.image_encoder.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            if skip_depthwise and isinstance(m, nn.Conv2d) and m.groups > 1 and m.groups == m.in_channels:
                continue
            out.append(("image_encoder." + name, m))
    return out


@torch.no_grad()
def fold_bn(model):
    """Fold every BatchNorm into the conv in front of it.

    conv weight  W' = W * gamma / sqrt(var + eps)        (per output channel)
    bias         b' = beta + (b - mean) * gamma / sqrt(var + eps)
    The BN layer is then set to "add b' and nothing else" (gamma=1, mean=0, var=1-eps,
    beta=b'), so the layer names and shapes stay identical. Output is unchanged up to
    float rounding. Core ML does this same fold at conversion, so quantizing AFTER folding
    quantizes the weights the phone actually uses.
    """
    n = 0
    for m in model.image_encoder.modules():
        if isinstance(m, ConvLayer) and isinstance(m.norm, nn.BatchNorm2d):
            conv, bn = m.conv, m.norm
            s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            conv.weight.mul_(s.view(-1, 1, 1, 1))
            b = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
            new_bias = bn.bias + (b - bn.running_mean) * s
            if conv.bias is not None:
                conv.bias.zero_()
            bn.weight.fill_(1.0)
            bn.bias.copy_(new_bias)
            bn.running_mean.zero_()
            bn.running_var.fill_(1.0 - bn.eps)
            n += 1
    return n


@torch.no_grad()
def fake_quant_(weight, bits, block=None):
    """Symmetric integer quantization, then back to float (in place).

    One scale per output channel, or per block of `block` consecutive input weights within
    an output channel (Core ML's per-block mode). Returns how many scales were used.
    """
    qmax = 2 ** (bits - 1) - 1  # int8: 127, int4: 7
    out_ch = weight.shape[0]
    w = weight.reshape(out_ch, -1)
    n_in = w.shape[1]
    if block and block < n_in:
        pad = (-n_in) % block
        wp = torch.nn.functional.pad(w, (0, pad))
        wb = wp.reshape(out_ch, -1, block)
    else:
        pad = 0
        wb = w.reshape(out_ch, 1, n_in)
    scale = wb.abs().amax(dim=2, keepdim=True).clamp(min=1e-12) / qmax
    deq = (wb / scale).round().clamp(-qmax, qmax) * scale
    deq = deq.reshape(out_ch, -1)[:, :n_in]
    weight.copy_(deq.reshape(weight.shape))
    return scale.numel()


@torch.no_grad()
def prune_(weight, sparsity):
    """Zero the smallest-magnitude `sparsity` fraction of this tensor (in place)."""
    k = int(round(sparsity * weight.numel()))
    if k < 1:
        return
    threshold = weight.abs().flatten().kthvalue(k).values
    weight.masked_fill_(weight.abs() <= threshold, 0.0)


@torch.no_grad()
def global_prune_(layers, sparsity):
    """One magnitude threshold shared by all given layers."""
    all_w = torch.cat([m.weight.abs().flatten() for _, m in layers])
    k = int(round(sparsity * all_w.numel()))
    threshold = all_w.kthvalue(k).values
    for _, m in layers:
        m.weight.masked_fill_(m.weight.abs() <= threshold, 0.0)


@torch.no_grad()
def size_report(model, layer_bits):
    """Estimated stored size in MB (1 MB = 1e6 bytes).

    layer_bits: {param name: (bits, number of scales)} for quantized weights. Everything
    else is stored at fp16. BN running stats are left out: they vanish when BN is folded.
    'sparse' assumes Core ML's sparse format: a 1-bit mask per weight + the nonzero values.
    """
    dense = sparse = 0
    total = nonzero = 0
    for name, p in model.named_parameters():
        n = p.numel()
        nz = int(torch.count_nonzero(p))
        bits, n_scales = layer_bits.get(name, (16, 0))
        dense += n * bits + n_scales * SCALE_BITS
        if name in layer_bits or name.startswith("image_encoder."):
            sparse += min(n * bits, n + nz * bits) + n_scales * SCALE_BITS
        else:
            sparse += n * bits
        if name.startswith("image_encoder.") and p.dim() > 1:
            total += n
            nonzero += nz
    n_params = sum(p.numel() for p in model.parameters())
    return {
        "stored_MB": dense / 8 / 1e6,
        "stored_MB_if_sparse": sparse / 8 / 1e6,
        "encoder_weight_sparsity": 1 - nonzero / total,
        "reference_fp32_MB": n_params * 4 / 1e6,
        "reference_fp16_MB": n_params * 2 / 1e6,
    }


def calib_images(calib_dir=None, max_side=1024):
    from PIL import Image
    import numpy as np

    if calib_dir:
        d = os.path.expanduser(calib_dir)
        files = [os.path.join(d, f) for f in sorted(os.listdir(d))
                 if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))]
    else:
        files = [f for f in CALIB_DEFAULT if os.path.exists(f)]
    imgs = []
    for f in files:
        im = Image.open(f).convert("RGB")
        im.thumbnail((max_side, max_side))
        imgs.append(np.array(im))
    if not imgs:
        raise SystemExit("No calibration images found; pass --calib DIR")
    return imgs, files


def _conv_parents(model):
    """conv module -> the ConvLayer that owns it (to find a folded BN to put a bias into)."""
    return {id(cl.conv): cl for cl in model.image_encoder.modules() if isinstance(cl, ConvLayer)}


def _bias_target(conv, parents):
    cl = parents.get(id(conv))
    if cl is not None and isinstance(cl.norm, nn.BatchNorm2d):
        return cl.norm.bias  # after fold_bn this BN is "y + bias"
    return conv.bias  # may be None: then the layer cannot be corrected


class _Stop(Exception):
    pass


@torch.no_grad()
def compress_layers(model, plan, bias_correct=False, images=None):
    """Apply plan(name, module) to every encoder conv, in forward order.

    plan returns None (leave the layer alone) or a function that changes module.weight in
    place and returns (bits, n_scales) or None (bits unchanged, e.g. pruning only).

    bias_correct: for each changed layer, run the calibration images through the (already
    partly compressed) encoder up to this layer, compare the layer's output with original
    vs changed weights on that same input, and subtract the per-channel mean difference
    from the bias (empirical bias correction, Nagel et al. 2019). This removes the
    systematic part of the error, which dominates in layers whose input has a large
    constant offset. Only per-channel means are fitted, so a few images suffice.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = model.image_encoder.to(device)
    xs = [model.transform(im).unsqueeze(0).to(device) for im in images] if bias_correct else []
    parents = _conv_parents(model)
    layer_bits, skipped, corrected = {}, [], 0

    for name, m in encoder_layers(model):
        fn = plan(name, m)
        if fn is None:
            continue
        w_fp = m.weight.detach().clone()
        res = fn(m.weight)
        if res is not None:
            layer_bits[name + ".weight"] = res

        if bias_correct:
            target = _bias_target(m, parents)
            if target is None:
                skipped.append(name)
                continue
            captured = []

            def grab(mod, inp):
                captured.append(inp[0])
                raise _Stop

            h = m.register_forward_pre_hook(grab)
            diff = 0
            for x in xs:
                try:
                    enc(x)
                except _Stop:
                    pass
                xin = captured.pop()
                d = m._conv_forward(xin, m.weight, None) - m._conv_forward(xin, w_fp, None)
                diff = diff + d.mean(dim=(0, 2, 3))
            h.remove()
            target.sub_(diff / len(xs))
            corrected += 1

    model.cpu()
    if bias_correct:
        print(f"  bias correction: {corrected} layers corrected, {len(skipped)} without a bias to correct")
    return layer_bits


def _protected(pname, m, keep16, fp16_small):
    return pname in keep16 or m.weight.numel() <= fp16_small


def quantize_model(model, bits, block, keep8=(), keep16=(), bias_correct=False, images=None, fp16_small=0):
    """Quantize every encoder conv; protected layers (keep16, small) stay fp16."""
    def plan(name, m):
        pname = name + ".weight"
        if _protected(pname, m, keep16, fp16_small):
            return None
        b, blk = (8, None) if pname in keep8 else (bits, block)
        return lambda w: (b, fake_quant_(w, b, blk))

    return compress_layers(model, plan, bias_correct, images)


def prune_model(model, sparsity, mode="layer", then_bits=None, block=None, keep16=(), bias_correct=False,
                images=None, fp16_small=0):
    """Magnitude-prune encoder convs (depthwise and protected layers are not pruned), optionally
    quantizing each layer right after (protected big layers at int8, small ones stay fp16),
    with one bias correction per layer."""
    def eligible(name, m):
        dw = isinstance(m, nn.Conv2d) and m.groups > 1 and m.groups == m.in_channels
        return not dw and not _protected(name + ".weight", m, keep16, fp16_small)

    threshold = None
    if mode == "global":
        all_w = torch.cat([m.weight.abs().flatten() for n, m in encoder_layers(model) if eligible(n, m)])
        threshold = all_w.kthvalue(int(round(sparsity * all_w.numel()))).values

    def plan(name, m):
        if not eligible(name, m):
            # Not pruned. With --then, still quantize it unless it is a small (fp16) layer.
            if then_bits and m.weight.numel() > fp16_small:
                return lambda w: (8, fake_quant_(w, 8, None))  # sensitive layers: int8
            return None

        def fn(w):
            if threshold is None:
                prune_(w, sparsity)
            else:
                w.masked_fill_(w.abs() <= threshold, 0.0)
            if then_bits:
                return then_bits, fake_quant_(w, then_bits, block if then_bits == 4 else None)
            return None
        return fn

    return compress_layers(model, plan, bias_correct, images)


@torch.no_grad()
def inspect(model, images):
    """Is the error amplified by a large constant offset (DC) in the layer inputs?

    For each BN layer: pre-BN |mean| / std per channel (from BN running stats). A ratio of
    100 means a 1% weight error becomes a 100% error after BN.
    For each conv: input DC ratio = mean_c |E[x_c]| / mean_c std(x_c) on the calibration
    images. Large values mean the input is mostly a constant offset.
    """
    sens = {}
    if os.path.exists(SENS_DEFAULT):
        sens = {r["layer"]: r["emb_rel_err"] for r in json.load(open(SENS_DEFAULT))["ranking"]}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = model.image_encoder.to(device)
    parents = _conv_parents(model)
    stats = {}

    def hook(name):
        def f(mod, inp):
            x = inp[0].double()
            mu = x.mean(dim=(0, 2, 3))
            sd = x.std(dim=(0, 2, 3))
            acc = stats.setdefault(name, [0, 0, 0])
            acc[0] += mu.abs().mean().item()
            acc[1] += sd.mean().item()
            acc[2] += 1
        return f

    hs = [m.register_forward_pre_hook(hook(n)) for n, m in encoder_layers(model)]
    for im in images:
        enc(model.transform(im).unsqueeze(0).to(device))
    for h in hs:
        h.remove()

    rows = []
    for name, m in encoder_layers(model):
        cl = parents.get(id(m))
        bn_ratio = None
        if cl is not None and isinstance(cl.norm, nn.BatchNorm2d):
            bn = cl.norm
            r = bn.running_mean.abs() / torch.sqrt(bn.running_var + bn.eps)
            bn_ratio = (r.max().item(), int((r > 10).sum()), r.numel())
        a = stats[name]
        rows.append((name, a[0] / a[2] / max(a[1] / a[2], 1e-12), bn_ratio, sens.get(name + ".weight")))

    rows.sort(key=lambda r: -(r[3] if r[3] is not None else r[1]))
    print(f"\n{'layer':62s} {'int4 sweep':>10s} {'input DC':>9s} {'BN max|mean|/std':>17s} {'ch>10':>9s}")
    for name, dc, bn, se in rows[:25]:
        short = name.replace("image_encoder.", "").replace("backbone.stages.", "s").replace(".main", "")
        bn_s = f"{bn[0]:17.1f} {bn[1]:4d}/{bn[2]:<4d}" if bn else f"{'-':>17s} {'-':>9s}"
        se_s = f"{se:10.3f}" if se is not None else f"{'-':>10s}"
        print(f"{short:62s} {se_s} {dc:9.2f} {bn_s}")
    model.cpu()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recipe", choices=["fold", "int8", "int4", "mixed", "prune", "inspect"])
    p.add_argument("--block", type=int, default=32, help="int4 block size (per-block scales); 0 = per channel")
    p.add_argument("--keep8", type=int, default=10, help="mixed: how many most-sensitive layers stay int8")
    p.add_argument("--sensitivity", default=SENS_DEFAULT)
    p.add_argument("--keep16", type=int, default=0, help="leave the N most sensitive layers unquantized")
    p.add_argument("--fp16_small", type=int, default=0, help="leave layers with <= N weights unquantized")
    p.add_argument("--bias_correct", action="store_true", help="empirical bias correction (calibration images)")
    p.add_argument("--calib", default=None, help="folder of calibration images (default: 4 repo images)")
    p.add_argument("--sparsity", type=float, default=0.5)
    p.add_argument("--mode", choices=["layer", "global"], default="layer", help="prune: same %% per layer, or one global threshold")
    p.add_argument("--then", choices=["none", "int8", "int4"], default="none", help="prune: quantize afterwards")
    p.add_argument("--name", default=None, help="output name (default: built from the settings)")
    p.add_argument("--weights", default=None, help="start from this checkpoint (default: original L0)")
    args = p.parse_args()

    model = load_model(args.weights)
    if args.recipe == "inspect":
        images, files = calib_images(args.calib)
        print(f"Inspecting the original model on {len(images)} calibration images")
        inspect(model, images)
        return
    n_folded = fold_bn(model)
    info = {"recipe": args.recipe, "bn_folded": n_folded}
    layer_bits = {}

    def ranking(skip_small=False):
        if not os.path.exists(args.sensitivity):
            raise SystemExit(f"Missing {args.sensitivity}. Run first:  python model/check.py sweep")
        rows = json.load(open(args.sensitivity))["ranking"]
        return [r["layer"] for r in rows if not (skip_small and r["params"] <= args.fp16_small)]

    keep16 = set(ranking()[: args.keep16]) if args.keep16 else set()
    images = None
    if args.bias_correct:
        images, files = calib_images(args.calib)
        info["calibration_images"] = files
    q = dict(keep16=keep16, bias_correct=args.bias_correct, images=images, fp16_small=args.fp16_small)
    suffix = ((f"_keep16x{args.keep16}" if args.keep16 else "") + (f"_s{args.fp16_small // 1000}k" if args.fp16_small else "")
              + ("_bc" if args.bias_correct else ""))

    if args.recipe == "fold":
        name = "fold"
    elif args.recipe == "int8":
        layer_bits = quantize_model(model, 8, None, **q)
        name = "int8" + suffix
    elif args.recipe == "int4":
        layer_bits = quantize_model(model, 4, args.block or None, **q)
        name = f"int4_b{args.block}" + suffix
        info["block"] = args.block
    elif args.recipe == "mixed":
        keep8 = [l for l in ranking(skip_small=True) if l not in keep16][: args.keep8]
        layer_bits = quantize_model(model, 4, args.block or None, keep8=set(keep8), **q)
        n8 = sum(b == 8 for b, _ in layer_bits.values())
        if n8 != len(keep8):
            raise SystemExit(f"Only {n8} of {len(keep8)} sensitive layers matched; check {args.sensitivity}")
        name = f"mixed_int4_b{args.block}_keep{args.keep8}" + suffix
        info.update(block=args.block, keep8=keep8)
    else:  # prune
        then_bits = {"none": None, "int8": 8, "int4": 4}[args.then]
        layer_bits = prune_model(model, args.sparsity, args.mode, then_bits, args.block or None, **q)
        name = f"prune{int(round(args.sparsity * 100))}_{args.mode}"
        name += {"none": "", "int8": "_int8", "int4": f"_int4_b{args.block}"}[args.then] + suffix
        info.update(sparsity_target=args.sparsity, mode=args.mode, then=args.then)
    info.update(keep16=sorted(keep16), bias_correct=args.bias_correct, fp16_small=args.fp16_small)

    name = args.name or name
    info.update(size_report(model, layer_bits))
    info["bits_per_layer"] = {k: v[0] for k, v in layer_bits.items()}

    os.makedirs(VARIANT_DIR, exist_ok=True)
    pt = os.path.join(VARIANT_DIR, name + ".pt")
    torch.save(model.state_dict(), pt)
    json.dump(info, open(os.path.join(VARIANT_DIR, name + ".json"), "w"), indent=1)

    print(f"\nSaved {pt}")
    print(f"  BN layers folded      {n_folded}")
    print(f"  encoder sparsity      {info['encoder_weight_sparsity']:.1%}")
    print(f"  stored size (est.)    {info['stored_MB']:.1f} MB   (fp16 original: {info['reference_fp16_MB']:.1f} MB, "
          f"fp32: {info['reference_fp32_MB']:.1f} MB)")
    if info["encoder_weight_sparsity"] > 0.01:
        print(f"  stored if sparse      {info['stored_MB_if_sparse']:.1f} MB")
    print(f"\nNext:  python model/check.py eval {os.path.relpath(pt, REPO_DIR)}\n")


if __name__ == "__main__":
    main()