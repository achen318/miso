"""Rebuild the team's compressed L0 weights (model/compress.py, Tracey's recipes) without
touching model/.

    python model-ios/build_variants.py                         # both final variants
    python model-ios/build_variants.py --only l0_int8_final
    python model-ios/build_variants.py --team-repo /path/to/miso-checkout-of-tracey
    python model-ios/build_variants.py --team-repo ../miso-tracey --export   # + Core ML exports

compress.py lives in the team's `model/` folder (branch `tracey`). This script imports it
from --team-repo (default: this repository), points it at model-ios/checkpoints/, and runs
the exact settings recorded in model/variants/<name>.json. Outputs go to
model-ios/checkpoints/variants/<name>.pt (+ .json); both are gitignored.

The weights are "fake-quantized": every value is already rounded to its int8/int4 grid but
stored as fp32, so the file is as large as the original. convert_coreml.py --compress
turns them into real int8 / 4-bit Core ML weights; --export runs it for each variant
(model-ios/exports/efficientvit-sam-l0-int8 and -int4mixed, which the app then offers).
"""

import argparse
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _efficientvit_import import REPO_ROOT  # noqa: E402  (registers the timm/triton stand-ins)

CHECKPOINT = os.path.join(REPO_ROOT, "model-ios", "checkpoints", "efficientvit_sam_l0.pt")
OUT_DIR = os.path.join(REPO_ROOT, "model-ios", "checkpoints", "variants")

# Flags reproduce model/variants/<name>.json on the tracey branch.
EXPORT_NAMES = {"l0_int8_final": "int8", "l0_int4mixed_final": "int4mixed"}
RECIPES = {
    "l0_int8_final": ["int8", "--bias_correct", "--fp16_small", "150000"],
    "l0_int4mixed_final": ["mixed", "--block", "16", "--keep8", "20", "--bias_correct", "--fp16_small", "150000"],
}
# The recorded runs calibrated on these three repo images (ReferencePhoto.png was not present yet).
CALIBRATION = ["diffusion_scaling_up.jpg", "uvit_2b_imagenet_512px.png", "dc_ae_diffusion_example.png"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--team-repo", default=REPO_ROOT, help="checkout whose model/compress.py to use")
    p.add_argument("--only", choices=sorted(RECIPES))
    p.add_argument("--export", action="store_true", help="also convert each variant to Core ML (fp16 compute, int8/int4 weights)")
    args = p.parse_args()

    model_dir = os.path.join(os.path.abspath(args.team_repo), "model")
    if not os.path.exists(os.path.join(model_dir, "compress.py")):
        raise SystemExit(f"{model_dir}/compress.py not found. Pass --team-repo pointing at a checkout of the tracey branch.")
    if not os.path.exists(CHECKPOINT):
        raise SystemExit(f"Missing {CHECKPOINT}")
    sys.path.insert(0, model_dir)
    import compress  # noqa: E402

    os.makedirs(OUT_DIR, exist_ok=True)
    compress.DEFAULT_CKPT = CHECKPOINT
    compress.VARIANT_DIR = OUT_DIR
    sens = os.path.join(model_dir, "results", "sensitivity_quant4_b32.json")

    assets = os.path.join(REPO_ROOT, "efficientvit", "assets")
    with tempfile.TemporaryDirectory() as calib:
        for name in CALIBRATION:
            shutil.copy(os.path.join(assets, name), calib)
        for name, flags in RECIPES.items():
            if args.only and name != args.only:
                continue
            print(f"=== {name} ===")
            sys.argv = ["compress.py", *flags, "--calib", calib, "--sensitivity", sens, "--name", name]
            compress.main()
            recorded = os.path.join(model_dir, "variants", name + ".json")
            if os.path.exists(recorded):
                ours = json.load(open(os.path.join(OUT_DIR, name + ".json")))
                theirs = json.load(open(recorded))
                same = ours["bits_per_layer"] == theirs["bits_per_layer"] and abs(ours["stored_MB"] - theirs["stored_MB"]) < 1e-3
                print(f"  matches recorded recipe: {'yes' if same else 'NO'}\n")
                if not same:
                    raise SystemExit(f"{name}: settings differ from {recorded}")

    if args.export:
        import convert_coreml

        for name, variant in EXPORT_NAMES.items():
            if args.only and name != args.only:
                continue
            print(f"=== Core ML export: {variant} ===")
            convert_coreml.convert("efficientvit-sam-l0", os.path.join(OUT_DIR, name + ".pt"), "fp16",
                                   os.path.join(REPO_ROOT, "model-ios", "exports", f"efficientvit-sam-l0-{variant}"),
                                   variant, compress=True)


if __name__ == "__main__":
    main()
