"""Check the iOS model contract against EfficientViT's official predictor and save test fixtures.

    python model-ios/make_fixture.py [--image ios/MISO/Resources/ReferencePhoto.png]

The script runs each prompt twice:
  1. Official path: EfficientViTSamPredictor.set_image + predict.
  2. App path: the steps the Swift provider will perform, using the same exported
     wrappers that were converted to Core ML: mean-colour pad, folded normalization,
     prompt scaling into the 1024 frame, 2-point slots, crop, and upsample.
It reports mask IoU between the two, then writes fixtures to model-ios/fixtures/<image>/:
  encoder_input.png, embeddings.npy, prompts.json, and per prompt low_res_<name>.npy and mask_<name>.png.
validate_coreml.py (macOS) compares the Core ML packages against these files.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _efficientvit_import import REPO_ROOT, DecoderOnnxModel, create_efficientvit_sam_model  # noqa: E402
from convert_coreml import DEFAULT_CHECKPOINTS, PIXEL_MEAN, NormalizedEncoder  # noqa: E402

from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor  # noqa: E402


def long_side_shape(h: int, w: int, long_side: int) -> tuple[int, int]:
    scale = long_side / max(h, w)
    return int(h * scale + 0.5), int(w * scale + 0.5)


def encoder_input(photo: Image.Image, size: int) -> Image.Image:
    h, w = long_side_shape(photo.height, photo.width, size)
    canvas = Image.new("RGB", (size, size), tuple(int(round(c)) for c in PIXEL_MEAN))
    canvas.paste(photo.resize((w, h), Image.BILINEAR), (0, 0))
    return canvas


def slots(prompt: dict, scale: float) -> tuple[np.ndarray, np.ndarray]:
    if prompt["type"] == "point":
        x, y = prompt["xy"]
        coords, labels = [[x * scale, y * scale], [0.0, 0.0]], [1.0, -1.0]
    else:
        x0, y0, x1, y1 = prompt["xyxy"]
        coords, labels = [[x0 * scale, y0 * scale], [x1 * scale, y1 * scale]], [2.0, 3.0]
    return np.array([coords], dtype=np.float32), np.array([labels], dtype=np.float32)


def low_res_to_mask(low_res: torch.Tensor, orig_hw: tuple[int, int], prompt_size: int) -> np.ndarray:
    """Same as EfficientViTSam.postprocess_masks, then threshold at 0."""
    up = F.interpolate(low_res, (prompt_size, prompt_size), mode="bilinear", align_corners=False)
    h, w = long_side_shape(*orig_hw, prompt_size)
    up = up[..., :h, :w]
    full = F.interpolate(up, orig_hw, mode="bilinear", align_corners=False)
    return (full[0, 0] > 0).numpy()


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="efficientvit-sam-l0", choices=sorted(DEFAULT_CHECKPOINTS))
    parser.add_argument("--image", default="ios/MISO/Resources/ReferencePhoto.png")
    parser.add_argument("--prompts", help='JSON list, e.g. \'[{"name":"tap","type":"point","xy":[512,518]}]\'')
    args = parser.parse_args()

    image_path = args.image if os.path.isabs(args.image) else os.path.join(REPO_ROOT, args.image)
    photo = Image.open(image_path).convert("RGB")
    W, H = photo.size
    prompts = json.loads(args.prompts) if args.prompts else [
        {"name": "tap_center", "type": "point", "xy": [W / 2, H / 2]},
        {"name": "box_center", "type": "box", "xyxy": [W * 0.25, H * 0.25, W * 0.75, H * 0.75]},
    ]

    sam = create_efficientvit_sam_model(args.model, True, os.path.join(REPO_ROOT, DEFAULT_CHECKPOINTS[args.model])).eval()
    prompt_size, enc_size = int(sam.image_size[0]), int(sam.image_size[1])
    out_dir = os.path.join(REPO_ROOT, "model-ios", "fixtures", os.path.splitext(os.path.basename(image_path))[0])
    os.makedirs(out_dir, exist_ok=True)

    predictor = EfficientViTSamPredictor(sam)
    predictor.set_image(np.array(photo))

    enc_in = encoder_input(photo, enc_size)
    enc_in.save(os.path.join(out_dir, "encoder_input.png"))
    pixels = torch.from_numpy(np.array(enc_in, dtype=np.float32)).permute(2, 0, 1)[None]
    decoder = DecoderOnnxModel(sam, return_single_mask=True).eval()
    with torch.no_grad():
        embeddings = NormalizedEncoder(sam).eval()(pixels)
    np.save(os.path.join(out_dir, "embeddings.npy"), embeddings.numpy())
    emb_diff = (embeddings - predictor.features).abs().max().item()
    print(f"image {W}x{H}; embedding max |app - official| = {emb_diff:.3e} (resize/padding rounding only)")

    scale = prompt_size / max(W, H)
    for p in prompts:
        coords, labels = slots(p, scale)
        with torch.no_grad():
            low_res, score = decoder(embeddings, torch.from_numpy(coords), torch.from_numpy(labels))
        app_mask = low_res_to_mask(low_res, (H, W), prompt_size)

        if p["type"] == "point":
            kwargs = {"point_coords": np.array([p["xy"]]), "point_labels": np.array([1])}
        else:
            kwargs = {"box": np.array(p["xyxy"])}
        masks, scores, _ = predictor.predict(multimask_output=True, **kwargs)
        official = masks[int(np.argmax(scores))]
        single, _, _ = predictor.predict(multimask_output=False, **kwargs)

        np.save(os.path.join(out_dir, f"low_res_{p['name']}.npy"), low_res.numpy())
        Image.fromarray((app_mask * 255).astype(np.uint8)).save(os.path.join(out_dir, f"mask_{p['name']}.png"))
        p.update(point_coords=coords.tolist(), point_labels=labels.tolist(), iou_prediction=float(score.item()),
                 coverage=float(app_mask.mean()))
        print(f"{p['name']:>12}: coverage {app_mask.mean():.3f}, predicted IoU {score.item():.3f} | "
              f"IoU vs official best-of-3 {iou(app_mask, official):.4f}, vs official single {iou(app_mask, single[0]):.4f}")

    with open(os.path.join(out_dir, "prompts.json"), "w") as f:
        json.dump({"image": os.path.relpath(image_path, REPO_ROOT), "size": [W, H], "prompts": prompts}, f, indent=2)
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
