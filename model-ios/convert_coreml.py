"""Convert EfficientViT-SAM to the two Core ML packages used by the MISO iOS app.

    python model-ios/convert_coreml.py                      # L0, FP32 baseline
    python model-ios/convert_coreml.py --precision fp16     # FP16 variant
    python model-ios/convert_coreml.py --model efficientvit-sam-l1 --checkpoint model-ios/checkpoints/efficientvit_sam_l1.pt

Produces, in --output-dir (default model-ios/exports/<model>-<precision>/):
    ImageEncoder.mlpackage   image (RGB, S x S)       -> image_embeddings
    MaskDecoder.mlpackage    embeddings + 2 points    -> masks (low-res logits), iou_predictions
    model_config.json        geometry/prompt contract the Swift provider reads
    io_spec.txt              coremltools' printout of both models' inputs/outputs

Conversion works on Linux or macOS. Running the converted models (validate_coreml.py)
requires macOS.

Contract (taken from EfficientViTSam / EfficientViTSamPredictor, not guessed):
  * Encoder input: the photo resized so its LONG side is `encoder_input_size`
    (512 for L-series), placed at the top-left of an S x S canvas. Padding is
    filled with the ImageNet mean colour, so it normalises to ~0 exactly like
    SamPad pads zeros after Normalize. Mean/std normalisation is folded into the model,
    so the input is plain 0-255 RGB.
  * Prompt space: coordinates are in the PROMPT frame whose long side is
    `prompt_input_size` (1024 for every variant). This differs from the encoder input size:
    `point = original_point * prompt_long_side / max(original_w, original_h)`.
  * Prompt slots: exactly 2 points.
        tap  -> [(x, y) label 1, (0, 0) label -1]
        box  -> [(x0, y0) label 2, (x1, y1) label 3]
  * Output `masks` are 1 x 1 x 256 x 256 logits covering the padded
    1024 x 1024 prompt frame. Crop to the resized-photo region, upsample to
    the original size, then threshold at 0.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _efficientvit_import import REPO_ROOT, DecoderOnnxModel, EncoderOnnxModel, create_efficientvit_sam_model  # noqa: E402

import coremltools as ct  # noqa: E402

PIXEL_MEAN = [123.675, 116.28, 103.53]
PIXEL_STD = [58.395, 57.12, 57.375]
NUM_PROMPT_POINTS = 2
DEFAULT_CHECKPOINTS = {
    "efficientvit-sam-l0": "model-ios/checkpoints/efficientvit_sam_l0.pt",
    "efficientvit-sam-l1": "model-ios/checkpoints/efficientvit_sam_l1.pt",
}


def _interp_matrix(in_size: int, out_size: int, mode: str, align_corners: bool) -> torch.Tensor:
    """Return A (out x in) such that A @ v equals PyTorch's 1-D `mode` interpolation of v."""
    basis = torch.eye(in_size).view(in_size, 1, in_size, 1)
    with torch.no_grad():
        cols = F.interpolate(basis, size=(out_size, 1), mode=mode, align_corners=align_corners)
    return cols.view(in_size, out_size).t().contiguous()


def make_upsampling_coreml_friendly(sam) -> int:
    """Replace bicubic UpSampleLayer resizes with two exact matrix multiplications.

    Core ML has no bicubic resize op. PyTorch bicubic interpolation is separable, so
    for the fixed feature sizes used here it equals A_h @ X @ A_w^T. The matrices are
    constants, so the converted model gives the same numbers as the original.
    """
    from efficientvit.models.nn.ops import UpSampleLayer

    patched = 0
    for module in sam.modules():
        if not isinstance(module, UpSampleLayer) or module.mode != "bicubic":
            continue
        module._matrix_cache = {}

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h, w = int(x.shape[-2]), int(x.shape[-1])
            out_h, out_w = self.size if self.size is not None else (h * self.factor, w * self.factor)
            if (out_h, out_w) == (h, w):
                return x
            key = (h, w, out_h, out_w)
            if key not in self._matrix_cache:
                self._matrix_cache[key] = (
                    _interp_matrix(h, out_h, self.mode, self.align_corners),
                    _interp_matrix(w, out_w, self.mode, self.align_corners),
                )
            a_h, a_w = self._matrix_cache[key]
            return torch.matmul(torch.matmul(a_h, x), a_w.t())

        module.forward = forward.__get__(module)
        patched += 1
    return patched


class NormalizedEncoder(nn.Module):
    """Raw 0-255 RGB -> (x - mean) / std -> EfficientViT image encoder."""

    def __init__(self, sam) -> None:
        super().__init__()
        self.encoder = EncoderOnnxModel(sam)
        self.register_buffer("mean", torch.tensor(PIXEL_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(PIXEL_STD).view(1, 3, 1, 1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.encoder((image - self.mean) / self.std)


def load_sam(model_name: str, checkpoint: str):
    path = checkpoint if os.path.isabs(checkpoint) else os.path.join(REPO_ROOT, checkpoint)
    if not os.path.exists(path):
        raise SystemExit(
            f"Checkpoint not found: {path}\n"
            "Download it from https://huggingface.co/mit-han-lab/efficientvit-sam/tree/main"
        )
    return create_efficientvit_sam_model(model_name, True, path).eval()


def model_config(sam, model_name: str, precision: str) -> dict:
    prompt_size, encoder_size = int(sam.image_size[0]), int(sam.image_size[1])
    embed_h, embed_w = sam.prompt_encoder.image_embedding_size
    return {
        "model": model_name,
        "precision": precision,
        "encoder_input_size": encoder_size,
        "prompt_input_size": prompt_size,
        "pad_color_rgb": PIXEL_MEAN,
        "pixel_mean": PIXEL_MEAN,
        "pixel_std": PIXEL_STD,
        "embedding_shape": [1, int(sam.prompt_encoder.embed_dim), int(embed_h), int(embed_w)],
        "low_res_mask_size": int(embed_h * 4),
        "num_prompt_points": NUM_PROMPT_POINTS,
        "point_labels": {"padding": -1, "background": 0, "foreground": 1, "box_top_left": 2, "box_bottom_right": 3},
        "mask_threshold": float(sam.mask_threshold),
        "encoder": {"input": "image", "output": "image_embeddings"},
        "decoder": {
            "inputs": ["image_embeddings", "point_coords", "point_labels"],
            "outputs": ["masks", "iou_predictions"],
        },
    }


def convert(model_name: str, checkpoint: str, precision: str, output_dir: str) -> None:
    sam = load_sam(model_name, checkpoint)
    cfg = model_config(sam, model_name, precision)
    size = cfg["encoder_input_size"]
    compute_precision = ct.precision.FLOAT16 if precision == "fp16" else ct.precision.FLOAT32
    os.makedirs(output_dir, exist_ok=True)

    print(f"[1/2] Tracing and converting the image encoder ({size}x{size})...")
    encoder = NormalizedEncoder(sam).eval()
    image = torch.rand(1, 3, size, size) * 255
    with torch.no_grad():
        reference_embeddings = encoder(image)
        print(f"      replaced {make_upsampling_coreml_friendly(sam)} bicubic upsample layer(s) with exact matmuls")
        encoder(image)  # build interpolation matrices outside the trace so they become constants
        traced_encoder = torch.jit.trace(encoder, image)
        embeddings = traced_encoder(image)
    drift = (embeddings - reference_embeddings).abs().max().item()
    print(f"      max |patched - original| embedding difference: {drift:.2e}")
    if drift > 1e-3:
        raise SystemExit("Bicubic replacement changed the encoder output; refusing to export.")
    assert list(embeddings.shape) == cfg["embedding_shape"], embeddings.shape
    encoder_ml = ct.convert(
        traced_encoder,
        inputs=[ct.ImageType(name="image", shape=image.shape, color_layout=ct.colorlayout.RGB, scale=1.0)],
        outputs=[ct.TensorType(name="image_embeddings")],
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=compute_precision,
    )
    encoder_ml.short_description = f"{model_name} image encoder. Input: 0-255 RGB, long side {size}, top-left, mean-colour padding."
    encoder_ml.user_defined_metadata.update({"model": model_name, "precision": precision})
    encoder_ml.save(os.path.join(output_dir, "ImageEncoder.mlpackage"))

    print("[2/2] Tracing and converting the mask decoder (2 prompt points)...")
    decoder = DecoderOnnxModel(sam, return_single_mask=True).eval()
    coords = torch.tensor([[[400.0, 300.0], [0.0, 0.0]]])
    labels = torch.tensor([[1.0, -1.0]])
    with torch.no_grad():
        traced_decoder = torch.jit.trace(decoder, (embeddings, coords, labels))
        masks, _ = traced_decoder(embeddings, coords, labels)
    assert masks.shape[-1] == cfg["low_res_mask_size"], masks.shape
    decoder_ml = ct.convert(
        traced_decoder,
        inputs=[
            ct.TensorType(name="image_embeddings", shape=embeddings.shape, dtype=np.float32),
            ct.TensorType(name="point_coords", shape=coords.shape, dtype=np.float32),
            ct.TensorType(name="point_labels", shape=labels.shape, dtype=np.float32),
        ],
        outputs=[ct.TensorType(name="masks"), ct.TensorType(name="iou_predictions")],
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=compute_precision,
    )
    decoder_ml.short_description = (
        f"{model_name} mask decoder. Points are in the {cfg['prompt_input_size']}-long-side prompt frame; "
        "tap=[pt:1, pad:-1], box=[tl:2, br:3]. Output: best low-res mask logits."
    )
    decoder_ml.user_defined_metadata.update({"model": model_name, "precision": precision})
    decoder_ml.save(os.path.join(output_dir, "MaskDecoder.mlpackage"))

    with open(os.path.join(output_dir, "model_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    spec = f"=== ImageEncoder ===\n{encoder_ml}\n\n=== MaskDecoder ===\n{decoder_ml}\n"
    with open(os.path.join(output_dir, "io_spec.txt"), "w") as f:
        f.write(spec)
    print(spec)
    print(f"Wrote {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="efficientvit-sam-l0", choices=sorted(DEFAULT_CHECKPOINTS))
    parser.add_argument("--checkpoint", help="Path to the .pt checkpoint (default: model-ios/checkpoints/<name>.pt)")
    parser.add_argument("--precision", default="fp32", choices=["fp32", "fp16"])
    parser.add_argument("--output-dir", help="Default: model-ios/exports/<model>-<precision>")
    args = parser.parse_args()
    checkpoint = args.checkpoint or DEFAULT_CHECKPOINTS[args.model]
    output_dir = args.output_dir or os.path.join(REPO_ROOT, "model-ios", "exports", f"{args.model}-{args.precision}")
    convert(args.model, checkpoint, args.precision, output_dir)


if __name__ == "__main__":
    main()
