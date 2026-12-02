"""Import EfficientViT-SAM for export without its training/CUDA-only dependencies.

The vendored repo pulls in `triton` (CUDA kernels used only by DC-AE) and the
training stack (`timm`, data providers) through package-level imports. Neither
is used by SAM inference, so we register tiny stand-ins before importing.
Install the full `efficientvit/requirements.txt` instead if you need training.
"""

import os
import sys
import types

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EFFICIENTVIT_ROOT = os.path.join(REPO_ROOT, "efficientvit")
ONNX_DEPLOY_DIR = os.path.join(EFFICIENTVIT_ROOT, "applications", "efficientvit_sam", "deployment", "onnx")


def _stub(name: str, **attrs) -> None:
    if name in sys.modules:
        return
    module = types.ModuleType(name)
    module.__all__ = list(attrs)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module


def _needs_stub(module: str) -> bool:
    try:
        __import__(module)
        return False
    except Exception:
        return True


if _needs_stub("triton"):
    _stub("efficientvit.models.nn.triton_rms_norm", TritonRMSNorm2dFunc=None)
if _needs_stub("timm"):

    class Scheduler:  # mirrors efficientvit.apps.trainer.run_config.Scheduler
        PROGRESS = 0

    _stub("efficientvit.apps.trainer.run_config", Scheduler=Scheduler)

for path in (EFFICIENTVIT_ROOT, ONNX_DEPLOY_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from efficientvit.sam_model_zoo import create_efficientvit_sam_model  # noqa: E402
from export_decoder import DecoderOnnxModel  # noqa: E402
from export_encoder import EncoderOnnxModel  # noqa: E402

__all__ = ["create_efficientvit_sam_model", "DecoderOnnxModel", "EncoderOnnxModel", "REPO_ROOT", "EFFICIENTVIT_ROOT"]
