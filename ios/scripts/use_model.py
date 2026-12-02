"""Point the Xcode project's "Core ML Models" group at the FP32 or FP16 export.

    python3 ios/scripts/use_model.py fp16   # build the app with exports/efficientvit-sam-l0-fp16
    python3 ios/scripts/use_model.py fp32   # back to the default

Only the group's folder path changes; the package names and build phases stay the same.
Close the project in Xcode first, or let Xcode reload it when asked.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "MISO.xcodeproj/project.pbxproj"
PATTERN = re.compile(r'path = "\.\./model-ios/exports/efficientvit-sam-l0-fp(32|16)";')


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in ("fp32", "fp16"):
        sys.exit(__doc__)
    precision = sys.argv[1]
    folder = ROOT.parent / "model-ios" / "exports" / f"efficientvit-sam-l0-{precision}"
    for name in ("ImageEncoder.mlpackage", "MaskDecoder.mlpackage"):
        if not (folder / name).exists():
            sys.exit(f"{folder / name} not found. Run: python3 model-ios/convert_coreml.py --precision {precision}")
    text = PROJECT.read_text()
    matches = PATTERN.findall(text)
    if len(matches) != 1:
        sys.exit(f"Expected one Core ML Models path in {PROJECT}, found {len(matches)}.")
    PROJECT.write_text(PATTERN.sub(f'path = "../model-ios/exports/efficientvit-sam-l0-{precision}";', text))
    print(f"The app now builds with {folder.relative_to(ROOT.parent)}. Clean the build folder (Shift-Command-K) before running.")


if __name__ == "__main__":
    main()
