# miso
Mobile Interactive Segmentation Offline (6.5940, Fall 2026, Final Project)

## iPhone app setup

You will need a Mac with Xcode 26 and an iPhone with Developer Mode on; note that INT4-mix needs iOS 18 or later).

```bash
git clone https://github.com/achen318/miso && cd miso
python -m venv .venv-ios && source .venv-ios/bin/activate
pip install -r model-ios/requirements.txt

mkdir -p model-ios/checkpoints
curl -L -o model-ios/checkpoints/efficientvit_sam_l0.pt \
  https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/efficientvit_sam_l0.pt

python model-ios/convert_coreml.py                   # FP32
python model-ios/convert_coreml.py --precision fp16  # FP16
python model-ios/build_variants.py --export          # INT8, INT4-mix
python model-ios/benchmark/prepare_testset.py        # test images
open ios/MISO.xcodeproj
```

In Xcode, select your signing team, set the run configuration to Release, and run on the phone. To run benchmarking, in the app, open the top-left menu and choose Run benchmark.