# MISO — native SwiftUI app

The native app lives here, separate from the earlier Expo prototype. It uses
SwiftUI, PhotosUI, ImageIO, CoreGraphics, Swift concurrency and OSLog. No network
service, JavaScript runtime or third-party dependencies are needed.

## Open and run on a Mac

1. Open `ios/MISO.xcodeproj` in Xcode (Xcode 26 with the iOS 26 simulator is
   appropriate for iPhone 17; the app's minimum deployment target is iOS 17).
2. Select the **MISO** scheme and an iPhone simulator. Press **Run**.
3. Add the two Core ML packages as described below. The bundled orange photo
   opens in **Live Core ML**. Tap an object or draw a box to run real inference.
4. Open the photo button's menu and choose **Take Photo** or **Choose from Library**.
   Camera capture lets you retake the photo before confirming it. Canceling either leaves
   the current photo and selection untouched. The upper-left menu restores
    the sample photo. Both sources use the same orientation-correct
    full-resolution decoding and tap/box selection flow. Every photo uses the
    Core ML runtime; there is no fixed mask or fallback segmentation provider.
5. Press **Command-U** to run the included XCTest target.

For a physical device, select your signing team in Xcode. No signing team or
credentials are stored in this project.

On a Mac with the iPhone 17 simulator installed:

```sh
xcodebuild -project ios/MISO.xcodeproj -scheme MISO \
  -destination 'platform=iOS Simulator,name=iPhone 17' \
  -derivedDataPath ios/DerivedData test CODE_SIGNING_ALLOWED=NO
```

This repository's Linux environment does not contain Xcode, Apple SDKs, the
iOS simulator or a Swift compiler. The source/project and resource structure can
be checked here; an iOS build or simulator launch cannot be claimed.
The Expo preview mirrors the palette and photo-entry options, but is **not this
SwiftUI app**. Mobile browser camera buttons depend on browser/device support;
a desktop browser may show a file chooser instead.

Camera capture requires a physical iPhone; the simulator has no camera. MISO
asks for camera access only when you choose **Take Photo**. If access is denied, use
the alert's **Open Settings** action or continue using the photo library.
No microphone permission is requested and captures are not automatically
saved to the photo library.

The native screen retains its original SwiftUI layout, system typography and
controls. Its theme uses pastel cream/yellow surfaces and brown text/actions,
with a separate green selection mask. Colors are named assets with light and
dark appearances; changing the action tint does not change the mask color.

## Implemented flow

- Bundled photo is aspect-fit without cropping. Gestures use the same fitted
  rectangle as the photo, mask and prompt overlay.
- Tap markers and boxes use original-image pixel coordinates, origin top left.
  Padding taps are ignored. Boxes normalize either drag direction, clamp to the
  image, and reject empty/subpixel rectangles.
- Every mask is produced by EfficientViT-SAM. The orange is only a convenient
  input photo. Missing model packages produce a readable error, never a sample mask.
- A single prediction may run at a time. Changing the photo or clearing
  the selection invalidates the request generation, so old results cannot appear.
  The gate stays closed until any old request actually finishes.
- Import decodes orientation-corrected full-size pixels off the main thread.
  Failed or canceled imports preserve the current image.
- The Core ML provider runs on its own actor; synchronous image decoding runs in
  detached work. The main actor manages UI state only.
- Timings measure real inference and postprocessing; there are no
  fabricated model timings or intentional inference delays.

## Provider contract and live integration

`SegmentationProvider` accepts a `SourcePhoto` (immutable, orientation-corrected
`CGImage`, stable ID) and `ImagePrompt.point(CGPoint)` or `.box(CGRect)`.
Coordinates are in original photo pixels with a top-left origin.

It asynchronously returns `MaskPrediction` with an **alpha mask CGImage exactly
matching the source dimensions**. The UI verifies dimensions before displaying
anything. Errors are surfaced as readable text. `invalidate()` must clear cached
image state. Changing the photo invokes it; changing only the prompt
does not.

### Live Core ML (EfficientViT-SAM)

`LiveCoreMLProvider` (`Segmentation/EfficientViTSAMProvider.swift`) runs the
EfficientViT-SAM encoder and decoder produced by `model-ios/convert_coreml.py`.

To enable it:

1. Export at least one model from the repository root, e.g.
   `python3 model-ios/convert_coreml.py` (FP32) and `--precision fp16` (FP16). The
   team's compressed variants come from `python3 model-ios/build_variants.py --team-repo
   <checkout of the tracey branch> --export` (INT8 and INT4-mixed; see `model-ios/README.md`).
2. Open the Xcode project. The `exports` folder reference bundles **every** folder of
   `model-ios/exports/` that has `ImageEncoder.mlpackage`, `MaskDecoder.mlpackage` and
   `model_config.json`. Nothing else to add: export a model, rebuild, and it shows up.
   Delete an export folder to leave it out of the app. Keep `ios/` and `model-ios/`
   side by side.
3. Run the app. The **LIVE CORE ML · L0 · FP32 · ALL** label at the top is a menu: pick the
   model to segment with and the **Compute** chips (Auto, All, CPU + Neural Engine, CPU + GPU,
   CPU only). Auto runs FP16-compute models on CPU + GPU, because they give wrong masks on the
   Neural Engine (`model-ios/diagnose_fp16.py`), and everything else on All. Both choices are
   remembered. Switching keeps the photo and clears the mask.

The packages are bundled as-is and compiled on the phone the first time each model is
used (a few seconds; the compiled copy is cached in Application Support and rebuilt
automatically when an export changes). INT4 exports need iOS 18 or later.

What the provider does. These steps match the official predictor at mask IoU 1.0 in
`model-ios/make_fixture.py`, and `SAMContractTests` checks the Swift math against PyTorch.

- Resizes the photo's long side to 512 and places it top-left on a 512×512 canvas
  padded with the mean colour. Normalization is inside the model.
- Runs the encoder **once per photo**. Later prompts reuse the 1×256×64×64 embedding
  until the photo changes or `invalidate()` runs.
- Scales prompts into the **1024** frame. A tap becomes `[pt:1, pad:-1]` and a box
  becomes `[top-left:2, bottom-right:3]`.
- Upsamples the 256×256 logits, crops away the padding, resizes to the original photo,
  and uses logit 0 as the edge.
- Checks the model's input and output names and shapes when loading. A mismatched
  export produces a readable error instead of a wrong mask.

Timing: the status line shows the total time, encoder time (first mask only), decoder
time and the model's predicted IoU. Each prediction also writes a log line in the
**LiveCoreML** category, visible in the Xcode console or Console.app. It lists total,
encoder, decoder and postprocess milliseconds, mask coverage and the app's memory
footprint. Model loading time is logged separately and excluded from mask timings.
Measure latency with a **Release** build: Debug builds don't optimize the per-pixel
mask code.

## On-device benchmark

The top-left menu's **Run benchmark** runs the team's COCO benchmark (100 images, 262
prompts) with live Core ML and shows accuracy, agreement with the GPU FP32 run, latency,
size and memory. **Save / Export** shares the results in the GPU run format. Run
`python3 model-ios/benchmark/prepare_testset.py` before building so the test images are
bundled, and use a Release build. The benchmark screen has its own **Model** picker
(starts on the model you are segmenting with). Full steps: `model-ios/benchmark/README.md`.

## Acceptance evidence

| Check | Implementation | Verification in this environment |
|---|---|---|
| Initial photo screen | Native SwiftUI + bundled orange input photo, live inference only | Not run: no Xcode/simulator |
| Center/edge mapping, padding, resize alignment | Shared geometry helpers + XCTest cases | Tests written, not executed without Apple SDKs |
| Offline live mask on iPhone 17 | EfficientViT-SAM Core ML provider | Python pipeline verified on Linux; Swift not compiled here, needs Xcode and device |
| Repeated prompts reuse image state; photo changes clear it | Embedding cache keyed by photo ID + invalidation, single-flight/stale-result guards | XCTest cases written (live test skips without bundled models) |
| Orientation-corrected import | ImageIO transform + EXIF rotation test | Test written, not executed without Apple SDKs |

There is no bundled mask or mask-generation script. Text prompts are out of scope.

## Copy and save cutouts

After inference, **Copy cutout** and **Save cutout** appear below the image.
Both apply the mask to the photo's alpha and crop to the smallest pixel-aligned
rectangle containing the visible result. The subject retains its original colors
and pixel resolution (it is not resized), without the full photo's empty margins.
The background within the crop is transparent. Every nonzero alpha pixel,
including soft mask edges, is included. An empty result shows an error instead
of copying or saving a blank image.
The green overlay and prompt markers are not exported. Hiding the overlay does
not change the export.

- **Copy cutout** writes PNG data to the clipboard for pasting into compatible apps.
  No Photos permission is needed. The receiving app controls how it displays transparency.
- **Save cutout** requests add-only Photos access, then saves a new transparent PNG.
  It never overwrites the original. A denied request offers an Open Settings action;
  copying remains available. Photos may display transparency against a solid background.
- Export runs off the main thread, prevents repeated taps, and reports success only
  after the clipboard write or Photos save completes.

When updating an existing Mac checkout, copy the updated `StudioView.swift`, add
`Models/CutoutExporter.swift` to the **MISO** target, and add
`CutoutRendererTests.swift` to **MISOTests**. Preserve your local model references.
In the MISO target's **Info** tab, add **Privacy - Photo Library Additions Usage
Description** (`NSPhotoLibraryAddUsageDescription`) with:
“MISO saves your selected object as a cutout image to your photo library when you
tap Save cutout.” This setting is already present in this workspace's Xcode project.
Do not request full photo-library read access.

Renderer tests cover PNG encoding, original colors, tight crop dimensions,
asymmetric mask alignment, transparent/partial-alpha pixels, single-pixel
selections at image edges, empty selections, and invalid mask dimensions.
These tests and the native copy/save permission flow require Xcode; they have not
been run in this Linux environment.

Portable project/resource checks (not a Swift build):

```sh
python3 ios/scripts/validate_project.py
```
