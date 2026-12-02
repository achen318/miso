# MISO — native SwiftUI app

The native app lives here, separate from the earlier Expo prototype. It uses
SwiftUI, PhotosUI, ImageIO, CoreGraphics, Swift concurrency and OSLog. No network
service, JavaScript runtime or third-party dependencies are needed.

## Open and run on a Mac

1. Open `ios/MISO.xcodeproj` in Xcode (Xcode 26 with the iOS 26 simulator is
   appropriate for iPhone 17; the app's minimum deployment target is iOS 17).
2. Select the **MISO** scheme and an iPhone simulator. Press **Run**.
3. The bundled orange photo opens in **Sample mask** mode. Tap the orange
   or draw a box around it. The result is visibly labeled **Reference mask**.
4. Open the photo button's menu and choose **Take Photo** or **Choose from Library**.
   Camera capture lets you retake the photo before confirming it. Canceling either leaves
   the current photo and selection untouched. The upper-left menu restores
   the sample or changes providers. Both sources use the same orientation-correct
   full-resolution decoding and tap/box selection flow. Neither can receive
   the sample's fixed mask; new-photo segmentation requires the Core ML runtime.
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
- A full-resolution bundled alpha mask matches only the sample photo and a tap
  inside its traced object or a roughly enclosing box. Other prompts show a
  readable, retryable error. It is an approximate traced ellipse, not learned
  pixel-perfect ground truth.
- A single prediction may run at a time. Changing the photo/provider or clearing
  the selection invalidates the request generation, so old results cannot appear.
  The gate stays closed until any old request actually finishes.
- Import decodes orientation-corrected full-size pixels off the main thread.
  Failed or canceled imports preserve the current image.
- Providers run on independent actors; synchronous image decoding runs in
  detached work. The main actor manages UI state only.
- Reference cache/timing logs explicitly say **fixture only, no embedding or
  model inference**. Timings measure actual fixture loading/reuse; there are no
  fabricated model timings or intentional inference delays.

## Provider contract and live integration

`SegmentationProvider` accepts a `SourcePhoto` (immutable, orientation-corrected
`CGImage`, stable ID) and `ImagePrompt.point(CGPoint)` or `.box(CGRect)`.
Coordinates are in original photo pixels with a top-left origin.

It asynchronously returns `MaskPrediction` with an **alpha mask CGImage exactly
matching the source dimensions**. The UI verifies dimensions before displaying
anything. Errors are surfaced as readable text. `invalidate()` must clear cached
image state. The photo/provider transition invokes it; changing only the prompt
does not.

`ReferenceMaskProvider` caches the loaded reference mask keyed by photo ID. This
is **not an embedding cache**: no real model packages have been supplied.

`LiveCoreMLProvider` is an explicit unavailable provider, not fake inference:
selecting live immediately displays an error. The placeholder bundle lookup uses
`ImageEncoder.mlmodelc` and `MaskDecoder.mlmodelc`; these are integration slots,
**not a claim about the real package filenames or tensor schema**.

When the actual model packages arrive:

1. Inspect their `MLModelDescription`, actual input/output names, shapes, data
   types, normalization, prompt encoding and mask decoding requirements. Do not
   guess these from the reference provider.
2. Add the packages to the native target and implement the live actor using
   Core ML. Retain the fixture for development.
3. Perform resizing/letterboxing, prompt projection, model execution, inverse
   padding removal and source-size mask reconstruction **inside the provider**.
4. Cache the image encoder output by `(photo.id, model identity/version)`.
   Prompt-only changes must reuse it; image/model changes and `invalidate()` must
   release it. Log first-mask and cached-embedding timings separately.
5. Test on the target iPhone in airplane mode with Wi-Fi off. No network-based
   fallback is permitted.

## Acceptance evidence

| Check | Implementation | Verification in this environment |
|---|---|---|
| Sample screen in simulator | Native SwiftUI + bundled reference fixture | Not run: no Xcode/simulator |
| Center/edge mapping, padding, resize alignment | Shared geometry helpers + XCTest cases | Tests written, not executed without Apple SDKs |
| Offline live mask on iPhone 17 | Live unavailable error is implemented | Blocked: no model packages or device |
| Repeated prompts reuse image state; photo changes clear it | Reference-mask cache + invalidation, single-flight/stale-result guards | XCTest cases written; no live embedding cache exists yet |
| Orientation-corrected import | ImageIO transform + EXIF rotation test | Test written, not executed without Apple SDKs |

The bundled mask can be regenerated with
`python3 ios/scripts/generate_reference_mask.py`. It is traced specifically for
the bundled 1024 × 1024 image. Cutout export and text prompts are out of scope.

Portable project/resource checks (not a Swift build):

```sh
python3 ios/scripts/validate_project.py
```
