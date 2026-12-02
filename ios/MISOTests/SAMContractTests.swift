import XCTest
@testable import MISO

/// Checks the Swift pre/post-processing against values computed with
/// model-ios/make_fixture.py (PyTorch's EfficientViTSam.postprocess_masks).
final class SAMContractTests: XCTestCase {
    func testResizedShapeMatchesSamResize() {
        XCTAssertTrue(SAMContract.resizedShape(width: 4032, height: 3024, longSide: 512) == (512, 384))
        XCTAssertTrue(SAMContract.resizedShape(width: 3024, height: 4032, longSide: 1024) == (768, 1024))
        XCTAssertTrue(SAMContract.resizedShape(width: 1000, height: 333, longSide: 1024) == (1024, 341))
    }

    func testPromptSlotsUseThe1024Frame() {
        let tap = SAMContract.promptSlots(.point(CGPoint(x: 2016, y: 1512)), imageWidth: 4032, imageHeight: 3024)
        XCTAssertEqual(tap.coords, [512, 384, 0, 0])
        XCTAssertEqual(tap.labels, [1, -1])
        let box = SAMContract.promptSlots(.box(CGRect(x: 100, y: 50, width: 200, height: 100)),
                                          imageWidth: 512, imageHeight: 256)
        XCTAssertEqual(box.coords, [200, 100, 600, 300])
        XCTAssertEqual(box.labels, [2, 3])
    }

    /// Logits = (x - 100.3) + 0.5 (y - 60.7) on the 256 grid. PyTorch's postprocess gives
    /// 1,223,503 positive pixels for 2000×1000 and 907,919 for 1000×1500.
    func testMaskReconstructionMatchesPyTorch() throws {
        let n = 256
        var lowRes = [Float](repeating: 0, count: n * n)
        for y in 0..<n { for x in 0..<n { lowRes[y * n + x] = (Float(x) - 100.3) + 0.5 * (Float(y) - 60.7) } }
        for (w, h, expected) in [(2000, 1000, 1_223_503), (1000, 1500, 907_919)] {
            let crop = SAMContract.resizedShape(width: w, height: h, longSide: 1024)
            let logits = MaskPostprocessor.upsampleAndCrop(lowRes: lowRes, size: n, frame: 1024,
                                                           cropWidth: crop.width, cropHeight: crop.height)
            let mask = try XCTUnwrap(MaskPostprocessor.alphaMask(logits: logits, width: crop.width, height: crop.height,
                                                                 outputWidth: w, outputHeight: h))
            XCTAssertEqual(mask.image.width, w)
            XCTAssertEqual(mask.image.height, h)
            let positives = Int((mask.coverage * Double(w * h)).rounded())
            XCTAssertEqual(Double(positives), Double(expected), accuracy: Double(w + h) * 0.01,
                           "Only float rounding at the boundary may differ from PyTorch.")
        }
    }

    func testEncoderInputIsTopLeftWithMeanPadding() throws {
        let photo = try PhotoDecoder.reference()
        let context = try XCTUnwrap(CGContext(data: nil, width: 200, height: 100, bitsPerComponent: 8,
                                              bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                              bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        context.draw(photo.pixels, in: CGRect(x: 0, y: 0, width: 200, height: 100))
        let wide = try XCTUnwrap(context.makeImage())
        let buffer = try LiveCoreMLProvider.encoderInput(wide)
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        XCTAssertEqual(CVPixelBufferGetWidth(buffer), 512)
        XCTAssertEqual(CVPixelBufferGetHeight(buffer), 512)
        let base = try XCTUnwrap(CVPixelBufferGetBaseAddress(buffer)).assumingMemoryBound(to: UInt8.self)
        let row = CVPixelBufferGetBytesPerRow(buffer)
        // 200×100 -> 512×256 at the top. Row 400 is padding: BGRA mean colour.
        let pad = base + 400 * row + 10 * 4
        XCTAssertEqual([pad[0], pad[1], pad[2]], [104, 116, 124])
    }
}
