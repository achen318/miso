import CoreGraphics
import ImageIO
import XCTest
@testable import MISO

final class CutoutRendererTests: XCTestCase {
    private func image(_ bytes: [UInt8], width: Int = 2, height: Int = 2) throws -> CGImage {
        let provider = try XCTUnwrap(CGDataProvider(data: Data(bytes) as CFData))
        return try XCTUnwrap(CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue
                | CGBitmapInfo.byteOrder32Big.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
    }

    func testExportPreservesColorOrientationAndMaskAlpha() throws {
        // Asymmetric pixels detect flips as well as accidental green overlays.
        let original = try image([255, 0, 0, 255, 0, 255, 0, 255,
                                  0, 0, 255, 255, 255, 255, 0, 255])
        let mask = try image([255, 255, 255, 255, 0, 0, 0, 0,
                              128, 128, 128, 128, 255, 255, 255, 255])
        let photo = SourcePhoto(id: UUID(), pixels: original, name: "Test", isReference: false)
        let prediction = MaskPrediction(alphaMask: mask, label: "Test", cacheHit: false, milliseconds: 0)
        let png = try CutoutRenderer.png(photo: photo, prediction: prediction)
        XCTAssertEqual(Array(png.prefix(8)), [137, 80, 78, 71, 13, 10, 26, 10])
        let source = try XCTUnwrap(CGImageSourceCreateWithData(png as CFData, nil))
        let decoded = try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
        XCTAssertEqual(decoded.width, 2)
        XCTAssertEqual(decoded.height, 2)
        let context = try XCTUnwrap(CGContext(
            data: nil, width: 2, height: 2, bitsPerComponent: 8, bytesPerRow: 8,
            space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        ))
        context.draw(decoded, in: CGRect(x: 0, y: 0, width: 2, height: 2))
        let pixels = try XCTUnwrap(context.data).assumingMemoryBound(to: UInt8.self)
        let expected: [UInt8] = [255, 0, 0, 255, 0, 0, 0, 0,
                                0, 0, 128, 128, 255, 255, 0, 255]
        for i in expected.indices {
            XCTAssertEqual(Double(pixels[i]), Double(expected[i]), accuracy: 1, "Channel \(i)")
        }
    }

    func testExportRejectsMisalignedMask() throws {
        let original = try image([UInt8](repeating: 255, count: 16))
        let mask = try image([255, 255, 255, 255], width: 1, height: 1)
        let photo = SourcePhoto(id: UUID(), pixels: original, name: "Test", isReference: false)
        let prediction = MaskPrediction(alphaMask: mask, label: "Test", cacheHit: false, milliseconds: 0)
        XCTAssertThrowsError(try CutoutRenderer.png(photo: photo, prediction: prediction)) { error in
            guard case MISOError.misalignedMask = error else {
                return XCTFail("Expected a mask dimension error, got \(error)")
            }
        }
    }

    private func export(original: [UInt8], mask: [UInt8], width: Int, height: Int) throws -> CGImage {
        let photo = SourcePhoto(id: UUID(), pixels: try image(original, width: width, height: height),
                                name: "Crop test", isReference: false)
        let prediction = MaskPrediction(alphaMask: try image(mask, width: width, height: height),
                                        label: "Test", cacheHit: false, milliseconds: 0)
        let png = try CutoutRenderer.png(photo: photo, prediction: prediction)
        let source = try XCTUnwrap(CGImageSourceCreateWithData(png as CFData, nil))
        return try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
    }

    private func rgba(_ image: CGImage) throws -> [UInt8] {
        let context = try XCTUnwrap(CGContext(
            data: nil, width: image.width, height: image.height, bitsPerComponent: 8,
            bytesPerRow: image.width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        ))
        context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        let base = try XCTUnwrap(context.data).assumingMemoryBound(to: UInt8.self)
        return Array(UnsafeBufferPointer(start: base, count: image.width * image.height * 4))
    }

    func testCropUsesTightVisibleBoundsAndRetainsSoftEdges() throws {
        let w = 6, h = 5
        var original = [UInt8](repeating: 0, count: w * h * 4)
        var mask = original
        for y in 0..<h {
            for x in 0..<w {
                let offset = (y * w + x) * 4
                original[offset] = UInt8(x * 30)
                original[offset + 1] = UInt8(y * 40)
                original[offset + 3] = 255
            }
        }
        // Offset, non-square source and different top/bottom colors catch flipped
        // crop coordinates. Alpha 1 must count toward the left/top bounds.
        for (x, y, alpha) in [(2, 1, UInt8(1)), (4, 1, UInt8(255)),
                              (3, 2, UInt8(128)), (2, 3, UInt8(255))] {
            let offset = (y * w + x) * 4
            for c in 0..<4 { mask[offset + c] = alpha }
        }
        let result = try export(original: original, mask: mask, width: w, height: h)
        XCTAssertEqual(result.width, 3)
        XCTAssertEqual(result.height, 3)
        let pixels = try rgba(result)
        XCTAssertEqual(pixels[3], 1, "Keep even faint antialiased boundary pixels.")
        XCTAssertEqual(Array(pixels[8..<12]), [120, 40, 0, 255], "Top-right source color must stay aligned.")
        XCTAssertEqual(Array(pixels[24..<28]), [60, 120, 0, 255], "Bottom-left source color must stay aligned.")
        XCTAssertEqual(pixels[7], 0, "Background within the crop stays transparent.")
        XCTAssertEqual(pixels[19], 128, "Partial alpha is preserved.")
    }

    func testSinglePixelAtImageEdgeExportsOnePixel() throws {
        var mask = [UInt8](repeating: 0, count: 3 * 2 * 4)
        for i in 20..<24 { mask[i] = 255 } // bottom-right
        let result = try export(original: [UInt8](repeating: 255, count: mask.count),
                                mask: mask, width: 3, height: 2)
        XCTAssertEqual(result.width, 1)
        XCTAssertEqual(result.height, 1)
        XCTAssertEqual(try rgba(result), [255, 255, 255, 255])
    }

    func testEmptyMaskReportsAnErrorInsteadOfExportingBlankImage() throws {
        XCTAssertThrowsError(try export(original: [UInt8](repeating: 255, count: 16),
                                        mask: [UInt8](repeating: 0, count: 16), width: 2, height: 2)) { error in
            guard case CutoutExportError.emptySelection = error else {
                return XCTFail("Expected an empty-selection error, got \(error)")
            }
        }
    }

    func testFullyTransparentSourceReportsEmptySelection() throws {
        XCTAssertThrowsError(try export(original: [UInt8](repeating: 0, count: 16),
                                        mask: [UInt8](repeating: 255, count: 16), width: 2, height: 2)) { error in
            guard case CutoutExportError.emptySelection = error else {
                return XCTFail("Expected an empty-selection error, got \(error)")
            }
        }
    }
}
