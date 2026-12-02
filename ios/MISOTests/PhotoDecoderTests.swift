import ImageIO
import UIKit
import UniformTypeIdentifiers
import XCTest
@testable import MISO

final class PhotoDecoderTests: XCTestCase {
    func testCameraPhotoUsesSharedOrientationDecoder() throws {
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        let original = UIGraphicsImageRenderer(size: CGSize(width: 60, height: 40), format: format).image { context in
            UIColor.yellow.setFill()
            context.fill(CGRect(x: 0, y: 0, width: 60, height: 40))
        }
        let pixels = try XCTUnwrap(original.cgImage)
        for orientation in [UIImage.Orientation.right, .leftMirrored] {
            let cameraImage = UIImage(cgImage: pixels, scale: 1, orientation: orientation)
            let data = try PhotoDecoder.cameraData(from: cameraImage)
            let decoded = try PhotoDecoder.decode(data, name: "Camera photo")
            XCTAssertEqual(decoded.pixels.width, 40)
            XCTAssertEqual(decoded.pixels.height, 60)
            XCTAssertFalse(decoded.isReference)
        }
    }

    func testEXIFRotationIsBakedIntoPixels() throws {
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        let original = UIGraphicsImageRenderer(size: CGSize(width: 60, height: 40), format: format).image { context in
            UIColor.orange.setFill()
            context.fill(CGRect(x: 0, y: 0, width: 60, height: 40))
        }
        let pixels = try XCTUnwrap(original.cgImage)
        let data = NSMutableData()
        let destination = try XCTUnwrap(CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, pixels, [kCGImagePropertyOrientation: 6] as CFDictionary)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
        let decoded = try PhotoDecoder.decode(data as Data, name: "Rotated")
        XCTAssertEqual(decoded.pixels.width, 40)
        XCTAssertEqual(decoded.pixels.height, 60)
        XCTAssertFalse(decoded.isReference)
    }

    func testInvalidImageIsReadableError() {
        XCTAssertThrowsError(try PhotoDecoder.decode(Data("not a photo".utf8), name: "Broken")) {
            XCTAssertEqual($0.localizedDescription, MISOError.invalidPhoto.localizedDescription)
        }
    }
}
