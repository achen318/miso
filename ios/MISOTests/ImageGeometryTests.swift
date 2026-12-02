import XCTest
@testable import MISO

final class ImageGeometryTests: XCTestCase {
    func testCenterAndFourEdges() {
        let image = CGSize(width: 1024, height: 1024)
        let fit = ImageGeometry.fit(image: image, in: CGSize(width: 400, height: 600))
        XCTAssertEqual(fit, CGRect(x: 0, y: 100, width: 400, height: 400))
        let cases: [(CGPoint, CGPoint)] = [
            (CGPoint(x: 200, y: 300), CGPoint(x: 512, y: 512)),
            (CGPoint(x: 0, y: 300), CGPoint(x: 0, y: 512)),
            (CGPoint(x: 400, y: 300), CGPoint(x: 1023, y: 512)),
            (CGPoint(x: 200, y: 100), CGPoint(x: 512, y: 0)),
            (CGPoint(x: 200, y: 500), CGPoint(x: 512, y: 1023))
        ]
        for (location, expected) in cases {
            XCTAssertEqual(ImageGeometry.pixel(at: location, fit: fit, image: image), expected)
        }
        XCTAssertNil(ImageGeometry.pixel(at: CGPoint(x: 200, y: 99), fit: fit, image: image))
        XCTAssertNil(ImageGeometry.pixel(at: CGPoint(x: 200, y: 501), fit: fit, image: image))
    }

    func testReverseDragAndClamp() {
        let size = CGSize(width: 1000, height: 500)
        let fit = ImageGeometry.fit(image: size, in: CGSize(width: 400, height: 400))
        let forward = ImageGeometry.box(from: CGPoint(x: -40, y: 80), to: CGPoint(x: 300, y: 260),
                                        fit: fit, image: size)
        let reverse = ImageGeometry.box(from: CGPoint(x: 300, y: 260), to: CGPoint(x: -40, y: 80),
                                        fit: fit, image: size)
        XCTAssertEqual(forward, reverse)
        XCTAssertEqual(forward, CGRect(x: 0, y: 0, width: 750, height: 400))
        XCTAssertNil(ImageGeometry.box(from: .zero, to: .zero, fit: fit, image: size))
    }

    func testResizeKeepsOriginalPixelAligned() {
        let size = CGSize(width: 1024, height: 1024)
        let pixel = CGPoint(x: 310, y: 317)
        for container in [CGSize(width: 390, height: 600), CGSize(width: 750, height: 300)] {
            let fit = ImageGeometry.fit(image: size, in: container)
            let point = ImageGeometry.viewPoint(pixel, fit: fit, image: size)
            let mapped = ImageGeometry.clampedPixel(at: point, fit: fit, image: size)
            XCTAssertEqual(mapped.x, pixel.x, accuracy: 0.0001)
            XCTAssertEqual(mapped.y, pixel.y, accuracy: 0.0001)
        }
    }
}
