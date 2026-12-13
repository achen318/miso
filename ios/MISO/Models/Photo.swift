import CoreGraphics
import Foundation
import ImageIO
import UIKit
import UniformTypeIdentifiers

/// Immutable decoded pixels. CGImage is immutable and safe to hand to a provider.
struct SourcePhoto: @unchecked Sendable {
    let id: UUID
    let pixels: CGImage
    let name: String
    let isReference: Bool

    var size: CGSize {
        CGSize(width: pixels.width, height: pixels.height)
    }
}

enum PhotoDecoder {
    /// Preserve the camera's original pixels and orientation for the shared decoder.
    static func cameraData(from image: UIImage) throws -> Data {
        guard let pixels = image.cgImage else { throw MISOError.invalidPhoto }
        let orientation: CGImagePropertyOrientation
        switch image.imageOrientation {
        case .up: orientation = .up
        case .upMirrored: orientation = .upMirrored
        case .down: orientation = .down
        case .downMirrored: orientation = .downMirrored
        case .left: orientation = .left
        case .leftMirrored: orientation = .leftMirrored
        case .right: orientation = .right
        case .rightMirrored: orientation = .rightMirrored
        @unknown default: orientation = .up
        }
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(
            data, UTType.jpeg.identifier as CFString, 1, nil
        ) else { throw MISOError.invalidPhoto }
        let properties: [CFString: Any] = [
            kCGImagePropertyOrientation: orientation.rawValue,
            kCGImageDestinationLossyCompressionQuality: 0.95
        ]
        CGImageDestinationAddImage(destination, pixels, properties as CFDictionary)
        guard CGImageDestinationFinalize(destination) else { throw MISOError.invalidPhoto }
        return data as Data
    }

    static func reference(bundle: Bundle = .main) throws -> SourcePhoto {
        guard let url = bundle.url(forResource: "ReferencePhoto", withExtension: "png") else {
            throw MISOError.assetMissing("ReferencePhoto.png")
        }
        return try decode(Data(contentsOf: url), name: "Reference photo", isReference: true)
    }

    /// ImageIO applies EXIF orientation to the pixel buffer, not just to its display.
    /// The full source dimension is retained; this is not a preview-size thumbnail.
    static func decode(_ data: Data, name: String, isReference: Bool = false) throws -> SourcePhoto {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let width = properties[kCGImagePropertyPixelWidth] as? NSNumber,
              let height = properties[kCGImagePropertyPixelHeight] as? NSNumber else {
            throw MISOError.invalidPhoto
        }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: max(width.intValue, height.intValue),
            kCGImageSourceShouldCacheImmediately: true
        ]
        guard let pixels = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else {
            throw MISOError.invalidPhoto
        }
        return SourcePhoto(id: UUID(), pixels: pixels, name: name, isReference: isReference)
    }
}
