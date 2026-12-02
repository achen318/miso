import Combine
import CoreGraphics
import Foundation
import ImageIO
import Photos
import UIKit
import UniformTypeIdentifiers

enum CutoutExportError: LocalizedError {
    case renderingFailed
    case photoAccessDenied
    case emptySelection

    var errorDescription: String? {
        switch self {
        case .renderingFailed:
            return "The cutout could not be created. Please try again."
        case .photoAccessDenied:
            return "Allow MISO to add photos in Settings to save your cutout. You can still copy it without Photos access."
        case .emptySelection:
            return "The mask contains no visible pixels. Select an object and try again."
        }
    }
}

/// Produces a transparent PNG tightly cropped to visible pixels, retaining the
/// source pixel resolution. Neither the green overlay nor prompts are exported.
/// Both inputs already have their orientation baked in.
enum CutoutRenderer {
    static func png(photo: SourcePhoto, prediction: MaskPrediction) throws -> Data {
        let image = photo.pixels
        let mask = prediction.alphaMask
        guard image.width == mask.width, image.height == mask.height else {
            throw MISOError.misalignedMask
        }
        guard let context = CGContext(
            data: nil, width: image.width, height: image.height,
            bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                | CGBitmapInfo.byteOrder32Big.rawValue
        ) else { throw CutoutExportError.renderingFailed }
        let rect = CGRect(x: 0, y: 0, width: image.width, height: image.height)
        context.draw(image, in: rect)
        // Keep the photo's RGB and multiply its alpha by the model's alpha.
        // CGImage.masking would use different semantics for an RGBA image mask.
        context.setBlendMode(.destinationIn)
        context.draw(mask, in: rect)
        // Scan the composited alpha rather than the prompt box: a box can include
        // background, and the source photo may itself contain transparent pixels.
        // Include every nonzero alpha value so soft mask edges are not clipped.
        guard let base = context.data else { throw CutoutExportError.renderingFailed }
        let pixels = base.assumingMemoryBound(to: UInt8.self)
        var minX = image.width, minY = image.height, maxX = -1, maxY = -1
        for y in 0..<image.height {
            let row = y * context.bytesPerRow
            for x in 0..<image.width where pixels[row + x * 4 + 3] > 0 {
                minX = min(minX, x)
                minY = min(minY, y)
                maxX = max(maxX, x)
                maxY = max(maxY, y)
            }
        }
        guard maxX >= minX, maxY >= minY else { throw CutoutExportError.emptySelection }
        let bounds = CGRect(x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1)
        // The context's RGBA rows and its CGImage share the same raster ordering;
        // cropping uses these pixel coordinates without an additional vertical flip.
        guard let fullImage = context.makeImage(),
              let cutout = fullImage.cropping(to: bounds) else {
            throw CutoutExportError.renderingFailed
        }
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(
            data, UTType.png.identifier as CFString, 1, nil
        ) else { throw CutoutExportError.renderingFailed }
        CGImageDestinationAddImage(destination, cutout, nil)
        guard CGImageDestinationFinalize(destination) else { throw CutoutExportError.renderingFailed }
        return data as Data
    }
}

@MainActor
final class CutoutExporter: ObservableObject {
    enum Action { case copy, save }

    @Published private(set) var isExporting = false
    @Published var message: String?
    @Published private(set) var needsSettings = false

    func export(photo: SourcePhoto, prediction: MaskPrediction, action: Action) async {
        guard !isExporting else { return }
        isExporting = true
        message = nil
        needsSettings = false
        defer { isExporting = false }
        do {
            // Request only add access, and only in response to Save—not Copy.
            if case .save = action {
                var status = PHPhotoLibrary.authorizationStatus(for: .addOnly)
                if status == .notDetermined {
                    status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
                }
                guard status == .authorized || status == .limited else {
                    needsSettings = status == .denied
                    throw CutoutExportError.photoAccessDenied
                }
            }
            // Capture the current photo/result; rendering never blocks the UI.
            let data = try await Task.detached(priority: .userInitiated) {
                try CutoutRenderer.png(photo: photo, prediction: prediction)
            }.value
            switch action {
            case .copy:
                UIPasteboard.general.setItems([[UTType.png.identifier: data]])
                message = "Cutout copied. Paste it into an app that supports images."
            case .save:
                try await PHPhotoLibrary.shared().performChanges {
                    let options = PHAssetResourceCreationOptions()
                    options.originalFilename = "MISO-cutout.png"
                    PHAssetCreationRequest.forAsset().addResource(with: .photo, data: data, options: options)
                }
                message = "Cutout saved to Photos as a transparent PNG."
            }
        } catch {
            message = "Could not \(action == .copy ? "copy" : "save") cutout. \(error.localizedDescription)"
        }
    }
}
