import CoreGraphics
import Foundation

enum ImagePrompt: Sendable {
    case point(CGPoint)
    case box(CGRect)
}

struct MaskPrediction: @unchecked Sendable {
    /// Original-image resolution. Alpha = selected pixel coverage (0...1).
    let alphaMask: CGImage
    let label: String
    let cacheHit: Bool
    let milliseconds: Double
    /// Nil when the prompt reuses a cached image embedding.
    var encoderMilliseconds: Double? = nil
    var decoderMilliseconds: Double? = nil
    var predictedIoU: Double? = nil
}

/// Providers own model resizing, padding, tensor coordinates and inverse mapping.
/// Input pixels have EXIF orientation baked in; prompts use top-left source pixels.
/// Output MUST be an alpha mask of exactly photo.pixels.width × height.
protocol SegmentationProvider: Sendable {
    func predict(photo: SourcePhoto, prompt: ImagePrompt) async throws -> MaskPrediction
    func invalidate() async
}

enum MISOError: LocalizedError {
    case assetMissing(String)
    case invalidPhoto
    case missingModels
    case modelIncompatible(String)
    case inferenceFailed(String)
    case misalignedMask

    var errorDescription: String? {
        switch self {
        case .assetMissing(let name): return "The bundled asset \(name) is missing."
        case .invalidPhoto: return "This photo could not be decoded. Try another image."
        case .missingModels:
            return "No Core ML models are bundled. Export at least one with python3 model-ios/convert_coreml.py (it writes to model-ios/exports, which the app bundles), then rebuild."
        case .modelIncompatible(let detail):
            return "The bundled Core ML models don't match MISO's EfficientViT-SAM contract. \(detail) Re-export them with model-ios/convert_coreml.py."
        case .inferenceFailed(let detail):
            return "Segmentation failed. \(detail)"
        case .misalignedMask:
            return "The provider returned a mask with incorrect dimensions. The result was not displayed."
        }
    }
}
