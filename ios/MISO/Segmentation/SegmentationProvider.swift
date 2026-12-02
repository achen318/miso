import CoreGraphics
import Foundation
import ImageIO
import OSLog

enum ImagePrompt: Sendable {
    case point(CGPoint)
    case box(CGRect)
}

enum ProviderChoice: String, CaseIterable, Identifiable {
    case reference = "Sample mask"
    case live = "Live Core ML"
    var id: String { rawValue }
}

struct MaskPrediction: @unchecked Sendable {
    /// Original-image resolution. Alpha = selected pixel coverage (0...1).
    let alphaMask: CGImage
    let label: String
    let cacheHit: Bool
    let milliseconds: Double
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
    case referencePhotoOnly
    case unmatchedPrompt
    case missingModels
    case modelAdapterRequired
    case misalignedMask

    var errorDescription: String? {
        switch self {
        case .assetMissing(let name): return "The bundled asset \(name) is missing."
        case .invalidPhoto: return "This photo could not be decoded. Try another image."
        case .referencePhotoOnly:
            return "The reference mask only matches the bundled orange photo. Choose “Use sample photo” to try it."
        case .unmatchedPrompt:
            return "No reference mask matches this prompt. Tap inside the orange or draw a box around it."
        case .missingModels:
            return "Core ML models are missing. Add the encoder and decoder packages and connect their actual input and output definitions. Reference mode is available now."
        case .modelAdapterRequired:
            return "Model files were found, but their input and output adapter has not been connected. No live inference has run."
        case .misalignedMask:
            return "The provider returned a mask with incorrect dimensions. The result was not displayed."
        }
    }
}

/// This is a traced reference, NOT inference and NOT a synthetic segmentation model.
actor ReferenceMaskProvider: SegmentationProvider {
    private let bundle: Bundle
    private var cachedPhotoID: UUID?
    private var cachedMask: CGImage?
    private let logger = Logger(subsystem: "com.miso.app", category: "ReferenceFixture")

    init(bundle: Bundle = .main) { self.bundle = bundle }

    func invalidate() async {
        cachedPhotoID = nil
        cachedMask = nil
    }

    func predict(photo: SourcePhoto, prompt: ImagePrompt) async throws -> MaskPrediction {
        let start = ProcessInfo.processInfo.systemUptime
        guard photo.isReference, photo.pixels.width == 1024, photo.pixels.height == 1024 else {
            throw MISOError.referencePhotoOnly
        }
        guard Self.matches(prompt) else { throw MISOError.unmatchedPrompt }
        let cacheHit = cachedPhotoID == photo.id && cachedMask != nil
        let mask: CGImage
        if cacheHit, let cachedMask {
            mask = cachedMask
        } else {
            guard let url = bundle.url(forResource: "ReferenceMask", withExtension: "png"),
                  let source = CGImageSourceCreateWithURL(url as CFURL, nil),
                  let loaded = CGImageSourceCreateImageAtIndex(source, 0, [
                    kCGImageSourceShouldCacheImmediately: true
                  ] as CFDictionary) else { throw MISOError.assetMissing("ReferenceMask.png") }
            mask = loaded
            cachedPhotoID = photo.id
            cachedMask = mask
        }
        guard mask.width == photo.pixels.width, mask.height == photo.pixels.height else {
            throw MISOError.misalignedMask
        }
        let elapsed = (ProcessInfo.processInfo.systemUptime - start) * 1000
        let phase = cacheHit ? "cached reference mask" : "first reference mask"
        logger.info("\(phase, privacy: .public): \(elapsed, format: .fixed(precision: 2)) ms; fixture only, no embedding or model inference")
        return MaskPrediction(alphaMask: mask, label: "Reference mask",
                              cacheHit: cacheHit, milliseconds: elapsed)
    }

    static func matches(_ prompt: ImagePrompt) -> Bool {
        // Traced ellipse matches the bundled alpha mask, not arbitrary photos.
        let bounds = CGRect(x: 310, y: 317, width: 404, height: 402)
        switch prompt {
        case .point(let point):
            let dx = (point.x - 512) / 202
            let dy = (point.y - 518) / 201
            return dx * dx + dy * dy <= 1
        case .box(let box):
            guard box.width > 0, box.height > 0 else { return false }
            return box.insetBy(dx: -24, dy: -24).contains(bounds)
                && box.width * box.height <= bounds.width * bounds.height * 2.6
        }
    }
}

/// Deliberately fails until real model definitions are supplied. Never substitutes
/// a fixture for live output. No unverified tensor names/shapes are hardcoded.
actor LiveCoreMLProvider: SegmentationProvider {
    static var availabilityError: MISOError {
        let encoder = Bundle.main.url(forResource: "ImageEncoder", withExtension: "mlmodelc")
        let decoder = Bundle.main.url(forResource: "MaskDecoder", withExtension: "mlmodelc")
        return encoder == nil || decoder == nil ? .missingModels : .modelAdapterRequired
    }

    func invalidate() async {}

    func predict(photo: SourcePhoto, prompt: ImagePrompt) async throws -> MaskPrediction {
        throw Self.availabilityError
    }
}
