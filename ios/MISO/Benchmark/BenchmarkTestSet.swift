import CoreGraphics
import CryptoKit
import Foundation
import ImageIO

/// The fixed benchmark test set written by `model-ios/benchmark/prepare_testset.py`:
/// the team's seeded COCO manifest (100 images, 262 objects) with prompts, COCO
/// ground-truth masks and the GPU FP32 run's masks, run-length encoded.
struct BenchmarkTestSet: Decodable, Sendable {
    struct Settings: Codable, Sendable {
        let warmup: Int
        let repeats: Int
        let cachedRepeats: Int

        enum CodingKeys: String, CodingKey {
            case warmup, repeats
            case cachedRepeats = "cached_repeats"
        }
    }

    struct ManifestMeta: Codable, Sendable {
        let version: Int
        let seed: Int
        let numImages: Int
        let maxObjects: Int
        let annotationSHA256: String

        enum CodingKeys: String, CodingKey {
            case version, seed
            case numImages = "num_images"
            case maxObjects = "max_objects"
            case annotationSHA256 = "annotation_sha256"
        }
    }

    struct Accuracy: Codable, Sendable {
        let miou: Double?
        let n: Int
    }

    struct Reference: Decodable, Sendable {
        let tag: String
        let folder: String
        let precision: String
        let hardware: String
        let accuracy: [String: Accuracy]
    }

    struct Object: Decodable, Sendable {
        let annID: Int
        let categoryID: Int
        let promptType: String
        let prompt: [Double]
        let area: Double
        let size: String
        let gtRLE: [Int]
        let referenceRLE: [Int]?

        enum CodingKeys: String, CodingKey {
            case prompt, area, size
            case annID = "ann_id"
            case categoryID = "category_id"
            case promptType = "prompt_type"
            case gtRLE = "gt_rle"
            case referenceRLE = "reference_rle"
        }

        /// Point: [x, y] in original pixels. Box: [x0, y0, x1, y1] (the GT box).
        var imagePrompt: ImagePrompt? {
            switch promptType {
            case "point" where prompt.count == 2:
                return .point(CGPoint(x: prompt[0], y: prompt[1]))
            case "box" where prompt.count == 4:
                return .box(CGRect(x: prompt[0], y: prompt[1], width: prompt[2] - prompt[0], height: prompt[3] - prompt[1]))
            default:
                return nil
            }
        }
    }

    struct Image: Decodable, Sendable {
        let imageID: Int
        let fileName: String
        let png: String
        let width: Int
        let height: Int
        let rgbSHA256: String
        let objects: [Object]

        enum CodingKeys: String, CodingKey {
            case png, width, height, objects
            case imageID = "image_id"
            case fileName = "file_name"
            case rgbSHA256 = "rgb_sha256"
        }
    }

    struct Counts: Codable, Sendable {
        let images: Int
        let objects: Int
        let point: Int
        let box: Int
    }

    let version: Int
    let manifest: String
    let manifestMeta: ManifestMeta
    let settings: Settings
    let reference: Reference?
    let counts: Counts
    let images: [Image]

    enum CodingKeys: String, CodingKey {
        case version, manifest, settings, reference, counts, images
        case manifestMeta = "manifest_meta"
    }

    static let supportedVersion = 1
    static let folderName = "testset"

    /// The folder copied into the app from model-ios/benchmark/testset.
    static func folderURL(bundle: Bundle = .main) -> URL? {
        bundle.url(forResource: folderName, withExtension: nil)
    }

    static func load(bundle: Bundle = .main) throws -> (testSet: BenchmarkTestSet, folder: URL) {
        guard let folder = folderURL(bundle: bundle) else {
            throw BenchmarkError.missingTestSet
        }
        let data = try Data(contentsOf: folder.appendingPathComponent("testset.json"))
        let testSet = try JSONDecoder().decode(BenchmarkTestSet.self, from: data)
        guard testSet.version == supportedVersion else {
            throw BenchmarkError.invalidTestSet("Test set version \(testSet.version) is not supported.")
        }
        let objects = testSet.images.reduce(0) { $0 + $1.objects.count }
        guard testSet.images.count == testSet.counts.images, objects == testSet.counts.objects,
              testSet.images.allSatisfy({ !$0.objects.isEmpty }) else {
            throw BenchmarkError.invalidTestSet("Image or object counts do not match the test set header.")
        }
        for image in testSet.images {
            for object in image.objects {
                guard object.imagePrompt != nil else {
                    throw BenchmarkError.invalidTestSet("Object \(object.annID) has an invalid \(object.promptType) prompt.")
                }
                guard RLE.pixelCount(object.gtRLE) == image.width * image.height,
                      object.referenceRLE.map({ RLE.pixelCount($0) == image.width * image.height }) ?? true else {
                    throw BenchmarkError.invalidTestSet("Mask for object \(object.annID) does not cover its image.")
                }
            }
        }
        return (testSet, folder)
    }
}

enum BenchmarkError: LocalizedError {
    case missingTestSet
    case invalidTestSet(String)
    case imageMismatch(String)
    case cancelled

    var errorDescription: String? {
        switch self {
        case .missingTestSet:
            return "The benchmark test set is not in the app. On the Mac, run python3 model-ios/benchmark/prepare_testset.py, then rebuild."
        case .invalidTestSet(let detail):
            return "The benchmark test set is invalid. \(detail)"
        case .imageMismatch(let detail):
            return "A benchmark image does not match the test set. \(detail) Rerun prepare_testset.py and rebuild."
        case .cancelled:
            return "The benchmark was cancelled."
        }
    }
}

/// Row-major run lengths, alternating 0-runs and 1-runs, starting with a 0-run.
enum RLE {
    static func pixelCount(_ counts: [Int]) -> Int { counts.reduce(0, +) }

    static func decode(_ counts: [Int], count: Int) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: count)
        var position = 0
        for (index, run) in counts.enumerated() {
            let end = min(position + run, count)
            if index % 2 == 1, end > position {
                for i in position..<end { out[i] = 1 }
            }
            position = end
        }
        return out
    }
}

enum BenchmarkImageLoader {
    /// Decodes a test-set PNG to the exact RGB bytes PIL wrote, checks them against the
    /// recorded SHA-256, and returns an sRGB photo for the provider. No orientation is
    /// applied (the PNGs have no EXIF), matching PIL's `.convert("RGB")`.
    static func load(_ image: BenchmarkTestSet.Image, folder: URL) throws -> SourcePhoto {
        let url = folder.appendingPathComponent("images").appendingPathComponent(image.png)
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let decoded = CGImageSourceCreateImageAtIndex(source, 0, [kCGImageSourceShouldCache: true] as CFDictionary) else {
            throw BenchmarkError.imageMismatch("\(image.png) is missing or unreadable.")
        }
        guard decoded.width == image.width, decoded.height == image.height else {
            throw BenchmarkError.imageMismatch("\(image.png) is \(decoded.width)×\(decoded.height), expected \(image.width)×\(image.height).")
        }
        let rgb = try rgbBytes(decoded)
        let digest = SHA256.hash(data: rgb).map { String(format: "%02x", $0) }.joined()
        guard digest == image.rgbSHA256 else {
            throw BenchmarkError.imageMismatch("\(image.png) decoded to different pixels than PIL.")
        }
        return SourcePhoto(id: UUID(), pixels: try sRGBImage(rgb: rgb, width: image.width, height: image.height),
                           name: image.fileName, isReference: false)
    }

    /// Raw RGB bytes, drawn in the image's own colour space so no colour conversion happens.
    static func rgbBytes(_ image: CGImage) throws -> Data {
        let w = image.width, h = image.height
        let space = image.colorSpace.flatMap { $0.model == .rgb ? $0 : nil } ?? CGColorSpace(name: CGColorSpace.sRGB)!
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        let drawn: Bool = rgba.withUnsafeMutableBytes { buffer in
            guard let context = CGContext(data: buffer.baseAddress, width: w, height: h, bitsPerComponent: 8,
                                          bytesPerRow: w * 4, space: space,
                                          bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            context.interpolationQuality = .none
            context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard drawn else { throw BenchmarkError.imageMismatch("Could not read image pixels.") }
        var rgb = Data(count: w * h * 3)
        rgb.withUnsafeMutableBytes { dst in
            for i in 0..<(w * h) {
                dst[i * 3] = rgba[i * 4]
                dst[i * 3 + 1] = rgba[i * 4 + 1]
                dst[i * 3 + 2] = rgba[i * 4 + 2]
            }
        }
        return rgb
    }

    static func sRGBImage(rgb: Data, width: Int, height: Int) throws -> CGImage {
        guard let provider = CGDataProvider(data: rgb as CFData),
              let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 24,
                                  bytesPerRow: width * 3, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false,
                                  intent: .defaultIntent) else {
            throw BenchmarkError.imageMismatch("Could not create the photo.")
        }
        return image
    }
}
