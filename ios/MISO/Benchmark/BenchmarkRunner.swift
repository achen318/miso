import CoreGraphics
import CoreML
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Settings chosen on the benchmark screen.
struct BenchmarkOptions: Sendable {
    var variant: ModelVariant?
    var computeUnits: MLComputeUnits = .all
    var tag: String = ""

    static func label(_ units: MLComputeUnits) -> String {
        switch units {
        case .all: return "all"
        case .cpuAndNeuralEngine: return "cpu+ne"
        case .cpuAndGPU: return "cpu+gpu"
        case .cpuOnly: return "cpu"
        @unknown default: return "unknown"
        }
    }
}

struct BenchmarkProgress: Sendable {
    let phase: String
    let completedImages: Int
    let totalImages: Int
    let thermalState: ProcessInfo.ThermalState
}

/// Everything one run measured. Exported in the GPU benchmark's summary.json schema.
struct BenchmarkReport: Sendable {
    struct Memory: Sendable {
        let beforeLoadMiB: Double?
        let afterLoadMiB: Double?
        let sampledMaxMiB: Double?
        let processPeakMiB: Double?
    }

    struct Conditions: Sendable {
        let thermalStart: ProcessInfo.ThermalState
        let thermalEnd: ProcessInfo.ThermalState
        let thermalWorst: ProcessInfo.ThermalState
        let lowPowerStart: Bool
        let lowPowerEnd: Bool
        let debugBuild: Bool
    }

    struct Timings: Sendable {
        var initial: [Double] = []
        var initialSetImage: [Double] = []
        var cached: [Double] = []
        var encoder: [Double] = []
        var decoder: [Double] = []
        var postprocess: [Double] = []
        var overlay: [Double] = []
    }

    let tag: String
    let model: String
    let precision: String
    let precisionSource: String
    let computeUnits: String
    let hardware: String
    let osVersion: String
    let startedAt: Date
    let finishedAt: Date
    let settings: BenchmarkTestSet.Settings
    let manifest: String
    let manifestMeta: BenchmarkTestSet.ManifestMeta
    let referenceTag: String?
    let referenceFolder: String?
    let referenceAccuracy: [String: BenchmarkTestSet.Accuracy]?
    let counts: BenchmarkTestSet.Counts
    let objects: [ObjectResult]
    let timings: Timings
    let modelLoadMs: Double?
    let modelSizesMiB: [String: Double]
    let memory: Memory
    let conditions: Conditions
    /// Temporary folder holding masks/<image>_<ann>.png, written during the run.
    let outputFolder: URL
    /// Export folder (e.g. efficientvit-sam-l0-int8); `precision` holds its variant name.
    var exportFolder: String? = nil
    /// Precision Core ML computes in, and how the weights are stored.
    var computePrecision: String? = nil
    var weights: String? = nil
    /// On-device compilation of the .mlpackage files; nil when a cached build was reused.
    var modelCompileMs: Double? = nil

    var accuracy: [String: BenchmarkMetrics.Group] { BenchmarkMetrics.accuracy(objects) }
    var agreement: BenchmarkMetrics.Agreement? { BenchmarkMetrics.agreement(objects) }
    var initial: BenchmarkMetrics.Stats { .init(timings.initial) }
    var initialSetImage: BenchmarkMetrics.Stats { .init(timings.initialSetImage) }
    var cached: BenchmarkMetrics.Stats { .init(timings.cached) }
    var coreMLSizeMiB: Double { modelSizesMiB.values.reduce(0, +) }
    var runName: String { "\(tag)_iphone_coreml-\(computeUnits)" }
}

/// Runs the GPU benchmark's protocol on device:
///   warm-up (untimed): one point and one box prompt, `warmup` rounds, each re-encoding;
///   initial latency: `repeats` per image, embedding cache cleared each time,
///     preprocessing + encoder + decoder + postprocessing + overlay (set_image part reported too);
///   cached latency + accuracy: `cached_repeats` per object on the already-encoded image.
/// Image decoding is excluded from all timings, as in the GPU script.
final class BenchmarkRunner: @unchecked Sendable {
    private let testSet: BenchmarkTestSet
    private let folder: URL
    private let options: BenchmarkOptions
    private let bundle: Bundle

    init(testSet: BenchmarkTestSet, folder: URL, options: BenchmarkOptions, bundle: Bundle = .main) {
        self.testSet = testSet
        self.folder = folder
        self.options = options
        self.bundle = bundle
    }

    func run(progress: @escaping @Sendable (BenchmarkProgress) -> Void) async throws -> BenchmarkReport {
        let started = Date()
        let info = ProcessInfo.processInfo
        var worstThermal = info.thermalState
        let thermalStart = info.thermalState, lowPowerStart = info.isLowPowerModeEnabled
        func noteThermal() -> ProcessInfo.ThermalState {
            let state = info.thermalState
            if state.rawValue > worstThermal.rawValue { worstThermal = state }
            return state
        }
        func report(_ phase: String, _ done: Int) {
            progress(BenchmarkProgress(phase: phase, completedImages: done, totalImages: testSet.images.count,
                                       thermalState: noteThermal()))
        }

        let output = FileManager.default.temporaryDirectory
            .appendingPathComponent("MISO-benchmark-\(UUID().uuidString)", isDirectory: true)
        let maskFolder = output.appendingPathComponent("masks", isDirectory: true)
        try FileManager.default.createDirectory(at: maskFolder, withIntermediateDirectories: true)

        // Model load (first load includes on-device specialization); not part of mask timings.
        report("Loading models (the first run of a model also compiles it)", 0)
        let beforeLoad = LiveCoreMLProvider.memoryFootprint()
        guard let variant = options.variant else { throw MISOError.missingModels }
        let provider = LiveCoreMLProvider(variant: variant, computeUnits: options.computeUnits)
        let loadTiming = try await provider.prepare()
        let afterLoad = LiveCoreMLProvider.memoryFootprint()
        let descriptions = try await provider.modelDescriptions()
        let sizes = Self.modelSizes(await provider.compiledModelURLs())
        let metadata = descriptions.encoder.metadata[.creatorDefinedKey] as? [String: String]
        let (precision, precisionSource) = metadata?["variant"] != nil
            ? (variant.variant, "model metadata")
            : Self.precision(descriptions.encoder, totalMiB: sizes.values.reduce(0, +))
        let modelName = (descriptions.encoder.metadata[.creatorDefinedKey] as? [String: String])?["model"]
            ?? "efficientvit-sam-l0"
        var sampledMax = afterLoad?.current ?? 0
        func sampleMemory() {
            if let now = LiveCoreMLProvider.memoryFootprint() { sampledMax = max(sampledMax, now.current) }
        }

        // Warm-up: first point and first box object in manifest order, as in the GPU script.
        report("Warming up", 0)
        var warm: [(SourcePhoto, ImagePrompt)] = []
        for wanted in ["point", "box"] {
            if let image = testSet.images.first(where: { $0.objects.contains { $0.promptType == wanted } }),
               let object = image.objects.first(where: { $0.promptType == wanted }),
               let prompt = object.imagePrompt {
                warm.append((try BenchmarkImageLoader.load(image, folder: folder), prompt))
            }
        }
        for _ in 0..<testSet.settings.warmup {
            for (photo, prompt) in warm {
                try Task.checkCancellation()
                await provider.invalidate()
                let result = try await provider.predictForBenchmark(photo: photo, prompt: prompt)
                _ = Self.renderOverlay(photo.pixels, mask: result.prediction.alphaMask)
            }
        }
        warm.removeAll()
        sampleMemory()

        var timings = BenchmarkReport.Timings()
        var results: [ObjectResult] = []
        for (index, entry) in testSet.images.enumerated() {
            try Task.checkCancellation()
            report("Image \(index + 1) of \(testSet.images.count)", index)
            let photo = try BenchmarkImageLoader.load(entry, folder: folder) // decode excluded from timing
            let pixelCount = entry.width * entry.height

            // Initial latency: new image -> first mask rendered.
            guard let firstPrompt = entry.objects[0].imagePrompt else { continue }
            for _ in 0..<testSet.settings.repeats {
                await provider.invalidate()
                let result = try await provider.predictForBenchmark(photo: photo, prompt: firstPrompt)
                guard let encoderMs = result.prediction.encoderMilliseconds else {
                    throw MISOError.inferenceFailed("The embedding cache was not cleared before an initial-latency run.")
                }
                let overlayMs = Self.timedOverlay(photo.pixels, mask: result.prediction.alphaMask)
                timings.initial.append(result.prediction.milliseconds + overlayMs)
                timings.initialSetImage.append(encoderMs)
                timings.encoder.append(encoderMs)
                timings.decoder.append(result.prediction.decoderMilliseconds ?? 0)
                timings.postprocess.append(result.postprocessMilliseconds)
                timings.overlay.append(overlayMs)
            }

            // Cached latency + accuracy: prompts on the already-encoded image.
            for object in entry.objects {
                guard let prompt = object.imagePrompt else { continue }
                var last: (mask: [UInt8], score: Double?)?
                for _ in 0..<testSet.settings.cachedRepeats {
                    try Task.checkCancellation()
                    let result = try await provider.predictForBenchmark(photo: photo, prompt: prompt)
                    guard result.prediction.cacheHit else {
                        throw MISOError.inferenceFailed("A cached-latency run re-encoded the image.")
                    }
                    let overlayMs = Self.timedOverlay(photo.pixels, mask: result.prediction.alphaMask)
                    timings.cached.append(result.prediction.milliseconds + overlayMs)
                    timings.decoder.append(result.prediction.decoderMilliseconds ?? 0)
                    timings.postprocess.append(result.postprocessMilliseconds)
                    timings.overlay.append(overlayMs)
                    last = (result.binaryMask, result.prediction.predictedIoU)
                }
                guard let last, last.mask.count == pixelCount else {
                    throw MISOError.misalignedMask
                }
                let gt = RLE.decode(object.gtRLE, count: pixelCount)
                let agreement = object.referenceRLE.map {
                    BenchmarkMetrics.iou(last.mask, RLE.decode($0, count: pixelCount))
                }
                let result = ObjectResult(imageID: entry.imageID, annID: object.annID, categoryID: object.categoryID,
                                          promptType: object.promptType, area: object.area, size: object.size,
                                          iou: BenchmarkMetrics.iou(last.mask, gt), agreementIoU: agreement,
                                          predictedIoU: last.score)
                results.append(result)
                try Self.writeMaskPNG(last.mask, width: entry.width, height: entry.height,
                                      to: maskFolder.appendingPathComponent("\(result.key).png"))
            }
            sampleMemory()
        }
        report("Finished", testSet.images.count)

        let end = LiveCoreMLProvider.memoryFootprint()
        return BenchmarkReport(
            tag: options.tag.isEmpty ? "\(variant.modelShortName.lowercased())_\(precision)" : options.tag,
            model: modelName, precision: precision, precisionSource: precisionSource,
            computeUnits: BenchmarkOptions.label(options.computeUnits),
            hardware: Self.hardwareIdentifier(), osVersion: info.operatingSystemVersionString,
            startedAt: started, finishedAt: Date(), settings: testSet.settings,
            manifest: testSet.manifest, manifestMeta: testSet.manifestMeta,
            referenceTag: testSet.reference?.tag, referenceFolder: testSet.reference?.folder,
            referenceAccuracy: testSet.reference?.accuracy, counts: testSet.counts,
            objects: results, timings: timings, modelLoadMs: loadTiming?.loadMs, modelSizesMiB: sizes,
            memory: .init(beforeLoadMiB: beforeLoad?.current, afterLoadMiB: afterLoad?.current,
                          sampledMaxMiB: sampledMax, processPeakMiB: end?.peak),
            conditions: .init(thermalStart: thermalStart, thermalEnd: noteThermal(), thermalWorst: worstThermal,
                              lowPowerStart: lowPowerStart, lowPowerEnd: info.isLowPowerModeEnabled,
                              debugBuild: Self.isDebugBuild),
            outputFolder: output, exportFolder: variant.id, computePrecision: variant.computePrecision,
            weights: variant.weights, modelCompileMs: loadTiming?.compileMs)
    }

    // MARK: - Helpers

    static var isDebugBuild: Bool {
        #if DEBUG
        return true
        #else
        return false
        #endif
    }

    /// Stand-in for the app's rendering step, like the GPU script's NumPy blend:
    /// the photo with the mask composited in 50% green, into a new bitmap.
    static func renderOverlay(_ image: CGImage, mask: CGImage) -> CGImage? {
        let w = image.width, h = image.height
        guard let context = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
        let rect = CGRect(x: 0, y: 0, width: w, height: h)
        context.draw(image, in: rect)
        context.setAlpha(0.5)
        context.beginTransparencyLayer(auxiliaryInfo: nil)
        context.draw(mask, in: rect)
        context.setBlendMode(.sourceIn)
        context.setFillColor(red: 0, green: 1, blue: 0, alpha: 1)
        context.fill(rect)
        context.endTransparencyLayer()
        return context.makeImage()
    }

    private static func timedOverlay(_ image: CGImage, mask: CGImage) -> Double {
        let start = ProcessInfo.processInfo.systemUptime
        _ = renderOverlay(image, mask: mask)
        return (ProcessInfo.processInfo.systemUptime - start) * 1000
    }

    /// 8-bit grayscale PNG, 255 = object (matches masks.npz after `> 127`).
    static func writeMaskPNG(_ mask: [UInt8], width: Int, height: Int, to url: URL) throws {
        let bytes = mask.map { $0 != 0 ? UInt8(255) : 0 }
        guard let provider = CGDataProvider(data: Data(bytes) as CFData),
              let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 8,
                                  bytesPerRow: width, space: CGColorSpaceCreateDeviceGray(),
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
              let destination = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            throw MISOError.inferenceFailed("Could not write a benchmark mask.")
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else {
            throw MISOError.inferenceFailed("Could not write a benchmark mask.")
        }
    }

    static func modelSizes(_ urls: [URL]) -> [String: Double] {
        var sizes: [String: Double] = [:]
        for url in urls {
            var bytes = 0
            if let files = FileManager.default.enumerator(at: url, includingPropertiesForKeys: [.fileSizeKey]) {
                for case let file as URL in files {
                    bytes += (try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
                }
            }
            // Compiled models are cached as <Name>-<hash>.mlmodelc.
            let name = url.deletingPathExtension().lastPathComponent
            sizes[name.components(separatedBy: "-").first ?? name] = Double(bytes) / 1_048_576
        }
        return sizes
    }

    /// Precision from the export's metadata (convert_coreml.py writes it); otherwise
    /// inferred from compiled size relative to L0's FP32 weights (34.8 M params, ~133 MiB).
    static func precision(_ encoder: MLModelDescription, totalMiB: Double) -> (String, String) {
        if let value = (encoder.metadata[.creatorDefinedKey] as? [String: String])?["precision"] {
            return (value, "model metadata")
        }
        let ratio = totalMiB / 132.7
        let guess = ratio > 0.75 ? "fp32" : ratio > 0.35 ? "fp16" : "compressed"
        return (guess, "inferred from model size")
    }

    static func hardwareIdentifier() -> String {
        var system = utsname()
        uname(&system)
        return withUnsafeBytes(of: &system.machine) { buffer in
            String(decoding: buffer.prefix(while: { $0 != 0 }), as: UTF8.self)
        }
    }
}
