import CoreGraphics
import CoreML
import CoreVideo
import Darwin
import Foundation
import OSLog

/// Geometry and prompt contract for EfficientViT-SAM's Core ML export
/// (`model-ios/convert_coreml.py`, mirrored in its `model_config.json`).
/// The numbers come from EfficientViTSam / EfficientViTSamPredictor and match
/// the official predictor at mask IoU 1.0 in `model-ios/make_fixture.py`.
enum SAMContract {
    /// Encoder input: long side resized to this, top-left on a square canvas.
    static let encoderInputSize = 512
    /// Prompt and mask frame: coordinates are scaled so the long side is 1024.
    static let promptFrameSize = 1024
    /// Low-resolution decoder logits cover the padded 1024 x 1024 prompt frame.
    static let lowResMaskSize = 256
    static let embeddingShape = [1, 256, 64, 64]
    /// ImageNet mean colour. It normalises to ~0, which matches SamPad's zero padding.
    static let padColor: (r: UInt8, g: UInt8, b: UInt8) = (124, 116, 104)

    static let encoderInput = "image"
    static let encoderOutput = "image_embeddings"
    static let decoderEmbeddings = "image_embeddings"
    static let decoderCoords = "point_coords"
    static let decoderLabels = "point_labels"
    static let decoderMasks = "masks"
    static let decoderScore = "iou_predictions"

    /// SamResize.get_preprocess_shape: (height, width) after scaling the long side.
    static func resizedShape(width: Int, height: Int, longSide: Int) -> (width: Int, height: Int) {
        let scale = Double(longSide) / Double(max(width, height))
        return (Int(Double(width) * scale + 0.5), Int(Double(height) * scale + 0.5))
    }

    /// Two prompt slots in the 1024 frame.
    /// tap: [(x, y) label 1, (0, 0) label -1]. box: [top-left label 2, bottom-right label 3].
    static func promptSlots(_ prompt: ImagePrompt, imageWidth: Int, imageHeight: Int)
        -> (coords: [Float], labels: [Float]) {
        let scale = Float(promptFrameSize) / Float(max(imageWidth, imageHeight))
        switch prompt {
        case .point(let p):
            return ([Float(p.x) * scale, Float(p.y) * scale, 0, 0], [1, -1])
        case .box(let r):
            return ([Float(r.minX) * scale, Float(r.minY) * scale,
                     Float(r.maxX) * scale, Float(r.maxY) * scale], [2, 3])
        }
    }
}

/// PyTorch-compatible bilinear resizing (align_corners=False), used to rebuild the
/// mask exactly like EfficientViTSam.postprocess_masks.
enum MaskPostprocessor {
    struct Axis {
        let lower: [Int]
        let upper: [Int]
        let weight: [Float]

        /// `scale` = input size / output size of the full (uncropped) resize.
        init(outputCount: Int, inputCount: Int, scale: Double) {
            var lower = [Int](repeating: 0, count: outputCount)
            var upper = lower
            var weight = [Float](repeating: 0, count: outputCount)
            for i in 0..<outputCount {
                let source = max(0, (Double(i) + 0.5) * scale - 0.5)
                let l = min(Int(source), inputCount - 1)
                lower[i] = l
                upper[i] = min(l + 1, inputCount - 1)
                weight[i] = Float(source - Double(l))
            }
            self.lower = lower
            self.upper = upper
            self.weight = weight
        }
    }

    /// Low-res logits (n x n, covering the padded prompt frame) -> logits over the
    /// resized-photo crop of the prompt frame (cropWidth x cropHeight).
    static func upsampleAndCrop(lowRes: [Float], size n: Int, frame: Int,
                                cropWidth: Int, cropHeight: Int) -> [Float] {
        let scale = Double(n) / Double(frame)
        let xs = Axis(outputCount: cropWidth, inputCount: n, scale: scale)
        let ys = Axis(outputCount: cropHeight, inputCount: n, scale: scale)
        var out = [Float](repeating: 0, count: cropWidth * cropHeight)
        lowRes.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                for y in 0..<cropHeight {
                    let r0 = ys.lower[y] * n, r1 = ys.upper[y] * n, wy = ys.weight[y]
                    for x in 0..<cropWidth {
                        let c0 = xs.lower[x], c1 = xs.upper[x], wx = xs.weight[x]
                        let top = src[r0 + c0] + (src[r0 + c1] - src[r0 + c0]) * wx
                        let bottom = src[r1 + c0] + (src[r1 + c1] - src[r1 + c0]) * wx
                        dst[y * cropWidth + x] = top + (bottom - top) * wy
                    }
                }
            }
        }
        return out
    }

    /// Resize crop logits to the original photo and convert them to premultiplied white RGBA.
    /// Logit 0 (the model's threshold) maps to alpha 0.5. Logits beyond ±1 become fully
    /// opaque or transparent, so only the boundary pixel is softened.
    /// If `binary` is given (w * h bytes), it receives 1 where logit > 0 (the model's
    /// threshold, as in PyTorch) and 0 elsewhere, computed in the same pass.
    static func alphaMask(logits: [Float], width cw: Int, height ch: Int,
                          outputWidth w: Int, outputHeight h: Int,
                          binary: UnsafeMutablePointer<UInt8>? = nil) -> (image: CGImage, coverage: Double)? {
        let xs = Axis(outputCount: w, inputCount: cw, scale: Double(cw) / Double(w))
        let ys = Axis(outputCount: h, inputCount: ch, scale: Double(ch) / Double(h))
        var bytes = [UInt8](repeating: 0, count: w * h * 4)
        var covered = 0
        logits.withUnsafeBufferPointer { src in
            bytes.withUnsafeMutableBufferPointer { dst in
                for y in 0..<h {
                    let r0 = ys.lower[y] * cw, r1 = ys.upper[y] * cw, wy = ys.weight[y]
                    for x in 0..<w {
                        let c0 = xs.lower[x], c1 = xs.upper[x], wx = xs.weight[x]
                        let top = src[r0 + c0] + (src[r0 + c1] - src[r0 + c0]) * wx
                        let bottom = src[r1 + c0] + (src[r1 + c1] - src[r1 + c0]) * wx
                        let logit = top + (bottom - top) * wy
                        if logit > 0 { covered += 1 }
                        binary?[y * w + x] = logit > 0 ? 1 : 0
                        let alpha = UInt8(max(0, min(1, 0.5 + 0.5 * logit)) * 255 + 0.5)
                        let o = (y * w + x) * 4
                        dst[o] = alpha; dst[o + 1] = alpha; dst[o + 2] = alpha; dst[o + 3] = alpha
                    }
                }
            }
        }
        guard let provider = CGDataProvider(data: Data(bytes) as CFData),
              let image = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32,
                                  bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false,
                                  intent: .defaultIntent) else { return nil }
        return (image, Double(covered) / Double(w * h))
    }
}

/// Runs one EfficientViT-SAM export (a `ModelVariant`) on device with Core ML. The image
/// encoder runs once per photo; later prompts on the same photo reuse the cached embedding
/// and run only the decoder. The bundled .mlpackage files are compiled on first use.
actor LiveCoreMLProvider: SegmentationProvider {
    /// Time spent getting the models ready (compile is nil when the cached build was reused).
    struct LoadTiming: Sendable {
        let compileMs: Double?
        let loadMs: Double
    }

    private struct Models {
        let encoder: MLModel
        let decoder: MLModel
        let compiledURLs: [URL]
    }

    private struct CachedEmbedding {
        let photoID: UUID
        let embeddings: MLMultiArray
    }

    nonisolated let variant: ModelVariant?
    private let computeUnits: MLComputeUnits
    private var models: Models?
    private var lastLoad: LoadTiming?
    private var cache: CachedEmbedding?
    private let logger = Logger(subsystem: "com.achen318.miso", category: "LiveCoreML")

    /// `variant` nil means no model is available; every prediction then fails with `.missingModels`.
    /// `computeUnits` nil = the variant's preferred chips (GPU for FP16-compute models).
    init(variant: ModelVariant?, computeUnits: MLComputeUnits? = nil) {
        self.variant = variant
        self.computeUnits = computeUnits ?? variant?.preferredComputeUnits ?? .all
    }

    func invalidate() async {
        cache = nil
    }

    func predict(photo: SourcePhoto, prompt: ImagePrompt) async throws -> MaskPrediction {
        try await run(photo: photo, prompt: prompt, keepBinaryMask: false).prediction
    }

    /// Benchmark entry point: the same pipeline as `predict`, plus the thresholded mask
    /// (row-major, 1 = object) and the postprocessing time.
    func predictForBenchmark(photo: SourcePhoto, prompt: ImagePrompt)
        async throws -> (prediction: MaskPrediction, binaryMask: [UInt8], postprocessMilliseconds: Double) {
        let result = try await run(photo: photo, prompt: prompt, keepBinaryMask: true)
        return (result.prediction, result.binaryMask ?? [], result.postprocessMilliseconds)
    }

    /// Loads the models if needed. Returns the compile/load times, or nil if already loaded.
    func prepare() async throws -> LoadTiming? {
        if models != nil { return nil }
        _ = try await loadModels()
        return lastLoad
    }

    /// Descriptions and metadata of the loaded models (loads them if needed).
    func modelDescriptions() async throws -> (encoder: MLModelDescription, decoder: MLModelDescription) {
        let models = try await loadModels()
        return (models.encoder.modelDescription, models.decoder.modelDescription)
    }

    /// URLs of the compiled models (after loading), for size reporting.
    func compiledModelURLs() -> [URL] {
        models?.compiledURLs ?? []
    }

    private func run(photo: SourcePhoto, prompt: ImagePrompt, keepBinaryMask: Bool)
        async throws -> (prediction: MaskPrediction, binaryMask: [UInt8]?, postprocessMilliseconds: Double) {
        let models = try await loadModels()
        let start = ProcessInfo.processInfo.systemUptime
        let width = photo.pixels.width, height = photo.pixels.height

        var encoderMs: Double?
        let embeddings: MLMultiArray
        if let cache, cache.photoID == photo.id {
            embeddings = cache.embeddings
        } else {
            let encodeStart = ProcessInfo.processInfo.systemUptime
            let pixelBuffer = try Self.encoderInput(photo.pixels)
            let input = try MLDictionaryFeatureProvider(dictionary: [
                SAMContract.encoderInput: MLFeatureValue(pixelBuffer: pixelBuffer)
            ])
            let output = try await models.encoder.prediction(from: input)
            guard let value = output.featureValue(for: SAMContract.encoderOutput)?.multiArrayValue,
                  value.shape.map(\.intValue) == SAMContract.embeddingShape else {
                throw MISOError.modelIncompatible("Encoder did not return a 1×256×64×64 image_embeddings array.")
            }
            // Older FP16 exports return FP16 embeddings; the decoder takes FP32.
            embeddings = try Self.float32Contiguous(value)
            cache = CachedEmbedding(photoID: photo.id, embeddings: embeddings)
            encoderMs = (ProcessInfo.processInfo.systemUptime - encodeStart) * 1000
        }

        let decodeStart = ProcessInfo.processInfo.systemUptime
        let slots = SAMContract.promptSlots(prompt, imageWidth: width, imageHeight: height)
        let coords = try MLMultiArray(shape: [1, 2, 2], dataType: .float32)
        let labels = try MLMultiArray(shape: [1, 2], dataType: .float32)
        for (i, v) in slots.coords.enumerated() { coords[i] = NSNumber(value: v) }
        for (i, v) in slots.labels.enumerated() { labels[i] = NSNumber(value: v) }
        let decoderInput = try MLDictionaryFeatureProvider(dictionary: [
            SAMContract.decoderEmbeddings: MLFeatureValue(multiArray: embeddings),
            SAMContract.decoderCoords: MLFeatureValue(multiArray: coords),
            SAMContract.decoderLabels: MLFeatureValue(multiArray: labels)
        ])
        let decoded = try await models.decoder.prediction(from: decoderInput)
        guard let masks = decoded.featureValue(for: SAMContract.decoderMasks)?.multiArrayValue else {
            throw MISOError.modelIncompatible("Decoder did not return masks.")
        }
        let score = decoded.featureValue(for: SAMContract.decoderScore)?.multiArrayValue?[0].floatValue
        let decoderMs = (ProcessInfo.processInfo.systemUptime - decodeStart) * 1000

        let postStart = ProcessInfo.processInfo.systemUptime
        let n = SAMContract.lowResMaskSize
        let lowRes = try Self.readLogits(masks, size: n)
        let crop = SAMContract.resizedShape(width: width, height: height, longSide: SAMContract.promptFrameSize)
        let cropLogits = MaskPostprocessor.upsampleAndCrop(lowRes: lowRes, size: n, frame: SAMContract.promptFrameSize,
                                                           cropWidth: crop.width, cropHeight: crop.height)
        var binary: [UInt8]? = keepBinaryMask ? [UInt8](repeating: 0, count: width * height) : nil
        let rendered: (image: CGImage, coverage: Double)?
        if binary != nil {
            rendered = binary!.withUnsafeMutableBufferPointer { buffer in
                MaskPostprocessor.alphaMask(logits: cropLogits, width: crop.width, height: crop.height,
                                            outputWidth: width, outputHeight: height, binary: buffer.baseAddress)
            }
        } else {
            rendered = MaskPostprocessor.alphaMask(logits: cropLogits, width: crop.width, height: crop.height,
                                                   outputWidth: width, outputHeight: height)
        }
        guard let mask = rendered else {
            throw MISOError.inferenceFailed("The mask image could not be created.")
        }
        let postMs = (ProcessInfo.processInfo.systemUptime - postStart) * 1000
        let total = (ProcessInfo.processInfo.systemUptime - start) * 1000

        let phase = encoderMs == nil ? "cached-embedding mask" : "first mask"
        let footprint = Self.memoryFootprintMB()
        let encoderLog = encoderMs ?? 0
        let scoreLog = score ?? -1
        logger.info("\(phase, privacy: .public): total \(total, format: .fixed(precision: 1)) ms | encoder \(encoderLog, format: .fixed(precision: 1)) ms | decoder \(decoderMs, format: .fixed(precision: 1)) ms | postprocess \(postMs, format: .fixed(precision: 1)) ms | image \(width)x\(height) | coverage \(mask.coverage, format: .fixed(precision: 3)) | predicted IoU \(scoreLog, format: .fixed(precision: 3)) | footprint \(footprint, format: .fixed(precision: 0)) MB")
        let prediction = MaskPrediction(alphaMask: mask.image, label: "EfficientViT-SAM \(variant?.title ?? "")",
                                        cacheHit: encoderMs == nil, milliseconds: total,
                                        encoderMilliseconds: encoderMs, decoderMilliseconds: decoderMs,
                                        predictedIoU: score.map { Double($0) })
        return (prediction, binary, postMs)
    }

    // MARK: - Model loading

    private func loadModels() async throws -> Models {
        if let models { return models }
        guard let variant else { throw MISOError.missingModels }
        let encoderFile = try await ModelCompiler.compiledModel(for: variant.encoderPackage, variantID: variant.id)
        let decoderFile = try await ModelCompiler.compiledModel(for: variant.decoderPackage, variantID: variant.id)
        let compileMs: Double? = encoderFile.compileMs == nil && decoderFile.compileMs == nil
            ? nil : (encoderFile.compileMs ?? 0) + (decoderFile.compileMs ?? 0)
        let start = ProcessInfo.processInfo.systemUptime
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        let encoder = try await MLModel.load(contentsOf: encoderFile.url, configuration: configuration)
        let decoder = try await MLModel.load(contentsOf: decoderFile.url, configuration: configuration)
        try Self.validate(encoder: encoder, decoder: decoder)
        let elapsed = (ProcessInfo.processInfo.systemUptime - start) * 1000
        let compileLog = compileMs ?? 0
        logger.info("\(variant.id, privacy: .public): compiled in \(compileLog, format: .fixed(precision: 1)) ms, loaded in \(elapsed, format: .fixed(precision: 1)) ms (not counted in mask timings)")
        let loaded = Models(encoder: encoder, decoder: decoder, compiledURLs: [encoderFile.url, decoderFile.url])
        lastLoad = LoadTiming(compileMs: compileMs, loadMs: elapsed)
        models = loaded
        return loaded
    }

    /// Fail clearly if the bundled packages were not produced by convert_coreml.py.
    private static func validate(encoder: MLModel, decoder: MLModel) throws {
        let size = SAMContract.encoderInputSize
        guard let image = encoder.modelDescription.inputDescriptionsByName[SAMContract.encoderInput]?
                .imageConstraint,
              image.pixelsWide == size, image.pixelsHigh == size else {
            throw MISOError.modelIncompatible("Encoder needs a \(size)×\(size) image input named “image”.")
        }
        let inputs = decoder.modelDescription.inputDescriptionsByName
        let expected: [(String, [Int])] = [
            (SAMContract.decoderEmbeddings, SAMContract.embeddingShape),
            (SAMContract.decoderCoords, [1, 2, 2]),
            (SAMContract.decoderLabels, [1, 2])
        ]
        for (name, shape) in expected {
            guard let actual = inputs[name]?.multiArrayConstraint?.shape.map(\.intValue), actual == shape else {
                throw MISOError.modelIncompatible("Decoder input “\(name)” must have shape \(shape).")
            }
        }
        guard decoder.modelDescription.outputDescriptionsByName[SAMContract.decoderMasks] != nil else {
            throw MISOError.modelIncompatible("Decoder has no “masks” output.")
        }
    }

    // MARK: - Pre/post-processing

    /// Long side -> 512, top-left on a 512×512 canvas filled with the mean colour.
    /// Normalisation happens inside the model, so pixels stay 0-255 RGB.
    static func encoderInput(_ image: CGImage) throws -> CVPixelBuffer {
        let size = SAMContract.encoderInputSize
        var created: CVPixelBuffer?
        let attributes: [CFString: Any] = [kCVPixelBufferCGImageCompatibilityKey: true,
                                           kCVPixelBufferCGBitmapContextCompatibilityKey: true]
        guard CVPixelBufferCreate(kCFAllocatorDefault, size, size, kCVPixelFormatType_32BGRA,
                                  attributes as CFDictionary, &created) == kCVReturnSuccess,
              let buffer = created else { throw MISOError.inferenceFailed("Could not allocate the encoder input.") }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let context = CGContext(
            data: CVPixelBufferGetBaseAddress(buffer), width: size, height: size, bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer), space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
        ) else { throw MISOError.inferenceFailed("Could not draw the encoder input.") }
        let pad = SAMContract.padColor
        context.setFillColor(red: CGFloat(pad.r) / 255, green: CGFloat(pad.g) / 255,
                             blue: CGFloat(pad.b) / 255, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: size, height: size))
        context.interpolationQuality = .high
        let resized = SAMContract.resizedShape(width: image.width, height: image.height, longSide: size)
        // Core Graphics has a bottom-left origin; this places the photo at the top-left.
        context.draw(image, in: CGRect(x: 0, y: size - resized.height, width: resized.width, height: resized.height))
        return buffer
    }

    /// Reads a 1×1×n×n logits array, respecting strides (Neural Engine outputs may be padded).
    /// A contiguous Float32 copy of `array` (returned unchanged if it already is one).
    static func float32Contiguous(_ array: MLMultiArray) throws -> MLMultiArray {
        let shape = array.shape.map(\.intValue)
        var expected = 1
        let contiguous = zip(shape, array.strides.map(\.intValue)).reversed().allSatisfy { dim, stride in
            defer { expected *= dim }
            return dim == 1 || stride == expected
        }
        if array.dataType == .float32 && contiguous { return array }
        let out = try MLMultiArray(shape: array.shape, dataType: .float32)
        let dst = out.dataPointer.assumingMemoryBound(to: Float.self)
        let strides = array.strides.map(\.intValue)
        let count = shape.reduce(1, *)
        func copy<T>(_ type: T.Type, _ convert: (T) -> Float) {
            let src = array.dataPointer.assumingMemoryBound(to: T.self)
            for linear in 0..<count {
                var rest = linear, offset = 0
                for axis in stride(from: shape.count - 1, through: 0, by: -1) {
                    offset += (rest % shape[axis]) * strides[axis]
                    rest /= shape[axis]
                }
                dst[linear] = convert(src[offset])
            }
        }
        switch array.dataType {
        case .float32: copy(Float.self) { $0 }
        case .double: copy(Double.self) { Float($0) }
        #if arch(arm64)
        case .float16: copy(Float16.self) { Float($0) }
        #endif
        default: throw MISOError.modelIncompatible("Unsupported embedding data type.")
        }
        return out
    }

    static func readLogits(_ array: MLMultiArray, size n: Int) throws -> [Float] {
        let shape = array.shape.map(\.intValue)
        guard shape.count == 4, shape[2] == n, shape[3] == n else {
            throw MISOError.modelIncompatible("Decoder masks must be 1×1×\(n)×\(n); got \(shape).")
        }
        let rowStride = array.strides[2].intValue, colStride = array.strides[3].intValue
        var out = [Float](repeating: 0, count: n * n)
        func copy<T>(_ type: T.Type, _ convert: (T) -> Float) {
            let src = array.dataPointer.assumingMemoryBound(to: T.self)
            for y in 0..<n { for x in 0..<n { out[y * n + x] = convert(src[y * rowStride + x * colStride]) } }
        }
        switch array.dataType {
        case .float32: copy(Float.self) { $0 }
        case .double: copy(Double.self) { Float($0) }
        #if arch(arm64)
        case .float16: copy(Float16.self) { Float($0) }
        #endif
        default: throw MISOError.modelIncompatible("Unsupported mask data type.")
        }
        return out
    }

    /// Physical memory footprint, the number Xcode's memory gauge reports.
    static func memoryFootprintMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? Double(info.phys_footprint) / 1_048_576 : -1
    }

    /// Current and lifetime-peak physical footprint in MiB (the peak is since process launch).
    static func memoryFootprint() -> (current: Double, peak: Double)? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return nil }
        return (Double(info.phys_footprint) / 1_048_576, Double(info.ledger_phys_footprint_peak) / 1_048_576)
    }
}
