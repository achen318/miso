import CoreML
import CryptoKit
import Foundation

/// One exported model, i.e. one folder of `model-ios/exports/` bundled as `exports/`:
/// ImageEncoder.mlpackage + MaskDecoder.mlpackage + model_config.json (convert_coreml.py).
struct ModelVariant: Identifiable, Hashable, Sendable {
    /// Folder name, e.g. "efficientvit-sam-l0-int8". Stable across launches.
    let id: String
    let folder: URL
    /// "efficientvit-sam-l0"
    let model: String
    /// Short variant name: "fp32", "fp16", "int8", "int4mixed", ...
    let variant: String
    /// Compute precision the packages were converted with ("fp32" / "fp16").
    let computePrecision: String
    /// How the weights are stored: "fp32", "fp16" or "int4/int8".
    let weights: String

    var encoderPackage: URL { folder.appendingPathComponent("ImageEncoder.mlpackage", isDirectory: true) }
    var decoderPackage: URL { folder.appendingPathComponent("MaskDecoder.mlpackage", isDirectory: true) }

    /// "L0" from "efficientvit-sam-l0".
    var modelShortName: String {
        (model.components(separatedBy: "-").last ?? model).uppercased()
    }

    /// "L0 · INT8"
    var title: String {
        let names = ["fp32": "FP32", "fp16": "FP16", "int8": "INT8", "int4mixed": "INT4 mixed",
                     "int8-fp32": "INT8 · FP32 compute", "int4mixed-fp32": "INT4 mixed · FP32 compute"]
        return "\(modelShortName) · \(names[variant] ?? variant.uppercased())"
    }

    /// "int8 weights · fp16 compute"
    var detail: String {
        weights == computePrecision ? "\(weights) weights and compute" : "\(weights) weights · \(computePrecision) compute"
    }

    /// Chips to run on by default. FP16-compute models give wrong masks on the Neural Engine
    /// (diagnose_fp16.py: the encoder's error grows from stage 3 on, embedding error 147% vs 3% on
    /// the GPU), so they run on the GPU, which still computes in FP16. FP32 models never use the
    /// Neural Engine anyway (it is FP16 only).
    var preferredComputeUnits: MLComputeUnits { computePrecision == "fp16" ? .cpuAndGPU : .all }

    /// Default benchmark run name, e.g. "l0_int8".
    var runTag: String { "\(modelShortName.lowercased())_\(variant.replacingOccurrences(of: "-", with: "_"))" }

    fileprivate var sortKey: (Int, String) {
        let order = ["fp32", "fp16", "int8", "int4mixed", "int8-fp32", "int4mixed-fp32"]
        return (order.firstIndex(of: variant) ?? order.count, id)
    }
}

enum ModelCatalog {
    /// Name of the bundled folder reference (model-ios/exports).
    static let folderName = "exports"
    private static let selectionKey = "selectedModelVariant"

    /// Every complete export in the bundle, FP32 first.
    static func variants(in bundle: Bundle = .main) -> [ModelVariant] {
        guard let root = bundle.url(forResource: folderName, withExtension: nil),
              let folders = try? FileManager.default.contentsOfDirectory(
                at: root, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles]) else {
            return []
        }
        return folders.compactMap(variant(at:)).sorted { $0.sortKey < $1.sortKey }
    }

    static func variant(at folder: URL) -> ModelVariant? {
        let fm = FileManager.default
        let config = folder.appendingPathComponent("model_config.json")
        guard fm.fileExists(atPath: folder.appendingPathComponent("ImageEncoder.mlpackage").path),
              fm.fileExists(atPath: folder.appendingPathComponent("MaskDecoder.mlpackage").path),
              let data = try? Data(contentsOf: config),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = json["model"] as? String else { return nil }
        let precision = json["precision"] as? String ?? "fp32"
        let id = folder.lastPathComponent
        // Exports made before the variant field existed are named <model>-<precision>.
        let variant = json["variant"] as? String
            ?? (id.hasPrefix(model + "-") ? String(id.dropFirst(model.count + 1)) : precision)
        return ModelVariant(id: id, folder: folder, model: model, variant: variant,
                            computePrecision: precision, weights: json["weights"] as? String ?? precision)
    }

    /// The last variant picked in the app (or FP32 / the first one available).
    static func savedSelection(in variants: [ModelVariant]) -> ModelVariant? {
        let saved = UserDefaults.standard.string(forKey: selectionKey)
        return variants.first { $0.id == saved } ?? variants.first
    }

    static func saveSelection(_ variant: ModelVariant) {
        UserDefaults.standard.set(variant.id, forKey: selectionKey)
    }
}

/// Which chips Core ML may use for segmenting (MLModelConfiguration.computeUnits). The CPU is
/// always allowed as a fallback; Core ML places each layer itself within the allowed set.
enum ComputeChoice: String, CaseIterable, Identifiable, Sendable {
    /// The model's preferred chips: CPU + GPU for FP16-compute models, All otherwise.
    case auto, all, cpuAndNeuralEngine, cpuAndGPU, cpuOnly

    var id: String { rawValue }

    var label: String {
        switch self {
        case .auto: return "Auto"
        case .all: return "All (Core ML picks)"
        case .cpuAndNeuralEngine: return "CPU + Neural Engine"
        case .cpuAndGPU: return "CPU + GPU"
        case .cpuOnly: return "CPU only"
        }
    }

    func units(for variant: ModelVariant?) -> MLComputeUnits {
        switch self {
        case .auto: return variant?.preferredComputeUnits ?? .all
        case .all: return .all
        case .cpuAndNeuralEngine: return .cpuAndNeuralEngine
        case .cpuAndGPU: return .cpuAndGPU
        case .cpuOnly: return .cpuOnly
        }
    }

    /// Short name of the chips actually used, e.g. "GPU" for Auto on an FP16 model.
    static func shortName(_ units: MLComputeUnits) -> String {
        switch units {
        case .all: return "ALL"
        case .cpuAndNeuralEngine: return "NE"
        case .cpuAndGPU: return "GPU"
        case .cpuOnly: return "CPU"
        @unknown default: return "?"
        }
    }

    private static let key = "MISO.computeChoice"
    static var saved: ComputeChoice {
        UserDefaults.standard.string(forKey: key).flatMap(ComputeChoice.init(rawValue:)) ?? .auto
    }
    func save() { UserDefaults.standard.set(rawValue, forKey: Self.key) }
}

/// Compiles bundled .mlpackage files on device once and keeps the .mlmodelc in
/// Application Support. The cache key is a hash of the package manifest (which gets
/// new identifiers on every export) and its size, so a re-exported model is recompiled.
enum ModelCompiler {
    static func compiledModel(for package: URL, variantID: String) async throws -> (url: URL, compileMs: Double?) {
        let name = package.deletingPathExtension().lastPathComponent
        let folder = try cacheRoot().appendingPathComponent(variantID, isDirectory: true)
        let destination = folder.appendingPathComponent("\(name)-\(try fingerprint(package)).mlmodelc", isDirectory: true)
        let fm = FileManager.default
        if fm.fileExists(atPath: destination.path) { return (destination, nil) }

        let start = ProcessInfo.processInfo.systemUptime
        let compiled = try await MLModel.compileModel(at: package)
        let elapsed = (ProcessInfo.processInfo.systemUptime - start) * 1000
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        // Drop older compilations of this package.
        for old in (try? fm.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        where old.lastPathComponent.hasPrefix(name + "-") {
            try? fm.removeItem(at: old)
        }
        do {
            try fm.moveItem(at: compiled, to: destination)
        } catch {
            // Fine if another load compiled it at the same time.
            guard fm.fileExists(atPath: destination.path) else { throw error }
        }
        return (destination, elapsed)
    }

    private static func cacheRoot() throws -> URL {
        var root = try FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask,
                                               appropriateFor: nil, create: true)
            .appendingPathComponent("CompiledModels", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? root.setResourceValues(values)
        return root
    }

    private static func fingerprint(_ package: URL) throws -> String {
        var hasher = SHA256()
        hasher.update(data: try Data(contentsOf: package.appendingPathComponent("Manifest.json")))
        var bytes = 0
        if let files = FileManager.default.enumerator(at: package, includingPropertiesForKeys: [.fileSizeKey]) {
            for case let file as URL in files {
                bytes += (try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            }
        }
        hasher.update(data: Data(String(bytes).utf8))
        return hasher.finalize().prefix(8).map { String(format: "%02x", $0) }.joined()
    }
}
