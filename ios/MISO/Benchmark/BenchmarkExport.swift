import Foundation

/// Writes a run in the GPU benchmark's format (benchmarks/benchmark_efficientvit_sam_model.py):
///   summary.json      same keys as the GPU summary, plus iPhone-only fields
///   per_object.json   same fields as the GPU per_object.json, plus predicted_iou
///   masks/*.png       one mask per object, named <image_id>_<ann_id>.png (255 = object);
///                     model-ios/benchmark/iphone_results.py turns these into masks.npz
///   timings.json      every raw timing in milliseconds
///   results_row.md    a Markdown table row for the report
/// and zips the folder for the share sheet.
enum BenchmarkExport {
    static func summary(_ r: BenchmarkReport) -> [String: Any] {
        let iso = ISO8601DateFormatter()
        let accuracy = r.accuracy
        var accuracyJSON: [String: Any] = [:]
        for name in BenchmarkMetrics.groupNames { accuracyJSON[name] = accuracy[name]?.json }

        var agreementJSON: Any = NSNull()
        if let a = r.agreement {
            agreementJSON = [
                "reference": jsonValue(r.referenceFolder.map { "\($0)/masks.npz" }),
                "reference_tag": jsonValue(r.referenceTag),
                "n": a.n, "unmatched": a.unmatched,
                "mean_iou": jsonValue(a.meanIoU), "median_iou": jsonValue(a.medianIoU),
                "min_iou": jsonValue(a.minIoU), "frac_ge_0.99": jsonValue(a.fractionAtLeast99)
            ] as [String: Any]
        }
        let t = r.timings
        let c = r.conditions
        return [
            "run": [
                "tag": r.tag, "model": r.model, "precision": r.precision,
                "precision_source": r.precisionSource,
                "variant": jsonValue(r.exportFolder),
                "compute_precision": jsonValue(r.computePrecision), "weights": jsonValue(r.weights),
                "device": "iphone-coreml-\(r.computeUnits)", "hardware": r.hardware, "host": "iPhone",
                "os": "iOS \(r.osVersion)", "torch": NSNull(), "cuda": NSNull(),
                "coreml_compute_units": r.computeUnits,
                "build": c.debugBuild ? "debug" : "release",
                "time": iso.string(from: r.startedAt), "finished": iso.string(from: r.finishedAt),
                "command": "MISO app > Run benchmark"
            ] as [String: Any],
            "config": [
                "manifest": r.manifest,
                "manifest_meta": [
                    "version": r.manifestMeta.version, "seed": r.manifestMeta.seed,
                    "num_images": r.manifestMeta.numImages, "max_objects": r.manifestMeta.maxObjects,
                    "annotation_sha256": r.manifestMeta.annotationSHA256
                ] as [String: Any],
                "image_root": "model-ios/benchmark/testset/images",
                "annotation_json_file": NSNull(),
                "checkpoint": "Core ML: \(r.exportFolder ?? "bundled") ImageEncoder + MaskDecoder (compiled on device)",
                "efficientvit_root": NSNull(),
                "warmup": r.settings.warmup, "repeats": r.settings.repeats,
                "cached_repeats": r.settings.cachedRepeats
            ] as [String: Any],
            "counts": [
                "images": r.counts.images, "objects": r.objects.count,
                "point": accuracy["point"]?.n ?? 0, "box": accuracy["box"]?.n ?? 0
            ] as [String: Any],
            "accuracy": accuracyJSON,
            "agreement": agreementJSON,
            "latency_ms": [
                "initial": r.initial.json,
                "initial_set_image": r.initialSetImage.json,
                "cached": r.cached.json,
                "stages": [
                    "encoder_with_preprocess": BenchmarkMetrics.Stats(t.encoder).json,
                    "decoder": BenchmarkMetrics.Stats(t.decoder).json,
                    "postprocess": BenchmarkMetrics.Stats(t.postprocess).json,
                    "overlay": BenchmarkMetrics.Stats(t.overlay).json
                ] as [String: Any],
                "model_load": jsonValue(r.modelLoadMs),
                "model_compile": jsonValue(r.modelCompileMs)
            ] as [String: Any],
            "size": [
                "params_M": NSNull(), "fp32_weights_MiB": NSNull(),
                "weight_bits": NSNull(), "estimated_MiB": NSNull(),
                "checkpoint_file_MiB": NSNull(), "checkpoint_sha256": NSNull(),
                "coreml_compiled_MiB": r.coreMLSizeMiB,
                "coreml_models_MiB": r.modelSizesMiB
            ] as [String: Any],
            "memory": [
                "cuda_peak_allocated_MiB": NSNull(),
                "ios_footprint_before_load_MiB": jsonValue(r.memory.beforeLoadMiB),
                "ios_footprint_after_load_MiB": jsonValue(r.memory.afterLoadMiB),
                "ios_footprint_sampled_max_MiB": jsonValue(r.memory.sampledMaxMiB),
                "ios_footprint_process_peak_MiB": jsonValue(r.memory.processPeakMiB)
            ] as [String: Any],
            "conditions": [
                "thermal_start": thermalName(c.thermalStart), "thermal_end": thermalName(c.thermalEnd),
                "thermal_worst": thermalName(c.thermalWorst),
                "low_power_mode_start": c.lowPowerStart, "low_power_mode_end": c.lowPowerEnd
            ] as [String: Any]
        ]
    }

    static func timings(_ r: BenchmarkReport) -> [String: Any] {
        let t = r.timings
        return ["initial": t.initial, "initial_set_image": t.initialSetImage, "cached": t.cached,
                "encoder_with_preprocess": t.encoder, "decoder": t.decoder,
                "postprocess": t.postprocess, "overlay": t.overlay]
    }

    static let tableHeader = "| Run | Device | Precision | Compute | mIoU all | Point | Box | Agree mean | Agree min | Agree ≥99% | Initial (ms) | Set image (ms) | Cached (ms) | Core ML (MiB) | Peak mem (MiB) |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"

    static func tableRow(_ r: BenchmarkReport) -> String {
        let a = r.accuracy, g = r.agreement
        func pct(_ v: Double?) -> String { v.map { String(format: "%.2f", $0 * 100) } ?? "–" }
        func ms(_ v: Double?) -> String { v.map { String(format: "%.2f", $0) } ?? "–" }
        let peak = r.memory.sampledMaxMiB.map { String(format: "%.1f", $0) } ?? "–"
        return "| \(r.tag) | \(r.hardware) | \(r.precision) | \(r.computeUnits) | \(pct(a["all"]?.miou)) | "
            + "\(pct(a["point"]?.miou)) | \(pct(a["box"]?.miou)) | \(pct(g?.meanIoU)) | \(pct(g?.minIoU)) | "
            + "\(pct(g?.fractionAtLeast99)) | \(ms(r.initial.median)) | \(ms(r.initialSetImage.median)) | "
            + "\(ms(r.cached.median)) | \(String(format: "%.1f", r.coreMLSizeMiB)) | \(peak) |"
    }

    /// Plain-text summary for Copy, laid out like the GPU script's printed summary.
    static func text(_ r: BenchmarkReport) -> String {
        let a = r.accuracy
        func pct(_ v: Double?) -> String { v.map { String(format: "%.2f", $0 * 100) } ?? "n/a" }
        func lat(_ s: BenchmarkMetrics.Stats) -> String {
            guard let median = s.median, let p95 = s.p95 else { return "n/a" }
            return String(format: "%.2f ms (p95 %.2f ms, n=%d)", median, p95, s.n)
        }
        var lines = [
            "EfficientViT-SAM benchmark — \(r.runName)",
            "Device: \(r.hardware), iOS \(r.osVersion), compute units \(r.computeUnits), \(r.conditions.debugBuild ? "DEBUG build" : "release build")",
            "Model: \(r.model) \(r.precision) (\(r.precisionSource))\(r.weights.map { ", \($0) weights" } ?? "")\(r.computePrecision.map { ", \($0) compute" } ?? ""), Core ML \(String(format: "%.1f", r.coreMLSizeMiB)) MiB",
            "Images / objects: \(r.counts.images) / \(r.objects.count)",
            "",
            "Accuracy (mean IoU, %)"
        ]
        for name in BenchmarkMetrics.groupNames {
            lines.append("  \(name.padding(toLength: 8, withPad: " ", startingAt: 0))\(pct(a[name]?.miou))  (n=\(a[name]?.n ?? 0))")
        }
        if let g = r.agreement {
            lines += ["", "Agreement vs \(r.referenceTag ?? "reference") (IoU, %)",
                      "  mean \(pct(g.meanIoU))  min \(pct(g.minIoU))  ≥99%: \(pct(g.fractionAtLeast99))  (n=\(g.n), unmatched \(g.unmatched))"]
        }
        lines += ["", "Latency (median)",
                  "  initial          \(lat(r.initial))",
                  "    set_image part \(lat(r.initialSetImage))",
                  "  cached           \(lat(r.cached))",
                  "  decoder          \(lat(.init(r.timings.decoder)))",
                  "  postprocess      \(lat(.init(r.timings.postprocess)))",
                  "  overlay          \(lat(.init(r.timings.overlay)))",
                  "  model load       \(r.modelLoadMs.map { String(format: "%.0f ms", $0) } ?? "already loaded")",
                  "", "Memory (iOS footprint, MiB)",
                  "  before load \(mib(r.memory.beforeLoadMiB))  after load \(mib(r.memory.afterLoadMiB))  max during run \(mib(r.memory.sampledMaxMiB))  process peak \(mib(r.memory.processPeakMiB))",
                  "", "Thermal: \(thermalName(r.conditions.thermalStart)) → \(thermalName(r.conditions.thermalEnd)) (worst \(thermalName(r.conditions.thermalWorst))), Low Power Mode \(r.conditions.lowPowerStart || r.conditions.lowPowerEnd ? "ON" : "off")"]
        return lines.joined(separator: "\n")
    }

    /// Writes the JSON and Markdown next to the masks and returns a zip of the folder.
    static func export(_ r: BenchmarkReport) throws -> URL {
        let fm = FileManager.default
        let folder = r.outputFolder
        func write(_ object: Any, _ name: String) throws {
            let data = try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
            try data.write(to: folder.appendingPathComponent(name))
        }
        try write(summary(r), "summary.json")
        try write(r.objects.map(\.json), "per_object.json")
        try write(timings(r), "timings.json")
        try (tableHeader + "\n" + tableRow(r) + "\n").write(to: folder.appendingPathComponent("results_row.md"),
                                                            atomically: true, encoding: .utf8)
        try text(r).write(to: folder.appendingPathComponent("summary.txt"), atomically: true, encoding: .utf8)

        // Name the folder inside the zip after the run.
        let staging = fm.temporaryDirectory.appendingPathComponent("MISO-export-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: staging, withIntermediateDirectories: true)
        let named = staging.appendingPathComponent(r.runName, isDirectory: true)
        try fm.copyItem(at: folder, to: named)

        var zipped: URL?
        var coordinationError: NSError?
        var copyError: Error?
        NSFileCoordinator().coordinate(readingItemAt: named, options: .forUploading, error: &coordinationError) { zip in
            let destination = staging.appendingPathComponent("\(r.runName).zip")
            do {
                try fm.copyItem(at: zip, to: destination)
                zipped = destination
            } catch {
                copyError = error
            }
        }
        if let error = coordinationError ?? copyError { throw error }
        guard let zipped else { throw MISOError.inferenceFailed("Could not create the results zip.") }
        return zipped
    }

    static func thermalName(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    private static func mib(_ v: Double?) -> String { v.map { String(format: "%.0f", $0) } ?? "n/a" }
}
