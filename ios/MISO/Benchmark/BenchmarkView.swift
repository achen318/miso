import CoreML
import SwiftUI

/// Runs the team's COCO benchmark on this iPhone and shows the results.
struct BenchmarkView: View {
    @StateObject private var model: BenchmarkModel
    @Environment(\.dismiss) private var dismiss
    @State private var copied = false

    init(initialVariant: ModelVariant?) {
        _model = StateObject(wrappedValue: BenchmarkModel(initialVariant: initialVariant))
    }

    private struct UnitChoice: Identifiable {
        let units: MLComputeUnits
        let label: String
        var id: String { label }
    }

    private let unitChoices = [
        UnitChoice(units: .all, label: "All"), UnitChoice(units: .cpuAndNeuralEngine, label: "CPU + NE"),
        UnitChoice(units: .cpuAndGPU, label: "CPU + GPU"), UnitChoice(units: .cpuOnly, label: "CPU")
    ]

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    setupCard
                    if model.isRunning || model.progress != nil && model.report == nil {
                        progressCard
                    }
                    if let error = model.runError {
                        Label(error, systemImage: "exclamationmark.triangle")
                            .font(.footnote)
                            .accessibilityIdentifier("benchmarkError")
                    }
                    if let report = model.report {
                        BenchmarkResultsView(report: report)
                        exportCard
                    }
                }
                .padding()
            }
            .foregroundStyle(MISOTheme.text)
            .background(MISOTheme.background.ignoresSafeArea())
            .navigationTitle("Benchmark")
            .navigationBarTitleDisplayMode(.inline)
            .toolbarBackground(MISOTheme.background, for: .navigationBar)
            .toolbarBackground(.visible, for: .navigationBar)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                        .disabled(model.isRunning)
                }
            }
        }
        .interactiveDismissDisabled(model.isRunning)
    }

    // MARK: - Setup

    private var setupCard: some View {
        Card {
            if let testSet = model.testSet {
                Text("COCO val2017 test set").font(.headline)
                Text("\(testSet.counts.images) images · \(testSet.counts.objects) objects (\(testSet.counts.point) point, \(testSet.counts.box) box) · seed \(testSet.manifestMeta.seed)")
                    .font(.footnote)
                    .foregroundStyle(MISOTheme.secondaryText)
                if let reference = testSet.reference {
                    Text("Agreement reference: \(reference.tag) (\(reference.hardware), \(reference.precision))")
                        .font(.footnote)
                        .foregroundStyle(MISOTheme.secondaryText)
                }
                Text("Protocol: \(testSet.settings.warmup) warm-up rounds, \(testSet.settings.repeats) initial runs per image, \(testSet.settings.cachedRepeats) cached runs per object.")
                    .font(.footnote)
                    .foregroundStyle(MISOTheme.secondaryText)

                Picker("Model", selection: Binding(
                    get: { model.variant?.id ?? "" },
                    set: { id in model.variant = model.variants.first { $0.id == id } }
                )) {
                    ForEach(model.variants) { variant in
                        Text("\(variant.title) · \(variant.detail)").tag(variant.id)
                    }
                }
                .pickerStyle(.menu)
                .disabled(model.isRunning || model.variants.isEmpty)
                .accessibilityIdentifier("benchmarkModel")

                Picker("Compute units", selection: $model.computeUnits) {
                    ForEach(unitChoices) { choice in
                        Text(choice.label).tag(choice.units)
                    }
                }
                .pickerStyle(.segmented)
                .background(MISOTheme.photoPadding, in: RoundedRectangle(cornerRadius: 8))
                .disabled(model.isRunning)
                .accessibilityIdentifier("benchmarkComputeUnits")

                TextField("Run name (default: \(model.variant?.runTag ?? "l0_<variant>"))", text: $model.tag)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .textFieldStyle(.roundedBorder)
                    .disabled(model.isRunning)
                    .accessibilityIdentifier("benchmarkTag")

                if model.isDebugBuild {
                    Label("Debug build: latency will be slower than a Release build. Use Product › Scheme › Edit Scheme › Run › Release for reportable numbers.",
                          systemImage: "exclamationmark.triangle")
                        .font(.caption)
                }
                if !model.modelsAvailable {
                    Label(MISOError.missingModels.localizedDescription, systemImage: "exclamationmark.triangle")
                        .font(.caption)
                }
                Text("For clean memory numbers, run this right after opening MISO, before segmenting a photo. Keep the phone plugged in and cool, with Low Power Mode off.")
                    .font(.caption)
                    .foregroundStyle(MISOTheme.secondaryText)

                HStack {
                    Button {
                        model.start()
                    } label: {
                        Label(model.report == nil ? "Run benchmark" : "Run again", systemImage: "play.fill")
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(model.isRunning || !model.modelsAvailable)
                    .accessibilityIdentifier("runBenchmark")
                    if model.isRunning {
                        Button("Cancel", role: .cancel, action: model.cancel)
                            .buttonStyle(.bordered)
                            .accessibilityIdentifier("cancelBenchmark")
                    }
                }
            } else if let error = model.loadError {
                Label(error, systemImage: "exclamationmark.triangle")
                    .font(.footnote)
                    .accessibilityIdentifier("benchmarkLoadError")
            } else {
                ProgressView("Loading test set…")
            }
        }
    }

    private var progressCard: some View {
        Card {
            if let progress = model.progress {
                ProgressView(value: Double(progress.completedImages), total: Double(max(progress.totalImages, 1))) {
                    Text(progress.phase).font(.subheadline)
                }
                Text("Thermal state: \(BenchmarkExport.thermalName(progress.thermalState))")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(progress.thermalState.rawValue >= ProcessInfo.ThermalState.serious.rawValue
                                     ? Color.red : MISOTheme.secondaryText)
            } else {
                ProgressView("Starting…")
            }
        }
        .accessibilityIdentifier("benchmarkProgress")
    }

    // MARK: - Export

    private var exportCard: some View {
        Card {
            Text("Save or export").font(.headline)
            Text("Exports summary.json, per_object.json, the masks, raw timings and a Markdown table row as a zip, in the GPU benchmark's format.")
                .font(.caption)
                .foregroundStyle(MISOTheme.secondaryText)
            HStack(spacing: 12) {
                if let url = model.exportURL {
                    ShareLink(item: url) {
                        Label("Save / Export", systemImage: "square.and.arrow.up")
                    }
                    .buttonStyle(.borderedProminent)
                    .accessibilityIdentifier("exportBenchmark")
                } else {
                    Button {
                        Task { await model.prepareExport() }
                    } label: {
                        Label(model.isExporting ? "Preparing…" : "Prepare export", systemImage: "doc.zipper")
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(model.isExporting)
                    .accessibilityIdentifier("prepareBenchmarkExport")
                }
                Button {
                    model.copySummary()
                    copied = true
                } label: {
                    Label(copied ? "Copied" : "Copy summary", systemImage: "doc.on.doc")
                }
                .buttonStyle(.bordered)
                .accessibilityIdentifier("copyBenchmarkSummary")
            }
            if let error = model.exportError {
                Label(error, systemImage: "exclamationmark.triangle").font(.caption)
            }
        }
        .task(id: model.report?.outputFolder) {
            copied = false
            await model.prepareExport()
        }
    }
}

/// The run's results, grouped like the GPU script's printed summary.
struct BenchmarkResultsView: View {
    let report: BenchmarkReport

    var body: some View {
        let accuracy = report.accuracy
        VStack(alignment: .leading, spacing: 16) {
            warnings
            Card {
                Text("Run").font(.headline)
                row("Name", report.runName)
                row("Device", "\(report.hardware) · iOS \(report.osVersion)")
                row("Model", "\(report.model) · \(report.precision)")
                if let weights = report.weights, let compute = report.computePrecision {
                    row("Weights / compute", "\(weights) / \(compute)")
                }
                row("Compute units", report.computeUnits)
                row("Images / objects", "\(report.counts.images) / \(report.objects.count)")
            }
            Card {
                Text("Accuracy · mean IoU vs COCO (%)").font(.headline)
                if report.referenceAccuracy != nil {
                    HStack {
                        Spacer()
                        Text("iPhone").frame(width: 70, alignment: .trailing)
                        Text(report.referenceTag.map { "GPU (\($0.components(separatedBy: "_").prefix(2).joined(separator: " ")))" } ?? "GPU")
                            .frame(width: 110, alignment: .trailing)
                    }
                    .font(.caption)
                    .foregroundStyle(MISOTheme.secondaryText)
                }
                ForEach(BenchmarkMetrics.groupNames, id: \.self) { name in
                    HStack {
                        Text(name.capitalized)
                        Text("n=\(accuracy[name]?.n ?? 0)").font(.caption).foregroundStyle(MISOTheme.secondaryText)
                        Spacer()
                        Text(pct(accuracy[name]?.miou)).frame(width: 70, alignment: .trailing)
                        if let reference = report.referenceAccuracy {
                            Text(pct(reference[name]?.miou))
                                .foregroundStyle(MISOTheme.secondaryText)
                                .frame(width: 110, alignment: .trailing)
                        }
                    }
                    .font(.subheadline.monospacedDigit())
                }
            }
            if let agreement = report.agreement {
                Card {
                    Text("Agreement with \(report.referenceTag ?? "reference") (IoU %)").font(.headline)
                    row("Mean", pct(agreement.meanIoU))
                    row("Median", pct(agreement.medianIoU))
                    row("Min", pct(agreement.minIoU))
                    row("Objects ≥ 99%", "\(pct(agreement.fractionAtLeast99))  (n=\(agreement.n))")
                }
            }
            Card {
                Text("Latency · median (p95)").font(.headline)
                row("Initial (first mask)", stats(report.initial))
                row("  set_image part", stats(report.initialSetImage))
                row("Cached prompt", stats(report.cached))
                row("Decoder", stats(.init(report.timings.decoder)))
                row("Postprocess", stats(.init(report.timings.postprocess)))
                row("Overlay", stats(.init(report.timings.overlay)))
                row("Model load", report.modelLoadMs.map { String(format: "%.0f ms", $0) } ?? "already loaded")
                row("On-device compile", report.modelCompileMs.map { String(format: "%.0f ms (first use)", $0) } ?? "cached")
            }
            Card {
                Text("Size & memory").font(.headline)
                row("Core ML models", String(format: "%.1f MiB", report.coreMLSizeMiB))
                row("Footprint before load", mib(report.memory.beforeLoadMiB))
                row("Footprint after load", mib(report.memory.afterLoadMiB))
                row("Max during run", mib(report.memory.sampledMaxMiB))
                row("Process peak (since launch)", mib(report.memory.processPeakMiB))
            }
            Card {
                Text("Conditions").font(.headline)
                row("Thermal", "\(BenchmarkExport.thermalName(report.conditions.thermalStart)) → \(BenchmarkExport.thermalName(report.conditions.thermalEnd)) (worst \(BenchmarkExport.thermalName(report.conditions.thermalWorst)))")
                row("Low Power Mode", report.conditions.lowPowerStart || report.conditions.lowPowerEnd ? "on" : "off")
                row("Build", report.conditions.debugBuild ? "Debug" : "Release")
                row("Duration", String(format: "%.0f s", report.finishedAt.timeIntervalSince(report.startedAt)))
            }
        }
        .accessibilityIdentifier("benchmarkResults")
    }

    @ViewBuilder
    private var warnings: some View {
        let c = report.conditions
        let messages = [
            c.debugBuild ? "Debug build: latencies are not reportable." : nil,
            c.thermalWorst.rawValue >= ProcessInfo.ThermalState.serious.rawValue
                ? "The phone reached a \(BenchmarkExport.thermalName(c.thermalWorst)) thermal state; latency may be throttled." : nil,
            c.lowPowerStart || c.lowPowerEnd ? "Low Power Mode was on; latency may be throttled." : nil
        ].compactMap { $0 }
        if !messages.isEmpty {
            Card {
                ForEach(messages, id: \.self) { message in
                    Label(message, systemImage: "exclamationmark.triangle").font(.footnote)
                }
            }
        }
    }

    private func row(_ label: String, _ value: String) -> some View {
        HStack(alignment: .firstTextBaseline) {
            Text(label)
            Spacer(minLength: 12)
            Text(value).multilineTextAlignment(.trailing).foregroundStyle(MISOTheme.text)
        }
        .font(.subheadline.monospacedDigit())
    }

    private func pct(_ value: Double?) -> String { value.map { String(format: "%.2f", $0 * 100) } ?? "–" }
    private func mib(_ value: Double?) -> String { value.map { String(format: "%.0f MiB", $0) } ?? "n/a" }
    private func stats(_ s: BenchmarkMetrics.Stats) -> String {
        guard let median = s.median, let p95 = s.p95 else { return "–" }
        return String(format: "%.1f ms (%.1f)", median, p95)
    }
}

private struct Card<Content: View>: View {
    @ViewBuilder let content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 8) { content }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(MISOTheme.photoPadding.opacity(0.55), in: RoundedRectangle(cornerRadius: 12))
    }
}
