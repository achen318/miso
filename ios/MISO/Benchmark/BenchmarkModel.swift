import CoreML
import Foundation
import UIKit

@MainActor
final class BenchmarkModel: ObservableObject {
    @Published private(set) var testSet: BenchmarkTestSet?
    @Published private(set) var loadError: String?
    let variants: [ModelVariant]
    /// Picking a model resets the compute units to that model's preferred chips.
    @Published var variant: ModelVariant? {
        didSet { if variant?.id != oldValue?.id { computeUnits = variant?.preferredComputeUnits ?? .all } }
    }
    @Published var computeUnits: MLComputeUnits = .all
    @Published var tag = ""
    @Published private(set) var isRunning = false
    @Published private(set) var progress: BenchmarkProgress?
    @Published private(set) var report: BenchmarkReport?
    @Published private(set) var runError: String?
    @Published private(set) var exportURL: URL?
    @Published private(set) var isExporting = false
    @Published private(set) var exportError: String?

    private var folder: URL?
    private var task: Task<Void, Never>?

    /// Starts on the model the studio is using; the picker can change it for this run.
    init(initialVariant: ModelVariant?, variants: [ModelVariant] = ModelCatalog.variants()) {
        self.variants = variants
        self.variant = variants.first { $0.id == initialVariant?.id } ?? variants.first
        self.computeUnits = variant?.preferredComputeUnits ?? .all
        Task { await loadTestSet() }
    }

    var modelsAvailable: Bool { variant != nil }
    var isDebugBuild: Bool { BenchmarkRunner.isDebugBuild }

    func loadTestSet() async {
        do {
            let loaded = try await Task.detached(priority: .userInitiated) { try BenchmarkTestSet.load() }.value
            testSet = loaded.testSet
            folder = loaded.folder
        } catch {
            loadError = error.localizedDescription
        }
    }

    func start() {
        guard let testSet, let folder, !isRunning else { return }
        isRunning = true
        runError = nil
        report = nil
        exportURL = nil
        exportError = nil
        progress = nil
        UIApplication.shared.isIdleTimerDisabled = true
        let options = BenchmarkOptions(variant: variant, computeUnits: computeUnits,
                                       tag: tag.trimmingCharacters(in: .whitespacesAndNewlines))
        let runner = BenchmarkRunner(testSet: testSet, folder: folder, options: options)
        task = Task {
            defer {
                isRunning = false
                UIApplication.shared.isIdleTimerDisabled = false
            }
            do {
                // run() is nonisolated, so it executes off the main actor while this task
                // keeps cancellation wired to Cancel.
                let result = try await runner.run { update in
                    Task { @MainActor [weak self] in self?.progress = update }
                }
                report = result
            } catch is CancellationError {
                runError = BenchmarkError.cancelled.localizedDescription
            } catch {
                runError = error.localizedDescription
            }
        }
    }

    func cancel() {
        task?.cancel()
    }

    /// Builds the zip once per report; the share sheet then reuses it.
    func prepareExport() async {
        guard let report, exportURL == nil, !isExporting else { return }
        isExporting = true
        defer { isExporting = false }
        do {
            exportURL = try await Task.detached(priority: .userInitiated) { try BenchmarkExport.export(report) }.value
        } catch {
            exportError = "Could not prepare the results. \(error.localizedDescription)"
        }
    }

    func copySummary() {
        guard let report else { return }
        UIPasteboard.general.string = BenchmarkExport.text(report) + "\n\n" + BenchmarkExport.tableHeader
            + "\n" + BenchmarkExport.tableRow(report)
    }
}
