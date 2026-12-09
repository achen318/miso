import CoreML
import Combine
import Foundation
import PhotosUI
import SwiftUI

@MainActor
final class StudioModel: ObservableObject {
    @Published private(set) var photo: SourcePhoto?
    @Published private(set) var prompt: ImagePrompt?
    @Published private(set) var prediction: MaskPrediction?
    @Published private(set) var isPredicting = false
    @Published private(set) var isImporting = false
    @Published private(set) var errorMessage: String?
    @Published var showMask = true
    /// Bundled exports the user can pick from, and the one used for segmenting.
    let variants: [ModelVariant]
    @Published private(set) var variant: ModelVariant?
    /// Chips Core ML may use (Auto = the model's preferred ones). Saved across launches.
    @Published private(set) var compute: ComputeChoice
    /// The compute units in effect for the current model.
    var computeUnits: MLComputeUnits { compute.units(for: variant) }
    /// "GPU", "NE", "ALL" or "CPU", for the model menu label.
    var computeShortName: String { ComputeChoice.shortName(computeUnits) }

    private var live: any SegmentationProvider
    /// False when a test injects its own provider; then the model can't be switched.
    private let ownsProvider: Bool
    private var generation = 0
    private var importID: UUID?

    init(live: (any SegmentationProvider)? = nil,
         variants: [ModelVariant] = ModelCatalog.variants(),
         loadSample: Bool = true) {
        self.variants = variants
        let selected = ModelCatalog.savedSelection(in: variants)
        self.variant = selected
        let compute = ComputeChoice.saved
        self.compute = compute
        self.live = live ?? LiveCoreMLProvider(variant: selected, computeUnits: compute.units(for: selected))
        self.ownsProvider = live == nil
        if loadSample {
            Task { await useSample() }
        }
    }

    /// Switch the model used for segmenting. The current photo stays; the selection is
    /// cleared because its mask came from the previous model.
    func select(_ newVariant: ModelVariant) {
        guard ownsProvider, newVariant != variant, !isPredicting else { return }
        ModelCatalog.saveSelection(newVariant)
        variant = newVariant
        live = LiveCoreMLProvider(variant: newVariant, computeUnits: computeUnits)
        clearSelection()
    }

    /// Switch the chips Core ML may use. Reloads the model on the next tap; the selection is
    /// cleared because its mask came from the previous setting.
    func select(compute newCompute: ComputeChoice) {
        guard ownsProvider, newCompute != compute, !isPredicting else { return }
        newCompute.save()
        compute = newCompute
        live = LiveCoreMLProvider(variant: variant, computeUnits: computeUnits)
        clearSelection()
    }

    /// Frees the loaded Core ML models (they reload on the next tap), so the benchmark
    /// measures memory without the segmenting model also resident.
    func releaseModels() {
        guard ownsProvider, !isPredicting else { return }
        live = LiveCoreMLProvider(variant: variant, computeUnits: computeUnits)
    }

    var timingDescription: String? {
        guard let prediction else { return nil }
        var parts = [String(format: "%.0f ms", prediction.milliseconds)]
        if let encoder = prediction.encoderMilliseconds {
            parts.append(String(format: "first mask (encoder %.0f ms)", encoder))
        } else {
            parts.append("cached embedding")
        }
        if let decoder = prediction.decoderMilliseconds {
            parts.append(String(format: "decoder %.0f ms", decoder))
        }
        if let iou = prediction.predictedIoU {
            parts.append(String(format: "score %.2f", iou))
        }
        return parts.joined(separator: " · ")
    }

    func clearSelection() {
        generation += 1
        prompt = nil
        prediction = nil
        errorMessage = variant == nil ? MISOError.missingModels.localizedDescription : nil
        // Do not release the single-prediction gate while old work is still running.
    }

    func useSample() async {
        let requestID = UUID()
        importID = requestID
        isImporting = true
        defer {
            if importID == requestID { isImporting = false }
        }
        do {
            let decoded = try await Task.detached(priority: .userInitiated) {
                try PhotoDecoder.reference()
            }.value
            guard importID == requestID else { return }
            await replacePhoto(decoded)
        } catch {
            guard importID == requestID else { return }
            errorMessage = error.localizedDescription
        }
    }

    func importPhoto(_ item: PhotosPickerItem) async {
        let requestID = UUID()
        importID = requestID
        isImporting = true
        defer {
            if importID == requestID { isImporting = false }
        }
        do {
            guard let data = try await item.loadTransferable(type: Data.self) else {
                throw MISOError.invalidPhoto
            }
            try await decodeAndReplace(data, name: "Imported photo", requestID: requestID)
        } catch {
            guard importID == requestID else { return }
            // A failed import leaves the existing photo and selection intact.
            errorMessage = "Could not import photo. \(error.localizedDescription)"
        }
    }

    func importCapturedPhoto(_ data: Data) async {
        let requestID = UUID()
        importID = requestID
        isImporting = true
        defer {
            if importID == requestID { isImporting = false }
        }
        do {
            try await decodeAndReplace(data, name: "Camera photo", requestID: requestID)
        } catch {
            guard importID == requestID else { return }
            errorMessage = "Could not open camera photo. \(error.localizedDescription)"
        }
    }

    private func decodeAndReplace(_ data: Data, name: String, requestID: UUID) async throws {
        let decoded = try await Task.detached(priority: .userInitiated) {
            try PhotoDecoder.decode(data, name: name)
        }.value
        guard importID == requestID else { return }
        await replacePhoto(decoded)
    }

    private func replacePhoto(_ decoded: SourcePhoto) async {
        generation += 1
        photo = decoded
        clearSelection()
        await live.invalidate()
    }

    func retry() {
        guard let prompt else {
            if photo == nil { Task { await useSample() } }
            return
        }
        predict(prompt)
    }

    func predict(_ newPrompt: ImagePrompt) {
        guard let photo, !isPredicting, !isImporting else { return }
        isPredicting = true
        prompt = newPrompt
        prediction = nil
        errorMessage = nil
        let requestGeneration = generation
        let provider = live
        Task {
            defer { isPredicting = false }
            do {
                let result = try await provider.predict(photo: photo, prompt: newPrompt)
                guard generation == requestGeneration else { return }
                guard result.alphaMask.width == photo.pixels.width,
                      result.alphaMask.height == photo.pixels.height else {
                    throw MISOError.misalignedMask
                }
                prediction = result
                showMask = true
            } catch {
                guard generation == requestGeneration else { return }
                errorMessage = error.localizedDescription
            }
        }
    }
}
