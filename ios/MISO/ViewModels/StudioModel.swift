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
    @Published private(set) var providerChoice: ProviderChoice = .reference
    @Published var showMask = true

    private let reference: any SegmentationProvider
    private let live: any SegmentationProvider
    private var generation = 0
    private var importID: UUID?

    init(reference: any SegmentationProvider = ReferenceMaskProvider(),
         live: any SegmentationProvider = LiveCoreMLProvider(),
         loadSample: Bool = true) {
        self.reference = reference
        self.live = live
        if loadSample {
            Task { await useSample() }
        }
    }

    var timingDescription: String? {
        guard let prediction else { return nil }
        return String(format: "%.2f ms · %@ · sample, no inference",
                      prediction.milliseconds,
                      prediction.cacheHit ? "cached mask" : "first mask")
    }

    func selectProvider(_ choice: ProviderChoice) {
        guard choice != providerChoice else { return }
        generation += 1
        providerChoice = choice
        clearSelection()
        Task {
            await reference.invalidate()
            await live.invalidate()
        }
        if choice == .live {
            errorMessage = LiveCoreMLProvider.availabilityError.localizedDescription
        }
    }

    func clearSelection() {
        generation += 1
        prompt = nil
        prediction = nil
        errorMessage = providerChoice == .live
            ? LiveCoreMLProvider.availabilityError.localizedDescription : nil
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
        await reference.invalidate()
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
        let provider = providerChoice == .reference ? reference : live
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
