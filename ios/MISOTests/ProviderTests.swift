import XCTest
@testable import MISO

final class ProviderTests: XCTestCase {
    @MainActor
    func testDefaultProviderRequiresRealModels() async throws {
        try XCTSkipIf(LiveCoreMLProvider.availabilityError == nil, "Models are bundled; use the live inference test.")
        let model = StudioModel(loadSample: false)
        await model.useSample()
        XCTAssertNil(model.prediction)
        model.predict(.point(CGPoint(x: 512, y: 518)))
        for _ in 0..<200 {
            if !model.isPredicting { break }
            try await Task.sleep(nanoseconds: 5_000_000)
        }
        XCTAssertFalse(model.isPredicting)
        XCTAssertNil(model.prediction, "Default mode must not return a fixed mask when models are missing.")
        XCTAssertEqual(model.errorMessage, MISOError.missingModels.localizedDescription)
    }

    func testMissingLiveModelNeverReturnsFixture() async throws {
        let photo = try PhotoDecoder.reference()
        // An empty bundle has no compiled models, so live mode must fail explicitly.
        let empty = Bundle(for: ProviderTests.self)
        try XCTSkipIf(empty.url(forResource: "ImageEncoder", withExtension: "mlmodelc") != nil)
        do {
            _ = try await LiveCoreMLProvider(bundle: empty).predict(photo: photo, prompt: .point(.zero))
            XCTFail("No live model was supplied.")
        } catch MISOError.missingModels {
            // Expected.
        } catch {
            XCTFail("Unexpected live-provider error: \(error)")
        }
    }

    /// Runs only when the Core ML packages are in the app target. Uses the bundled orange,
    /// where PyTorch gives ~12.5% coverage for a tap on the fruit (model-ios fixtures).
    func testLiveModelSegmentsOrangeAndReusesEmbedding() async throws {
        try XCTSkipIf(LiveCoreMLProvider.availabilityError != nil, "Core ML packages not bundled.")
        let photo = try PhotoDecoder.reference()
        let provider = LiveCoreMLProvider()
        let first = try await provider.predict(photo: photo, prompt: .point(CGPoint(x: 512, y: 518)))
        let second = try await provider.predict(photo: photo, prompt: .box(CGRect(x: 300, y: 305, width: 424, height: 425)))
        XCTAssertFalse(first.cacheHit)
        XCTAssertNotNil(first.encoderMilliseconds)
        XCTAssertTrue(second.cacheHit, "A new prompt on the same photo must reuse the embedding.")
        XCTAssertNil(second.encoderMilliseconds)
        XCTAssertEqual(first.alphaMask.width, 1024)
        XCTAssertEqual(first.alphaMask.height, 1024)
        await provider.invalidate()
        let afterReset = try await provider.predict(photo: photo, prompt: .point(CGPoint(x: 512, y: 518)))
        XCTAssertFalse(afterReset.cacheHit)
    }

    @MainActor
    func testPhotoChangeDiscardsPendingResultAndPreservesSingleFlight() async throws {
        let gate = GatedProvider()
        let model = StudioModel(live: gate, loadSample: false)
        await model.useSample()
        model.predict(.point(CGPoint(x: 512, y: 518)))
        for _ in 0..<200 {
            if await gate.requestCount == 1 { break }
            try await Task.sleep(nanoseconds: 5_000_000)
        }
        let started = await gate.requestCount
        XCTAssertEqual(started, 1)
        await model.useSample()
        XCTAssertTrue(model.isPredicting)
        model.predict(.point(.zero))
        let count = await gate.requestCount
        XCTAssertEqual(count, 1, "Changing a photo must not allow two simultaneous predictions.")
        await gate.release()
        for _ in 0..<200 {
            if !model.isPredicting { break }
            try await Task.sleep(nanoseconds: 5_000_000)
        }
        XCTAssertFalse(model.isPredicting)
        XCTAssertNil(model.prediction, "The result for the old photo must be discarded.")
        XCTAssertNil(model.prompt)
    }
}

private actor GatedProvider: SegmentationProvider {
    private(set) var requestCount = 0
    private var pending: CheckedContinuation<MaskPrediction, Never>?
    private var photo: SourcePhoto?

    func invalidate() async {}

    func predict(photo: SourcePhoto, prompt: ImagePrompt) async throws -> MaskPrediction {
        requestCount += 1
        self.photo = photo
        return await withCheckedContinuation { pending = $0 }
    }

    func release() {
        guard let photo else { return }
        pending?.resume(returning: MaskPrediction(alphaMask: photo.pixels, label: "Test only",
                                                  cacheHit: false, milliseconds: 0))
        pending = nil
    }
}
