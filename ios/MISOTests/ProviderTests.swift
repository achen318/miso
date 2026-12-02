import XCTest
@testable import MISO

final class ProviderTests: XCTestCase {
    func testReferenceCacheAndInvalidation() async throws {
        let photo = try PhotoDecoder.reference()
        let provider = ReferenceMaskProvider()
        let prompt = ImagePrompt.point(CGPoint(x: 512, y: 518))
        let first = try await provider.predict(photo: photo, prompt: prompt)
        let next = try await provider.predict(photo: photo, prompt: prompt)
        XCTAssertFalse(first.cacheHit)
        XCTAssertTrue(next.cacheHit)
        XCTAssertEqual(first.label, "Reference mask")
        XCTAssertEqual(first.alphaMask.width, photo.pixels.width)
        XCTAssertEqual(first.alphaMask.height, photo.pixels.height)
        await provider.invalidate()
        let afterReset = try await provider.predict(photo: photo, prompt: prompt)
        XCTAssertFalse(afterReset.cacheHit)
    }

    func testUnmatchedPromptsAndImportedPhotoAreRejected() async throws {
        let photo = try PhotoDecoder.reference()
        let provider = ReferenceMaskProvider()
        XCTAssertTrue(ReferenceMaskProvider.matches(.point(CGPoint(x: 512, y: 518))))
        XCTAssertTrue(ReferenceMaskProvider.matches(.box(CGRect(x: 300, y: 300, width: 430, height: 440))))
        XCTAssertFalse(ReferenceMaskProvider.matches(.point(.zero)))
        do {
            _ = try await provider.predict(photo: photo, prompt: .point(.zero))
            XCTFail("An unrelated point must not return the fixture.")
        } catch MISOError.unmatchedPrompt {
            // Expected.
        }
        let imported = SourcePhoto(id: UUID(), pixels: photo.pixels, name: "Imported", isReference: false)
        do {
            _ = try await provider.predict(photo: imported, prompt: .point(CGPoint(x: 512, y: 518)))
            XCTFail("Imported photos must not receive the reference mask.")
        } catch MISOError.referencePhotoOnly {
            // Expected.
        }
    }

    func testMissingLiveModelNeverReturnsFixture() async throws {
        let photo = try PhotoDecoder.reference()
        do {
            _ = try await LiveCoreMLProvider().predict(photo: photo, prompt: .point(.zero))
            XCTFail("No live model was supplied.")
        } catch MISOError.missingModels {
            // Expected for this source-only fixture build.
        } catch MISOError.modelAdapterRequired {
            // Also explicit if packages are later added before an adapter.
        } catch {
            XCTFail("Unexpected live-provider error: \(error)")
        }
    }

    @MainActor
    func testPhotoChangeDiscardsPendingResultAndPreservesSingleFlight() async throws {
        let gate = GatedProvider()
        let model = StudioModel(reference: gate, loadSample: false)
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
