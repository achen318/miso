import XCTest
@testable import MISO

final class ProviderTests: XCTestCase {
    @MainActor
    func testNoModelMeansExplicitError() async throws {
        let model = StudioModel(variants: [], loadSample: false)
        XCTAssertNil(model.variant)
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

    func testCatalogReadsExportFolders() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("catalog-\(UUID())")
        func export(_ name: String, config: [String: Any]) throws {
            let folder = root.appendingPathComponent(name)
            for package in ["ImageEncoder.mlpackage", "MaskDecoder.mlpackage"] {
                try FileManager.default.createDirectory(at: folder.appendingPathComponent(package),
                                                        withIntermediateDirectories: true)
            }
            try JSONSerialization.data(withJSONObject: config).write(to: folder.appendingPathComponent("model_config.json"))
        }
        try export("efficientvit-sam-l0-int8", config: ["model": "efficientvit-sam-l0", "precision": "fp16",
                                                        "variant": "int8", "weights": "int4/int8"])
        try export("efficientvit-sam-l0-fp16", config: ["model": "efficientvit-sam-l0", "precision": "fp16"])
        defer { try? FileManager.default.removeItem(at: root) }

        let int8 = try XCTUnwrap(ModelCatalog.variant(at: root.appendingPathComponent("efficientvit-sam-l0-int8")))
        XCTAssertEqual(int8.title, "L0 · INT8")
        XCTAssertEqual(int8.detail, "int4/int8 weights · fp16 compute")
        XCTAssertEqual(int8.runTag, "l0_int8")
        // Older exports have no variant field; it comes from the folder name.
        let fp16 = try XCTUnwrap(ModelCatalog.variant(at: root.appendingPathComponent("efficientvit-sam-l0-fp16")))
        XCTAssertEqual(fp16.variant, "fp16")
        XCTAssertEqual(fp16.detail, "fp16 weights and compute")
        XCTAssertNil(ModelCatalog.variant(at: root), "A folder without packages is not a model.")
    }

    func testMissingLiveModelNeverReturnsFixture() async throws {
        let photo = try PhotoDecoder.reference()
        // The test bundle has no exports, so live mode must fail explicitly.
        XCTAssertTrue(ModelCatalog.variants(in: Bundle(for: ProviderTests.self)).isEmpty)
        do {
            _ = try await LiveCoreMLProvider(variant: nil).predict(photo: photo, prompt: .point(.zero))
            XCTFail("No live model was supplied.")
        } catch MISOError.missingModels {
            // Expected.
        } catch {
            XCTFail("Unexpected live-provider error: \(error)")
        }
    }

    /// Runs every bundled export on the bundled orange, where PyTorch gives ~12.5% coverage
    /// for a tap on the fruit (model-ios fixtures).
    func testEveryBundledModelSegmentsOrangeAndReusesEmbedding() async throws {
        let variants = ModelCatalog.variants()
        try XCTSkipIf(variants.isEmpty, "No Core ML exports bundled.")
        for variant in variants {
            try await checkLiveModel(variant)
        }
    }

    private func checkLiveModel(_ variant: ModelVariant) async throws {
        let photo = try PhotoDecoder.reference()
        let provider = LiveCoreMLProvider(variant: variant)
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
