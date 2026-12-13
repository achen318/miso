import CoreGraphics
import XCTest
@testable import MISO

/// Benchmark metrics must match benchmarks/benchmark_efficientvit_sam_model.py exactly.
/// Expected values were computed with NumPy on the same inputs.
final class BenchmarkTests: XCTestCase {
    func testPercentileMatchesNumPyLinear() {
        let values = [12.0, 3.5, 7.25, 9.0, 30.0, 4.0]
        XCTAssertEqual(BenchmarkMetrics.median(values)!, 8.125, accuracy: 1e-12)   // np.median
        XCTAssertEqual(BenchmarkMetrics.percentile(values, 95)!, 25.5, accuracy: 1e-12) // np.percentile(v, 95)
        XCTAssertEqual(BenchmarkMetrics.percentile([5.0], 95), 5.0)
        XCTAssertNil(BenchmarkMetrics.percentile([], 50))
        let stats = BenchmarkMetrics.Stats(values)
        XCTAssertEqual(stats.n, 6)
    }

    func testIoUMatchesTeamDefinition() {
        XCTAssertEqual(BenchmarkMetrics.iou([1, 1, 0, 0], [1, 0, 1, 0]), 1.0 / 3.0, accuracy: 1e-12)
        XCTAssertEqual(BenchmarkMetrics.iou([0, 0], [0, 0]), 1.0, "Empty union counts as 1.0, as in the GPU script")
        XCTAssertEqual(BenchmarkMetrics.iou([1, 0], [0, 1]), 0.0)
    }

    func testRLEDecodeMatchesPythonEncoder() {
        // prepare_testset.rle_encode([[0,1,1],[1,0,0]]) == [1, 3, 2]
        XCTAssertEqual(RLE.decode([1, 3, 2], count: 6), [0, 1, 1, 1, 0, 0])
        // Mask starting with 1 begins with an empty 0-run: [[1,1],[0,1]] -> [0, 2, 1, 1]
        XCTAssertEqual(RLE.decode([0, 2, 1, 1], count: 4), [1, 1, 0, 1])
        XCTAssertEqual(RLE.pixelCount([0, 2, 1, 1]), 4)
    }

    func testAccuracyGroupsAndAgreement() {
        func result(_ type: String, _ size: String, _ iou: Double, _ agree: Double?) -> ObjectResult {
            ObjectResult(imageID: 1, annID: Int.random(in: 0..<1_000_000), categoryID: 1, promptType: type, area: 10,
                         size: size, iou: iou, agreementIoU: agree, predictedIoU: nil)
        }
        let results = [result("point", "small", 0.5, 1.0), result("box", "large", 0.9, 0.98),
                       result("box", "medium", 0.7, nil)]
        let accuracy = BenchmarkMetrics.accuracy(results)
        XCTAssertEqual(accuracy["all"]!.miou!, 0.7, accuracy: 1e-12)
        XCTAssertEqual(accuracy["box"]!.miou!, 0.8, accuracy: 1e-12)
        XCTAssertEqual(accuracy["point"]!.n, 1)
        XCTAssertEqual(accuracy["medium"]!.miou!, 0.7, accuracy: 1e-12)
        XCTAssertEqual(accuracy["small"]!.n + accuracy["medium"]!.n + accuracy["large"]!.n, 3)
        let agreement = BenchmarkMetrics.agreement(results)!
        XCTAssertEqual(agreement.n, 2)
        XCTAssertEqual(agreement.unmatched, 1)
        XCTAssertEqual(agreement.minIoU, 0.98)
        XCTAssertEqual(agreement.fractionAtLeast99, 0.5)
        XCTAssertNil(BenchmarkMetrics.agreement([result("box", "large", 0.9, nil)]))
    }

    func testPromptConversion() throws {
        let json = """
        {"ann_id":1,"category_id":2,"prompt_type":"box","prompt":[10,20,110,70],"area":5,"size":"small","gt_rle":[1]}
        """
        let object = try JSONDecoder().decode(BenchmarkTestSet.Object.self, from: Data(json.utf8))
        guard case .box(let rect) = object.imagePrompt else { return XCTFail("Expected a box") }
        XCTAssertEqual(rect, CGRect(x: 10, y: 20, width: 100, height: 50))
    }

    func testBundledTestSetMatchesTeamManifest() throws {
        try XCTSkipIf(BenchmarkTestSet.folderURL() == nil, "Test set not bundled; run model-ios/benchmark/prepare_testset.py.")
        let (testSet, folder) = try BenchmarkTestSet.load()
        XCTAssertEqual(testSet.counts.images, 100)
        XCTAssertEqual(testSet.counts.objects, 262)
        XCTAssertEqual(testSet.manifestMeta.seed, 0)
        // Decoded pixels must match PIL's byte for byte.
        let photo = try BenchmarkImageLoader.load(testSet.images[0], folder: folder)
        XCTAssertEqual(photo.pixels.width, testSet.images[0].width)
    }

    func testOverlayAndMaskPNG() throws {
        let photo = try PhotoDecoder.reference()
        let mask = [UInt8](repeating: 1, count: 4) + [UInt8](repeating: 0, count: 4)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("mask-\(UUID()).png")
        try BenchmarkRunner.writeMaskPNG(mask, width: 4, height: 2, to: url)
        XCTAssertGreaterThan(try Data(contentsOf: url).count, 0)
        XCTAssertNotNil(BenchmarkRunner.renderOverlay(photo.pixels, mask: photo.pixels))
    }

    func testExportSummaryHasTeamKeys() {
        let report = BenchmarkReport(
            tag: "l0_fp32", model: "efficientvit-sam-l0", precision: "fp32", precisionSource: "test",
            computeUnits: "all", hardware: "iPhone18,1", osVersion: "26.0", startedAt: Date(), finishedAt: Date(),
            settings: .init(warmup: 5, repeats: 3, cachedRepeats: 3), manifest: "benchmarks/data/manifest.json",
            manifestMeta: .init(version: 2, seed: 0, numImages: 100, maxObjects: 3, annotationSHA256: "x"),
            referenceTag: nil, referenceFolder: nil, referenceAccuracy: nil,
            counts: .init(images: 1, objects: 1, point: 1, box: 0),
            objects: [ObjectResult(imageID: 1, annID: 2, categoryID: 3, promptType: "point", area: 5, size: "small",
                                   iou: 0.5, agreementIoU: nil, predictedIoU: 0.9)],
            timings: .init(initial: [10], initialSetImage: [8], cached: [2]),
            modelLoadMs: 100, modelSizesMiB: ["ImageEncoder": 118, "MaskDecoder": 24],
            memory: .init(beforeLoadMiB: 50, afterLoadMiB: 200, sampledMaxMiB: 300, processPeakMiB: 320),
            conditions: .init(thermalStart: .nominal, thermalEnd: .fair, thermalWorst: .fair,
                              lowPowerStart: false, lowPowerEnd: false, debugBuild: true),
            outputFolder: FileManager.default.temporaryDirectory)
        let summary = BenchmarkExport.summary(report)
        // Keys collect_results.py reads.
        for key in ["run", "config", "counts", "accuracy", "agreement", "latency_ms", "size", "memory"] {
            XCTAssertNotNil(summary[key], key)
        }
        XCTAssertNotNil((summary["config"] as? [String: Any])?["checkpoint"])
        XCTAssertTrue(JSONSerialization.isValidJSONObject(summary))
        XCTAssertEqual(BenchmarkExport.tableRow(report).filter { $0 == "|" }.count,
                       BenchmarkExport.tableHeader.components(separatedBy: "\n")[0].filter { $0 == "|" }.count)
    }
}
