import Foundation

/// An optional as a JSON value: the value itself, or NSNull for nil.
func jsonValue(_ value: Any?) -> Any { value ?? NSNull() }

/// Metric definitions copied from benchmarks/benchmark_efficientvit_sam_model.py so the
/// iPhone numbers are directly comparable with the GPU runs.
enum BenchmarkMetrics {
    /// `iou(a, b)`: intersection / union, and 1.0 when both masks are empty.
    static func iou(_ a: [UInt8], _ b: [UInt8]) -> Double {
        precondition(a.count == b.count, "Masks must have the same size")
        var intersection = 0, union = 0
        a.withUnsafeBufferPointer { pa in
            b.withUnsafeBufferPointer { pb in
                for i in 0..<pa.count {
                    let x = pa[i] != 0, y = pb[i] != 0
                    if x || y {
                        union += 1
                        if x && y { intersection += 1 }
                    }
                }
            }
        }
        return union > 0 ? Double(intersection) / Double(union) : 1.0
    }

    /// NumPy's default (linear) percentile, q in 0...100.
    static func percentile(_ values: [Double], _ q: Double) -> Double? {
        guard !values.isEmpty else { return nil }
        let sorted = values.sorted()
        let rank = q / 100 * Double(sorted.count - 1)
        let lower = Int(rank.rounded(.down)), upper = min(lower + 1, sorted.count - 1)
        return sorted[lower] + (sorted[upper] - sorted[lower]) * (rank - Double(lower))
    }

    static func median(_ values: [Double]) -> Double? { percentile(values, 50) }

    static func mean(_ values: [Double]) -> Double? {
        values.isEmpty ? nil : values.reduce(0, +) / Double(values.count)
    }

    /// `ms_stats`: median, p95 and count of timings already in milliseconds.
    struct Stats: Equatable, Sendable {
        let median: Double?
        let p95: Double?
        let n: Int

        init(_ ms: [Double]) {
            median = BenchmarkMetrics.median(ms)
            p95 = BenchmarkMetrics.percentile(ms, 95)
            n = ms.count
        }

        var json: [String: Any] {
            ["median": jsonValue(median), "p95": jsonValue(p95), "n": n]
        }
    }

    struct Group: Equatable, Sendable {
        let miou: Double?
        let n: Int

        var json: [String: Any] { ["miou": jsonValue(miou), "n": n] }
    }

    /// The six groups the GPU summary reports, in its order.
    static let groupNames = ["all", "point", "box", "small", "medium", "large"]

    static func accuracy(_ results: [ObjectResult]) -> [String: Group] {
        func group(_ include: (ObjectResult) -> Bool) -> Group {
            let values = results.filter(include).map(\.iou)
            return Group(miou: mean(values), n: values.count)
        }
        return [
            "all": group { _ in true },
            "point": group { $0.promptType == "point" },
            "box": group { $0.promptType == "box" },
            "small": group { $0.size == "small" },
            "medium": group { $0.size == "medium" },
            "large": group { $0.size == "large" }
        ]
    }

    struct Agreement: Equatable, Sendable {
        let n: Int
        let unmatched: Int
        let meanIoU: Double?
        let medianIoU: Double?
        let minIoU: Double?
        let fractionAtLeast99: Double?
    }

    static func agreement(_ results: [ObjectResult]) -> Agreement? {
        guard results.contains(where: { $0.agreementIoU != nil }) else { return nil }
        let values = results.compactMap(\.agreementIoU)
        return Agreement(n: values.count, unmatched: results.count - values.count,
                         meanIoU: mean(values), medianIoU: median(values), minIoU: values.min(),
                         fractionAtLeast99: values.isEmpty ? nil
                            : Double(values.filter { $0 >= 0.99 }.count) / Double(values.count))
    }
}

/// One prompted object's outcome; the same fields as the GPU per_object.json.
struct ObjectResult: Sendable {
    let imageID: Int
    let annID: Int
    let categoryID: Int
    let promptType: String
    let area: Double
    let size: String
    let iou: Double
    let agreementIoU: Double?
    let predictedIoU: Double?

    var key: String { "\(imageID)_\(annID)" }

    var json: [String: Any] {
        var out: [String: Any] = [
            "image_id": imageID, "ann_id": annID, "category_id": categoryID,
            "prompt_type": promptType, "area": area, "size": size, "iou": iou
        ]
        if let agreementIoU { out["agreement_iou"] = agreementIoU }
        out["predicted_iou"] = jsonValue(predictedIoU)
        return out
    }
}
