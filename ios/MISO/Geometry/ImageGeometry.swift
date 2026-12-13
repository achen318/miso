import Foundation

enum ImageGeometry {
    static func fit(image: CGSize, in container: CGSize) -> CGRect {
        guard image.width > 0, image.height > 0,
              container.width > 0, container.height > 0 else { return .zero }
        let scale = min(container.width / image.width, container.height / image.height)
        let size = CGSize(width: image.width * scale, height: image.height * scale)
        return CGRect(x: (container.width - size.width) / 2,
                      y: (container.height - size.height) / 2,
                      width: size.width, height: size.height)
    }

    /// Original image pixels, origin at top left. Letterbox padding is not a prompt.
    static func pixel(at location: CGPoint, fit: CGRect, image: CGSize) -> CGPoint? {
        guard fit.width > 0, fit.height > 0,
              location.x >= fit.minX, location.x <= fit.maxX,
              location.y >= fit.minY, location.y <= fit.maxY else { return nil }
        let point = clampedPixel(at: location, fit: fit, image: image)
        return CGPoint(x: min(image.width - 1, floor(point.x)),
                       y: min(image.height - 1, floor(point.y)))
    }

    static func clampedPixel(at location: CGPoint, fit: CGRect, image: CGSize) -> CGPoint {
        guard fit.width > 0, fit.height > 0 else { return .zero }
        return CGPoint(
            x: min(image.width, max(0, (location.x - fit.minX) * image.width / fit.width)),
            y: min(image.height, max(0, (location.y - fit.minY) * image.height / fit.height))
        )
    }

    static func viewPoint(_ pixel: CGPoint, fit: CGRect, image: CGSize) -> CGPoint {
        guard image.width > 0, image.height > 0 else { return .zero }
        return CGPoint(x: fit.minX + pixel.x * fit.width / image.width,
                       y: fit.minY + pixel.y * fit.height / image.height)
    }

    static func box(from start: CGPoint, to end: CGPoint, fit: CGRect, image: CGSize) -> CGRect? {
        guard fit.width > 0, fit.height > 0 else { return nil }
        let a = clampedPixel(at: start, fit: fit, image: image)
        let b = clampedPixel(at: end, fit: fit, image: image)
        let rect = CGRect(x: min(a.x, b.x), y: min(a.y, b.y),
                          width: abs(a.x - b.x), height: abs(a.y - b.y))
        // Ignore empty/subpixel rectangles but allow drags in either direction.
        return rect.width >= 1 && rect.height >= 1 ? rect : nil
    }

    static func viewRect(_ rect: CGRect, fit: CGRect, image: CGSize) -> CGRect {
        let origin = viewPoint(rect.origin, fit: fit, image: image)
        let end = viewPoint(CGPoint(x: rect.maxX, y: rect.maxY), fit: fit, image: image)
        return CGRect(x: origin.x, y: origin.y, width: end.x - origin.x, height: end.y - origin.y)
    }
}
