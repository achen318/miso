import SwiftUI

enum SelectionMode: String, CaseIterable, Identifiable {
    case tap = "Tap"
    case box = "Box"
    var id: String { rawValue }
}

struct ImageStage: View {
    let photo: SourcePhoto
    let prompt: ImagePrompt?
    let mask: CGImage?
    let mode: SelectionMode
    let isBusy: Bool
    let onPrompt: (ImagePrompt) -> Void
    @State private var drag: CGRect?

    var body: some View {
        GeometryReader { geometry in
            let fit = ImageGeometry.fit(image: photo.size, in: geometry.size)
            ZStack(alignment: .topLeading) {
                MISOTheme.photoPadding
                Image(decorative: photo.pixels, scale: 1, orientation: .up)
                    .resizable()
                    .frame(width: fit.width, height: fit.height)
                    .position(x: fit.midX, y: fit.midY)

                if let mask {
                    MISOTheme.selection.opacity(0.38)
                        .frame(width: fit.width, height: fit.height)
                        .mask {
                            Image(decorative: mask, scale: 1, orientation: .up)
                                .resizable()
                        }
                        .position(x: fit.midX, y: fit.midY)
                        .allowsHitTesting(false)
                }
                if let prompt {
                    switch prompt {
                    case .point(let pixel):
                        let location = ImageGeometry.viewPoint(pixel, fit: fit, image: photo.size)
                        Image(systemName: "plus.circle.fill")
                            .font(.system(size: 25))
                            .symbolRenderingMode(.palette)
                            .foregroundStyle(MISOTheme.background, MISOTheme.selection)
                            .shadow(color: MISOTheme.text.opacity(0.4), radius: 2)
                            .position(location)
                            .allowsHitTesting(false)
                    case .box(let box):
                        selectionRectangle(box, fit: fit)
                    }
                }
                if let drag {
                    selectionRectangle(drag, fit: fit)
                }
            }
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { value in
                        guard !isBusy, mode == .box else { return }
                        drag = ImageGeometry.box(from: value.startLocation, to: value.location,
                                                 fit: fit, image: photo.size)
                    }
                    .onEnded { value in
                        defer { drag = nil }
                        guard !isBusy else { return }
                        switch mode {
                        case .tap:
                            guard abs(value.translation.width) < 8,
                                  abs(value.translation.height) < 8,
                                  let pixel = ImageGeometry.pixel(at: value.startLocation,
                                                                  fit: fit, image: photo.size) else { return }
                            onPrompt(.point(pixel))
                        case .box:
                            guard let box = ImageGeometry.box(from: value.startLocation, to: value.location,
                                                               fit: fit, image: photo.size) else { return }
                            onPrompt(.box(box))
                        }
                    }
            )
            .accessibilityLabel("Photo selection area")
            .accessibilityHint(mode == .tap ? "Tap an object to segment it on device."
                                            : "Drag a box around an object to segment it on device.")
        }
        .onChange(of: photo.id) { _, _ in drag = nil }
        .onChange(of: mode) { _, _ in drag = nil }
        .onChange(of: isBusy) { _, busy in if busy { drag = nil } }
    }

    private func selectionRectangle(_ box: CGRect, fit: CGRect) -> some View {
        let rect = ImageGeometry.viewRect(box, fit: fit, image: photo.size)
        return Rectangle()
            .fill(MISOTheme.selection.opacity(0.10))
            .overlay {
                Rectangle().strokeBorder(MISOTheme.selection,
                                         style: StrokeStyle(lineWidth: 2, dash: [6, 4]))
            }
            .frame(width: rect.width, height: rect.height)
            .position(x: rect.midX, y: rect.midY)
            .allowsHitTesting(false)
    }
}
