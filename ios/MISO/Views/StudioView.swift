import PhotosUI
import SwiftUI
import AVFoundation
import UIKit

struct StudioView: View {
    @StateObject private var model = StudioModel()
    @StateObject private var exporter = CutoutExporter()
    @State private var mode = SelectionMode.tap
    @State private var pickedPhoto: PhotosPickerItem?
    @State private var showPhotoLibrary = false
    @State private var showCamera = false
    @State private var requestingCamera = false
    @State private var cameraError: String?
    @State private var cameraNeedsSettings = false
    @State private var showBenchmark = false
    @Environment(\.openURL) private var openURL

    var body: some View {
        NavigationStack {
            VStack(spacing: 16) {
                HStack {
                    modelMenu
                    Spacer()
                    if let photo = model.photo {
                        Text("\(photo.pixels.width) × \(photo.pixels.height)")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(MISOTheme.secondaryText)
                    }
                }

                if let photo = model.photo {
                    ImageStage(photo: photo, prompt: model.prompt,
                               mask: model.showMask ? model.prediction?.alphaMask : nil,
                               mode: mode, isBusy: model.isPredicting || model.isImporting || exporter.isExporting,
                               onPrompt: model.predict)
                        .clipShape(RoundedRectangle(cornerRadius: 12))
                        .frame(minHeight: 120)
                        .overlay(alignment: .topLeading) {
                            if let result = model.prediction, model.showMask {
                                Text(result.label)
                                    .font(.caption.weight(.semibold))
                                    .padding(8)
                                    .background(MISOTheme.background.opacity(0.94), in: Capsule())
                                    .padding(12)
                                    .allowsHitTesting(false)
                            }
                        }
                } else {
                    ContentUnavailableView("No photo loaded", systemImage: "photo",
                                           description: Text("Take a photo, choose one, or load the sample."))
                        .frame(maxHeight: .infinity)
                }

                status
                if let photo = model.photo, let prediction = model.prediction {
                    HStack(spacing: 16) {
                        Button {
                            Task { await exporter.export(photo: photo, prediction: prediction, action: .copy) }
                        } label: {
                            Label("Copy cutout", systemImage: "doc.on.doc")
                        }
                        .accessibilityIdentifier("copyCutout")
                        Button {
                            Task { await exporter.export(photo: photo, prediction: prediction, action: .save) }
                        } label: {
                            Label("Save cutout", systemImage: "square.and.arrow.down")
                        }
                        .accessibilityIdentifier("saveCutout")
                    }
                    .buttonStyle(.bordered)
                    .disabled(model.isPredicting || model.isImporting)
                }
                if exporter.isExporting {
                    HStack(spacing: 8) {
                        ProgressView()
                        Text("Exporting cutout…").font(.footnote)
                    }
                    .accessibilityIdentifier("exportProgress")
                }
                HStack(spacing: 16) {
                    Picker("Selection mode", selection: $mode) {
                        ForEach(SelectionMode.allCases) { mode in
                            Text(mode.rawValue).tag(mode)
                        }
                    }
                    .pickerStyle(.segmented)
                    .background(MISOTheme.photoPadding, in: RoundedRectangle(cornerRadius: 8))
                    .disabled(model.isPredicting || model.isImporting)
                    .accessibilityIdentifier("selectionMode")

                    Button {
                        model.showMask.toggle()
                    } label: {
                        Image(systemName: model.showMask ? "eye" : "eye.slash")
                            .frame(minWidth: 30, minHeight: 44)
                    }
                    .disabled(model.prediction == nil)
                    .accessibilityLabel(model.showMask ? "Hide mask" : "Show mask")
                    Button(role: .destructive, action: model.clearSelection) {
                        Image(systemName: "trash")
                            .frame(minWidth: 30, minHeight: 44)
                            .foregroundStyle(Color.accentColor)
                    }
                    .disabled(model.prompt == nil)
                    .accessibilityLabel("Clear selection")
                }
                Text(mode == .tap ? "Tap the subject to select it." : "Draw a box around the subject.")
                    .font(.footnote)
                    .foregroundStyle(MISOTheme.secondaryText)
            }
            .disabled(exporter.isExporting)
            .padding()
            .foregroundStyle(MISOTheme.text)
            .background(MISOTheme.background.ignoresSafeArea())
            .navigationTitle("MISO")
            .navigationBarTitleDisplayMode(.inline)
            .toolbarBackground(MISOTheme.background, for: .navigationBar)
            .toolbarBackground(.visible, for: .navigationBar)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Menu {
                        Button("Use sample photo", systemImage: "photo") {
                            Task { await model.useSample() }
                        }
                        .disabled(model.isImporting || exporter.isExporting)
                        Button("Run benchmark", systemImage: "speedometer") {
                            model.releaseModels()
                            showBenchmark = true
                        }
                        .disabled(model.isPredicting || exporter.isExporting)
                        .accessibilityIdentifier("openBenchmark")
                    } label: {
                        Image(systemName: "slider.horizontal.3")
                    }
                    .accessibilityLabel("Sample photo and benchmark options")
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Menu {
                        Button {
                            Task { await openCamera() }
                        } label: {
                            Label("Take Photo", systemImage: "camera")
                        }
                        .accessibilityIdentifier("takePhoto")
                        Button {
                            showPhotoLibrary = true
                        } label: {
                            Label("Choose from Library", systemImage: "photo.on.rectangle")
                        }
                        .accessibilityIdentifier("chooseFromLibrary")
                    } label: {
                        Label("Add photo", systemImage: "photo.badge.plus")
                    }
                    .accessibilityLabel("Take photo or choose from library")
                    .accessibilityIdentifier("openPhoto")
                    .disabled(model.isImporting || requestingCamera || exporter.isExporting)
                }
            }
            .sheet(isPresented: $showBenchmark) {
                BenchmarkView(initialVariant: model.variant)
            }
            .photosPicker(isPresented: $showPhotoLibrary, selection: $pickedPhoto,
                          matching: .images, preferredItemEncoding: .current)
            .fullScreenCover(isPresented: $showCamera) {
                CameraCaptureView { result in
                    showCamera = false
                    guard let result else { return } // Cancel preserves the current photo.
                    switch result {
                    case .success(let data):
                        Task { await model.importCapturedPhoto(data) }
                    case .failure(let error):
                        cameraNeedsSettings = false
                        cameraError = "Could not capture photo. \(error.localizedDescription)"
                    }
                }
                .ignoresSafeArea()
            }
            .alert("Camera", isPresented: Binding(
                get: { cameraError != nil },
                set: { if !$0 { cameraError = nil } }
            )) {
                if cameraNeedsSettings {
                    Button("Open Settings") {
                        if let url = URL(string: UIApplication.openSettingsURLString) {
                            openURL(url)
                        }
                    }
                }
                Button("OK", role: .cancel) { cameraError = nil }
            } message: {
                Text(cameraError ?? "")
            }
            .alert("Cutout", isPresented: Binding(
                get: { exporter.message != nil },
                set: { if !$0 { exporter.message = nil } }
            )) {
                if exporter.needsSettings {
                    Button("Open Settings") {
                        if let url = URL(string: UIApplication.openSettingsURLString) {
                            openURL(url)
                        }
                    }
                }
                Button("OK", role: .cancel) { exporter.message = nil }
            } message: {
                Text(exporter.message ?? "")
            }
            .onChange(of: pickedPhoto) { _, item in
                guard let item else { return }
                Task {
                    await model.importPhoto(item)
                    if pickedPhoto == item { pickedPhoto = nil }
                }
            }
        }
    }

    @MainActor
    private func openCamera() async {
        guard !requestingCamera, !showCamera, !model.isImporting else { return }
        requestingCamera = true
        cameraNeedsSettings = false
        defer { requestingCamera = false }
        guard UIImagePickerController.isSourceTypeAvailable(.camera) else {
            cameraError = "This device has no available camera. You can still choose a photo from your library."
            return
        }
        let granted: Bool
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized: granted = true
        case .notDetermined: granted = await AVCaptureDevice.requestAccess(for: .video)
        default: granted = false
        }
        guard granted else {
            cameraNeedsSettings = AVCaptureDevice.authorizationStatus(for: .video) == .denied
            cameraError = "Allow camera access in Settings to take photos, or choose a photo from your library."
            return
        }
        showCamera = true
    }

    /// Shows which export and chips are segmenting and lets the user switch either.
    private var modelMenu: some View {
        Menu {
            Section("Model") {
                Picker("Model", selection: Binding(
                    get: { model.variant?.id ?? "" },
                    set: { id in
                        if let picked = model.variants.first(where: { $0.id == id }) { model.select(picked) }
                    }
                )) {
                    ForEach(model.variants) { variant in
                        VStack {
                            Text(variant.title)
                            Text(variant.detail)
                        }
                        .tag(variant.id)
                    }
                }
            }
            Section("Compute") {
                Picker("Compute", selection: Binding(
                    get: { model.compute },
                    set: { model.select(compute: $0) }
                )) {
                    ForEach(ComputeChoice.allCases) { choice in
                        VStack {
                            Text(choice.label)
                            if choice == .auto {
                                Text("FP16 models on GPU, others on All")
                            } else if (choice == .cpuAndNeuralEngine || choice == .all)
                                        && model.variant?.computePrecision == "fp16" {
                                Text("FP16 masks are wrong on the Neural Engine")
                            }
                        }
                        .tag(choice)
                    }
                }
            }
        } label: {
            HStack(spacing: 4) {
                Label("LIVE CORE ML · \(model.variant?.title ?? "NO MODEL") · \(model.computeShortName)",
                      systemImage: "cpu")
                Image(systemName: "chevron.up.chevron.down").imageScale(.small)
            }
            .font(.caption.weight(.semibold))
            .foregroundStyle(MISOTheme.text)
        }
        .disabled(model.variants.isEmpty || model.isPredicting || model.isImporting || exporter.isExporting)
        .accessibilityLabel("Model: \(model.variant?.title ?? "none"), compute \(model.compute.label). Choose another model or compute")
        .accessibilityIdentifier("modelPicker")
    }

    @ViewBuilder
    private var status: some View {
        if model.isImporting || model.isPredicting {
            HStack(spacing: 10) {
                ProgressView()
                Text(model.isImporting ? "Opening photo…" : "Requesting mask…")
                    .font(.subheadline)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .accessibilityIdentifier("predictionProgress")
        } else if let error = model.errorMessage {
            VStack(alignment: .leading, spacing: 8) {
                Label(error, systemImage: "exclamationmark.triangle")
                    .font(.footnote)
                    .foregroundStyle(MISOTheme.text)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("predictionError")
                if model.prompt != nil || model.photo == nil {
                    Button("Try again", action: model.retry)
                        .font(.footnote.weight(.semibold))
                        .accessibilityIdentifier("retryPrediction")
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        } else if let timing = model.timingDescription {
            Text(timing)
                .font(.caption.monospacedDigit())
                .foregroundStyle(MISOTheme.secondaryText)
                .frame(maxWidth: .infinity, alignment: .leading)
        } else {
            Text("Tap an object or draw a box · runs on device")
                .font(.caption)
                .foregroundStyle(MISOTheme.secondaryText)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

/// The system camera supplies capture, retake and confirmation controls.
private struct CameraCaptureView: UIViewControllerRepresentable {
    let onResult: (Result<Data, Error>?) -> Void

    func makeCoordinator() -> Coordinator { Coordinator(onResult: onResult) }

    func makeUIViewController(context: Context) -> UIImagePickerController {
        let picker = UIImagePickerController()
        picker.sourceType = .camera
        picker.mediaTypes = ["public.image"]
        picker.allowsEditing = false
        picker.delegate = context.coordinator
        return picker
    }

    func updateUIViewController(_ controller: UIImagePickerController, context: Context) {}

    final class Coordinator: NSObject, UIImagePickerControllerDelegate, UINavigationControllerDelegate {
        private let onResult: (Result<Data, Error>?) -> Void
        init(onResult: @escaping (Result<Data, Error>?) -> Void) { self.onResult = onResult }

        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) {
            onResult(nil)
        }

        func imagePickerController(_ picker: UIImagePickerController,
                                   didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]) {
            do {
                guard let image = info[.originalImage] as? UIImage else { throw MISOError.invalidPhoto }
                onResult(.success(try PhotoDecoder.cameraData(from: image)))
            } catch {
                onResult(.failure(error))
            }
        }
    }
}
