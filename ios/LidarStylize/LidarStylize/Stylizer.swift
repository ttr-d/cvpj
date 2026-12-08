import CoreML
import CoreVideo
import Foundation

/// Which processor Core ML may use. Worth comparing on the device: the Neural Engine is fastest but
/// runs in fp16, which on the Mac left ~0.2 % of pixels visibly off (scattered speckles); CPU matches PyTorch.
enum ComputeChoice: String, CaseIterable, Identifiable {
    case auto, neuralEngine, gpu, cpu

    var id: String { rawValue }

    var title: String {
        switch self {
        case .auto: return "Auto"
        case .neuralEngine: return "ANE"
        case .gpu: return "GPU"
        case .cpu: return "CPU"
        }
    }

    var units: MLComputeUnits {
        switch self {
        case .auto: return .all
        case .neuralEngine: return .cpuAndNeuralEngine
        case .gpu: return .cpuAndGPU
        case .cpu: return .cpuOnly
        }
    }
}

/// Runs AesFA (one Core ML model per style, exported by ios/tools/export_coreml.py) off the render loop.
///
/// The renderer asks for an input buffer only when the model is idle (`reserveInput`), fills it on the GPU,
/// and calls `run` once the GPU is done. The screen always shows the most recent finished output (`latest`),
/// so a slow model lowers the stylized frame rate but never stalls the camera view.
final class Stylizer {
    /// Style name ("great_wave") -> compiled model in the app bundle ("AesFA_great_wave.mlmodelc").
    static func availableStyles() -> [String: URL] {
        var found: [String: URL] = [:]
        guard let walker = FileManager.default.enumerator(at: Bundle.main.bundleURL,
                                                          includingPropertiesForKeys: nil,
                                                          options: [.skipsHiddenFiles]) else { return found }
        for case let url as URL in walker where url.pathExtension == "mlmodelc" {
            let name = url.deletingPathExtension().lastPathComponent
            if name.hasPrefix("AesFA_") {
                found[String(name.dropFirst("AesFA_".count))] = url
            }
            walker.skipDescendants()
        }
        return found
    }

    private let urls = Stylizer.availableStyles()
    private let queue = DispatchQueue(label: "stylizer", qos: .userInitiated)
    private let lock = NSLock()

    // Everything below is guarded by `lock`.
    private var model: MLModel?
    private var loaded: (style: String, compute: ComputeChoice)?
    private var inputSize = ""
    private var requested: (style: String, compute: ComputeChoice)?
    private var inputPool: CVPixelBufferPool?
    private var outputPool: CVPixelBufferPool?
    private var useOutputBacking = true
    private var busy = false
    private var latestOutput: CVPixelBuffer?
    private var status = "no style model loaded"
    // Timing. The first predictions after a (re)load are slow (Core ML prepares the model), so they are skipped;
    // ms/frame is the median of the last `window` predictions, fps is counted from the first measured one.
    private static let warmupRuns = 3
    private static let window = 20
    private var warmupLeft = Stylizer.warmupRuns
    private var recentMs: [Double] = []
    private var measuredCount = 0
    private var measureStart: TimeInterval = 0

    // MARK: - Model

    /// Called every frame; (re)loads the model only when the style or compute choice changed.
    func request(style: String, compute: ComputeChoice) {
        lock.lock()
        let unchanged = requested?.style == style && requested?.compute == compute
        if !unchanged { requested = (style, compute) }
        lock.unlock()
        if unchanged { return }

        guard let url = urls[style] else {
            setStatus("no model for \"\(style)\": run ios/tools/export_coreml.py")
            return
        }
        setStatus("loading \(style) on \(compute.title)… (first load compiles, can take a few s)")
        queue.async { [weak self] in
            guard let self else { return }
            let config = MLModelConfiguration()
            config.computeUnits = compute.units
            do {
                let model = try MLModel(contentsOf: url, configuration: config)
                let (inPool, outPool) = try Self.makePools(for: model)
                self.lock.lock()
                self.model = model
                self.inputPool = inPool
                self.outputPool = outPool
                self.loaded = (style, compute)
                if let image = model.modelDescription.inputDescriptionsByName["image"]?.imageConstraint {
                    self.inputSize = "\(image.pixelsWide)×\(image.pixelsHigh)"
                }
                self.useOutputBacking = true
                self.latestOutput = nil
                self.warmupLeft = Self.warmupRuns
                self.recentMs = []
                self.measuredCount = 0
                self.status = "\(style) \(self.inputSize) · \(compute.title) · warming up…"
                self.lock.unlock()
            } catch {
                self.setStatus("could not load \(style): \(error.localizedDescription)")
            }
        }
    }

    // MARK: - Frames

    /// If a model is loaded and idle: marks it busy and returns an empty BGRA input buffer
    /// (IOSurface-backed, so the GPU can write it). Returns nil when busy.
    func reserveInput() -> CVPixelBuffer? {
        lock.lock()
        defer { lock.unlock() }
        guard !busy, model != nil, let pool = inputPool else { return nil }
        var buffer: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &buffer) == kCVReturnSuccess, let buffer else { return nil }
        busy = true
        return buffer
    }

    /// Gives back a reservation that was not used.
    func cancel() {
        lock.lock()
        busy = false
        lock.unlock()
    }

    /// Runs the model on `input` (already written by the GPU). Clears the busy flag when done.
    /// `then` gets each successful output, on the stylizer's queue (the text repair hooks in here).
    func run(_ input: CVPixelBuffer, then: ((CVPixelBuffer) -> Void)? = nil) {
        queue.async { [weak self] in
            guard let self else { return }
            self.lock.lock()
            let model = self.model, outPool = self.outputPool, useBacking = self.useOutputBacking
            self.lock.unlock()
            guard let model, let outPool else { self.cancel(); return }

            var backing: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(nil, outPool, &backing)

            let start = ProcessInfo.processInfo.systemUptime
            var output: CVPixelBuffer?
            var failure: String?
            do {
                let features = try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: input)])
                let options = MLPredictionOptions()
                if useBacking, let backing {
                    options.outputBackings = ["stylised": backing]   // Core ML writes straight into our Metal-compatible buffer
                }
                let result = try model.prediction(from: features, options: options)
                output = result.featureValue(for: "stylised")?.imageBufferValue
            } catch {
                if useBacking {
                    // Some configurations refuse output backings: drop this frame, retry without from now on.
                    self.lock.lock()
                    self.useOutputBacking = false
                    self.busy = false
                    self.lock.unlock()
                    return
                }
                failure = "prediction failed: \(error.localizedDescription)"
            }
            let ms = (ProcessInfo.processInfo.systemUptime - start) * 1000

            // What we display must be an IOSurface-backed BGRA buffer (so Metal can read it without a copy).
            if let out = output, out !== backing {
                output = Self.copyBGRA(out, into: backing)
                if output == nil {
                    failure = "unsupported model output format \(Self.fourCC(CVPixelBufferGetPixelFormatType(out)))"
                }
            }

            self.lock.lock()
            if let output {
                self.latestOutput = output
                self.record(ms: ms)
            }
            if let failure { self.status = failure }
            self.busy = false
            self.lock.unlock()
            if let output { then?(output) }
        }
    }

    /// The most recent stylized frame (BGRA, model output size), if any.
    func latest() -> CVPixelBuffer? {
        lock.lock()
        defer { lock.unlock() }
        return latestOutput
    }

    var statusLine: String {
        lock.lock()
        defer { lock.unlock() }
        return status
    }

    // MARK: - Helpers

    private func setStatus(_ text: String) {
        lock.lock()
        status = text
        lock.unlock()
    }

    /// Lock must be held.
    private func record(ms: Double) {
        guard let loaded else { return }
        let now = ProcessInfo.processInfo.systemUptime
        if warmupLeft > 0 {
            warmupLeft -= 1
            status = String(format: "%@ %@ · %@ · warming up (%.0f ms)…", loaded.style, inputSize, loaded.compute.title, ms)
            if warmupLeft == 0 { measureStart = now }
            return
        }
        recentMs.append(ms)
        if recentMs.count > Self.window { recentMs.removeFirst() }
        measuredCount += 1
        let median = recentMs.sorted()[recentMs.count / 2]
        let elapsed = now - measureStart
        let fpsText = elapsed > 0.5 ? String(format: "%.1f fps", Double(measuredCount) / elapsed) : "… fps"
        status = String(format: "%@ %@ · %@ · %.0f ms/frame (median of %d) · %@",
                        loaded.style, inputSize, loaded.compute.title, median, recentMs.count, fpsText)
    }

    private static func makePools(for model: MLModel) throws -> (CVPixelBufferPool, CVPixelBufferPool) {
        let description = model.modelDescription
        guard let input = description.inputDescriptionsByName["image"]?.imageConstraint,
              let output = description.outputDescriptionsByName["stylised"]?.imageConstraint else {
            throw NSError(domain: "Stylizer", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "model needs an image input 'image' and image output 'stylised'"])
        }
        return (try makePool(input.pixelsWide, input.pixelsHigh), try makePool(output.pixelsWide, output.pixelsHigh))
    }

    private static func makePool(_ width: Int, _ height: Int) throws -> CVPixelBufferPool {
        let attributes: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: width,
            kCVPixelBufferHeightKey as String: height,
            kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
            kCVPixelBufferMetalCompatibilityKey as String: true,
        ]
        var pool: CVPixelBufferPool?
        let status = CVPixelBufferPoolCreate(nil, nil, attributes as CFDictionary, &pool)
        guard status == kCVReturnSuccess, let pool else {
            throw NSError(domain: "Stylizer", code: Int(status),
                          userInfo: [NSLocalizedDescriptionKey: "could not create pixel buffer pool (\(status))"])
        }
        return pool
    }

    /// Row-by-row copy of a BGRA buffer into `destination` (same size). Nil if formats or sizes differ.
    private static func copyBGRA(_ source: CVPixelBuffer, into destination: CVPixelBuffer?) -> CVPixelBuffer? {
        guard let destination,
              CVPixelBufferGetPixelFormatType(source) == kCVPixelFormatType_32BGRA,
              CVPixelBufferGetWidth(source) == CVPixelBufferGetWidth(destination),
              CVPixelBufferGetHeight(source) == CVPixelBufferGetHeight(destination) else { return nil }
        CVPixelBufferLockBaseAddress(source, .readOnly)
        CVPixelBufferLockBaseAddress(destination, [])
        defer {
            CVPixelBufferUnlockBaseAddress(source, .readOnly)
            CVPixelBufferUnlockBaseAddress(destination, [])
        }
        guard let src = CVPixelBufferGetBaseAddress(source), let dst = CVPixelBufferGetBaseAddress(destination) else { return nil }
        let srcRow = CVPixelBufferGetBytesPerRow(source), dstRow = CVPixelBufferGetBytesPerRow(destination)
        let rowBytes = CVPixelBufferGetWidth(source) * 4
        for y in 0..<CVPixelBufferGetHeight(source) {
            memcpy(dst + y * dstRow, src + y * srcRow, rowBytes)
        }
        return destination
    }

    private static func fourCC(_ code: OSType) -> String {
        let bytes = [24, 16, 8, 0].map { UInt8((code >> $0) & 0xFF) }
        return String(bytes: bytes, encoding: .ascii) ?? String(code)
    }
}
