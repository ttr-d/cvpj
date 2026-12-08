import CoreML
import CoreVideo
import Foundation

/// Which temporal step runs after the text repair (release pipeline step 3).
enum TemporalChoice: String, CaseIterable, Identifiable {
    case off, laiGPU, laiANE

    var id: String { rawValue }

    var title: String {
        switch self {
        case .off: return "No Lai"
        case .laiGPU: return "Lai GPU"
        case .laiANE: return "Lai ANE"
        }
    }

    /// Lai on the Neural Engine can run while AesFA uses the GPU; on the GPU they take turns.
    var units: MLComputeUnits? {
        switch self {
        case .off: return nil
        case .laiGPU: return .cpuAndGPU
        case .laiANE: return .cpuAndNeuralEngine
        }
    }
}

/// The Lai temporal network (textfix/src/lai.py), exported by ios/tools/export_lai.py as `Lai_<H>x<W>.mlmodelc`.
///
/// The model contains the spec's low-resolution mode: Lai runs at half the working size (360×480) and only its
/// correction is upsampled and added to the full-resolution frame, so the repaired text stays sharp:
///     O_t = P'_t + upsample(o_low − p_low)
/// State carried between frames: o_low (previous low-res output), i_low (previous low-res camera frame), h, c
/// (ConvLSTM). First frame, and after a reset: output = P'_t, o_prev = p_low, state = 0 (textfix/release/README.md).
///
/// Not thread-safe: `step` is called on the text repair's queue only.
final class LaiTemporal {
    static func modelURL() -> URL? {
        guard let walker = FileManager.default.enumerator(at: Bundle.main.bundleURL, includingPropertiesForKeys: nil,
                                                          options: [.skipsHiddenFiles]) else { return nil }
        for case let url as URL in walker where url.pathExtension == "mlmodelc" {
            if url.lastPathComponent.hasPrefix("Lai_") { return url }
            walker.skipDescendants()
        }
        return nil
    }

    private let url = LaiTemporal.modelURL()
    private let loadQueue = DispatchQueue(label: "lai-load", qos: .userInitiated)
    private let lock = NSLock()
    private var model: MLModel?            // guarded by lock (set by the load queue)
    private var loadedChoice: TemporalChoice?
    private var requestedChoice: TemporalChoice?

    // Recurrent state (nil = the next frame is a first frame).
    private var oPrev, iPrev, h, c: MLMultiArray?
    private var zerosLow, zerosState: MLMultiArray?
    private var outputPool: CVPixelBufferPool?
    private var lastStep: TimeInterval = 0
    private var recentMs: [Double] = []
    private var status = "Lai off"            // guarded by lock

    var statusLine: String {
        lock.lock(); defer { lock.unlock() }
        return status
    }

    private func setStatus(_ s: String) {
        lock.lock(); status = s; lock.unlock()
    }

    /// Starts the next frame from scratch (style change, tracking lost, long pause: a "scene cut").
    func reset() {
        oPrev = nil; iPrev = nil; h = nil; c = nil
    }

    /// One temporal step. Returns O_t, or nil when Lai is off, not loaded yet, or failed (then show P'_t).
    func step(p: CVPixelBuffer, iLow: CVPixelBuffer, choice: TemporalChoice) -> CVPixelBuffer? {
        guard let units = choice.units else {
            reset()
            lock.lock(); requestedChoice = nil; status = "Lai off"; lock.unlock()
            return nil
        }
        guard let model = load(choice, units) else { return nil }

        // A gap of more than a second (Style tab left, app paused) breaks the sequence: start again.
        let now = ProcessInfo.processInfo.systemUptime
        if now - lastStep > 1.0 { reset() }
        lastStep = now

        do {
            let first = oPrev == nil
            let zl = try zeros(&zerosLow, [1, 3, NSNumber(value: CVPixelBufferGetHeight(iLow)), NSNumber(value: CVPixelBufferGetWidth(iLow))])
            let zs = try zeros(&zerosState, [1, 128, NSNumber(value: CVPixelBufferGetHeight(iLow) / 4),
                                             NSNumber(value: CVPixelBufferGetWidth(iLow) / 4)])
            let features = try MLDictionaryFeatureProvider(dictionary: [
                "p": MLFeatureValue(pixelBuffer: p),
                "i": MLFeatureValue(pixelBuffer: iLow),
                "o_prev": MLFeatureValue(multiArray: oPrev ?? zl),
                "i_prev": MLFeatureValue(multiArray: iPrev ?? zl),
                "h": MLFeatureValue(multiArray: h ?? zs),
                "c": MLFeatureValue(multiArray: c ?? zs),
            ])
            let options = MLPredictionOptions()
            var backing: CVPixelBuffer?
            if let pool = makePool(CVPixelBufferGetWidth(p), CVPixelBufferGetHeight(p)) {
                CVPixelBufferPoolCreatePixelBuffer(nil, pool, &backing)
                if let backing { options.outputBackings = ["out": backing] }
            }
            let start = ProcessInfo.processInfo.systemUptime
            let result = try model.prediction(from: features, options: options)
            let ms = (ProcessInfo.processInfo.systemUptime - start) * 1000

            guard let o = result.featureValue(for: "o_low")?.multiArrayValue,
                  let i = result.featureValue(for: "i_low")?.multiArrayValue,
                  let pLow = result.featureValue(for: "p_low")?.multiArrayValue,
                  let hOut = result.featureValue(for: "h_out")?.multiArrayValue,
                  let cOut = result.featureValue(for: "c_out")?.multiArrayValue,
                  var out = result.featureValue(for: "out")?.imageBufferValue else {
                setStatus("Lai: missing outputs")
                return nil
            }
            if out !== backing {                          // Core ML ignored the backing: copy into a Metal-friendly buffer
                guard let backing, Self.copyBGRA(out, into: backing) else {
                    setStatus("Lai: unsupported output format")
                    return nil
                }
                out = backing
            }
            record(ms, choice)
            if first {                                    // pass through, start the state
                oPrev = pLow; iPrev = i; h = zs; c = zs
                return nil
            }
            oPrev = o; iPrev = i; h = hOut; c = cOut
            return out
        } catch {
            setStatus("Lai failed: \(error.localizedDescription)")
            reset()
            return nil
        }
    }

    // MARK: - Helpers

    /// Loads (once per compute choice) on a background queue; nil until ready, so the first frames show P'_t.
    private func load(_ choice: TemporalChoice, _ units: MLComputeUnits) -> MLModel? {
        lock.lock()
        defer { lock.unlock() }
        if loadedChoice == choice, let model { return model }
        if requestedChoice == choice { return nil }       // already loading
        requestedChoice = choice
        guard let url else {
            status = "no Lai model: run ios/tools/export_lai.py"
            return nil
        }
        status = "loading \(choice.title)… (first load compiles, a few s)"
        loadQueue.async { [weak self] in
            let config = MLModelConfiguration()
            config.computeUnits = units
            let loaded = try? MLModel(contentsOf: url, configuration: config)
            guard let self else { return }
            self.lock.lock()
            if self.requestedChoice == choice {
                self.model = loaded
                self.loadedChoice = loaded == nil ? nil : choice
                if loaded == nil { self.status = "could not load the Lai model" }
            }
            self.lock.unlock()
        }
        reset()
        recentMs = []
        return nil
    }

    private func record(_ ms: Double, _ choice: TemporalChoice) {
        recentMs.append(ms)
        if recentMs.count > 20 { recentMs.removeFirst() }
        let median = recentMs.sorted()[recentMs.count / 2]
        setStatus(String(format: "%@ %.0f ms/frame (median of %d)", choice.title, median, recentMs.count))
    }

    private static func copyBGRA(_ src: CVPixelBuffer, into dst: CVPixelBuffer) -> Bool {
        guard CVPixelBufferGetPixelFormatType(src) == kCVPixelFormatType_32BGRA,
              CVPixelBufferGetWidth(src) == CVPixelBufferGetWidth(dst),
              CVPixelBufferGetHeight(src) == CVPixelBufferGetHeight(dst) else { return false }
        CVPixelBufferLockBaseAddress(src, .readOnly)
        CVPixelBufferLockBaseAddress(dst, [])
        defer {
            CVPixelBufferUnlockBaseAddress(src, .readOnly)
            CVPixelBufferUnlockBaseAddress(dst, [])
        }
        guard let s = CVPixelBufferGetBaseAddress(src), let d = CVPixelBufferGetBaseAddress(dst) else { return false }
        let sRow = CVPixelBufferGetBytesPerRow(src), dRow = CVPixelBufferGetBytesPerRow(dst)
        for y in 0..<CVPixelBufferGetHeight(src) { memcpy(d + y * dRow, s + y * sRow, CVPixelBufferGetWidth(src) * 4) }
        return true
    }

    private func zeros(_ cache: inout MLMultiArray?, _ shape: [NSNumber]) throws -> MLMultiArray {
        if let cache, cache.shape == shape { return cache }
        let a = try MLMultiArray(shape: shape, dataType: .float32)
        memset(a.dataPointer, 0, a.count * MemoryLayout<Float>.size)
        cache = a
        return a
    }

    private func makePool(_ w: Int, _ h: Int) -> CVPixelBufferPool? {
        if let p = outputPool, let attrs = CVPixelBufferPoolGetPixelBufferAttributes(p) as? [String: Any],
           attrs[kCVPixelBufferWidthKey as String] as? Int == w, attrs[kCVPixelBufferHeightKey as String] as? Int == h {
            return p
        }
        let attributes: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: w,
            kCVPixelBufferHeightKey as String: h,
            kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
            kCVPixelBufferMetalCompatibilityKey as String: true,
        ]
        CVPixelBufferPoolCreate(nil, nil, attributes as CFDictionary, &outputPool)
        return outputPool
    }
}
