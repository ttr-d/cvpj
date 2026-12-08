import Accelerate
import CoreVideo
import Foundation

/// What the text repair needs from the camera frame that was sent to AesFA. The renderer builds it at that moment,
/// so the stroke masks come from exactly the frame that was stylised.
struct TextJob {
    let luma: CVPixelBuffer          // camera Y plane, full resolution (copy)
    let depth: DepthCopy             // for anchoring newly found text in 3D
    let geometry: FrameGeometry      // pose and intrinsics of that frame
    let boxes: [ProjectedBox]        // tracked text boxes, projected into that frame
    let style: String
    let repair: Bool                 // run M2g (off = plain AesFA, for comparison)
    let showBoxes: Bool              // draw box outlines
    let iLow: CVPixelBuffer?         // camera frame at half the working size, for Lai (nil = temporal step off)
    let temporal: TemporalChoice
}

/// Steps 2 and 3 of the release pipeline (AesFA -> **M2g -> Lai**), on its own queue so they overlap with the next
/// AesFA run:
///   1. upsample the AesFA output to the working resolution (960×720);
///   2. hand the frame to the OCR when it is idle (new boxes, readability r for the gate);
///   3. per tracked box: gate alpha from r, stroke mask from the ORIGINAL frame, M2g on the lightness (M2g.swift);
///   4. Lai temporal step (LaiTemporal.swift), after the repair as the spec requires;
///   5. optionally draw the boxes: green = repaired, yellow = gate off (already readable), red = no usable stroke mask.
final class TextRepair {
    let tracker = TextTracker()
    private let lai = LaiTemporal()
    private let queue = DispatchQueue(label: "m2g", qos: .userInitiated)
    private let lock = NSLock()

    // Guarded by `lock`.
    private var pending: (styled: CVPixelBuffer, job: TextJob)?
    private var running = false
    private var latestOutput: CVPixelBuffer?
    private var outputPool: CVPixelBufferPool?
    private var lumaPool: CVPixelBufferPool?
    private var lowPool: CVPixelBufferPool?
    private var status = ""

    // Only touched on `queue`.
    private var gate = M2g.Gate()
    private var recentMs: [Double] = []
    private var lastStyle = ""

    /// L (0..100) of the average of 2×2 luma bytes, indexed by their sum (0…1020).
    private static let lightnessOfSum: [Float] = (0...1020).map { M2g.lightness(grey: Float($0) / 1020) }

    // MARK: - Called by the renderer

    /// Copies the camera's Y plane (ARKit recycles its buffers). About 2.7 MB; Vision reads it as a grey image.
    func copyLuma(_ image: CVPixelBuffer) -> CVPixelBuffer? {
        let w = CVPixelBufferGetWidthOfPlane(image, 0), h = CVPixelBufferGetHeightOfPlane(image, 0)
        guard let copy = makeBuffer(&lumaPool, w, h, kCVPixelFormatType_OneComponent8) else { return nil }
        CVPixelBufferLockBaseAddress(image, .readOnly)
        CVPixelBufferLockBaseAddress(copy, [])
        defer {
            CVPixelBufferUnlockBaseAddress(image, .readOnly)
            CVPixelBufferUnlockBaseAddress(copy, [])
        }
        guard let src = CVPixelBufferGetBaseAddressOfPlane(image, 0), let dst = CVPixelBufferGetBaseAddress(copy) else { return nil }
        let srcRow = CVPixelBufferGetBytesPerRowOfPlane(image, 0), dstRow = CVPixelBufferGetBytesPerRow(copy)
        for y in 0..<h { memcpy(dst + y * dstRow, src + y * srcRow, w) }
        return copy
    }

    /// Called on the stylizer's queue with each AesFA output. If the repair is still busy with an older frame,
    /// only the newest waiting frame is kept.
    func submit(styled: CVPixelBuffer, job: TextJob) {
        lock.lock()
        pending = (styled, job)
        let start = !running
        running = true
        lock.unlock()
        if start {
            queue.async { [weak self] in self?.drain() }
        }
    }

    /// The newest repaired frame (BGRA, working resolution).
    func latest() -> CVPixelBuffer? {
        lock.lock(); defer { lock.unlock() }
        return latestOutput
    }

    var statusLine: String {
        lock.lock()
        let s = status
        lock.unlock()
        return [s, lai.statusLine, tracker.statusLine].filter { !$0.isEmpty }.joined(separator: "\n")
    }

    /// Camera frame at half the working size, for Lai (the renderer fills it on the GPU).
    func makeLowBuffer(width: Int, height: Int) -> CVPixelBuffer? {
        makeBuffer(&lowPool, width, height, kCVPixelFormatType_32BGRA)
    }

    // MARK: - Work

    private func drain() {
        while true {
            lock.lock()
            guard let next = pending else {
                running = false
                lock.unlock()
                return
            }
            pending = nil
            lock.unlock()
            let start = ProcessInfo.processInfo.systemUptime
            let job = next.job
            var (output, line, outlines) = process(next.styled, job)
            let ms = (ProcessInfo.processInfo.systemUptime - start) * 1000
            if job.style != lastStyle { lai.reset(); lastStyle = job.style }
            if let p = output, let iLow = job.iLow, let o = lai.step(p: p, iLow: iLow, choice: job.temporal) {
                output = o
            } else if job.iLow == nil {
                _ = lai.step(p: next.styled, iLow: next.styled, choice: .off)   // reports "Lai off", drops the state
            }
            if let output, !outlines.isEmpty { Self.draw(outlines, on: output) }
            recentMs.append(ms)
            if recentMs.count > 20 { recentMs.removeFirst() }
            let median = recentMs.sorted()[recentMs.count / 2]
            lock.lock()
            if let output { latestOutput = output }
            status = String(format: "text %.0f ms (median of %d) · %@", median, recentMs.count, line)
            lock.unlock()
        }
    }

    typealias Outline = (quad: [SIMD2<Float>], color: (UInt8, UInt8, UInt8))

    /// Returns P'_t (AesFA + M2g, working resolution), a status line, and the box outlines to draw at the end.
    private func process(_ styled: CVPixelBuffer, _ job: TextJob) -> (CVPixelBuffer?, String, [Outline]) {
        let W = Int(job.geometry.size.x), H = Int(job.geometry.size.y)
        guard let out = makeBuffer(&outputPool, W, H, kCVPixelFormatType_32BGRA),
              Self.scale(styled, into: out) else { return (nil, "could not upsample the style output", []) }

        // OCR on this frame if the OCR is idle. It reads the stylised image before the repair changes it.
        if (job.repair || job.showBoxes) && tracker.isIdle, let copy = makeBuffer(&outputPool, W, H, kCVPixelFormatType_32BGRA) {
            Self.copyBGRA(out, into: copy)
            tracker.submit(TextTracker.Input(luma: job.luma, styled: copy, depth: job.depth, geometry: job.geometry))
        }
        guard job.repair || job.showBoxes else { return (out, "text fix and boxes off", []) }
        guard !job.boxes.isEmpty else { return (out, "no text boxes yet", []) }

        CVPixelBufferLockBaseAddress(out, [])
        CVPixelBufferLockBaseAddress(job.luma, .readOnly)
        defer {
            CVPixelBufferUnlockBaseAddress(out, [])
            CVPixelBufferUnlockBaseAddress(job.luma, .readOnly)
        }
        guard let base = CVPixelBufferGetBaseAddress(out)?.assumingMemoryBound(to: UInt8.self),
              let lumaBase = CVPixelBufferGetBaseAddress(job.luma)?.assumingMemoryBound(to: UInt8.self) else {
            return (out, "could not read buffers", [])
        }
        let bpr = CVPixelBufferGetBytesPerRow(out)

        var results: [(box: ProjectedBox, mask: M2g.Mask?, alpha: Float)] = []
        if job.repair {
            // The upright view: (x', y') = (H − 1 − y, x). As strides: one step in x' moves one row up, one step
            // in y' moves one pixel right. Text is horizontal in this view, as M2g expects.
            let upright = base + (H - 1) * bpr
            let lumaRow = CVPixelBufferGetBytesPerRow(job.luma)
            let lumaW = CVPixelBufferGetWidth(job.luma), lumaH = CVPixelBufferGetHeight(job.luma)
            let twoByTwo = lumaW == 2 * W && lumaH == 2 * H
            let lut = Self.lightnessOfSum
            let cropL: (Int, Int, Int, Int) -> [Float] = { x0, y0, x1, y1 in
                var L = [Float](repeating: 0, count: (x1 - x0) * (y1 - y0))
                var i = 0
                for yu in y0..<y1 {
                    for xu in x0..<x1 {
                        let x = yu, y = H - 1 - xu              // back to the landscape working image
                        if twoByTwo {
                            let p = lumaBase + 2 * y * lumaRow + 2 * x
                            L[i] = lut[Int(p[0]) + Int(p[1]) + Int(p[lumaRow]) + Int(p[lumaRow + 1])]
                        } else {
                            let v = lumaBase[(y * lumaH / H) * lumaRow + x * lumaW / W]
                            L[i] = lut[4 * Int(v)]
                        }
                        i += 1
                    }
                }
                return L
            }
            let params = M2g.Params.forStyle(job.style)
            for box in job.boxes {
                let alpha = gate(box.id, box.r)
                let mask = M2g.repair(image: upright, width: H, height: W, bytesPerRow: 4, bytesPerPixel: -bpr,
                                      quad: box.quad.map(job.geometry.upright), alpha: alpha, params: params, cropL: cropL)
                results.append((box, mask, alpha))
            }
        } else {
            results = job.boxes.map { ($0, nil, 0) }
        }

        var outlines: [Outline] = []
        if job.showBoxes {
            for r in results {
                let color: (UInt8, UInt8, UInt8)          // B, G, R
                if r.mask == nil { color = (255, 255, 255) }                      // repair off
                else if r.alpha <= 1e-3 { color = (0, 220, 255) }                 // gate off: yellow
                else if r.mask!.valid { color = (0, 220, 0) }                     // repaired: green
                else { color = (0, 0, 255) }                                      // no usable stroke mask: red
                outlines.append((r.box.quad, color))
            }
        }
        let repaired = results.filter { ($0.mask?.valid ?? false) && $0.alpha > 1e-3 }.count
        return (out, "\(results.count) boxes, \(repaired) repaired", outlines)
    }

    /// Box outlines go on last, after Lai, so they are not blended into the next frames.
    private static func draw(_ outlines: [Outline], on buffer: CVPixelBuffer) {
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let base = CVPixelBufferGetBaseAddress(buffer)?.assumingMemoryBound(to: UInt8.self) else { return }
        let bpr = CVPixelBufferGetBytesPerRow(buffer)
        let W = CVPixelBufferGetWidth(buffer), H = CVPixelBufferGetHeight(buffer)
        for o in outlines { drawQuad(o.quad, o.color, base, bpr, W, H) }
    }

    // MARK: - Buffers

    private func makeBuffer(_ pool: inout CVPixelBufferPool?, _ w: Int, _ h: Int, _ format: OSType) -> CVPixelBuffer? {
        lock.lock()
        defer { lock.unlock() }
        if let p = pool, let attrs = CVPixelBufferPoolGetPixelBufferAttributes(p) as? [String: Any],
           (attrs[kCVPixelBufferWidthKey as String] as? Int) != w || (attrs[kCVPixelBufferHeightKey as String] as? Int) != h {
            pool = nil
        }
        if pool == nil {
            let attributes: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: format,
                kCVPixelBufferWidthKey as String: w,
                kCVPixelBufferHeightKey as String: h,
                kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
                kCVPixelBufferMetalCompatibilityKey as String: true,
            ]
            CVPixelBufferPoolCreate(nil, nil, attributes as CFDictionary, &pool)
        }
        guard let pool else { return nil }
        var buffer: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, pool, &buffer)
        return buffer
    }

    /// BGRA resize with vImage (Lanczos).
    private static func scale(_ src: CVPixelBuffer, into dst: CVPixelBuffer) -> Bool {
        guard CVPixelBufferGetPixelFormatType(src) == kCVPixelFormatType_32BGRA else { return false }
        CVPixelBufferLockBaseAddress(src, .readOnly)
        CVPixelBufferLockBaseAddress(dst, [])
        defer {
            CVPixelBufferUnlockBaseAddress(src, .readOnly)
            CVPixelBufferUnlockBaseAddress(dst, [])
        }
        var s = vImage_Buffer(data: CVPixelBufferGetBaseAddress(src), height: vImagePixelCount(CVPixelBufferGetHeight(src)),
                              width: vImagePixelCount(CVPixelBufferGetWidth(src)), rowBytes: CVPixelBufferGetBytesPerRow(src))
        var d = vImage_Buffer(data: CVPixelBufferGetBaseAddress(dst), height: vImagePixelCount(CVPixelBufferGetHeight(dst)),
                              width: vImagePixelCount(CVPixelBufferGetWidth(dst)), rowBytes: CVPixelBufferGetBytesPerRow(dst))
        return vImageScale_ARGB8888(&s, &d, nil, vImage_Flags(kvImageNoFlags)) == kvImageNoError
    }

    private static func copyBGRA(_ src: CVPixelBuffer, into dst: CVPixelBuffer) {
        CVPixelBufferLockBaseAddress(src, .readOnly)
        CVPixelBufferLockBaseAddress(dst, [])
        defer {
            CVPixelBufferUnlockBaseAddress(src, .readOnly)
            CVPixelBufferUnlockBaseAddress(dst, [])
        }
        guard let s = CVPixelBufferGetBaseAddress(src), let d = CVPixelBufferGetBaseAddress(dst) else { return }
        let sRow = CVPixelBufferGetBytesPerRow(src), dRow = CVPixelBufferGetBytesPerRow(dst)
        let bytes = min(sRow, dRow)
        for y in 0..<min(CVPixelBufferGetHeight(src), CVPixelBufferGetHeight(dst)) {
            memcpy(d + y * dRow, s + y * sRow, bytes)
        }
    }

    /// 2-pixel outline in the landscape working image.
    private static func drawQuad(_ q: [SIMD2<Float>], _ c: (UInt8, UInt8, UInt8), _ base: UnsafeMutablePointer<UInt8>,
                                 _ bpr: Int, _ W: Int, _ H: Int) {
        for i in 0..<4 {
            let a = q[i], b = q[(i + 1) % 4]
            let d = b - a
            let steps = max(1, Int(max(abs(d.x), abs(d.y)) * 2))
            for s in 0...steps {
                let p = a + d * (Float(s) / Float(steps))
                for oy in 0...1 {
                    for ox in 0...1 {
                        let x = Int(p.x) + ox, y = Int(p.y) + oy
                        guard x >= 0, x < W, y >= 0, y < H else { continue }
                        let px = base + y * bpr + 4 * x
                        px[0] = c.0; px[1] = c.1; px[2] = c.2
                    }
                }
            }
        }
    }
}
