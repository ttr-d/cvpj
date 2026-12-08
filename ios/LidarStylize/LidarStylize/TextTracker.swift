import CoreVideo
import Foundation
import simd
import Vision

/// Camera geometry of one frame, at the working resolution (camera image / 2, i.e. 960×720).
struct FrameGeometry {
    var pose: simd_float4x4      // ARKit camera -> world
    var k: SIMD4<Float>          // fx, fy, cx, cy in working-resolution pixels
    var size: SIMD2<Float>       // working resolution (width, height)

    /// ARKit camera space is x right, y up, z backward; computer-vision space is x right, y down, z forward.
    static let flipYZ = simd_float4x4(diagonal: SIMD4<Float>(1, -1, -1, 1))

    func project(_ world: SIMD3<Float>) -> (pixel: SIMD2<Float>, z: Float) {
        let c = Self.flipYZ * pose.inverse * SIMD4<Float>(world, 1)
        return (SIMD2(k.x * c.x / c.z + k.z, k.y * c.y / c.z + k.w), c.z)
    }

    /// Working (landscape) pixel -> the upright image the user sees (portrait): the camera image turned 90°
    /// clockwise. Text is horizontal in the upright image, which is what the text repair expects.
    func upright(_ p: SIMD2<Float>) -> SIMD2<Float> {
        SIMD2(size.y - 1 - p.y, p.x)
    }

    func unproject(_ pixel: SIMD2<Float>, depth z: Float) -> SIMD3<Float> {
        let c = SIMD4<Float>((pixel.x - k.z) / k.x * z, (pixel.y - k.w) / k.y * z, z, 1)
        let w = pose * Self.flipYZ * c
        return SIMD3(w.x, w.y, w.z)
    }
}

/// LiDAR depth of one frame, copied (ARKit recycles its buffers).
struct DepthCopy {
    var width = 0, height = 0
    var depth: [Float] = []      // metres along the optical axis
    var confidence: [UInt8] = [] // ARConfidenceLevel raw values: 0 low, 1 medium, 2 high

    init() {}

    init(depth d: CVPixelBuffer, confidence c: CVPixelBuffer) {
        width = CVPixelBufferGetWidth(d)
        height = CVPixelBufferGetHeight(d)
        depth = [Float](repeating: 0, count: width * height)
        confidence = [UInt8](repeating: 0, count: width * height)
        CVPixelBufferLockBaseAddress(d, .readOnly)
        CVPixelBufferLockBaseAddress(c, .readOnly)
        defer {
            CVPixelBufferUnlockBaseAddress(d, .readOnly)
            CVPixelBufferUnlockBaseAddress(c, .readOnly)
        }
        guard let dp = CVPixelBufferGetBaseAddress(d), let cp = CVPixelBufferGetBaseAddress(c) else { return }
        let dRow = CVPixelBufferGetBytesPerRow(d), cRow = CVPixelBufferGetBytesPerRow(c)
        for y in 0..<height {
            let dr = (dp + y * dRow).assumingMemoryBound(to: Float.self)
            let cr = (cp + y * cRow).assumingMemoryBound(to: UInt8.self)
            for x in 0..<width {
                depth[y * width + x] = dr[x]
                confidence[y * width + x] = cr[x]
            }
        }
    }
}

/// A text box tracked in 3D, projected into one frame.
struct ProjectedBox {
    let id: Int
    let quad: [SIMD2<Float>]     // working-resolution pixels
    let r: Float                 // readability of the stylised text, from the last OCR run
    let text: String
}

/// Finds text with Vision and keeps a stable id per text box (one gate state per id, as the spec asks).
///
/// OCR is slow (hundreds of ms), so it runs on its own queue whenever it is idle, on a frame that has just been
/// stylised. Between runs, each box stays put in the world: its 4 corners are lifted to 3D with the LiDAR depth once,
/// then projected into every later frame with that frame's camera pose. This replaces s3b_tracks.propagate (which
/// moved boxes with optical flow).
///
/// Readability (the gate's input): r = 1 − NED(text read on the stylised frame, text read on the original),
/// the same definition as textfix/release/params.json "gate_what".
final class TextTracker {
    struct Track {
        let id: Int
        var corners: [SIMD3<Float>]  // world space, tl tr br bl
        var text: String
        var r: Float
        var missed = 0               // OCR runs in a row in which it was in view but not found
    }

    struct Input {
        let luma: CVPixelBuffer      // the original camera frame, Y plane at full resolution
        let styled: CVPixelBuffer    // AesFA output of the same frame at working resolution (BGRA), before repair
        let depth: DepthCopy
        let geometry: FrameGeometry
    }

    // Tunables
    private let minConfidence: Float = 0.3   // Vision's confidence in the recognised string
    private let minChars = 2                 // ignore single letters / digits (mostly false detections)
    private let minHeight: Float = 6         // text height in working pixels
    private let matchIoU: Float = 0.3        // a new detection continues a track when their boxes overlap this much
    private let maxMissed = 2                // drop a track after this many OCR runs without finding it
    private let maxTracks = 256              // a page of text is easily 40+ lines

    private let queue = DispatchQueue(label: "ocr", qos: .utility)
    private let lock = NSLock()
    private var tracks: [Track] = []
    private var nextID = 0
    private var busy = false
    private var status = "OCR: waiting for a stylised frame"

    var isIdle: Bool {
        lock.lock(); defer { lock.unlock() }
        return !busy
    }

    var statusLine: String {
        lock.lock(); defer { lock.unlock() }
        return status
    }

    func reset() {
        lock.lock()
        tracks = []
        lock.unlock()
    }

    /// Every track whose box is (at least partly) in view, in this frame's pixels.
    func project(into g: FrameGeometry) -> [ProjectedBox] {
        lock.lock()
        let tracks = self.tracks
        lock.unlock()
        return tracks.compactMap { t in
            guard let quad = Self.project(t.corners, g) else { return nil }
            return ProjectedBox(id: t.id, quad: quad, r: t.r, text: t.text)
        }
    }

    /// Starts an OCR run on `input` unless one is already running.
    func submit(_ input: Input) {
        lock.lock()
        if busy { lock.unlock(); return }
        busy = true
        lock.unlock()
        queue.async { [weak self] in
            self?.run(input)
        }
    }

    // MARK: - OCR run

    struct Detection {
        var quad: [SIMD2<Float>]     // working pixels, tl tr br bl (upright text)
        var text: String
    }

    private func run(_ input: Input) {
        let start = ProcessInfo.processInfo.systemUptime
        let size = input.geometry.size
        let g = input.geometry
        let original = recognise(input.luma, size: size).filter { d in
            M2g.quadHW(d.quad.map(g.upright)).h >= minHeight && Self.alnumCount(d.text) >= minChars
        }
        let styled = original.isEmpty ? [] : recognise(input.styled, size: size)

        var found: [(det: Detection, corners: [SIMD3<Float>], r: Float)] = []
        for d in original {
            guard let corners = lift(d.quad, input.depth, input.geometry) else { continue }
            found.append((d, corners, 1 - M2g.ned(Self.text(in: d.quad, of: styled, g), d.text)))
        }

        lock.lock()
        var matched = Set<Int>()
        for f in found {
            let box = Self.bounds(f.det.quad)
            var best = -1
            var bestIoU = matchIoU
            for (i, t) in tracks.enumerated() where !matched.contains(t.id) {
                guard let q = Self.project(t.corners, input.geometry) else { continue }
                let iou = Self.iou(box, Self.bounds(q))
                if iou >= bestIoU { bestIoU = iou; best = i }
            }
            if best >= 0 {
                tracks[best].corners = f.corners
                tracks[best].text = f.det.text
                tracks[best].r = f.r
                tracks[best].missed = 0
                matched.insert(tracks[best].id)
            } else {
                tracks.append(Track(id: nextID, corners: f.corners, text: f.det.text, r: f.r))
                matched.insert(nextID)
                nextID += 1
            }
        }
        // Tracks that should have been seen (in view) but were not: count, then drop.
        for i in tracks.indices where !matched.contains(tracks[i].id) {
            if Self.project(tracks[i].corners, input.geometry) != nil { tracks[i].missed += 1 }
        }
        tracks.removeAll { $0.missed > maxMissed }
        if tracks.count > maxTracks {
            // Over the limit: drop the oldest boxes that are out of view; never the ones on screen.
            var excess = tracks.count - maxTracks
            tracks.removeAll { t in
                guard excess > 0, Self.project(t.corners, input.geometry) == nil else { return false }
                excess -= 1
                return true
            }
        }
        let ms = (ProcessInfo.processInfo.systemUptime - start) * 1000
        let rs = found.map(\.r)
        let meanR = rs.isEmpty ? 0 : rs.reduce(0, +) / Float(rs.count)
        status = String(format: "OCR %.0f ms · %d found (%d without depth) · %d tracks · mean r %.2f",
                        ms, found.count, original.count - found.count, tracks.count, meanR)
        busy = false
        lock.unlock()
    }

    /// Vision text recognition. The camera image is landscape and the phone is held upright, so the text is
    /// rotated: `.right` tells Vision to turn the image 90° clockwise first. Vision answers in that upright image,
    /// normalised, origin bottom-left; this maps the corners back to the landscape working image.
    func recognise(_ buffer: CVPixelBuffer, size: SIMD2<Float>) -> [Detection] {
        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.usesLanguageCorrection = false
        // Vision reads English only by default: Korean, Chinese, Japanese… lines were missed entirely.
        request.automaticallyDetectsLanguage = true
        let handler = VNImageRequestHandler(cvPixelBuffer: buffer, orientation: .right, options: [:])
        do { try handler.perform([request]) } catch { return [] }
        func toWorking(_ p: CGPoint) -> SIMD2<Float> {
            SIMD2(Float(1 - p.y) * size.x, Float(1 - p.x) * size.y)
        }
        return (request.results ?? []).compactMap { o in
            guard let c = o.topCandidates(1).first, c.confidence >= minConfidence else { return nil }
            return Detection(quad: [toWorking(o.topLeft), toWorking(o.topRight),
                                    toWorking(o.bottomRight), toWorking(o.bottomLeft)],
                             text: c.string)
        }
    }

    /// Everything read on the stylised frame whose centre lies inside this (slightly grown) box, in Vision's order.
    private static func text(in quad: [SIMD2<Float>], of detections: [Detection], _ g: FrameGeometry) -> String {
        let b = bounds(quad)
        let grow = 0.25 * M2g.quadHW(quad.map(g.upright)).h
        return detections.filter { d in
            let c = d.quad.reduce(SIMD2<Float>(0, 0), +) / 4
            return c.x >= b.lo.x - grow && c.x <= b.hi.x + grow && c.y >= b.lo.y - grow && c.y <= b.hi.y + grow
        }.map(\.text).joined(separator: " ")
    }

    // MARK: - 3D anchoring

    /// Lifts the 4 corners to world points. Fits a plane to the LiDAR depth inside the box, in inverse depth
    /// (1/z is linear in the normalised image coordinates for a plane), so slanted signs keep their shape.
    /// Falls back to the median depth when the fit is poor. Nil when the box has no usable depth.
    func lift(_ quad: [SIMD2<Float>], _ depth: DepthCopy, _ g: FrameGeometry) -> [SIMD3<Float>]? {
        guard depth.width > 0 else { return nil }
        let sx = Float(depth.width) / g.size.x, sy = Float(depth.height) / g.size.y
        let b = Self.bounds(quad)
        let x0 = max(0, Int((b.lo.x * sx).rounded(.down))), x1 = min(depth.width - 1, Int((b.hi.x * sx).rounded(.up)))
        let y0 = max(0, Int((b.lo.y * sy).rounded(.down))), y1 = min(depth.height - 1, Int((b.hi.y * sy).rounded(.up)))
        guard x0 <= x1, y0 <= y1 else { return nil }

        func samples(minConfidence: UInt8) -> [SIMD3<Float>] {   // (xn, yn, 1/z)
            var out: [SIMD3<Float>] = []
            for y in y0...y1 {
                for x in x0...x1 {
                    let i = y * depth.width + x
                    let z = depth.depth[i]
                    guard z > 0.05, depth.confidence[i] >= minConfidence else { continue }
                    let p = SIMD2<Float>((Float(x) + 0.5) / sx, (Float(y) + 0.5) / sy)
                    guard Self.contains(quad, p) || (x1 - x0 < 2 || y1 - y0 < 2) else { continue }
                    out.append(SIMD3((p.x - g.k.z) / g.k.x, (p.y - g.k.w) / g.k.y, 1 / z))
                }
            }
            return out
        }
        var s = samples(minConfidence: 1)
        if s.count < 3 { s = samples(minConfidence: 0) }
        guard !s.isEmpty else { return nil }

        let zMedian = 1 / Float(M2g.median(s.map(\.z)))
        var depths = [Float](repeating: zMedian, count: 4)
        if s.count >= 6 {
            // Least squares for 1/z = a·xn + b·yn + c.
            var ata = simd_float3x3(0), atb = SIMD3<Float>(0, 0, 0)
            for v in s {
                let row = SIMD3<Float>(v.x, v.y, 1)
                ata += simd_float3x3(rows: [row * row.x, row * row.y, row * row.z])
                atb += row * v.z
            }
            if abs(ata.determinant) > 1e-12 {
                let coef = ata.inverse * atb
                let fitted = quad.map { p -> Float in
                    let xn = (p.x - g.k.z) / g.k.x, yn = (p.y - g.k.w) / g.k.y
                    return 1 / (coef.x * xn + coef.y * yn + coef.z)
                }
                if fitted.allSatisfy({ $0.isFinite && $0 > 0.5 * zMedian && $0 < 2 * zMedian }) { depths = fitted }
            }
        }
        return zip(quad, depths).map { g.unproject($0, depth: $1) }
    }

    // MARK: - Helpers

    /// Projected quad, or nil when a corner is behind the camera or the box is entirely out of view.
    static func project(_ corners: [SIMD3<Float>], _ g: FrameGeometry) -> [SIMD2<Float>]? {
        var quad: [SIMD2<Float>] = []
        for c in corners {
            let (p, z) = g.project(c)
            guard z > 0.05 else { return nil }
            quad.append(p)
        }
        let b = bounds(quad)
        guard b.hi.x > 0, b.hi.y > 0, b.lo.x < g.size.x, b.lo.y < g.size.y else { return nil }
        return quad
    }

    static func bounds(_ q: [SIMD2<Float>]) -> (lo: SIMD2<Float>, hi: SIMD2<Float>) {
        (q.reduce(SIMD2(repeating: .infinity)) { simd_min($0, $1) }, q.reduce(SIMD2(repeating: -.infinity)) { simd_max($0, $1) })
    }

    static func iou(_ a: (lo: SIMD2<Float>, hi: SIMD2<Float>), _ b: (lo: SIMD2<Float>, hi: SIMD2<Float>)) -> Float {
        let lo = simd_max(a.lo, b.lo), hi = simd_min(a.hi, b.hi)
        let inter = max(0, hi.x - lo.x) * max(0, hi.y - lo.y)
        let area = { (r: (lo: SIMD2<Float>, hi: SIMD2<Float>)) in (r.hi.x - r.lo.x) * (r.hi.y - r.lo.y) }
        let union = area(a) + area(b) - inter
        return union > 0 ? inter / union : 0
    }

    /// Point in a convex quad (either winding).
    static func contains(_ q: [SIMD2<Float>], _ p: SIMD2<Float>) -> Bool {
        var sign: Float = 0
        for i in 0..<4 {
            let a = q[i], b = q[(i + 1) % 4]
            let cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x)
            if cross != 0 {
                if sign == 0 { sign = cross } else if (cross > 0) != (sign > 0) { return false }
            }
        }
        return true
    }

    static func alnumCount(_ s: String) -> Int {
        s.unicodeScalars.filter { CharacterSet.alphanumerics.contains($0) }.count
    }
}
