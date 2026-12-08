import Accelerate
import Foundation

/// The text repair "M2g", ported line by line from textfix:
///   - `strokeMask`   <- src/strokes.py  stroke_mask, feather
///   - `repair`       <- src/methods.py  m2
///   - `Gate`         <- src/methods.py  Gate
///   - `ned`          <- src/common.py   ned, norm_text
/// Parameters come from textfix/release/params.json (copied into `Params.perStyle`).
///
/// Foundation and Accelerate only, so the same file also builds on a Mac for ios/tools/check_m2g.py, which compares it with
/// textfix/release/test_vectors/common/m2g_<t>.png. All image operations copy OpenCV's conventions
/// (border REFLECT_101, kernel sizes from sigma, structuring elements), because the reference was made with OpenCV.
///
/// Images are row-major. `L` (Lab lightness, 0..100) of the ORIGINAL frame is read through a crop function, so
/// the app can compute it from the camera's luma plane and the Mac check from OpenCV's Lab.
enum M2g {

    // MARK: - Parameters (textfix/release/params.json -> m2g_text_repair)

    struct Params {
        var k: Float          // strength of the original's high-pass detail
        var sigRel: Float     // blur sigma relative to the text height
        var dil: Int          // mask dilation, pixels
        var fea: Float        // mask feather sigma, pixels

        static let generic = Params(k: 1.0, sigRel: 0.15, dil: 1, fea: 1.0)
        static let perStyle: [String: Params] = [
            "composition_vii": Params(k: 2.0, sigRel: 0.15, dil: 1, fea: 1.0),
            "grande_jatte":    Params(k: 1.0, sigRel: 0.15, dil: 1, fea: 1.0),
            "great_wave":      Params(k: 1.5, sigRel: 0.15, dil: 1, fea: 1.0),
            "starry_night":    Params(k: 1.0, sigRel: 0.15, dil: 1, fea: 1.0),
            "the_scream":      Params(k: 0.5, sigRel: 0.15, dil: 2, fea: 1.0),
            "water_lilies":    Params(k: 0.5, sigRel: 0.15, dil: 2, fea: 1.0),
        ]

        /// "great_wave_288x384" -> the great_wave parameters.
        static func forStyle(_ style: String) -> Params {
            for (name, p) in perStyle where style == name || style.hasPrefix(name + "_") { return p }
            return generic
        }
    }

    // MARK: - Stroke mask (strokes.py)

    struct Mask {
        var x0 = 0, y0 = 0, x1 = 0, y1 = 0     // crop in frame pixels (x1, y1 exclusive)
        var width: Int { x1 - x0 }
        var height: Int { y1 - y0 }
        var stroke: [Bool] = []                // text strokes, crop-sized
        var inside: [Bool] = []                // the text quad, crop-sized
        var dark = false                       // original text darker than its background
        var valid = false                      // passed the sanity checks (stroke fraction 3–60 %)
        var h: Float = 0                       // text height, pixels
        var method = ""                        // "otsu" | "adaptive" | "" (too small)
    }

    static let etaMin = 0.45

    /// `cropL(x0, y0, x1, y1)` returns the original's L (0..100) for that crop, row-major.
    static func strokeMask(quad: [SIMD2<Float>], frameWidth W: Int, frameHeight H: Int,
                           cropL: (Int, Int, Int, Int) -> [Float]) -> (Mask, [Float]) {
        let q = orderQuad(quad)
        let (h, _) = quadHW(q)
        let margin = Int((0.35 * Double(h)).rounded(.up)) + 2
        var x0 = Int(floor(q.map(\.x).min()!)) - margin, y0 = Int(floor(q.map(\.y).min()!)) - margin
        var x1 = Int(ceil(q.map(\.x).max()!)) + margin + 1, y1 = Int(ceil(q.map(\.y).max()!)) + margin + 1
        x0 = max(0, x0); y0 = max(0, y0); x1 = min(W, x1); y1 = min(H, y1)
        var info = Mask(x0: x0, y0: y0, x1: x1, y1: y1, h: h)
        guard x1 > x0, y1 > y0 else { return (info, []) }
        let w = x1 - x0, hh = y1 - y0, n = w * hh
        let L = cropL(x0, y0, x1, y1)

        let inside = fillConvex(q.map { SIMD2(($0.x - Float(x0)).rounded(.toNearestOrEven), ($0.y - Float(y0)).rounded(.toNearestOrEven)) }, w, hh)
        let bw = max(1, Int((0.12 * Double(h)).rounded(.toNearestOrEven)))
        let eroded = erodeRect(inside, w, hh, radius: bw)
        var band = [Bool](repeating: false, count: n)
        var insideCount = 0, bandCount = 0
        for i in 0..<n {
            band[i] = inside[i] && !eroded[i]
            if inside[i] { insideCount += 1 }
            if band[i] { bandCount += 1 }
        }
        info.inside = inside
        info.stroke = [Bool](repeating: false, count: n)
        if insideCount < 20 || bandCount < 5 { return (info, L) }

        var vals: [Float] = []
        vals.reserveCapacity(insideCount)
        var bandVals: [Float] = []
        for i in 0..<n {
            if inside[i] { vals.append(L[i]) }
            if band[i] { bandVals.append(L[i]) }
        }
        let (thr, eta) = otsu(vals)
        var loSum = 0.0, loN = 0, hiSum = 0.0, hiN = 0
        for v in vals {
            if v <= thr { loSum += Double(v); loN += 1 } else { hiSum += Double(v); hiN += 1 }
        }
        let bg = median(bandVals)
        let mlo = loN > 0 ? loSum / Double(loN) : Double(thr)
        let mhi = hiN > 0 ? hiSum / Double(hiN) : Double(thr)
        let dark = abs(mlo - bg) > abs(mhi - bg)          // text is the class farther from the background

        var m = [Bool](repeating: false, count: n)
        if eta >= etaMin {
            for i in 0..<n where inside[i] { m[i] = dark ? L[i] <= thr : L[i] > thr }
            info.method = "otsu"
        } else {
            let blk = max(3, Int((1.5 * Double(h)).rounded(.toNearestOrEven))) | 1
            let loc = boxBlur(L, w, hh, size: blk)
            let c = 0.25 * std(vals)
            for i in 0..<n where inside[i] { m[i] = dark ? L[i] < loc[i] - c : L[i] > loc[i] + c }
            info.method = "adaptive"
        }
        if h >= 20 { m = open2x2(m, w, hh) }

        // Connected components (8-connected): drop specks, blobs, frame-like and border-hugging pieces.
        let comps = components(m, w, hh)
        var out = [Bool](repeating: false, count: n)
        var kept = 0
        let hD = Double(h)
        for c in comps {
            let a = c.pixels.count
            if Double(a) < max(4, 0.003 * hD * hD) { continue }
            if Double(a) > 0.5 * Double(insideCount) { continue }
            if Double(c.height) > 1.3 * hD + 2 && Double(c.width) > 1.3 * hD + 2 { continue }
            var inBand = 0
            for p in c.pixels where band[p] { inBand += 1 }
            if Double(inBand) > 0.6 * Double(a) { continue }
            for p in c.pixels { out[p] = true }
            kept += a
        }
        let frac = Double(kept) / Double(max(insideCount, 1))
        info.stroke = out
        info.dark = dark
        info.valid = frac >= 0.03 && frac <= 0.6
        return (info, L)
    }

    /// strokes.feather: dilate by `dil` (elliptic element), Gaussian-feather, never below the mask itself.
    static func feather(_ m: [Bool], _ w: Int, _ h: Int, dil: Int, sigma: Float) -> [Float] {
        let d = dil > 0 ? dilate(m, w, h, element: ellipse(dil)) : m
        var f = d.map { $0 ? Float(1) : 0 }
        if sigma > 0 {
            f = gaussianBlur(f, w, h, sigma: Double(sigma))
            for i in 0..<f.count where m[i] { f[i] = max(f[i], 1) }
        }
        return f
    }

    // MARK: - Repair (methods.m2)

    /// Repairs one text box in place. `image` is 8-bit B, G, R(, A): pixel (x, y) starts at
    /// image + y·bytesPerRow + x·bytesPerPixel. The two strides may be negative, so a rotated view of a buffer works
    /// (the app passes the landscape camera frame turned upright, where text is horizontal).
    /// Returns the stroke mask (for display and diagnostics); the image is changed only if it is valid and alpha > 0.
    @discardableResult
    static func repair(image: UnsafeMutablePointer<UInt8>, width W: Int, height H: Int, bytesPerRow: Int, bytesPerPixel bpp: Int,
                       quad: [SIMD2<Float>], alpha: Float, params P: Params,
                       cropL: (Int, Int, Int, Int) -> [Float]) -> Mask {
        let (m, Lo) = strokeMask(quad: quad, frameWidth: W, frameHeight: H, cropL: cropL)
        guard m.valid, alpha > 1e-3 else { return m }
        let w = m.width, h = m.height, n = w * h

        // Stylised crop -> Lab.
        var Ls = [Float](repeating: 0, count: n), As = Ls, Bs = Ls
        for y in 0..<h {
            let row = image + (m.y0 + y) * bytesPerRow + m.x0 * bpp
            for x in 0..<w {
                let p = row + x * bpp
                let lab = labFrom8(p[2], p[1], p[0])
                Ls[y * w + x] = lab.0; As[y * w + x] = lab.1; Bs[y * w + x] = lab.2
            }
        }

        let sig = Double(max(0.8, P.sigRel * m.h))
        let blurLo = gaussianBlur(Lo, w, h, sigma: sig)
        let blurLs = gaussianBlur(Ls, w, h, sigma: sig)

        // Stylised text polarity: if it is reversed w.r.t. the original, add the detail with the opposite sign.
        var k = P.k
        let grown = dilate(m.stroke, w, h, element: square(2))
        var sm = 0.0, smN = 0, sb = 0.0, sbN = 0
        for i in 0..<n {
            if m.stroke[i] { sm += Double(Ls[i]); smN += 1 }
            if m.inside[i] && !grown[i] { sb += Double(Ls[i]); sbN += 1 }
        }
        let contrast = (smN < 3 || sbN < 3) ? 0.0 : sm / Double(smN) - sb / Double(sbN)
        let sign: Double = m.dark ? -1 : 1
        if contrast * sign < -3.0 { k = -k }

        let wgt = feather(m.stroke, w, h, dil: P.dil, sigma: P.fea)
        for y in 0..<h {
            let row = image + (m.y0 + y) * bytesPerRow + m.x0 * bpp
            for x in 0..<w {
                let i = y * w + x
                let a = wgt[i] * alpha
                if a <= 0 { continue }            // untouched pixels keep their exact value (no Lab round trip)
                let lNew = blurLs[i] + k * (Lo[i] - blurLo[i])
                let l = min(max((1 - a) * Ls[i] + a * lNew, 0), 100)
                let (r, g, b) = labTo8(l, As[i], Bs[i])
                let p = row + x * bpp
                p[0] = b; p[1] = g; p[2] = r
            }
        }
        return m
    }

    // MARK: - Readability gate (methods.Gate)

    /// One state per text track id. r = readability of the stylised crop (1 = reads the same as the original).
    struct Gate {
        var enter: Float = 0.9, exit: Float = 1.0, floor: Float = 0.4, beta: Float = 0.6
        private var on: [Int: Bool] = [:]
        private var alpha: [Int: Float] = [:]

        mutating func callAsFunction(_ id: Int, _ r: Float) -> Float {
            var isOn = on[id] ?? false
            if isOn && r > exit { isOn = false } else if !isOn && r < enter { isOn = true }
            on[id] = isOn
            let target = isOn ? floor + (1 - floor) * min(max((exit - r) / max(exit, 1e-6), 0), 1) : 0
            let a = alpha[id].map { beta * $0 + (1 - beta) * target } ?? target
            alpha[id] = a
            return a
        }

        mutating func forget(_ id: Int) { on[id] = nil; alpha[id] = nil }
        mutating func reset() { on = [:]; alpha = [:] }
    }

    /// Normalised edit distance on case-folded letters and digits (0 = identical).
    /// common.norm_text keeps only a–z and 0–9 (its datasets were English); here letters and digits of any script
    /// count, so Korean or Chinese text is not "identical" just because it normalises to nothing.
    /// For English text the result is the same as in Python.
    static func ned(_ a: String, _ b: String) -> Float {
        func norm(_ s: String) -> [Character] {
            s.lowercased().filter { $0.isLetter || $0.isNumber }.map { $0 }
        }
        let a = norm(a), b = norm(b)
        if a.isEmpty && b.isEmpty { return 0 }
        if a.isEmpty || b.isEmpty { return 1 }
        var prev = Array(0...b.count)
        for i in 1...a.count {
            var cur = [i] + [Int](repeating: 0, count: b.count)
            for j in 1...b.count {
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1))
            }
            prev = cur
        }
        return Float(prev[b.count]) / Float(max(a.count, b.count))
    }

    // MARK: - Geometry (common.py)

    /// tl, tr, br, bl (smallest x+y, smallest y−x, largest x+y, largest y−x).
    static func orderQuad(_ q: [SIMD2<Float>]) -> [SIMD2<Float>] {
        let s = q.map { $0.x + $0.y }, d = q.map { $0.y - $0.x }
        func argmin(_ v: [Float]) -> Int { v.indices.min { v[$0] < v[$1] || (v[$0] == v[$1] && $0 < $1) }! }
        func argmax(_ v: [Float]) -> Int { v.indices.max { v[$0] < v[$1] || (v[$0] == v[$1] && $0 > $1) }! }
        return [q[argmin(s)], q[argmin(d)], q[argmax(s)], q[argmax(d)]]
    }

    static func quadHW(_ quad: [SIMD2<Float>]) -> (h: Float, w: Float) {
        let q = orderQuad(quad)
        func len(_ v: SIMD2<Float>) -> Float { (v.x * v.x + v.y * v.y).squareRoot() }
        let w = 0.5 * (len(q[1] - q[0]) + len(q[2] - q[3]))
        let h = 0.5 * (len(q[3] - q[0]) + len(q[2] - q[1]))
        return (h, w)
    }

    /// cv2.fillPoly of a convex quad with integer corners: boundary pixels included.
    static func fillConvex(_ q: [SIMD2<Float>], _ w: Int, _ h: Int) -> [Bool] {
        var out = [Bool](repeating: false, count: w * h)
        let ys = q.map(\.y)
        let yLo = max(0, Int(ys.min()!)), yHi = min(h - 1, Int(ys.max()!))
        guard yLo <= yHi else { return out }
        for y in yLo...yHi {
            let fy = Float(y)
            var xl = Float.infinity, xr = -Float.infinity
            for i in 0..<4 {
                let a = q[i], b = q[(i + 1) % 4]
                if a.y == b.y {
                    if a.y == fy { xl = min(xl, a.x, b.x); xr = max(xr, a.x, b.x) }
                } else if (fy >= min(a.y, b.y)) && (fy <= max(a.y, b.y)) {
                    let x = a.x + (fy - a.y) * (b.x - a.x) / (b.y - a.y)
                    xl = min(xl, x); xr = max(xr, x)
                }
            }
            guard xl <= xr else { continue }
            let from = max(0, Int(xl.rounded())), to = min(w - 1, Int(xr.rounded()))
            if from <= to { for x in from...to { out[y * w + x] = true } }
        }
        return out
    }

    // MARK: - Small image operations (OpenCV conventions)

    static func reflect101(_ i: Int, _ n: Int) -> Int {
        if n == 1 { return 0 }
        var i = i
        while i < 0 || i >= n { i = i < 0 ? -i : 2 * n - 2 - i }
        return i
    }

    /// cv2.getGaussianKernel for sigma > 0, size from cv2.GaussianBlur(ksize=(0,0)) on float images.
    static func gaussianKernel(sigma: Double) -> [Float] {
        let n = Int((sigma * 8 + 1).rounded(.toNearestOrEven)) | 1
        let scale = -0.5 / (sigma * sigma)
        var k = (0..<n).map { i -> Double in let x = Double(i) - Double(n - 1) / 2; return exp(scale * x * x) }
        let sum = k.reduce(0, +)
        k = k.map { $0 / sum }
        return k.map(Float.init)
    }

    /// Separable filter (rows, then columns), border REFLECT_101: pad by the kernel radius, filter with vImage, crop.
    static func separable(_ src: [Float], _ w: Int, _ h: Int, _ k: [Float]) -> [Float] {
        let r = k.count / 2
        let pw = w + 2 * r, ph = h + 2 * r
        var pad = [Float](repeating: 0, count: pw * ph)
        var tmp = pad
        for y in 0..<ph {
            let sy = reflect101(y - r, h) * w
            for x in 0..<pw { pad[y * pw + x] = src[sy + reflect101(x - r, w)] }
        }
        pad.withUnsafeMutableBufferPointer { p in
            tmp.withUnsafeMutableBufferPointer { t in
                k.withUnsafeBufferPointer { kp in
                    var a = vImage_Buffer(data: p.baseAddress, height: vImagePixelCount(ph), width: vImagePixelCount(pw), rowBytes: pw * 4)
                    var b = vImage_Buffer(data: t.baseAddress, height: vImagePixelCount(ph), width: vImagePixelCount(pw), rowBytes: pw * 4)
                    let flags = vImage_Flags(kvImageEdgeExtend)   // irrelevant: only the interior is kept
                    vImageConvolve_PlanarF(&a, &b, nil, 0, 0, kp.baseAddress!, 1, UInt32(k.count), 0, flags)
                    vImageConvolve_PlanarF(&b, &a, nil, 0, 0, kp.baseAddress!, UInt32(k.count), 1, 0, flags)
                }
            }
        }
        var dst = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            let from = (y + r) * pw + r
            for x in 0..<w { dst[y * w + x] = pad[from + x] }
        }
        return dst
    }

    static func gaussianBlur(_ src: [Float], _ w: Int, _ h: Int, sigma: Double) -> [Float] {
        separable(src, w, h, gaussianKernel(sigma: sigma))
    }

    /// cv2.blur (normalised box filter).
    static func boxBlur(_ src: [Float], _ w: Int, _ h: Int, size: Int) -> [Float] {
        separable(src, w, h, [Float](repeating: 1 / Float(size), count: size))
    }

    /// Erosion with a (2r+1)² square; pixels outside the image do not erode (OpenCV's default border).
    static func erodeRect(_ m: [Bool], _ w: Int, _ h: Int, radius r: Int) -> [Bool] {
        var tmp = m, out = m
        for y in 0..<h { for x in 0..<w {
            var v = true
            for xx in max(0, x - r)...min(w - 1, x + r) where !m[y * w + xx] { v = false; break }
            tmp[y * w + x] = v
        } }
        for y in 0..<h { for x in 0..<w {
            var v = true
            for yy in max(0, y - r)...min(h - 1, y + r) where !tmp[yy * w + x] { v = false; break }
            out[y * w + x] = v
        } }
        return out
    }

    /// Structuring element as a list of (dx, dy) offsets relative to the anchor.
    typealias Element = [(Int, Int)]

    static func square(_ r: Int) -> Element {
        var e: Element = []
        for dy in -r...r { for dx in -r...r { e.append((dx, dy)) } }
        return e
    }

    /// cv2.getStructuringElement(MORPH_ELLIPSE, (2r+1, 2r+1)), anchor at the centre.
    static func ellipse(_ r: Int) -> Element {
        var e: Element = []
        let inv = r > 0 ? 1.0 / Double(r * r) : 0
        for i in 0...(2 * r) {
            let dy = i - r
            let dx = Int((Double(r) * (Double(r * r - dy * dy) * inv).squareRoot()).rounded(.toNearestOrEven))
            for j in max(r - dx, 0)..<min(r + dx + 1, 2 * r + 1) { e.append((j - r, dy)) }
        }
        return e
    }

    static func dilate(_ m: [Bool], _ w: Int, _ h: Int, element: Element) -> [Bool] {
        var out = [Bool](repeating: false, count: w * h)
        for y in 0..<h { for x in 0..<w where m[y * w + x] {
            // dst(x, y) = max over the element of src(x + dx, y + dy): spread each set pixel by the reflected element
            for (dx, dy) in element {
                let xx = x - dx, yy = y - dy
                if xx >= 0 && xx < w && yy >= 0 && yy < h { out[yy * w + xx] = true }
            }
        } }
        return out
    }

    /// cv2.morphologyEx(MORPH_OPEN, 2×2 ones): OpenCV puts the anchor of an even kernel at (1, 1), so both the
    /// erosion and the dilation look at (x−1…x, y−1…y).
    static func open2x2(_ m: [Bool], _ w: Int, _ h: Int) -> [Bool] {
        func at(_ a: [Bool], _ x: Int, _ y: Int, _ outside: Bool) -> Bool {
            (x < 0 || y < 0) ? outside : a[y * w + x]
        }
        var e = m
        for y in 0..<h { for x in 0..<w {
            e[y * w + x] = at(m, x, y, true) && at(m, x - 1, y, true) && at(m, x, y - 1, true) && at(m, x - 1, y - 1, true)
        } }
        var d = e
        for y in 0..<h { for x in 0..<w {
            d[y * w + x] = at(e, x, y, false) || at(e, x - 1, y, false) || at(e, x, y - 1, false) || at(e, x - 1, y - 1, false)
        } }
        return d
    }

    struct Component { var pixels: [Int] = []; var width = 0; var height = 0 }

    static func components(_ m: [Bool], _ w: Int, _ h: Int) -> [Component] {
        var seen = [Bool](repeating: false, count: w * h)
        var out: [Component] = []
        var stack: [Int] = []
        for start in 0..<(w * h) where m[start] && !seen[start] {
            var c = Component()
            var minX = Int.max, maxX = Int.min, minY = Int.max, maxY = Int.min
            seen[start] = true
            stack.append(start)
            while let p = stack.popLast() {
                c.pixels.append(p)
                let x = p % w, y = p / w
                minX = min(minX, x); maxX = max(maxX, x); minY = min(minY, y); maxY = max(maxY, y)
                for dy in -1...1 { for dx in -1...1 {
                    let xx = x + dx, yy = y + dy
                    guard xx >= 0, xx < w, yy >= 0, yy < h else { continue }
                    let q = yy * w + xx
                    if m[q] && !seen[q] { seen[q] = true; stack.append(q) }
                } }
            }
            c.width = maxX - minX + 1
            c.height = maxY - minY + 1
            out.append(c)
        }
        return out
    }

    /// strokes._otsu: 128 bins over L 0..100. Returns (threshold, separation eta = between-class / total variance).
    static func otsu(_ vals: [Float]) -> (Float, Double) {
        let bins = 128
        let edges = (0...bins).map { Float($0) * 100 / Float(bins) }
        var hist = [Double](repeating: 0, count: bins)
        for v0 in vals {
            let v = min(max(v0, 0), 100)
            var i = min(Int(v * 1.28), bins - 1)
            if v < edges[i] { i -= 1 }                              // numpy's edge correction
            if i < bins - 1 && v >= edges[i + 1] { i += 1 }
            hist[i] += 1
        }
        let total = max(hist.reduce(0, +), 1)
        let p = hist.map { $0 / total }
        let c = (0..<bins).map { Double((edges[$0] + edges[$0 + 1]) / 2) }
        var w0 = 0.0, m0 = 0.0
        let mt = zip(p, c).reduce(0) { $0 + $1.0 * $1.1 }
        var best = -1.0, k = 0
        for i in 0..<bins {
            w0 += p[i]; m0 += p[i] * c[i]
            let w1 = 1 - w0
            let sb = (w0 > 0 && w1 > 0) ? (mt * w0 - m0) * (mt * w0 - m0) / max(w0 * w1, 1e-12) : 0
            if sb > best { best = sb; k = i }
        }
        let st = zip(p, c).reduce(0) { $0 + $1.0 * ($1.1 - mt) * ($1.1 - mt) }
        return (Float(c[k]), st > 0 ? best / st : 0)
    }

    /// numpy.median (mean of the two middle values for an even count), by quickselect instead of a full sort.
    static func median(_ v: [Float]) -> Double {
        let n = v.count
        if n == 0 { return 0 }
        var a = v
        let hi = select(&a, n / 2)
        if n % 2 == 1 { return Double(hi) }
        let lo = a[0..<(n / 2)].max()!          // after select, everything left of n/2 is <= a[n/2]
        return (Double(lo) + Double(hi)) / 2
    }

    /// Puts the k-th smallest value at a[k], smaller-or-equal values before it; returns it.
    static func select(_ a: inout [Float], _ k: Int) -> Float {
        var lo = 0, hi = a.count - 1
        while lo < hi {
            let pivot = a[(lo + hi) / 2]
            var i = lo, j = hi
            while i <= j {
                while a[i] < pivot { i += 1 }
                while a[j] > pivot { j -= 1 }
                if i <= j { a.swapAt(i, j); i += 1; j -= 1 }
            }
            if k <= j { hi = j } else if k >= i { lo = i } else { break }
        }
        return a[k]
    }

    static func std(_ v: [Float]) -> Float {
        let n = Double(v.count)
        let mean = v.reduce(0.0) { $0 + Double($1) } / n
        let varSum = v.reduce(0.0) { $0 + (Double($1) - mean) * (Double($1) - mean) }
        return Float((varSum / n).squareRoot())
    }

    // MARK: - Colour (OpenCV float BGR <-> Lab, sRGB, D65)

    @inline(__always) static func toLinear(_ v: Float) -> Float {
        v <= 0.04045 ? v / 12.92 : powf((v + 0.055) / 1.055, 2.4)
    }

    @inline(__always) static func fromLinear(_ v: Float) -> Float {
        v <= 0.0031308 ? 12.92 * v : 1.055 * powf(v, 1 / 2.4) - 0.055
    }

    /// sRGB 8-bit level -> linear.
    static let linearOf8: [Float] = (0..<256).map { toLinear(Float($0) / 255) }
    /// level v (1…255) is reached when the linear value is at least toLinear((v − 0.5) / 255).
    static let levelThresholds: [Float] = (0..<256).map { $0 == 0 ? -Float.infinity : toLinear((Float($0) - 0.5) / 255) }

    /// Starting guess per 1/4096 of the linear range (the level reached at the start of each step).
    static let levelGuess: [UInt8] = (0...4096).map { i in
        UInt8(levelThresholds.lastIndex { $0 <= Float(i) / 4096 }!)
    }

    /// linear 0..1 -> 8-bit sRGB level, same as to8(fromLinear(v)) without the pow: largest level whose threshold
    /// is <= v. The table gives a lower bound; at most a couple of steps up from there.
    @inline(__always) static func quantise(_ v: Float) -> UInt8 {
        var level = Int(levelGuess[Int(v * 4096)])
        while level < 255 && levelThresholds[level + 1] <= v { level += 1 }
        return UInt8(level)
    }

    static func labFrom8(_ r: UInt8, _ g: UInt8, _ b: UInt8) -> (Float, Float, Float) {
        labFromLinear(linearOf8[Int(r)], linearOf8[Int(g)], linearOf8[Int(b)])
    }

    static func labTo8(_ L: Float, _ a: Float, _ b: Float) -> (UInt8, UInt8, UInt8) {
        let (R, G, B) = linearFromLab(L, a, b)
        return (quantise(R), quantise(G), quantise(B))
    }

    /// L (0..100) of a grey level 0..1, i.e. of R = G = B = v.
    static func lightness(grey v: Float) -> Float {
        let y = toLinear(v)
        return y > 0.008856 ? 116 * cbrtf(y) - 16 : 903.3 * y
    }

    static func rgbToLab(_ r: Float, _ g: Float, _ b: Float) -> (Float, Float, Float) {
        labFromLinear(toLinear(r), toLinear(g), toLinear(b))
    }

    static func labFromLinear(_ R: Float, _ G: Float, _ B: Float) -> (Float, Float, Float) {
        let X = (0.412453 * R + 0.357580 * G + 0.180423 * B) / 0.950456
        let Y = 0.212671 * R + 0.715160 * G + 0.072169 * B
        let Z = (0.019334 * R + 0.119193 * G + 0.950227 * B) / 1.088754
        func f(_ t: Float) -> Float { t > 0.008856 ? cbrtf(t) : 7.787 * t + 16.0 / 116.0 }
        let L = Y > 0.008856 ? 116 * cbrtf(Y) - 16 : 903.3 * Y
        return (L, 500 * (f(X) - f(Y)), 200 * (f(Y) - f(Z)))
    }

    static func labToRGB(_ L: Float, _ a: Float, _ b: Float) -> (Float, Float, Float) {
        let (R, G, B) = linearFromLab(L, a, b)
        return (fromLinear(R), fromLinear(G), fromLinear(B))
    }

    /// Lab -> linear RGB, clipped to 0..1.
    static func linearFromLab(_ L: Float, _ a: Float, _ b: Float) -> (Float, Float, Float) {
        var y: Float, fy: Float
        if L <= 903.3 * 0.008856 { y = L / 903.3; fy = 7.787 * y + 16.0 / 116.0 } else { fy = (L + 16) / 116; y = fy * fy * fy }
        func inv(_ f: Float) -> Float { f <= 7.787 * 0.008856 + 16.0 / 116.0 ? (f - 16.0 / 116.0) / 7.787 : f * f * f }
        let X = inv(fy + a / 500) * 0.950456, Z = inv(fy - b / 200) * 1.088754
        let R =  3.240479 * X - 1.53715 * y - 0.498535 * Z
        let G = -0.969256 * X + 1.875991 * y + 0.041556 * Z
        let B =  0.055648 * X - 0.204043 * y + 1.057311 * Z
        return (min(max(R, 0), 1), min(max(G, 0), 1), min(max(B, 0), 1))
    }

    @inline(__always) static func to8(_ v: Float) -> UInt8 { UInt8(min(max(v * 255 + 0.5, 0), 255)) }
}
