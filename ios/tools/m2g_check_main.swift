// Command-line driver for ios/tools/check_m2g.py: runs the app's M2g.swift on raw frames written by the script.
//   <dir>/meta.json            {"width", "height", "style", "frames": [[{"id", "quad", "r"}, ...], ...]}
//   <dir>/L_<t>.f32            original Lab lightness, float32, row-major
//   <dir>/aesfa_<t>.bgr        stylised frame, uint8 BGR
// writes <dir>/out_<t>.bgr and prints one line per box.
import Foundation

struct Box: Decodable { let id: Int; let quad: [[Float]]; let r: Float? }
struct Meta: Decodable { let width: Int; let height: Int; let style: String; let frames: [[Box]] }

let dir = URL(fileURLWithPath: CommandLine.arguments[1])
let meta = try JSONDecoder().decode(Meta.self, from: Data(contentsOf: dir.appendingPathComponent("meta.json")))
let W = meta.width, H = meta.height
let params = M2g.Params.forStyle(meta.style)
var gate = M2g.Gate()

for (t, boxes) in meta.frames.enumerated() {
    let lData = try Data(contentsOf: dir.appendingPathComponent("L_\(t).f32"))
    let L: [Float] = lData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    var image = [UInt8](try Data(contentsOf: dir.appendingPathComponent("aesfa_\(t).bgr")))
    let cropL: (Int, Int, Int, Int) -> [Float] = { x0, y0, x1, y1 in
        var out: [Float] = []
        out.reserveCapacity((x1 - x0) * (y1 - y0))
        for y in y0..<y1 { out.append(contentsOf: L[(y * W + x0)..<(y * W + x1)]) }
        return out
    }
    let start = Date()
    for b in boxes {
        let quad = b.quad.map { SIMD2<Float>($0[0], $0[1]) }
        let alpha = b.r.map { gate(b.id, $0) } ?? 1
        let m = image.withUnsafeMutableBufferPointer { p in
            M2g.repair(image: p.baseAddress!, width: W, height: H, bytesPerRow: W * 3, bytesPerPixel: 3,
                       quad: quad, alpha: alpha, params: params, cropL: cropL)
        }
        print(String(format: "frame %d box %d: crop %d,%d-%d,%d  %@ valid=%d dark=%d strokes=%d alpha=%.3f",
                     t, b.id, m.x0, m.y0, m.x1, m.y1, m.method, m.valid ? 1 : 0, m.dark ? 1 : 0,
                     m.stroke.filter { $0 }.count, alpha))
    }
    print(String(format: "frame %d: %.1f ms", t, Date().timeIntervalSince(start) * 1000))
    try Data(image).write(to: dir.appendingPathComponent("out_\(t).bgr"))
}
