import SwiftUI

/// What the full-screen Metal view shows. Raw values are passed to the fragment shader as `mode`.
enum ViewMode: Int, CaseIterable, Identifiable {
    case stylized = 6   // AesFA output (Core ML), see Stylizer.swift
    case camera = 0     // RGB camera image
    case depth = 1      // LiDAR depth, turbo colour map (blue = near, red = far)
    case overlay = 2    // 50/50 blend of the two: checks that depth lines up with the image
    case warped = 3     // previous frame reprojected into the current one (magenta = occluded / unreliable)
    case errWarp = 4    // |current - reprojected previous|   -> should be dark on static scenes
    case errNoWarp = 5  // |current - previous| with no motion compensation, for comparison

    var id: Int { rawValue }

    var title: String {
        switch self {
        case .stylized: return "Style"
        case .camera: return "RGB"
        case .depth: return "Depth"
        case .overlay: return "Mix"
        case .warped: return "Warp"
        case .errWarp: return "Err"
        case .errNoWarp: return "Err0"
        }
    }
}

/// UI state shared between SwiftUI and the renderer. Only touched on the main thread.
final class AppState: ObservableObject {
    @Published var mode: ViewMode = .stylized
    @Published var useSmoothedDepth = false
    @Published var hud = "Starting AR session…"
    /// M2g text repair on the stylised image (off = plain AesFA, to compare).
    @Published var textRepair = true
    /// Outline the tracked text boxes: green repaired, yellow gate off, red no stroke mask, white repair off.
    @Published var showBoxes = true
    /// Temporal step after the text repair: the Lai network on the GPU or the Neural Engine, or none.
    @Published var temporal: TemporalChoice = .laiANE
    @Published var fatalMessage: String?

    /// Styles whose Core ML model is in the app bundle (ios/tools/export_coreml.py).
    let styles: [String]
    @Published var style: String
    /// GPU: measured fastest on an iPhone 17 Pro at every size (the Neural Engine was 1.5-2x slower, Auto picks it).
    @Published var compute: ComputeChoice = .gpu

    /// 288x384 is the size that runs at ~30 fps on the GPU (29 ms/frame on an iPhone 17 Pro); see README.
    static let preferredStyles = ["great_wave_288x384", "great_wave"]

    init() {
        // Per style, smallest (fastest) size first.
        styles = Stylizer.availableStyles().keys.sorted { a, b in
            let (sa, pa) = Self.split(a), (sb, pb) = Self.split(b)
            return sa != sb ? sa < sb : pa < pb
        }
        style = Self.preferredStyles.first(where: styles.contains) ?? styles.first ?? ""
    }

    /// Models exported without --tag-size are the full 720x960 ones.
    static let untaggedSize = "720x960"

    /// "great_wave_288x384" -> ("great_wave", 288·384 pixels); "great_wave" -> ("great_wave", 720·960).
    static func split(_ style: String) -> (name: String, pixels: Int) {
        if let r = style.range(of: #"_(\d+)x(\d+)$"#, options: .regularExpression) {
            let dims = style[r].dropFirst().split(separator: "x").compactMap { Int($0) }
            return (String(style[..<r.lowerBound]), dims.reduce(1, *))
        }
        return (style, 720 * 960)
    }

    /// "great_wave_288x384" -> "Great Wave 288x384"; "great_wave" -> "Great Wave 720x960 (slow)"
    static func displayName(_ style: String) -> String {
        let (name, _) = split(style)
        let words = name.split(separator: "_").map { $0.prefix(1).uppercased() + $0.dropFirst() }.joined(separator: " ")
        return name == style ? words + " " + untaggedSize + " (slow)" : words + " " + style.dropFirst(name.count + 1)
    }
}
