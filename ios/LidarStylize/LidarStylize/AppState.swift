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
    @Published var fatalMessage: String?

    /// Styles whose Core ML model is in the app bundle (ios/tools/export_coreml.py).
    let styles: [String]
    @Published var style: String
    @Published var compute: ComputeChoice = .auto

    init() {
        styles = Stylizer.availableStyles().keys.sorted()
        style = styles.contains("great_wave") ? "great_wave" : (styles.first ?? "")
    }

    static func displayName(_ style: String) -> String {
        style.split(separator: "_").map { $0.capitalized }.joined(separator: " ")
    }
}
