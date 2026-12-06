import SwiftUI

/// What the full-screen Metal view shows. Raw values are passed to the fragment shader as `mode`.
enum ViewMode: Int, CaseIterable, Identifiable {
    case camera      // RGB camera image
    case depth       // LiDAR depth, turbo colour map (blue = near, red = far)
    case overlay     // 50/50 blend of the two: checks that depth lines up with the image
    case warped      // previous frame reprojected into the current one (magenta = occluded / unreliable)
    case errWarp     // |current - reprojected previous|   -> should be dark on static scenes
    case errNoWarp   // |current - previous| with no motion compensation, for comparison

    var id: Int { rawValue }

    var title: String {
        switch self {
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
    @Published var mode: ViewMode = .camera
    @Published var useSmoothedDepth = false
    @Published var hud = "Starting AR session…"
    @Published var fatalMessage: String?
}
