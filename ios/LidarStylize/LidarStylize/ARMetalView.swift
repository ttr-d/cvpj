import MetalKit
import SwiftUI

/// Hosts the MTKView that the Renderer draws into. The Renderer owns the ARSession.
struct ARMetalView: UIViewRepresentable {
    let state: AppState

    func makeCoordinator() -> Renderer {
        Renderer(state: state)
    }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: context.coordinator.device)
        view.colorPixelFormat = .bgra8Unorm
        view.framebufferOnly = true
        view.preferredFramesPerSecond = 60
        context.coordinator.attach(to: view)
        return view
    }

    func updateUIView(_ uiView: MTKView, context: Context) {}

    static func dismantleUIView(_ uiView: MTKView, coordinator: Renderer) {
        coordinator.pause()
    }
}
