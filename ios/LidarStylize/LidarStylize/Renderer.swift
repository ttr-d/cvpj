import ARKit
import Metal
import MetalKit
import simd

// MARK: - Uniforms shared with Shaders.metal (field order and sizes must match exactly)

/// 64 bytes. Matches `DisplayUniforms` in Shaders.metal.
struct DisplayUniforms {
    var viewToImage: simd_float3x3   // normalised view coords -> normalised camera-image coords
    var mode: Int32                  // ViewMode.rawValue
    var hasWarp: Int32               // 1 if the reprojection ran this frame
    var depthMax: Float              // metres mapped to the top of the colour map
    var errScale: Float              // display gain for the error views
}

/// 112 bytes. Matches `ReprojUniforms` in Shaders.metal.
struct ReprojUniforms {
    var curToPrev: simd_float4x4     // current camera -> previous camera (computer-vision axes)
    var kCur: SIMD4<Float>           // fx, fy, cx, cy of the current frame, working-resolution pixels
    var kPrev: SIMD4<Float>          // same for the previous frame
    var size: SIMD2<Float>           // working resolution (width, height)
    var minConfidence: UInt32        // ARConfidenceLevel: 0 low, 1 medium, 2 high
    var occRel: Float                // relative depth tolerance of the occlusion test
}

/// Owns the ARSession and does all per-frame work:
///   1. camera YCbCr -> RGB at half resolution          (kernel ycbcrToRGB)
///   2. reproject the previous frame using depth + pose  (kernel reproject)  — replaces RAFT in s3a_flow.py
///   3. draw the selected view to the screen             (displayVertex / displayFragment)
///   4. keep this frame's RGB, depth and pose for the next frame
final class Renderer: NSObject, MTKViewDelegate, ARSessionDelegate {
    let device: MTLDevice
    private let queue: MTLCommandQueue
    private let ycbcrPipeline: MTLComputePipelineState
    private let reprojPipeline: MTLComputePipelineState
    private let modelInputPipeline: MTLComputePipelineState
    private let displayPipeline: MTLRenderPipelineState
    private let stylizer = Stylizer()
    private let textRepair = TextRepair()
    private var textureCache: CVMetalTextureCache?
    private let session = ARSession()
    private let state: AppState
    private let inFlight = DispatchSemaphore(value: 3)

    // Tunables (same role as the occlusion threshold in s3a_flow.occlusion).
    private let minConfidence: UInt32 = 1      // ignore low-confidence LiDAR pixels
    private let occlusionRelTolerance: Float = 0.05
    private let depthMaxMetres: Float = 4
    private let errorDisplayGain: Float = 4

    // Textures we own. Working resolution = camera image / 2 (960×720 on current iPhones).
    private var rgb: [MTLTexture] = []         // ping-pong: rgb[cur] = this frame, rgb[cur ^ 1] = previous
    private var warped: MTLTexture?
    private var errTex: MTLTexture?            // r = error with warp, g = error without warp, b = occluded
    private var prevDepth: MTLTexture?
    private var cur = 0

    // Previous-frame state.
    private var hasPrev = false
    private var prevPose = matrix_identity_float4x4
    private var prevK = SIMD4<Float>(repeating: 0)
    private var lastTimestamp: TimeInterval = -1
    private var frameCount = 0

    /// ARKit camera space is x right, y up, z backward; image/computer-vision space is x right, y down, z forward.
    private let flipYZ = simd_float4x4(diagonal: SIMD4<Float>(1, -1, -1, 1))

    init(state: AppState) {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let library = device.makeDefaultLibrary() else {
            fatalError("Metal is not available on this device")
        }
        self.device = device
        self.queue = queue
        self.state = state
        do {
            ycbcrPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "ycbcrToRGB")!)
            reprojPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "reproject")!)
            modelInputPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "toModelInput")!)
            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = library.makeFunction(name: "displayVertex")
            desc.fragmentFunction = library.makeFunction(name: "displayFragment")
            desc.colorAttachments[0].pixelFormat = .bgra8Unorm
            displayPipeline = try device.makeRenderPipelineState(descriptor: desc)
        } catch {
            fatalError("Could not build Metal pipelines: \(error)")
        }
        super.init()
        CVMetalTextureCacheCreate(nil, nil, device, nil, &textureCache)
        session.delegate = self
    }

    // MARK: - Session

    func attach(to view: MTKView) {
        view.delegate = self
        start()
    }

    func start() {
        guard ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) else {
            state.fatalMessage = "This device has no LiDAR scanner.\nUse an iPhone Pro / iPad Pro with LiDAR."
            return
        }
        let config = ARWorldTrackingConfiguration()
        config.frameSemantics.insert(.sceneDepth)
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth) {
            config.frameSemantics.insert(.smoothedSceneDepth)
        }
        // The reconstructed mesh is not needed for camera-space reprojection.
        // Turn it on later for raycasts / painting styles onto surfaces:
        // config.sceneReconstruction = .mesh
        session.run(config)
    }

    func pause() {
        session.pause()
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        state.fatalMessage = "AR session failed: \(error.localizedDescription)"
    }

    func sessionWasInterrupted(_ session: ARSession) {
        hasPrev = false
    }

    // MARK: - Per frame

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        guard let frame = session.currentFrame, frame.timestamp != lastTimestamp else { return }

        let depthData = state.useSmoothedDepth ? (frame.smoothedSceneDepth ?? frame.sceneDepth) : frame.sceneDepth
        guard let depthData, let confidenceMap = depthData.confidenceMap else { return }

        let image = frame.capturedImage
        guard let yRef = makeTexture(image, .r8Unorm, plane: 0),
              let cRef = makeTexture(image, .rg8Unorm, plane: 1),
              let dRef = makeTexture(depthData.depthMap, .r32Float, plane: 0),
              let qRef = makeTexture(confidenceMap, .r8Uint, plane: 0),
              let yTex = CVMetalTextureGetTexture(yRef),
              let cTex = CVMetalTextureGetTexture(cRef),
              let dTex = CVMetalTextureGetTexture(dRef),
              let qTex = CVMetalTextureGetTexture(qRef) else { return }

        inFlight.wait()
        guard let cmd = queue.makeCommandBuffer(),
              let drawable = view.currentDrawable,
              let pass = view.currentRenderPassDescriptor else {
            inFlight.signal()
            return
        }
        lastTimestamp = frame.timestamp

        let width = CVPixelBufferGetWidthOfPlane(image, 0) / 2
        let height = CVPixelBufferGetHeightOfPlane(image, 0) / 2
        ensureTextures(width: width, height: height, depth: dTex)
        let curRGB = rgb[cur]
        let prevRGB = rgb[cur ^ 1]

        // Intrinsics are given for the full camera image; scale them to the working resolution.
        let K = frame.camera.intrinsics
        let s = Float(width) / Float(frame.camera.imageResolution.width)
        let k = SIMD4<Float>(K[0][0] * s, K[1][1] * s, K[2][0] * s, K[2][1] * s)
        let pose = frame.camera.transform   // camera -> world

        // 1. YCbCr -> RGB
        if let enc = cmd.makeComputeCommandEncoder() {
            enc.setComputePipelineState(ycbcrPipeline)
            enc.setTexture(yTex, index: 0)
            enc.setTexture(cTex, index: 1)
            enc.setTexture(curRGB, index: 2)
            dispatch(enc, ycbcrPipeline, width, height)
            enc.endEncoding()
        }

        // 1b. Style: if the model is idle, copy this camera frame into its input buffer (resized to the
        //     model's input size). The model runs after the GPU finishes, on the stylizer's own queue.
        let stylizeThisFrame = state.mode == .stylized && !state.style.isEmpty
        if stylizeThisFrame {
            stylizer.request(style: state.style, compute: state.compute)
        }
        var styleInput: CVPixelBuffer?
        var styleInputRef: CVMetalTexture?
        var textJob: TextJob?
        var iLow: CVPixelBuffer?
        var iLowRef: CVMetalTexture?
        if stylizeThisFrame, let buffer = stylizer.reserveInput() {
            if let ref = makeTexture(buffer, .bgra8Unorm, plane: 0, writable: true),
               let target = CVMetalTextureGetTexture(ref),
               let enc = cmd.makeComputeCommandEncoder() {
                enc.setComputePipelineState(modelInputPipeline)
                enc.setTexture(curRGB, index: 0)
                enc.setTexture(target, index: 1)
                dispatch(enc, modelInputPipeline, target.width, target.height)
                // Lai also needs this camera frame at half size. The same kernel resizes: at exactly half,
                // its bilinear sample at each output pixel centre is the 2×2 average (= the spec's area resize).
                if state.temporal != .off, let low = textRepair.makeLowBuffer(width: width / 2, height: height / 2),
                   let lowRef = makeTexture(low, .bgra8Unorm, plane: 0, writable: true),
                   let lowTex = CVMetalTextureGetTexture(lowRef) {
                    enc.setTexture(lowTex, index: 1)
                    dispatch(enc, modelInputPipeline, lowTex.width, lowTex.height)
                    iLow = low
                    iLowRef = lowRef
                }
                enc.endEncoding()
                styleInput = buffer
                styleInputRef = ref
                // Everything the text repair needs from this exact frame (see TextRepair.swift).
                let geometry = FrameGeometry(pose: pose, k: k, size: SIMD2(Float(width), Float(height)))
                if let luma = textRepair.copyLuma(image) {
                    textJob = TextJob(luma: luma,
                                      depth: DepthCopy(depth: depthData.depthMap, confidence: confidenceMap),
                                      geometry: geometry,
                                      boxes: textRepair.tracker.project(into: geometry),
                                      style: state.style,
                                      repair: state.textRepair,
                                      showBoxes: state.showBoxes,
                                      iLow: iLow,
                                      temporal: state.temporal)
                }
            } else {
                stylizer.cancel()
            }
        }

        // 2. Reproject the previous frame into this one.
        let stats = device.makeBuffer(length: 4 * MemoryLayout<UInt32>.stride, options: .storageModeShared)!
        memset(stats.contents(), 0, stats.length)
        let didWarp = hasPrev
        if didWarp, let prevDepth, let warped, let errTex, let enc = cmd.makeComputeCommandEncoder() {
            // X_prev = flip · T_prev⁻¹ · T_now · flip · X_cur   (flip converts between ARKit and CV camera axes)
            var u = ReprojUniforms(curToPrev: flipYZ * prevPose.inverse * pose * flipYZ,
                                   kCur: k, kPrev: prevK,
                                   size: SIMD2(Float(width), Float(height)),
                                   minConfidence: minConfidence,
                                   occRel: occlusionRelTolerance)
            enc.setComputePipelineState(reprojPipeline)
            enc.setTexture(dTex, index: 0)
            enc.setTexture(qTex, index: 1)
            enc.setTexture(prevDepth, index: 2)
            enc.setTexture(prevRGB, index: 3)
            enc.setTexture(curRGB, index: 4)
            enc.setTexture(warped, index: 5)
            enc.setTexture(errTex, index: 6)
            enc.setBytes(&u, length: MemoryLayout<ReprojUniforms>.stride, index: 0)
            enc.setBuffer(stats, offset: 0, index: 1)
            dispatch(enc, reprojPipeline, width, height)
            enc.endEncoding()
        }

        // 3. Draw. The Style view shows the newest text-repaired frame, else the newest model output
        //    (camera until the first one arrives).
        var styleBuffer: CVPixelBuffer?
        var styleRef: CVMetalTexture?
        if state.mode == .stylized, let raw = stylizer.latest(),
           let buffer = Optional(textRepair.latest() ?? raw), let ref = makeTexture(buffer, .bgra8Unorm, plane: 0) {
            styleBuffer = buffer
            styleRef = ref
        }
        let styleTex = styleRef.flatMap { CVMetalTextureGetTexture($0) }
        let shownMode: ViewMode = (state.mode == .stylized && styleTex == nil) ? .camera : state.mode

        pass.colorAttachments[0].loadAction = .dontCare   // the full-screen triangle covers every pixel
        if let enc = cmd.makeRenderCommandEncoder(descriptor: pass) {
            var u = DisplayUniforms(viewToImage: viewToImage(frame, view.drawableSize),
                                    mode: Int32(shownMode.rawValue),
                                    hasWarp: didWarp ? 1 : 0,
                                    depthMax: depthMaxMetres,
                                    errScale: errorDisplayGain)
            enc.setRenderPipelineState(displayPipeline)
            enc.setVertexBytes(&u, length: MemoryLayout<DisplayUniforms>.stride, index: 0)
            enc.setFragmentBytes(&u, length: MemoryLayout<DisplayUniforms>.stride, index: 0)
            enc.setFragmentTexture(curRGB, index: 0)
            enc.setFragmentTexture(dTex, index: 1)
            enc.setFragmentTexture(warped, index: 2)
            enc.setFragmentTexture(errTex, index: 3)
            enc.setFragmentTexture(styleTex, index: 4)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
        }

        // 4. Keep this frame's depth for the next frame's occlusion test.
        //    (ARKit recycles its pixel buffers, so copy into a texture we own.)
        if let prevDepth, let blit = cmd.makeBlitCommandEncoder() {
            blit.copy(from: dTex, to: prevDepth)
            blit.endEncoding()
        }

        cmd.present(drawable)

        // Textures made from pixel buffers must outlive the GPU work that uses them.
        let keepAlive: [Any?] = [yRef, cRef, dRef, qRef, styleInputRef, styleBuffer, styleRef, iLowRef]
        let report = frameCount % 15 == 0
        let tracking = Self.describe(frame.camera.trackingState)
        let depthSize = "\(dTex.width)×\(dTex.height)"
        let stylizer = self.stylizer
        let textRepair = self.textRepair
        let showStyleStatus = state.mode == .stylized
        cmd.addCompletedHandler { [weak self] _ in
            _ = keepAlive
            if let styleInput {
                // The GPU has finished writing it. Each output then goes on to the text repair.
                stylizer.run(styleInput, then: textJob.map { job in { textRepair.submit(styled: $0, job: job) } })
            }
            if report {
                var line = "tracking \(tracking) · depth \(depthSize)"
                if showStyleStatus {
                    line += "\n" + stylizer.statusLine + "\n" + textRepair.statusLine
                }
                if didWarp {
                    // stats: [0] Σ err with warp, [1] # unoccluded, [2] Σ err without warp, [3] # sampled (0–255 scale)
                    let p = stats.contents().bindMemory(to: UInt32.self, capacity: 4)
                    let valid = Double(max(p[1], 1)), total = Double(max(p[3], 1))
                    line += String(format: "\nmean |Δ| warp %.1f · no warp %.1f · occluded %.0f%%",
                                   Double(p[0]) / valid, Double(p[2]) / valid, 100 * (1 - Double(p[1]) / total))
                }
                DispatchQueue.main.async { self?.state.hud = line }
            }
            self?.inFlight.signal()
        }
        cmd.commit()

        prevPose = pose
        prevK = k
        cur ^= 1
        hasPrev = true
        frameCount += 1
    }

    // MARK: - Helpers

    private func dispatch(_ enc: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState, _ width: Int, _ height: Int) {
        let tw = pipeline.threadExecutionWidth
        let th = max(1, pipeline.maxTotalThreadsPerThreadgroup / tw)
        enc.dispatchThreads(MTLSize(width: width, height: height, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
    }

    private func makeTexture(_ buffer: CVPixelBuffer, _ format: MTLPixelFormat, plane: Int, writable: Bool = false) -> CVMetalTexture? {
        guard let textureCache else { return nil }
        let planar = CVPixelBufferIsPlanar(buffer)
        let w = planar ? CVPixelBufferGetWidthOfPlane(buffer, plane) : CVPixelBufferGetWidth(buffer)
        let h = planar ? CVPixelBufferGetHeightOfPlane(buffer, plane) : CVPixelBufferGetHeight(buffer)
        let attributes: CFDictionary? = writable
            ? [kCVMetalTextureUsage as String: MTLTextureUsage([.shaderRead, .shaderWrite]).rawValue] as CFDictionary
            : nil
        var texture: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(nil, textureCache, buffer, attributes, format, w, h, plane, &texture)
        return status == kCVReturnSuccess ? texture : nil
    }

    private func ensureTextures(width: Int, height: Int, depth: MTLTexture) {
        if rgb.first?.width != width || rgb.first?.height != height {
            rgb = (0..<2).map { _ in makeOwnedTexture(.rgba8Unorm, width, height) }
            warped = makeOwnedTexture(.rgba8Unorm, width, height)
            errTex = makeOwnedTexture(.rgba16Float, width, height)
            hasPrev = false
        }
        if prevDepth?.width != depth.width || prevDepth?.height != depth.height {
            prevDepth = makeOwnedTexture(.r32Float, depth.width, depth.height)
            hasPrev = false
        }
    }

    private func makeOwnedTexture(_ format: MTLPixelFormat, _ width: Int, _ height: Int) -> MTLTexture {
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
        desc.usage = [.shaderRead, .shaderWrite]
        desc.storageMode = .private
        return device.makeTexture(descriptor: desc)!
    }

    /// The camera image is landscape; the app is portrait. ARKit gives the image -> view mapping; we need the inverse.
    private func viewToImage(_ frame: ARFrame, _ viewport: CGSize) -> simd_float3x3 {
        let t = frame.displayTransform(for: .portrait, viewportSize: viewport).inverted()
        return simd_float3x3(SIMD3<Float>(Float(t.a), Float(t.b), 0),
                             SIMD3<Float>(Float(t.c), Float(t.d), 0),
                             SIMD3<Float>(Float(t.tx), Float(t.ty), 1))
    }

    private static func describe(_ state: ARCamera.TrackingState) -> String {
        switch state {
        case .normal: return "normal"
        case .notAvailable: return "not available"
        case .limited(.initializing): return "initializing"
        case .limited(.excessiveMotion): return "moving too fast"
        case .limited(.insufficientFeatures): return "too few features"
        case .limited(.relocalizing): return "relocalizing"
        case .limited: return "limited"
        }
    }
}
