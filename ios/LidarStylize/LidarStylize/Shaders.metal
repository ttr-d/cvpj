#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// Uniforms: must match DisplayUniforms / ReprojUniforms in Renderer.swift.
// ---------------------------------------------------------------------------

struct DisplayUniforms {          // 64 bytes
    float3x3 viewToImage;
    int      mode;
    int      hasWarp;
    float    depthMax;
    float    errScale;
};

struct ReprojUniforms {           // 112 bytes
    float4x4 curToPrev;           // current camera -> previous camera, CV axes (x right, y down, z forward)
    float4   kCur;                // fx, fy, cx, cy (working-resolution pixels)
    float4   kPrev;
    float2   size;                // working resolution
    uint     minConfidence;
    float    occRel;
};

constexpr sampler linearClamp(filter::linear, address::clamp_to_edge);
constexpr sampler nearestClamp(filter::nearest, address::clamp_to_edge);  // depth: never blend across edges

// ---------------------------------------------------------------------------
// 1. Camera YCbCr (full range, BT.601) -> RGB at working resolution.
//    Sampling at output-pixel centres with a linear filter averages 2×2 input pixels.
// ---------------------------------------------------------------------------

kernel void ycbcrToRGB(texture2d<float, access::sample> yTex   [[texture(0)]],
                       texture2d<float, access::sample> cTex   [[texture(1)]],
                       texture2d<float, access::write>  outTex [[texture(2)]],
                       uint2 gid [[thread_position_in_grid]])
{
    uint W = outTex.get_width(), H = outTex.get_height();
    if (gid.x >= W || gid.y >= H) return;
    float2 uv = (float2(gid) + 0.5) / float2(float(W), float(H));

    const float4x4 ycbcrToRGB = float4x4(float4( 1.0000,  1.0000,  1.0000, 0.0),
                                         float4( 0.0000, -0.3441,  1.7720, 0.0),
                                         float4( 1.4020, -0.7141,  0.0000, 0.0),
                                         float4(-0.7010,  0.5291, -0.8860, 1.0));
    float  y    = yTex.sample(linearClamp, uv).r;
    float2 cbcr = cTex.sample(linearClamp, uv).rg;
    float3 rgb  = (ycbcrToRGB * float4(y, cbcr, 1.0)).rgb;
    outTex.write(float4(saturate(rgb), 1.0), gid);
}

// ---------------------------------------------------------------------------
// 1b. Camera RGB -> the style model's input buffer (BGRA pixel buffer, any size).
//     Writing float4(r, g, b, a) to a bgra8Unorm texture stores the channels in BGRA order.
// ---------------------------------------------------------------------------

kernel void toModelInput(texture2d<float, access::sample> src [[texture(0)]],
                         texture2d<float, access::write>  dst [[texture(1)]],
                         uint2 gid [[thread_position_in_grid]])
{
    uint W = dst.get_width(), H = dst.get_height();
    if (gid.x >= W || gid.y >= H) return;
    float2 uv = (float2(gid) + 0.5) / float2(float(W), float(H));
    dst.write(float4(src.sample(linearClamp, uv).rgb, 1.0), gid);
}

// ---------------------------------------------------------------------------
// 2. Depth-based reprojection. Replaces s3a_flow.py (RAFT + warp + occlusion):
//
//    X      = z · K⁻¹ · [u, v, 1]          lift the pixel to 3D with LiDAR depth
//    X_prev = curToPrev · X                 move it into the previous camera
//    p_prev = K_prev · X_prev / z_prev      project -> where this pixel was last frame
//
//    Occluded / unreliable when: no depth, low LiDAR confidence, outside the
//    previous frame, or the previous depth map disagrees (something was in front).
//
//    errTex: r = mean |cur - warped prev|   (this is `err` in methods.t2_alpha, /255)
//            g = mean |cur - prev| with no motion compensation, for comparison
//            b = 1 if occluded
// ---------------------------------------------------------------------------

static inline float meanAbs(float3 a, float3 b)
{
    float3 d = abs(a - b);
    return (d.x + d.y + d.z) / 3.0;
}

kernel void reproject(texture2d<float, access::sample> curDepth  [[texture(0)]],
                      texture2d<uint,  access::read>   curConf   [[texture(1)]],
                      texture2d<float, access::sample> prevDepth [[texture(2)]],
                      texture2d<float, access::sample> prevRGB   [[texture(3)]],
                      texture2d<float, access::read>   curRGB    [[texture(4)]],
                      texture2d<float, access::write>  warped    [[texture(5)]],
                      texture2d<float, access::write>  errTex    [[texture(6)]],
                      constant ReprojUniforms &U                 [[buffer(0)]],
                      device atomic_uint *stats                  [[buffer(1)]],
                      uint2 gid [[thread_position_in_grid]])
{
    if (float(gid.x) >= U.size.x || float(gid.y) >= U.size.y) return;
    float2 p  = float2(gid) + 0.5;
    float2 uv = p / U.size;

    // LiDAR depth (metres along the optical axis) and its confidence at this pixel.
    float z = curDepth.sample(nearestClamp, uv).r;
    uint2 cw = uint2(curConf.get_width(), curConf.get_height());
    uint conf = curConf.read(min(uint2(uv * float2(cw)), cw - 1)).r;

    // Lift, move, project.
    float3 X  = float3((p.x - U.kCur.z) / U.kCur.x * z,
                       (p.y - U.kCur.w) / U.kCur.y * z,
                       z);
    float4 Xp = U.curToPrev * float4(X, 1.0);
    float2 pp = float2(U.kPrev.x * Xp.x / Xp.z + U.kPrev.z,
                       U.kPrev.y * Xp.y / Xp.z + U.kPrev.w);
    float2 uvp = pp / U.size;

    bool inside   = Xp.z > 1e-3 && all(uvp >= 0.0) && all(uvp <= 1.0);
    float zPrev   = prevDepth.sample(nearestClamp, uvp).r;
    bool occluded = z <= 0.0 || conf < U.minConfidence || !inside ||
                    abs(zPrev - Xp.z) > U.occRel * Xp.z + 0.02;

    float3 cur   = curRGB.read(gid).rgb;
    float3 warp  = prevRGB.sample(linearClamp, uvp).rgb;
    float3 same  = prevRGB.sample(linearClamp, uv).rgb;
    float  eWarp = occluded ? 0.0 : meanAbs(cur, warp);
    float  eNone = meanAbs(cur, same);

    warped.write(float4(warp, occluded ? 0.0 : 1.0), gid);
    errTex.write(float4(eWarp, eNone, occluded ? 1.0 : 0.0, 1.0), gid);

    // Statistics on a 1-in-16 pixel grid (keeps atomic traffic low).
    // [0] Σ err with warp, [1] # unoccluded, [2] Σ err without warp (same pixels), [3] # sampled
    if ((gid.x & 3) == 0 && (gid.y & 3) == 0) {
        atomic_fetch_add_explicit(&stats[3], 1u, memory_order_relaxed);
        if (!occluded) {
            atomic_fetch_add_explicit(&stats[0], uint(eWarp * 255.0 + 0.5), memory_order_relaxed);
            atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&stats[2], uint(eNone * 255.0 + 0.5), memory_order_relaxed);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Display: one full-screen triangle; the view -> image transform rotates the
//    landscape camera image into the portrait screen (and crops to fill it).
// ---------------------------------------------------------------------------

struct VOut {
    float4 position [[position]];
    float2 uv;      // normalised camera-image coordinates
};

vertex VOut displayVertex(uint vid [[vertex_id]],
                          constant DisplayUniforms &U [[buffer(0)]])
{
    float2 p = float2(float((vid << 1) & 2), float(vid & 2));   // (0,0) (2,0) (0,2)
    VOut o;
    o.position = float4(p * 2.0 - 1.0, 0.0, 1.0);
    float2 viewUV = float2(p.x, 1.0 - p.y);                      // top-left origin
    o.uv = (U.viewToImage * float3(viewUV, 1.0)).xy;
    return o;
}

// Polynomial approximation of the Turbo colour map (blue -> green -> yellow -> red).
static float3 turbo(float x)
{
    const float4 kR4 = float4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
    const float4 kG4 = float4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
    const float4 kB4 = float4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
    const float2 kR2 = float2(-152.94239396, 59.28637943);
    const float2 kG2 = float2(4.27729857, 2.82956604);
    const float2 kB2 = float2(-89.90310912, 27.34824973);
    x = saturate(x);
    float4 v4 = float4(1.0, x, x * x, x * x * x);
    float2 v2 = v4.zw * v4.z;
    return saturate(float3(dot(v4, kR4) + dot(v2, kR2),
                           dot(v4, kG4) + dot(v2, kG2),
                           dot(v4, kB4) + dot(v2, kB2)));
}

fragment float4 displayFragment(VOut in [[stage_in]],
                                constant DisplayUniforms &U [[buffer(0)]],
                                texture2d<float> rgbTex    [[texture(0)]],
                                texture2d<float> depthTex  [[texture(1)]],
                                texture2d<float> warpedTex [[texture(2)]],
                                texture2d<float> errTex    [[texture(3)]],
                                texture2d<float> styleTex  [[texture(4)]])
{
    const float3 magenta = float3(0.85, 0.0, 0.85);
    if (U.mode == 6) return float4(styleTex.sample(linearClamp, in.uv).rgb, 1.0);  // Style (AesFA output)
    float3 rgb = rgbTex.sample(linearClamp, in.uv).rgb;

    if (U.mode == 0) return float4(rgb, 1.0);                                   // RGB
    float3 depthColor = turbo(depthTex.sample(nearestClamp, in.uv).r / U.depthMax);
    if (U.mode == 1) return float4(depthColor, 1.0);                            // Depth
    if (U.mode == 2) return float4(mix(rgb, depthColor, 0.5), 1.0);             // Mix

    if (U.hasWarp == 0) return float4(rgb * 0.5, 1.0);                          // first frame
    if (U.mode == 3) {                                                          // Warp
        float4 w = warpedTex.sample(linearClamp, in.uv);
        return float4(w.a > 0.5 ? w.rgb : mix(w.rgb, magenta, 0.6), 1.0);
    }
    float4 e = errTex.sample(nearestClamp, in.uv);
    if (U.mode == 4) return float4(e.b > 0.5 ? magenta * 0.4 : turbo(e.r * U.errScale), 1.0);  // Err
    return float4(turbo(e.g * U.errScale), 1.0);                                              // Err0
}
