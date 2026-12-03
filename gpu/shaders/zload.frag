#version 450
#extension GL_GOOGLE_include_directive : require
// A depth buffer brought up to date from the colour target over the same memory, at the internal resolution
// (GsRenderer::ConvertTargetToDepth; zconvert.comp the other way): drawn over the image (date.vert's triangle),
// every pixel's Z the colour target's bytes at the same word of memory - Z24 its low three - as the depth
// (Z / 2^32, as depth_load.frag). Pixels outside the rows asked for, or with no target pixel, are left alone.

layout(set = 0, binding = 0) uniform sampler2D colour;

layout(push_constant) uniform Params {
    uint bp, bw, src_psm;               // the colour target: base (blocks), FBW, its PSM; the depth buffer's base
    uint z_psm;                         // the depth buffer's PSM (Z32, Z24)
    uint row0, rows;                    // the GS rows brought up to date
    uint src_w, src_h;                  // the target's size in GS pixels
    uint scale_x, scale_y;              // both images' internal resolution (scale.glsl)
    uint z_bw;                          // the depth buffer's FBW (the target's, bw, may differ: its own layout)
} p;

#include "scale.glsl"
#include "zviews.glsl"

void main() {
    const uvec2 i = uvec2(gl_FragCoord.xy);
    const uvec2 q = uvec2(max(p.scale_x, 1024u), max(p.scale_y, 1024u));
    const uvec2 pixel = ScaleBack(i, q);
    if (pixel.y < p.row0 || pixel.y >= p.row0 + p.rows) discard;
    uvec2 sub, span;
    ScaleCore(i, pixel, q, sub, span);
    const uvec2 s = PixelOf(WordOf(p.bp, p.z_bw, p.z_psm, pixel), p.bp, p.bw, p.src_psm);
    ivec2 at;
    if (!SquareAt(s, sub, span, q, uvec2(p.src_w, p.src_h), textureSize(colour, 0), at)) discard;
    uint v = packUnorm4x8(texelFetch(colour, at, 0));
    if (p.z_psm == PSMZ24) v &= 0xFFFFFFu;
    gl_FragDepth = float(v) * (1.0 / 4294967296.0);
}
