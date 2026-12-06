#version 450
#extension GL_GOOGLE_include_directive : require
// A Z24 depth buffer's bytes changed in place as a colour draw through its CT24 view would change them
// (GsRenderer::PointwiseDepth): one blend of a constant source over every byte - where the batch covers whole pages of
// that view, the result is the same whichever layout holds the bytes. God of War II takes its depth buffer through a
// CT24 view and back twice a picture for this (Z -> C, strips of Cs - Cd, C -> Z: three full-size passes each trip).
// Drawn over the depth buffer (date.vert's triangle), its depth before sampled from a copy (set 0).
//
// At an internal resolution each image pixel takes the depth the round trip would have given it: the view's image
// pixel zload.frag would read for it (C -> Z), and the depth's image pixel zconvert.comp filled that view pixel from
// (Z -> C) - not always its own where a GS pixel's square is not the same size in both layouts (a fractional scale:
// P1 12-04, 5x 0/63 with the image pixel's own, ~8 k pixels a picture).

layout(set = 0, binding = 0) uniform sampler2D depth;      // Z / 2^32, as before this pass
#ifdef ZOP_TABLE
// The mapping below worked out once (zop_table.comp): each image pixel's source x | y << 16, ~0 left as it was.
layout(set = 1, binding = 0, r32ui) uniform readonly uimage2D table;
#endif

layout(push_constant) uniform Params {
    uint ops;       // the blend's A (bits 0-1), B (2-3), D (6-7): 0 Cs, 1 Cd, 2 zero; bit 8 COLCLAMP
    uint cs;        // the source's RGB (low three bytes)
    uint bp, bw;    // the depth buffer's base (blocks) and FBW - its CT24 view's the same
    uint w, h;      // its size in GS pixels - the view's the same
    uint scale_x, scale_y;      // the internal resolution (scale.glsl)
} p;

#include "scale.glsl"
#include "zviews.glsl"

uint Pick(uint sel, uint cs, uint cd) { return sel == 0u ? cs : sel == 1u ? cd : 0u; }

void main() {
    const uvec2 i = uvec2(gl_FragCoord.xy);
#ifdef ZOP_TABLE
    const uint entry = imageLoad(table, ivec2(i)).r;
    if (entry == 0xFFFFFFFFu) {
        gl_FragDepth = texelFetch(depth, ivec2(i), 0).r;
        return;
    }
    const ivec2 at_depth = ivec2(int(entry & 0xFFFFu), int(entry >> 16u));
#else
    const uvec2 q = uvec2(max(p.scale_x, 1024u), max(p.scale_y, 1024u));
    const ivec2 size = textureSize(depth, 0);
    const uvec2 limit = uvec2(p.w, p.h);
    // C -> Z (zload.frag): the view's image pixel for this one.
    const uvec2 pixel = ScaleBack(i, q);
    uvec2 sub, span;
    ScaleCore(i, pixel, q, sub, span);
    const uvec2 v = PixelOf(WordOf(p.bp, p.bw, PSMZ24, pixel), p.bp, p.bw, 0x01u);
    ivec2 at_view;
    if (!SquareAt(v, sub, span, q, limit, size, at_view)) {
        // (zload.frag leaves it alone: the depth as it was.)
        gl_FragDepth = texelFetch(depth, ivec2(i), 0).r;
        return;
    }
    // Z -> C (zconvert.comp): the depth's image pixel that view pixel was filled from.
    const uvec2 view_pixel = ScaleBack(uvec2(at_view), q);
    uvec2 sub2, span2;
    ScaleCore(uvec2(at_view), view_pixel, q, sub2, span2);
    const uvec2 s = PixelOf(WordOf(p.bp, p.bw, 0x01u, view_pixel), p.bp, p.bw, PSMZ24);
    ivec2 at_depth;
    if (!SquareAt(s, sub2, span2, q, limit, size, at_depth)) at_depth = ivec2(i);
#endif
    const float d = texelFetch(depth, at_depth, 0).r;
    const uint z = d >= 1.0 ? 0xFFFFFFFFu : uint(d * 4294967296.0);
    uint result = 0u;
    for (uint k = 0u; k < 3u; ++k) {
        const uint cd = (z >> (8u * k)) & 0xFFu, cs = (p.cs >> (8u * k)) & 0xFFu;
        // (A - B) * FIX 0x80 >> 7 + D: (A - B) + D, then COLCLAMP's clamp or the low byte.
        int r = int(Pick(p.ops & 3u, cs, cd)) - int(Pick((p.ops >> 2) & 3u, cs, cd)) +
                int(Pick((p.ops >> 6) & 3u, cs, cd));
        r = (p.ops & 256u) != 0u ? clamp(r, 0, 255) : (r & 255);
        result |= uint(r) << (8u * k);
    }
    gl_FragDepth = float(result) * (1.0 / 4294967296.0);
}
