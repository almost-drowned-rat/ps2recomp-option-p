#version 450
// A GS vertex: position in pixels, colour 0-255 (normalised by the attribute
// format), texture coordinate S, T, Q. The GS samples a pixel at its whole
// coordinates and Vulkan at its centre, so positions move half a pixel.

layout(location = 0) in vec2 position;
layout(location = 1) in vec4 colour;
layout(location = 2) in vec3 stq;
layout(location = 3) in uint z;     // the GS's Z, unsigned; larger is nearer
layout(location = 4) in float fog;  // F, 0-1
// A sprite on a target drawn larger: the S, T the GS reads at its first and
// last pixels (s0, t0, s1, t1) - the texture coordinates kept inside them.
layout(location = 5) in vec4 range;
// A palettized texture's CLUT: its first entry in the ring, CSA, 8-bit (gs.frag's draw_clut) - each primitive its
// own, so draws with different CLUTs share a batch (agent L, 2026-11-22: ZOE ended ~70 % of its batches on a new CLUT).
layout(location = 6) in uint clut;

layout(push_constant) uniform Target {
    vec2 size;          // the target, in pixels
} target;

layout(location = 0) out vec4 shade;
// The GS interpolates S, T and Q linearly across the screen and divides per
// pixel: no perspective correction of its own.
layout(location = 1) noperspective out vec3 coordinate;
layout(location = 2) noperspective out float fog_out;
layout(location = 3) flat out vec4 range_out;
layout(location = 4) flat out uint clut_out;
// The position in GS pixels: its steps an image pixel give the target's own internal resolution (gs.frag's
// g_to_sample - the texture's may differ: a shadow drawn at 1x, sampled into a picture drawn larger).
layout(location = 5) noperspective out vec2 gs_at;

void main() {
    vec2 ndc = (position + 0.5) / target.size * 2.0 - 1.0;
    gl_Position = vec4(ndc, float(z) / 4294967296.0, 1.0);
    gs_at = position;
    shade = colour;
    coordinate = stq;
    fog_out = fog;
    range_out = range;
    clut_out = clut & 0xFFFFFF00u;      // (its low byte F: gs_renderer.cpp's PackedVertex::fog_clut)
}
