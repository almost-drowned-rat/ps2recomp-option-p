#version 450
// The GS's per-pixel work, in its own terms (0-255, with 0x80 as 1.0 where it
// multiplies): the texture function, then the alpha test. Blending is the
// fixed-function blender's; the GS's factor - source alpha or FIX over 128 -
// goes out as the second output (dual-source blending), since the alpha
// written is the source alpha as it is. Compiled a second time with
// SINGLE_OUTPUT for devices without dual-source blending, and a third with
// SHADER_BLEND: the GS's blend done here, from a copy of the target - for a
// factor the blender cannot have (FIX over 0x80: more than 1.0, which a
// fixed-point target clamps to 1).
#extension GL_GOOGLE_include_directive : require
#ifdef SHADER_BLEND
#define SINGLE_OUTPUT
layout(set = 2, binding = 0) uniform sampler2D destination;
// SOFT DATE's count of passing taps a pixel (softdate.comp), where its radius reads 255; else the copy's words.
layout(set = 2, binding = 1) uniform usampler2D destination_count;
#endif
#include "scale.glsl"

layout(location = 0) in vec4 shade;
layout(location = 1) noperspective in vec3 coordinate;
layout(location = 2) noperspective in float fog;
layout(location = 3) flat in vec4 range;   // a sprite's S, T at its first and last pixels (gs.vert)
layout(location = 4) flat in uint draw_clut;    // the primitive's CLUT in the ring (gs.vert; was p.clut)
layout(location = 5) noperspective in vec2 gs_at;   // the position in GS pixels (gs.vert)

layout(set = 0, binding = 0) uniform sampler2D texture_image;
// The same image's texels as 32-bit words (R in bits 0-7, A in 24-31): the
// four texels a bilinear sample mixes in one gather - one read of the
// texture rather than four (Sample).
layout(set = 0, binding = 1) uniform usampler2D texture_words;
// The GPU's CLUT (decode.comp's), 256 entries as the GS expands them: a target
// read as PSMT8H (tex_format 4) indexes it by its alpha byte.
layout(std430, set = 1, binding = 0) readonly buffer Clut { uint clut[256]; };
// CLUTs as the GS model held them when draws were made (GsRenderer::ClutVersion), 256 entries each: a
// palettized texture decoded as indices (tex_format 5) looks its texels up in the draw's (p.clut).
layout(std430, set = 1, binding = 1) readonly buffer ClutRing { uint ring[]; };

layout(push_constant) uniform Params {
    layout(offset = 16) uint textured;
    uint tfx;           // 0 MODULATE, 1 DECAL, 2 HIGHLIGHT, 3 HIGHLIGHT2
    uint tcc;           // the texel's alpha counts
    uint atst;          // 0 NEVER, 1 ALWAYS, 2 LESS, 3 LEQUAL, 4 EQUAL, 5 GEQUAL, 6 GREATER, 7 NOTEQUAL
    uint aref;
    uint fix_factor;    // blend with FIX rather than the source alpha
    uint fix;
    uint afail;         // which pixels this pass draws: 0 passing, 1 failing, 2 all
    uint fge;           // fog
    uint fogcol;        // FOGCOL, R G B in bytes 0-2
    uint pabe;          // which pixels this pass draws: 0 all, 1 As >= 0x80, 2 As < 0x80
    uint bilinear;      // bit 0: the four texels around, else the nearest; bits 1 and on: Mip
    uint wms, wmt;      // CLAMP: 0 REPEAT, 1 CLAMP, 2 REGION_CLAMP, 3 REGION_REPEAT
    uint minu, maxu, minv, maxv;
    uint tw, th;        // TEX0's size (0: the image's own)
    uint tex_format;    // a target read as 0 32-bit, 1 24-bit, 2 16-bit texels, 4 PSMT8H through the CLUT
    uint texa;          // TEXA: TA0 in bits 0-7, TA1 8-15, AEM 16
    uint image_size;    // the bound image's size in its pixels, width in bits 0-15, height 16-31 - not
                        // asked of the image (textureSize: a sampler's message per pixel on some GPUs)
    uint logic;         // FBMSK masking part of a channel: 1 the AND pass, 2 the OR pass, 0 neither
    uint keep;          // ...the bits FBMSK keeps, RGBA bytes as the target holds them
    uint scale;         // a target drawn larger (the internal resolution): its pixels to a GS texel, in
                        // 1/1024ths (scale.glsl), columns in bits 0-15, rows 16-31
    uint blend_ops;     // bits 0-7, SHADER_BLEND: ALPHA's A, B, C, D, two bits each; 8-15: Snap (2: on);
                        // 16: a 16-bit target (five bits a channel stored)
    uint clut;          // tex_format 5: the CLUT's first entry in `ring` (bits 0-21), CSA (22-26), 8-bit indices (27)
} p;

// What a draw may use, from its parameters (gs_renderer.cpp's Features): a
// pipeline made for a kind of draw leaves out the rest - the same results,
// the work and registers of what it never does gone (an integrated GPU's
// time at 2x was this shader's: the whole of it, everything a draw might
// do, for every pixel). Everything by default: the shader as it is.
layout(constant_id = 0) const uint kFeatures = 0xFFFFFFFFu;
const uint kTextured = 1u, kReplaced = 2u, kMip = 4u, kLinear = 8u, kExpand = 16u, kFine = 32u, kSnap = 64u,
           kFog = 128u, kAlphaTest = 256u, kPabe = 512u, kLogic = 1024u, kSixteen = 2048u;
bool Has(uint feature) { return (kFeatures & feature) != 0u; }
const float kEdge = 1.0 / 16384.0;       // Sample's nudge past a texel's edge

float Ta0() { return float(p.texa & 255u); }
float Ta1() { return float((p.texa >> 8) & 255u); }
bool Aem() { return ((p.texa >> 16) & 1u) != 0u; }
ivec2 ImageSize() { return ivec2(int(p.image_size & 0xFFFFu), int(p.image_size >> 16)); }

// A target drawn larger: its pixels to a GS texel, each way (scale.glsl's
// 1/1024ths; 1024 where none can be).
uvec2 Scale() { return Has(kFine) ? uvec2(p.scale & 0xFFFFu, p.scale >> 16) : uvec2(1024u); }
bool Upscaled() { return any(greaterThan(Scale(), uvec2(1024u))); }

// A texel coordinate wrapped as CLAMP says, as the software GS's Wrap. A
// target drawn larger (Fine) is addressed in its own pixels: its size and a
// region's bounds scaled (q: the axis's scale); REGION_REPEAT's masks do not
// scale (Texel takes those in GS texels).
int Wrap(int i, int size, uint mode, uint lo, uint hi, uint q) {
    // (A power of two - TEX0's sizes are, and a target drawn at 2x or 4x -
    // wraps by its mask, the same for negative i: two integer divisions a
    // call otherwise, four calls a bilinear pixel.)
    if (mode == 0u) return q == 1024u || (size & (size - 1)) == 0 ? (i & (size - 1)) : ((i % size) + size) % size;
    if (mode == 1u) return clamp(i, 0, size - 1);
    if (mode == 2u) return clamp(i, int(ScaleEdge(lo, q)), int(ScaleEdge(hi + 1u, q)) - 1);
    return (i & int(lo)) | int(hi);
}

// Whether the texture is a target drawn larger, addressed in its own pixels.
bool Fine() { return Upscaled() && p.wms != 3u && p.wmt != 3u; }

ivec2 TextureSize() {
    return p.tw != 0u ? ivec2(int(p.tw), int(p.th)) : ImageSize();
}

// A texel as the GS expands it: TEXA's alpha for 24- and 16-bit texels, a
// target read as PSMT8H through the CLUT.
vec4 Expand(vec4 t) {
    if (!Has(kExpand)) return t;
    if (p.tex_format == 4u) {                       // PSMT8H: the alpha byte indexes the CLUT
        const uint c = clut[uint(t.a) & 255u];
        return vec4(float(c & 255u), float((c >> 8) & 255u), float((c >> 16) & 255u), float(c >> 24));
    }
    if (p.tex_format == 5u) {                       // indices: the draw's CLUT, a 4-bit one at CSA's row
        const uint i = uint(t.a) & 255u;
        const uint at = ((draw_clut >> 27) & 1u) != 0u ? i : (((draw_clut >> 22) & 31u) * 16u + (i & 15u)) & 255u;
        // (Its first entry: bits 8-21, and bit 22 of it in bit 28 - gs_renderer.cpp's ClutWord.)
        const uint c = ring[(draw_clut & 0x3FFF00u) + (((draw_clut >> 28) & 1u) << 22) + at];
        return vec4(float(c & 255u), float((c >> 8) & 255u), float((c >> 16) & 255u), float(c >> 24));
    }
    bool black = t.r + t.g + t.b == 0.0;
    if (p.tex_format == 1u) {                       // 24-bit: TEXA's alpha
        t.a = (Aem() && black) ? 0.0 : Ta0();
    } else if (p.tex_format == 2u) {                // 16-bit: 5 bits a channel, alpha by its bit
        bool bit = t.a >= 128.0;
        t.rgb = floor(t.rgb / 8.0) * 8.0;
        black = t.r + t.g + t.b == 0.0;
        t.a = bit ? Ta1() : ((Aem() && black) ? 0.0 : Ta0());
    }
    return t;
}

vec4 Fetch(ivec2 at) { return Expand(floor(texelFetch(texture_image, at, 0) * 255.0 + 0.5)); }
vec4 Unpack(uint w) { return Expand(vec4(float(w & 255u), float((w >> 8) & 255u), float((w >> 16) & 255u), float(w >> 24))); }

vec4 Texel(int u, int v) {
    const bool fine = Fine();
    const uvec2 q = fine ? Scale() : uvec2(1024u);
    const ivec2 size = fine ? ivec2(ScaleSize(uvec2(TextureSize()), q)) : TextureSize();
    ivec2 at = ivec2(Wrap(u, size.x, p.wms, p.minu, p.maxu, q.x), Wrap(v, size.y, p.wmt, p.minv, p.maxv, q.y));
    if (!fine) at &= 2047;
    // A target drawn larger with REGION_REPEAT: the GS texel, and the middle
    // of its square.
    if (!fine && Upscaled()) at = ivec2(ScaleMid(uvec2(at), Scale()));
    // A target may be smaller than TEX0 says: what lies beyond is not drawn here.
    at = min(at, ImageSize() - 1);
    return Fetch(at);
}

// A texel of mipmap level n (n > 0: a texture from memory, never a target):
// TW-n by TH-n, below the levels before it at the image's left edge
// (gs_renderer.cpp's TextureFromMemory), a region's bounds shifted as its
// coordinates are.
vec4 Texel(int u, int v, int n) {
    if (n == 0) return Texel(u, v);
    const ivec2 size = max(TextureSize() >> n, ivec2(1));
    ivec2 at = ivec2(Wrap(u, size.x, p.wms, p.minu >> n, p.maxu >> n, 1024u),
                     Wrap(v, size.y, p.wmt, p.minv >> n, p.maxv >> n, 1024u));
    at = clamp(at, ivec2(0), size - 1);
    for (int i = 0; i < n; ++i) at.y += max(TextureSize().y >> i, 1);
    return Fetch(at);
}

// Texel's addresses for the four texels around (u0, v0) in level n, worked
// out together (x0, x1, y0, y1): a bilinear sample otherwise repeats the
// size, wrap and mip work four times. The same texels as Texel's.
ivec4 Neighbours(ivec2 i0, int n) {
    const bool fine = n == 0 && Fine();
    const uvec2 q = fine ? Scale() : uvec2(1024u);
    const ivec2 size = fine ? ivec2(ScaleSize(uvec2(TextureSize()), q))
                            : n == 0 ? TextureSize() : max(TextureSize() >> n, ivec2(1));
    ivec2 a = ivec2(Wrap(i0.x, size.x, p.wms, p.minu >> n, p.maxu >> n, q.x),
                    Wrap(i0.y, size.y, p.wmt, p.minv >> n, p.maxv >> n, q.y));
    ivec2 b = ivec2(Wrap(i0.x + 1, size.x, p.wms, p.minu >> n, p.maxu >> n, q.x),
                    Wrap(i0.y + 1, size.y, p.wmt, p.minv >> n, p.maxv >> n, q.y));
    if (n == 0) {
        if (!fine) { a &= 2047; b &= 2047; }
        if (!fine && Upscaled()) { a = ivec2(ScaleMid(uvec2(a), Scale())); b = ivec2(ScaleMid(uvec2(b), Scale())); }
        a = min(a, ImageSize() - 1);
        b = min(b, ImageSize() - 1);
    } else {
        a = clamp(a, ivec2(0), size - 1);
        b = clamp(b, ivec2(0), size - 1);
        int offset = 0;
        for (int i = 0; i < n; ++i) offset += max(TextureSize().y >> i, 1);
        a.y += offset;
        b.y += offset;
    }
    return ivec4(a.x, b.x, a.y, b.y);
}

// The texel at (u, v) in level 0's texels, in level n: the nearest, or the
// four around (u - 0.5, v - 0.5) mixed per channel as the GS mixes them: in
// sixteenths (its coordinates' 4 fractional bits), each step truncated - a
// game that filters its last frame back in relies on the loss (the software
// GS's Texel).
// From this fragment's texel coordinate to the one at its GS pixel's own sample point (main; GS texels).
vec2 g_to_sample = vec2(0.0);

vec4 Sample(vec2 uv, int n, bool linear) {
    const vec2 gs_uv = uv;                          // in GS texels
    if (Fine()) uv *= vec2(Scale()) / 1024.0;       // in the target's own pixels
    uv /= float(1 << n);
    // A coordinate the GS has on a texel's edge (its fixed point: sprites'
    // texels one to a pixel) comes out of the GPU's interpolation a hair to
    // either side, as the GPU rounds: nudged on (kEdge: about a float's
    // last bit at a coordinate of 1024 - larger nudges took coordinates
    // genuinely just short of an edge over it too), every GPU takes the same
    // texel.
    if (!linear) {
        ivec2 at = ivec2(floor(uv + kEdge));
        // A target drawn larger, nearest: an image pixel of the GS texel the GS takes for the GS pixel this image
        // pixel is of - the coordinate at that pixel's own sample point (g_to_sample: GS pixel x owns the image
        // pixels sampling it at s in [x, x + 1), scale.glsl, and samples at x). The image pixel under the
        // coordinate is that texel's but within an image pixel of its edges, and there it could be the
        // neighbour's: a sprite copying 8 texels over at 2.8125 x reads 22.5 image pixels over, and each 8-wide
        // strip's last image column took the strip beside it - God of War II's comb at 1440x1080, green dashes
        // over the picture (the maintainer's play session, 2026-11-27).
        if (n == 0 && Fine()) {
            const uvec2 q = Scale();
            const ivec2 size = TextureSize();
            const ivec2 texel = ivec2(floor(gs_uv - g_to_sample + kEdge));
            if (texel.x >= 0 && texel.x < size.x) {
                const int lo = int(ScaleEdge(uint(texel.x), q.x)), hi = int(ScaleEdge(uint(texel.x + 1), q.x));
                at.x = clamp(at.x, lo, max(hi, lo + 1) - 1);
            }
            if (texel.y >= 0 && texel.y < size.y) {
                const int lo = int(ScaleEdge(uint(texel.y), q.y)), hi = int(ScaleEdge(uint(texel.y + 1), q.y));
                at.y = clamp(at.y, lo, max(hi, lo + 1) - 1);
            }
        }
        return Texel(at.x, at.y, n);
    }
    const ivec2 xy = ivec2(floor((uv - 0.5) * 16.0 + kEdge * 16.0));
    const ivec2 i0 = xy >> 4;
    const vec4 f = vec4(xy & 15, 0, 0);
    const ivec4 at = Neighbours(i0, n);
    vec4 c00, c10, c01, c11;
    if (at.y == at.x + 1 && at.w == at.z + 1) {
        // Side by side in the image (almost always - not where a wrap or a
        // clamp parts them): gathered at the corner they share.
        const uvec4 w = textureGather(texture_words, vec2(at.yw) / vec2(ImageSize()), 0);
        c01 = Unpack(w.x);
        c11 = Unpack(w.y);
        c10 = Unpack(w.z);
        c00 = Unpack(w.w);
    } else {
        c00 = Fetch(at.xz);
        c10 = Fetch(at.yz);
        c01 = Fetch(at.xw);
        c11 = Fetch(at.yw);
    }
    const vec4 top = c00 + floor((c10 - c00) * f.x / 16.0), bottom = c01 + floor((c11 - c01) * f.x / 16.0);
    return top + floor((bottom - top) * f.y / 16.0);
}

// A texture pack's replacement (GsRenderer::UploadReplacement): finer than
// the GS's TW x TH, with mipmap levels of its own (levels - 1 in tex_format's
// bits 9-11), its texels RGBA as they are (alpha 0x80 is 1.0, as the GS's). Placed
// over the GS's texels: CLAMP's modes and region in them, k replacement
// texels to one; filtered as the game filters, with the level the pixel's
// footprint in the replacement's texels asks for (the GS's LOD knows only its
// own texels).
bool Replaced() { return Has(kReplaced) && (p.tex_format & 0x100u) != 0u; }

ivec2 ReplacedSize(int n) { return textureSize(texture_image, n); }

int ReplacedWrap(int i, int size, uint mode, uint lo, uint hi, float k) {
    if (mode == 0u) return ((i % size) + size) % size;
    if (mode == 1u) return clamp(i, 0, size - 1);
    if (mode == 2u) return clamp(i, int(floor(float(lo) * k)), int(ceil(float(hi + 1u) * k)) - 1);
    // REGION_REPEAT: the GS's texel masked, the replacement's texels within it kept.
    const int g = int(floor(float(i) / k));
    return int(float((g & int(lo)) | int(hi)) * k) + (i - int(float(g) * k));
}

vec4 ReplacedTexel(int u, int v, int n, vec2 k) {
    const ivec2 size = ReplacedSize(n);
    ivec2 at = ivec2(ReplacedWrap(u, size.x, p.wms, p.minu, p.maxu, k.x),
                     ReplacedWrap(v, size.y, p.wmt, p.minv, p.maxv, k.y));
    at = clamp(at, ivec2(0), size - 1);
    return floor(texelFetch(texture_image, at, n) * 255.0 + 0.5);
}

vec4 ReplacedLevel(vec2 r, int n, bool linear) {
    const vec2 k = vec2(ReplacedSize(n)) / vec2(TextureSize());      // its texels to a GS texel, at this level
    r /= float(1 << n);
    if (!linear) return ReplacedTexel(int(floor(r.x)), int(floor(r.y)), n, k);
    const vec2 xy = r - 0.5;
    const ivec2 i0 = ivec2(floor(xy));
    const vec2 f = xy - vec2(i0);
    const vec4 c00 = ReplacedTexel(i0.x, i0.y, n, k), c10 = ReplacedTexel(i0.x + 1, i0.y, n, k);
    const vec4 c01 = ReplacedTexel(i0.x, i0.y + 1, n, k), c11 = ReplacedTexel(i0.x + 1, i0.y + 1, n, k);
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

// `r`: where in level 0's texels; `footprint`: its derivatives' larger length.
vec4 ReplacedSample(vec2 r, float footprint) {
    const uint m = p.bilinear;
    const bool linear = (m & 2u) == 0u ? (m & 1u) != 0u : ((m >> 8) & 1u) != 0u || ((m >> 5) & 7u) >= 4u;
    const int last = int((p.tex_format >> 9) & 7u);
    const float lod = clamp(log2(max(footprint, 1e-6)), 0.0, float(last));
    const int n = int(floor(lod));
    const vec4 c0 = ReplacedLevel(r, n, linear);
    if (!linear || n >= last || lod == float(n)) return floor(c0 + 0.5);
    return floor(mix(c0, ReplacedLevel(r, n + 1, linear), lod - float(n)) + 0.5);
}

// ANISOTROPIC FILTER (RECOMP OPTIONS, off by default - not the GS's, a PC enhancement): p.bilinear's bits
// 28-31 the most taps as a power of two (0 off, 1 2x .. 4 16x). A bilinear sample whose footprint (main's
// derivatives, in level 0's texels) is longer one way than the other is taken as that many bilinear samples
// along the long way, evenly over it, averaged - a floor far off sharp, not a smear.
vec2 g_major = vec2(0.0);       // the footprint's long axis (main), in level 0's texels
float g_major_length = 0.0;     // its length
int g_taps = 1;
// TEXTURE FILTERING FAST (blend_ops bit 17, gs_renderer.cpp): the GPU's sampler filters - bilinear, and its own
// anisotropic filter if the set's sampler has one - in one fetch. The pixel's footprint from main (before a
// sprite's clamp), in the image's normalized coordinates.
vec2 g_hw_dx = vec2(0.0), g_hw_dy = vec2(0.0);
bool HardwareFiltered() { return ((p.blend_ops >> 17) & 1u) != 0u; }
vec4 HardwareSample(vec2 uv) {
    // blend_ops bit 23 (no anisotropic filter): one level, one filter either way - the footprint decides nothing,
    // level 0 sampled as such (the same texels and weights; textureGrad cost more per pixel).
    if (((p.blend_ops >> 23) & 1u) != 0u)
        return floor(textureLod(texture_image, uv / vec2(ImageSize()), 0.0) * 255.0 + 0.5);
    return floor(textureGrad(texture_image, uv / vec2(ImageSize()), g_hw_dx, g_hw_dy) * 255.0 + 0.5);
}
vec4 AnisoSample(vec2 uv, int n, bool linear) {
    if (!linear || g_taps <= 1) return Sample(uv, n, linear);
    // Taps at most a texel of level n apart: past that more of them read the same texels again (the footprint
    // 2^n times shorter in level n's texels than in level 0's).
    const int taps = min(g_taps, max(int(ceil(g_major_length / float(1 << n))), 1));
    if (taps <= 1) return Sample(uv, n, linear);
    vec4 sum = vec4(0.0);
    for (int i = 0; i < taps; ++i)
        sum += Sample(uv + g_major * ((float(i) + 0.5) / float(taps) - 0.5), n, true);
    return floor(sum / float(taps) + 0.5);
}

// TEX1's mipmapping (GsDrawState::mip, in p.bilinear): the GS's LOD from the
// pixel's Q - (log2(1/|Q|) << L) + K, or K alone (LCM) - magnifies (MMAG,
// level 0) up to 0, else minifies by MMIN: 2 and 4 the nearest level, 3 and 5
// the two around mixed; 4 and 5 bilinear within a level. The GS's own
// selection, not the GPU's: the levels it picks at any internal resolution
// (the software GS's ChooseLevel).
vec4 Sample(vec2 uv) {
    const uint m = p.bilinear;
    if (Has(kLinear) && HardwareFiltered()) return HardwareSample(uv);
    if (!Has(kMip) || (m & 2u) == 0u) return AnisoSample(uv, 0, Has(kLinear) && (m & 1u) != 0u);
    const int mxl = int((m >> 2) & 7u);
    const uint mmin = (m >> 5) & 7u;
    float lod = float(int(m << 4) >> 20) / 16.0;    // K, 4 fractional bits
    const float q = coordinate.z != 0.0 ? abs(coordinate.z) : 1.0;     // as the software GS's
    if (((m >> 9) & 1u) == 0u) lod += -log2(q) * float(1u << ((m >> 10) & 3u));
    if (lod <= 0.0) return AnisoSample(uv, 0, ((m >> 8) & 1u) != 0u);
    const bool linear = mmin == 4u || mmin == 5u;
    if (mmin == 2u || mmin == 4u) return AnisoSample(uv, int(min(floor(lod + 0.5), float(mxl))), linear);
    lod = min(lod, float(mxl));
    const int n = int(floor(lod));
    const float f = lod - float(n);
    const vec4 c0 = AnisoSample(uv, n, linear);
    if (n >= mxl || f == 0.0) return c0;
    const vec4 c1 = AnisoSample(uv, n + 1, linear);
    return floor(c0 + (c1 - c0) * f + 0.5);
}

// TEST's alpha test (ATST, AREF) on the pixel's alpha.
bool AlphaPasses(uint a) {
    switch (p.atst) {
        case 0u: return false;
        case 2u: return a < p.aref;
        case 3u: return a <= p.aref;
        case 4u: return a == p.aref;
        case 5u: return a >= p.aref;
        case 6u: return a > p.aref;
        case 7u: return a != p.aref;
        default: return true;
    }
}

#ifdef SINGLE_OUTPUT
layout(location = 0) out vec4 colour;
#else
layout(location = 0, index = 0) out vec4 colour;
layout(location = 0, index = 1) out vec4 factor;
#endif

void main() {
    vec4 v = round(shade * 255.0);
    // blend_ops bit 22: PS2HOST_GPU_WHATIF=flat (diagnosis only - WRONG pictures): the vertex colour and nothing
    // else - the draws' cost without the shader's own work (blending, depth and the passes as they are).
    if (((p.blend_ops >> 22) & 1u) != 0u) {
        colour = v / 255.0;
#ifndef SINGLE_OUTPUT
        factor = vec4(v.a / 128.0);
#endif
        return;
    }
    vec4 c = v;
    if (Has(kTextured) && p.textured != 0u) {
        vec2 uv = coordinate.xy / coordinate.z * vec2(TextureSize());
        // A texture drawn larger (Sample's nearest): the coordinate's step to this image pixel from where its GS
        // pixel samples - how far into the GS pixel it lies (s - x, scale.glsl, at the TARGET's internal
        // resolution: GS pixels an image pixel, from gs_at's steps) times the coordinate's steps a GS pixel.
        // A target at 1x: none.
        // A texture at the PS2's resolution copied texel for texel onto a target drawn larger (a sprite one texel a
        // GS pixel, axis-aligned - kSnap's draws only): sampled where the GS pixel samples, as the GS does - at the
        // image pixel's own place, half a texel's step put the texel's edge inside the GS pixel and half its image
        // pixels read the neighbour (God of War II's comb through its 64-wide scratch buffer at 1x: each pass moved
        // the shadow mask's lower and right image rows one GS pixel over - streaks at 4x; P 2026-12-01).
        const bool snap_target = Has(kSnap) && ((p.blend_ops >> 8) & 255u) > 1u;
        if (Fine() || snap_target) {
            const vec2 per = abs(vec2(dFdx(gs_at.x), dFdy(gs_at.y)));  // GS pixels an image pixel
            const uvec2 q = max(uvec2(round(1024.0 / max(per, vec2(1e-3)))), uvec2(1024u));
            const vec2 k = vec2(q) / 1024.0;
            const vec2 step_x = dFdx(uv) * k.x, step_y = dFdy(uv) * k.y;  // texels a GS pixel
            const bool copy = all(lessThan(abs(step_x - vec2(1.0, 0.0)), vec2(1.0 / 64.0))) &&
                              all(lessThan(abs(step_y - vec2(0.0, 1.0)), vec2(1.0 / 64.0)));
            // Where the pixel lies in its GS pixel (ScaleBack's divisions) only where it is used: a target read
            // finely (Fine), or a copy sprite (bit 20: PS2HOST_GPU_NO_COPY_SNAP). Every other textured draw on an
            // upscaled target discarded it - and paid ~2.8 ms a frame for it (God of War II at 5x, P1's nosnap
            // what-if on a9d0468). The same values where it is used.
            const bool copy_snap = copy && ((p.blend_ops >> 20) & 1u) == 0u;
            if (Fine() || copy_snap) {
                const uvec2 pixel = uvec2(gl_FragCoord.xy);
                vec2 into = (vec2(pixel) + 0.5) / k - 0.5 - vec2(ScaleBack(pixel, q));
                into = mix(vec2(0.0), into, greaterThan(q, uvec2(1024u)));    // an axis at 1x: on the sample
                g_to_sample = into.x * step_x + into.y * step_y;
                if (!Fine()) {
                    uv -= g_to_sample;
                    g_to_sample = vec2(0.0);
                }
            }
        }
        // TEXTURE FILTERING FAST's footprint (HardwareSample), from the coordinates before any clamp below.
        if (Has(kLinear) && HardwareFiltered()) {
            g_hw_dx = dFdx(uv) / vec2(ImageSize());
            g_hw_dy = dFdy(uv) / vec2(ImageSize());
        }
        // ANISOTROPIC FILTER's footprint (AnisoSample), from the coordinates before any clamp below.
        if (Has(kLinear) && (p.bilinear >> 28) != 0u) {
            const vec2 dx = dFdx(uv), dy = dFdy(uv);
            const float lx = length(dx), ly = length(dy);
            // The short way at least a texel: on a target drawn larger it is often less (a floor at 2.4x: ~0.2
            // across, ~3 along), and major / minor then took 15 taps a fifth of a texel apart over the 3 texels
            // 3 cover (P 2026-12-10: God of War II's ANISOTROPIC FILTER 16x, +2.2 ms a 1080 fight picture).
            const float major = max(lx, ly), minor = max(min(lx, ly), 1.0);
            if (major > 1.0) {
                g_major = lx >= ly ? dx : dy;
                g_major_length = major;
                g_taps = int(min(ceil(major / minor), float(1u << (p.bilinear >> 28))));
            }
        }
        // A sprite on a target drawn larger: sampled as finely as the target
        // is drawn, within the coordinates the GS reads at its first and last
        // pixels (gs_renderer.cpp's DrawTriangles: further, where it meets
        // another), and - REPEAT, the sprite within one copy of the texture -
        // not wrapping round to its far side (a tile's edge: seams).
        const uint snap = (p.blend_ops >> 8) & 255u;
        if (Has(kSnap) && snap > 1u) {
            const vec2 size = vec2(TextureSize());
            const vec2 lo = min(range.xy, range.zw), hi = max(range.xy, range.zw);
            uv = clamp(uv, lo * size, hi * size);
            const float inset = p.bilinear != 0u ? 0.5 : 0.001;
            if (p.wms == 0u && lo.x >= 0.0 && hi.x <= 1.0) uv.x = clamp(uv.x, inset, size.x - inset);
            if (p.wmt == 0u && lo.y >= 0.0 && hi.y <= 1.0) uv.y = clamp(uv.y, inset, size.y - inset);
        }
        // The footprint in a replacement's texels, from the coordinates before
        // the sprite's clamp above (whose edges would read as a large one).
        vec4 t;
        if (Replaced()) {
            const vec2 k = vec2(ReplacedSize(0)) / vec2(TextureSize());
            const vec2 r = coordinate.xy / coordinate.z * vec2(TextureSize()) * k;
            const vec2 dx = dFdx(r), dy = dFdy(r);
            t = ReplacedSample(uv * k, sqrt(max(dot(dx, dx), dot(dy, dy))));
        } else {
            t = Sample(uv);
        }
        // blend_ops bits 26-27: PS2HOST_GPU_WHATIF_TEXSTEPS=1 / 2 / 3 (diagnosis only - WRONG pictures): a textured
        // draw's shading stopped after the sample (1), the texture function (2) or fog (3) - where the ~2.45 ms of
        // textured shading at 5x goes (P1's blanktex split, 12-04).
        // (Not with SOFT DATE: bit 18, its radius in bits 24-31.)
        const uint steps = ((p.blend_ops >> 18) & 1u) == 0u ? (p.blend_ops >> 26) & 3u : 0u;
        if (steps == 1u) {
            colour = t / 255.0;
#ifndef SINGLE_OUTPUT
            factor = vec4(t.a / 128.0);
#endif
            return;
        }
        vec3 product = floor(t.rgb * v.rgb / 128.0);
        if (p.tfx == 0u) {
            c.rgb = product;
            c.a = p.tcc != 0u ? floor(t.a * v.a / 128.0) : v.a;
        } else if (p.tfx == 1u) {
            c.rgb = t.rgb;
            c.a = p.tcc != 0u ? t.a : v.a;
        } else if (p.tfx == 2u) {
            c.rgb = product + v.a;
            c.a = p.tcc != 0u ? t.a + v.a : v.a;
        } else {
            c.rgb = product + v.a;
            c.a = p.tcc != 0u ? t.a : v.a;
        }
        c = min(c, vec4(255.0));
    }
    // (WHATIF_TEXSTEPS 2: after the texture function. Not with SOFT DATE: bit 18, its radius in bits 24-31.)
    const uint whatif_steps = ((p.blend_ops >> 18) & 1u) == 0u ? (p.blend_ops >> 26) & 3u : 0u;
    if (whatif_steps == 2u) {
        colour = c / 255.0;
#ifndef SINGLE_OUTPUT
        factor = vec4(c.a / 128.0);
#endif
        return;
    }

    if (Has(kFog) && p.fge != 0u) {
        // Towards FOGCOL as F falls, colour only.
        float f = round(fog * 255.0);
        vec3 fc = vec3(float(p.fogcol & 0xFFu), float((p.fogcol >> 8) & 0xFFu), float((p.fogcol >> 16) & 0xFFu));
        c.rgb = floor((f * c.rgb + (255.0 - f) * fc) / 256.0);
    }
    if (whatif_steps == 3u) {                               // (3: after fog)
        colour = c / 255.0;
#ifndef SINGLE_OUTPUT
        factor = vec4(c.a / 128.0);
#endif
        return;
    }

    // (Without kAlphaTest: the test ALWAYS, and no pass of failing pixels -
    // nothing discarded, as the GPU likes it: depth tested before shading.)
    // afail 4 (gs_renderer.cpp's RgbOnlyOnePass, AFAIL RGB_ONLY without depth written): nothing discarded - the
    // test's result the second output's alpha, by which the pipeline blends the alpha channel (As where it passes,
    // the target's where it fails). Outside kAlphaTest: such a pipeline has no discard at all.
    float alpha_by_pass = 1.0;
    if (p.afail == 4u) alpha_by_pass = AlphaPasses(uint(c.a)) ? 1.0 : 0.0;
    if (Has(kAlphaTest)) {
        const bool pass = AlphaPasses(uint(c.a));
        // The renderer draws AFAIL as passes: 0 keeps the passing pixels, 1 the
        // failing ones (with only what AFAIL writes), 2 all of them.
        if (p.afail == 0u && !pass) discard;
        if (p.afail == 1u && pass) discard;
    }
    if (Has(kPabe)) {
        if (p.pabe == 1u && c.a < 128.0) discard;
        if (p.pabe == 2u && c.a >= 128.0) discard;
    }

#ifdef SHADER_BLEND
    // Cv = ((A - B) * C >> 7) + D, clamped (COLCLAMP), as the software GS.
    vec4 dst = round(texelFetch(destination, ivec2(gl_FragCoord.xy), 0) * 255.0);
    uint ops = p.blend_ops & 255u;
    vec3 op_a = (ops & 3u) == 0u ? c.rgb : (ops & 3u) == 1u ? dst.rgb : vec3(0.0);
    vec3 op_b = ((ops >> 2) & 3u) == 0u ? c.rgb : ((ops >> 2) & 3u) == 1u ? dst.rgb : vec3(0.0);
    float op_c = ((ops >> 4) & 3u) == 0u ? c.a : ((ops >> 4) & 3u) == 1u ? dst.a : float(p.fix);
    vec3 op_d = ((ops >> 6) & 3u) == 0u ? c.rgb : ((ops >> 6) & 3u) == 1u ? dst.rgb : vec3(0.0);
    c.rgb = clamp(floor((op_a - op_b) * op_c / 128.0) + op_d, 0.0, 255.0);
    // SOFT DATE (gs_renderer.cpp's SetSoftDate; blend_ops bit 18, DATM bit 19, the radius in image pixels in
    // 24-31): instead of the destination alpha test's pass or fail, the share of a disk of the target's pixels
    // around whose alpha bit passes (the centre and 16 on a sunflower spiral), the result mixed over the target
    // by it - the GS's own result where they all agree, nothing drawn where none passes.
    if (((p.blend_ops >> 18) & 1u) != 0u) {
        const bool datm = ((p.blend_ops >> 19) & 1u) != 0u;
        const float radius = float(p.blend_ops >> 24);
        float passed = (dst.a >= 128.0) == datm ? 1.0 : 0.0;
        float taps = 1.0;
        if (radius == 255.0) {
            // (255: the count over the taps made for the batch - softdate.comp, gs_renderer.cpp's SoftDateMask.)
            passed = float(texelFetch(destination_count, ivec2(gl_FragCoord.xy), 0).r);
            taps = 17.0;
        } else if (radius > 0.0) {      // (0: the pixel's own bit alone - the GS's test)
            const ivec2 limit = textureSize(destination, 0) - 1;
            const ivec2 centre = ivec2(gl_FragCoord.xy);
            for (int k = 1; k <= 16; ++k) {
                const float r = radius * sqrt(float(k) / 16.0), angle = float(k) * 2.39996323;
                const ivec2 at = clamp(centre + ivec2(round(r * vec2(cos(angle), sin(angle)))), ivec2(0), limit);
                const float a = round(texelFetch(destination, at, 0).a * 255.0);
                passed += (a >= 128.0) == datm ? 1.0 : 0.0;
            }
            taps = 17.0;
        }
        if (passed == 0.0) discard;
        // bit 21: the darkening as a multiply - the target times (128 - FIX) / 128 (gs_renderer.cpp's SetSoftDate).
        if (((p.blend_ops >> 21) & 1u) != 0u) c.rgb = floor(dst.rgb * (128.0 - float(p.fix)) / 128.0);
        c = round(mix(dst, c, passed / taps));
    }
#endif
    // A 16-bit target keeps the top five bits of each colour byte.
    if (Has(kSixteen) && ((p.blend_ops >> 16) & 1u) != 0u) c.rgb = floor(c.rgb / 8.0) * 8.0;
    colour = c / 255.0;
    // A partly masked channel: the target ANDed with what FBMSK keeps, then
    // ORed with the rest of the source's bits (the pipelines' logic ops).
    if (Has(kLogic)) {
        if (p.logic == 1u) colour = unpackUnorm4x8(p.keep);
        if (p.logic == 2u) colour = unpackUnorm4x8(packUnorm4x8(c / 255.0) & ~p.keep);
    }
#ifndef SINGLE_OUTPUT
    float k = p.fix_factor != 0u ? float(p.fix) : c.a;
    factor = vec4(k / 128.0);
    if (p.afail == 4u) factor.a = alpha_by_pass;    // (the colour's C then from factor.rgb: SRC1_COLOR)
#endif
}
