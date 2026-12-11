/*
 * The GS on the GPU (engine/docs/GPU.md, stage two): primitives the host's GS
 * model has assembled, drawn with Vulkan into render targets that stand for
 * regions of the GS's local memory.
 *
 * Drawn so far: triangles - flat or Gouraud, scissored - textured or not, with
 * the GS's four texture functions, its alpha test, its blending and its depth
 * test, into 32-bit targets at the native resolution, which read back for
 * testing against the software GS (engine/host/src/gs_draw.cpp). Textures arrive decoded: the host
 * reads them out of local memory (swizzle, CLUT, TEXA) into RGBA and names
 * them with a key of its choosing. Depth is a 32-bit float buffer holding
 * Z / 2^32. The destination alpha test, fog and FBMSK are next.
 *
 * Colours are in the GS's terms throughout: 0-255 per channel, with 0x80 as
 * 1.0 where the GS multiplies (vertex colour against texture, alpha as a blend
 * factor).
 *
 * Gpu is the device without a window (tests, off-screen work); a Display's
 * device can stand in for it later.
 */

#ifndef PS2GPU_GS_RENDERER_H
#define PS2GPU_GS_RENDERER_H

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ps2gpu {

/* The internal resolution: an image's pixels to a GS pixel, each way, in
   1/1024ths (1024 = the PS2's own) - a quarter step's factor on the lines
   (RENDER RESOLUTION's 1.00x-5.00x, as the Xbox ports' option-c toolkit
   nv2a_vk_set_render_scale) and, for a picture shown wider than 4:3, the
   columns times the shape over 4:3 as well. The GS samples pixel x at x,
   the GPU at a pixel's centre (gs.vert moves positions half a GS pixel):
   image pixel i samples the GS at s(i) = (i + 0.5) / k - 0.5. GS pixel x
   owns the image pixels whose s(i) lies in [x, x + 1) - those a primitive
   covering GS pixel x covers - from ScaleEdge(x) to ScaleEdge(x + 1) (the
   last clamped to the image, ScaleSize; pixels sampling left of 0 are GS
   pixel 0's); the first of them, ScaleMid(x), samples nearest x and is the
   one taken back to memory. At a whole factor k ScaleMid is x * k + k / 2,
   the pixel the integer scale took. The shaders have the same in
   scale.glsl. */
constexpr std::uint32_t kScaleOne = 1024;
struct GsScale {
    std::uint32_t x = kScaleOne, y = kScaleOne;
    bool operator==(const GsScale& o) const { return x == o.x && y == o.y; }
    bool operator!=(const GsScale& o) const { return !(*this == o); }
    bool Upscaled() const { return x > kScaleOne || y > kScaleOne; }
    std::uint32_t Packed() const { return (x & 0xFFFFu) | (y << 16); }    // gs.frag's
};
/* An image of `size` GS pixels: its pixels (ceil(size * k): every GS
   pixel's ScaleMid inside). */
inline std::uint32_t ScaleSize(std::uint32_t size, std::uint32_t q) {
    return std::uint32_t((std::uint64_t(size) * q + 1023u) >> 10);
}
/* The first image pixel sampling at or past GS pixel x: ceil((x + 0.5) k - 0.5). */
inline std::uint32_t ScaleMid(std::uint32_t at, std::uint32_t q) {
    return std::uint32_t(((2u * std::uint64_t(at) + 1u) * q + 1023u) >> 11);
}
/* GS pixel x's first image pixel (0 for x = 0: what samples left of the picture too). */
inline std::uint32_t ScaleEdge(std::uint32_t at, std::uint32_t q) { return at == 0 ? 0u : ScaleMid(at, q); }
/* The GS pixel owning an image pixel (ScaleEdge inverted): floor(s(i)), 0 below 0. */
inline std::uint32_t ScaleBack(std::uint32_t pixel, std::uint32_t q) {
    const std::uint64_t twice = (2u * std::uint64_t(pixel) + 1u) * 1024u;
    return twice <= q ? 0u : std::uint32_t((twice - q) / (2u * std::uint64_t(q)));
}

/* Told each time the CPU waited for the GPU (a command buffer's slot to come
   back): why, and from when to when (steady clock, nanoseconds) - for the
   host's profiler (PS2HOST_PROFILE). On the waiting thread. */
using GpuWaitObserver = void (*)(const char* why, std::uint64_t from_ns, std::uint64_t to_ns);
void SetGpuWaitObserver(GpuWaitObserver observer);

/* GPU BLENDING (the "gpu_blending" setting, the maintainer 2026-12-07): whether the renderer's colour blending is
   dynamic state (VK_EXT_extended_dynamic_state3) - AUTO by the driver (off on AMD's proprietary one), FAST on where
   offered, COMPATIBLE off. Taken when a device is made: set it before the window opens. */
enum class GpuBlending { kAuto, kFast, kCompatible };
void SetGpuBlending(GpuBlending mode);

/* Called first thing on the threaded renderer's own thread (MakeThreadedGsRenderer) - for the host's sampling
   profiler (--sample-render), which samples the thread it is started on. */
using RenderThreadStart = void (*)();
void SetRenderThreadStart(RenderThreadStart start);

/* A Vulkan instance and device with one graphics queue (Vulkan 1.3: dynamic
   rendering). Opaque; created headless. */
class Gpu {
public:
    virtual ~Gpu() = default;
    virtual std::string Describe() const = 0;
};
std::unique_ptr<Gpu> CreateGpu(std::string* error);

/* A vertex as the GS has it after XYOFFSET: position in pixels (the GS samples
   at whole pixel coordinates), colour 0-255, and the texture coordinate as
   S/Q, T/Q over the texture's size (with UV, the host passes u / 16 / width,
   v / 16 / height and q = 1). */
struct GsVertex {
    float x, y;
    std::uint32_t z;
    std::uint8_t r, g, b, a;
    float s, t, q;
    std::uint8_t fog = 0xFF;            /* F: 255 keeps the colour, 0 is all FOGCOL */
};

/* TEX0.TFX: how the texel and the vertex colour combine. */
enum class TextureFunction : std::uint32_t { Modulate = 0, Decal = 1, Highlight = 2, Highlight2 = 3 };

/* ALPHA's operands: Cv = (A - B) * C / 128 + D. */
enum class BlendColour : std::uint32_t { Source = 0, Dest = 1, Zero = 2 };
enum class BlendAlpha : std::uint32_t { Source = 0, Dest = 1, Fix = 2 };

/* The state a batch of triangles is drawn with. */
struct GsDrawState {
    std::uint32_t fbp = 0, fbw = 1, psm = 0;            /* FRAME: the target */
    std::uint32_t fbmsk = 0;                             /* FRAME.FBMSK: bits not written */
    std::uint32_t width = 640, height = 448;            /* how much of it to make */
    std::int32_t scissor_x0 = 0, scissor_y0 = 0, scissor_x1 = 639, scissor_y1 = 447;   /* inclusive */
    bool gouraud = true;                                 /* else the last vertex's colour */
    /* A sprite (PRIM 6): on a target drawn larger, sampled where the GS
       samples - at its pixel's centre - not between (a 2D blit's strips met
       at seams of texels from beyond them). */
    bool sprite = false;
    /* A sprite (PRIM 6) at any internal resolution: what blends by the
       destination's alpha in the shader (ShaderBlend). */
    bool sprite_prim = false;

    /* Texturing (PRIM.TME): a texture uploaded under this key. */
    bool textured = false;
    std::uint64_t texture = 0;
    TextureFunction tfx = TextureFunction::Modulate;
    bool tcc = true;                                     /* TEX0.TCC: the texel's alpha counts */
    bool bilinear = false;                               /* TEX1: the four texels around */
    /* TEX1's mipmapping, per pixel (0: none - `bilinear` throughout): bit 1
       set, MXL in bits 2-4, MMIN 5-7, MMAG 8, LCM 9, L 10-11, K 16-27 (as
       TEX1 has them). A texture decoded with MXL + 1 levels holds levels 1
       and on below level 0 (GsTextureDecode). */
    std::uint32_t mip = 0;
    /* CLAMP: WMS/WMT 0 REPEAT, 1 CLAMP, 2 REGION_CLAMP (to MIN..MAX), 3
       REGION_REPEAT (MIN is a mask, MAX ORed in). */
    std::uint32_t wms = 0, wmt = 0, minu = 0, maxu = 0, minv = 0, maxv = 0;
    std::uint32_t tw = 0, th = 0;                        /* TEX0's size (0: the texture's own) */
    /* ...or a target sampled as the texture (render to texture): TEX0's TBP is
       the target's FBP * 32 and TBW its FBW. 24- and 16-bit texture formats
       read it as the GS would - TEXA's alpha, 16-bit colour to 5 bits. */
    bool texture_target = false;
    std::uint32_t tex_fbp = 0, tex_fbw = 0, tex_target_psm = 0;
    std::uint32_t tex_format = 0;                        /* 0 32-bit, 1 24-bit, 2 16-bit, 4 PSMT8H through the CLUT */
    std::uint32_t ta0 = 0, ta1 = 0x80;                   /* TEXA */
    bool aem = false;
    /* A palettized texture decoded as its indices (GsTextureDecode::indices), looked up per texel in the
       shader - before filtering, as the GS does - in the CLUT `clut_version` names (ClutVersion), a 4-bit
       one at CSA's row: a new CLUT is no new decode. */
    bool palette = false;
    std::uint32_t csa = 0;
    bool palette_eight = true;                           /* 8-bit indices, else 4-bit at CSA */
    std::uint64_t clut_version = 0;
    /* The texels' alpha, where the bridge knows it (a palette's CLUT rows as the GS model holds them): every
       texel's within [tex_alpha_lo, tex_alpha_hi]; lo > hi unknown. Lets an alpha test the range decides be
       folded away (DrawTriangles); not part of the batch's state. */
    std::int32_t tex_alpha_lo = 1, tex_alpha_hi = 0;

    /* The alpha test (TEST.ATE, ATST, AREF, AFAIL). What a failing pixel
       writes: AFAIL 0 KEEP nothing, 1 FB_ONLY its colour (not depth), 2
       ZB_ONLY its depth (not colour), 3 RGB_ONLY its colour without alpha
       (not depth) - drawn as a second pass over the failing pixels. */
    bool alpha_test = false;
    std::uint32_t atst = 1, aref = 0, afail = 0;         /* ATST 1 is ALWAYS */

    /* The destination alpha test (TEST.DATE, DATM): a pixel is drawn only
       where the target's alpha bit (its alpha's top bit) equals DATM. */
    bool date = false;
    std::uint32_t datm = 0;

    /* Blending (PRIM.ABE) with ALPHA's operands and FIX. */
    bool blend = false;
    BlendColour a = BlendColour::Source, b = BlendColour::Dest, d = BlendColour::Dest;
    BlendAlpha c = BlendAlpha::Source;
    std::uint32_t fix = 0x80;
    bool pabe = false;                                   /* PABE: blend only where As >= 0x80 */

    /* Fog (PRIM.FGE): C = (F * C + (255 - F) * FOGCOL) / 256, colour only. */
    bool fog = false;
    std::uint32_t fogcol = 0;                            /* FOGCOL: R, G, B in bytes 0-2 */

    /* Depth (ZBUF, TEST.ZTE/ZTST): a depth buffer named by ZBP, as large as
       the target. ZTST 0 NEVER, 1 ALWAYS, 2 GEQUAL, 3 GREATER - the GS keeps
       the larger Z. Without `depth` nothing is tested or written. */
    bool depth = false;
    std::uint32_t zbp = 0, ztst = 1;
    bool depth_write = true;                             /* !ZBUF.ZMSK */
};

/* Whether two states are the same bytes (as memcmp == 0): inline and without a branch a word - the CRT's memcmp,
   out of line and looking for the first difference, was ~5 % of God of War II's renderer thread at 120 Hz, asked
   once or twice a primitive (SameBatch; P1's --sample-render on 8d3edd4, 2026-11-27). */
// (The CRT's memcmp after all: c5891bd's word loop without a branch, meant to save its call, came to 8 % of the
// renderer's thread at 1920x1080 against memcmp's 5 % - P1's --sample-render on 25f3bc1, 2026-11-27.)
inline bool SameStateBytes(const GsDrawState& x, const GsDrawState& y) { return std::memcmp(&x, &y, sizeof x) == 0; }

/* A texture in GS local memory, and how its texels expand: TEX0's TBP0 (in
   blocks), TBW, PSM and size, CLAMP's modes and region, TEXA, CSA, and the
   CLUT as the GS model holds it (256 RGBA entries; palettized formats). */
struct GsTextureDecode {
    std::uint32_t tbp = 0, tbw = 1, psm = 0, tw = 1, th = 1;
    std::uint32_t wms = 0, wmt = 0, minu = 0, maxu = 0, minv = 0, maxv = 0;
    std::uint32_t texa_lo = 0;      // TA0, and AEM at bit 15
    std::uint32_t ta1 = 0, csa = 0;
    /* Mipmap levels (1-7): level n, TW-n by TH-n from level_tbp[n] and
       level_tbw[n] (MIPTBP1/2), goes below level n-1 in the same image, at
       its left edge - the image tw wide, as tall as all of them. */
    std::uint32_t levels = 1;
    std::uint32_t level_tbp[7] = {}, level_tbw[7] = {};
    /* Of level 0 (a texture of one level), only texels [0, decode_w) x [0, decode_h): what the draws
       sample (the bridge's SampledTexels); the rest of the image keeps what it held. 0: all of it. */
    std::uint32_t decode_w = 0, decode_h = 0;
    /* part_x1 > 0: only texels [part_x0, part_x1) x [part_y0, part_y1) of level 0 decoded again, into the
       image the key holds (same size; the rest of it kept as decoded before) - what a wrapped part drawn over
       changed (the bridge's partial re-decode). Where the image cannot be kept, all of [0, decode_w/h). */
    std::uint32_t part_x0 = 0, part_y0 = 0, part_x1 = 0, part_y1 = 0;
    /* A palettized format's indices, not its colours: each texel's index in its alpha byte (the CLUT
       applied in the draw, GsDrawState::palette). */
    bool indices = false;
    /* The CLUT as the GS model holds it, or null: the CLUT the GPU holds
       (ClutFromMemory, ClutRows) at this point of what is recorded. */
    const std::uint32_t* clut = nullptr;
};

/* A CLUT load (TEX0's CLD) from GS local memory, as the host's GS model does
   one: CBP (blocks), CPSM, CSA, an 8-bit texture's 256 entries or a 4-bit
   one's 16, 16-bit entries expanded by TEXA (TA0 and AEM at bit 15, TA1). */
struct GsClutLoad {
    std::uint32_t cbp = 0, cpsm = 0, csa = 0;
    bool eight = true;
    std::uint32_t texa_lo = 0, ta1 = 0;
};

/* A channel shuffle: a sprite drawn into a 16-bit view (VIEW_PSM) of a
   32-bit colour target, its texels a 16-bit view (TEX_PSM, Z16 or Z16S) of a
   depth buffer, copied 1:1 (the texel the pixel plus (du, dv)) - each 16-bit
   pixel a half of a 32-bit word (Burnout 3's fog: the depth's bits 8-15 into
   the picture's alpha). ChannelShuffle does it on the 32-bit target itself,
   as the GS would through memory: the bits WRITE16 of each 16-bit pixel the
   sprite covers (FRAME's mask), from its texel as the GS expands it (TEXA,
   AEM; FBA sets the alpha bit). The target and the depth buffer are named as
   they were made (FBP, FBW, CT32; ZBP and the size it was made at); the view
   can start further into the target (VIEW_FBP: Burnout 3's player 2, 224
   rows down), the texture further into the depth buffer (TBP). */
struct GsShuffle {
    std::uint32_t fbp = 0, fbw = 1, view_fbp = 0, view_psm = 0;
    std::int32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;        /* the sprite in the view, ends exclusive */
    std::int32_t du = 0, dv = 0;
    std::uint32_t tbp = 0, tbw = 1, tex_psm = 0;        /* TEX0: TBP in blocks */
    std::uint32_t zbp = 0, zwidth = 0, zheight = 0;
    std::uint32_t write16 = 0;
    std::uint32_t ta0 = 0, ta1 = 0x80;
    bool aem = false, fba = false;
    /* The texture's kind (2026-12-02, God of War II's comb): 0 a depth buffer's Z16 view (zbp, zwidth, zheight,
       above); 1 a 32-bit colour image's 16-bit view (CT16 / CT16S at TBP); 2 a 16-bit colour image itself. 1 and 2
       name the image as it was made: IMG_FBP, IMG_FBW, IMG_PSM (CT32, or its 16-bit PSM), its size in GS pixels -
       and take the same internal resolution as the destination. 3 (CanShuffle16Depth): a depth buffer's memory read
       as kind 1 reads the CT24 / CT32 view at its base would (each word converted from the depth as that view would
       be; a Z24 word's top byte memory's) - IMG_* the depth buffer (IMG_PSM its Z format), ZBP, ZWIDTH, ZHEIGHT its
       image. */
    std::uint32_t src_kind = 0;
    std::uint32_t img_fbp = 0, img_fbw = 1, img_psm = 0, img_width = 0, img_height = 0;
    /* The destination a 16-bit colour image itself (FBP, FBW, VIEW_PSM; its pixels the view's), not a 32-bit
       target's view. Only with src_kind 1 or 2. */
    bool dst16 = false;
};

class GsRenderer {
public:
    virtual ~GsRenderer() = default;
    /* The internal resolution: targets and depth buffers drawn `scale` times
       as large (GsScale: each way on its own, in quarter steps and
       finer); textures, memory and everything read back stay in GS pixels.
       Changing it drops every target and depth buffer: what the GPU drew
       must be in local memory first; they come back from it. */
    virtual GsScale Scale() const { return GsScale{}; }
    virtual void SetScale(GsScale scale) { (void)scale; }
    /* Whether targets of a w x h GS picture at this scale fit the device
       (its image limits): RENDER RESOLUTION refuses a step that does not. */
    virtual bool ScaleFits(GsScale scale, std::uint32_t w, std::uint32_t h) const {
        (void)scale; (void)w; (void)h;
        return true;
    }
    /* Whether a target or depth buffer drawn larger failed to allocate (out
       of device memory) since the last call: the caller goes back to the
       last scale that ran without one. Any thread. */
    virtual bool TakeScaleFailure() { return false; }
    /* A texture, RGBA in memory (alpha as the GS has it, 0x80 is 1.0), rows
       top-down. Replaces what the key named. */
    virtual void UploadTexture(std::uint64_t key, const std::uint32_t* pixels, std::uint32_t width,
                               std::uint32_t height) = 0;
    /* A texture pack's replacement: an image of its own under `id`, shared by
       every texture it replaces. `format` 0 RGBA8 (alpha as the GS's: 0x80
       is 1.0), 1-4 BC1, BC2, BC3, BC7 as a DDS stores them; `levels` (mipmap
       levels) largest first, one after another in `data`. False if the GPU
       cannot take it (block compression it lacks). Replacements the draws
       have not used for a while go when they take more than a budget of
       GPU memory: HasReplacement says whether one is still there. */
    virtual bool UploadReplacement(std::uint64_t id, std::uint32_t format, std::uint32_t width, std::uint32_t height,
                                   std::uint32_t levels, const std::uint8_t* data, std::size_t bytes) {
        (void)id, (void)format, (void)width, (void)height, (void)levels, (void)data, (void)bytes;
        return false;
    }
    virtual bool HasReplacement(std::uint64_t id) const { (void)id; return false; }
    /* The texture under `key` drawn as replacement `id`: finer than the GS's
       TW x TH (the draw's tw, th), sampled in its own texels at the same
       places. Until the key is uploaded or decoded again. */
    virtual void UseReplacement(std::uint64_t key, std::uint64_t id) { (void)key, (void)id; }
    /* Whether block-compressed replacements can be uploaded as they are. */
    virtual bool BlockCompression() const { return false; }
    /* A depth buffer's contents, one Z per pixel, rows top-down: what local
       memory holds there (the GS's Z, unsigned). */
    virtual void UploadDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height,
                             const std::uint32_t* z) = 0;
    /* A target's contents from local memory, RGBA rows top-down (made, at
       this size, if there was none). */
    virtual void UploadTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, const std::uint32_t* pixels,
                              std::uint32_t width, std::uint32_t height) = 0;
    /* Forgets a texture (after what is recorded has used it). */
    virtual void ReleaseTexture(std::uint64_t key) = 0;
    /* Whether a target exists for (FBP, FBW, PSM) - what a draw can sample. */
    virtual bool HasTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm) const = 0;
    /* Triangles, three vertices each, in GS order. */
    virtual void DrawTriangles(const GsDrawState& state, const GsVertex* vertices, std::size_t count) = 0;
    /* The same, where `state`'s bytes are those of the last DrawTriangles' or DrawTrianglesSame's (the threaded
       renderer's draws of one state in a row): a renderer may skip comparing. */
    virtual void DrawTrianglesSame(const GsDrawState& state, const GsVertex* vertices, std::size_t count) {
        DrawTriangles(state, vertices, count);
    }
    /* The same, where the caller knows `state` is the last DrawTriangles'
       (or DrawTrianglesAgain's) but for `gouraud`: a renderer that compares
       each draw's state with the last may take less care. `run`: the caller
       could have drawn it in one call with the last (a primitive run: no
       feedback, DATE, two passes or shader blend) - only measured so far
       (PS2HOST_GPU_RUN_STATS, threaded_renderer.cpp), drawn the same. */
    virtual void DrawTrianglesAgain(const GsDrawState& state, const GsVertex* vertices, std::size_t count,
                                    bool run = false) {
        (void)run;
        DrawTriangles(state, vertices, count);
    }
    /* A run of primitives of one state, each as DrawTrianglesAgain would take it, in order: `sizes[i]` vertices
       the i-th (the bridge's buffered run, PS2HOST_GPU_RUNS - one call where there were `primitives`). A renderer
       that cares draws them all at once; by default one by one. */
    virtual void DrawTrianglesRun(const GsDrawState& state, const GsVertex* vertices, const std::uint8_t* sizes,
                                  std::size_t primitives) {
        for (std::size_t i = 0; i < primitives; vertices += sizes[i], ++i) DrawTrianglesAgain(state, vertices, sizes[i]);
    }
    /* A run built in place (the bridge's PS2HOST_GPU_RUNS): RunBegin with the last drawn state (false: not here -
       draw each with DrawTrianglesAgain), then RunAdd each primitive's vertices, RunEnd when done - the same as a
       DrawTrianglesRun of them, the vertices copied once. Anything else drawn or done ends an open run first. */
    virtual bool RunBegin(const GsDrawState& state) { (void)state; return false; }
    /* Whether the state's alpha test is drawn in two passes (AFAIL FB_ONLY/ZB_ONLY with depth written, RGB_ONLY but
       where the renderer draws it in one: the Vulkan renderer's RgbOnlyOnePass) - the bridge's run statistics. */
    virtual bool DrawsInTwoPasses(const GsDrawState& s) const {
        const bool depth_written = s.depth && s.depth_write;
        return s.alpha_test && s.atst != 1 && (((s.afail == 1 || s.afail == 2) && depth_written) || s.afail == 3);
    }
    virtual void RunAdd(const GsVertex* vertices, std::size_t count) { (void)vertices, (void)count; }
    virtual void RunEnd() {}
    /* Raw primitives into the open run (the bridge's PS2HOST_GPU_RAW, gow2 docs/gs_raw_vertex_design_2026-12-03.md):
       `primitives` of `stride` bytes each from `raw`, in order, each made into triangles by `convert` (at most 6
       vertices; 0: none) where it is drawn - on a renderer's own thread when it has one, so the caller's thread
       does no vertex work - then drawn as RunAdd would. `params` is the caller's, copied with the bytes. `tail`:
       bytes past stride * primitives the last primitive reads too (a strip's: its primitives overlap, the stride
       a vertex). */
    struct RawParams {
        std::uint64_t words[4];
    };
    using RawConvert = std::size_t (*)(const void* primitive, const RawParams& params, GsVertex* out);
    virtual void RunAddRaw(const void* raw, std::size_t stride, std::size_t primitives, RawConvert convert,
                           const RawParams& params, std::size_t tail = 0) {
        (void)tail;
        GsVertex v[6];
        const auto* at = static_cast<const std::uint8_t*>(raw);
        for (std::size_t i = 0; i < primitives; ++i, at += stride)
            if (const std::size_t n = convert(at, params, v)) RunAdd(v, n);
    }
    /* Runs what has been drawn. */
    virtual void Flush() = 0;
    /* Hands what has been recorded to the GPU without waiting for it (once a
       frame, say), so that the GPU draws while the CPU goes on rather than
       all at once when something next waits. */
    virtual void Kick() {}
    /* GS local memory on the GPU: 4 MB, as the GS lays it out, which targets
       and depth buffers are swizzled into and out of without the CPU. Blocks
       are 256 bytes; [begin, end) in blocks. Nothing waits but MemoryRead. */
    /* The CPU's copy of blocks, into the GPU's. */
    virtual void MemoryWrite(std::uint32_t begin, std::uint32_t end, const std::uint8_t* bytes) = 0;
    /* The GPU's copy of blocks, into `bytes` (runs what is recorded, waits). */
    virtual void MemoryRead(std::uint32_t begin, std::uint32_t end, std::uint8_t* bytes) = 0;
    /* Words of the GPU's copy patched under masks - `count` of (word index,
       value, mask), the mask's bits set taken from the value - in turn with
       what is recorded, nothing waiting: part of a block written over what
       the GPU drew there, without bringing it back. */
    virtual void MemoryPatch(const std::uint32_t* words, std::size_t count) { (void)words, (void)count; }
    /* A target's rows [first_row, rows), columns [first_col, cols), into GPU
       memory at FBP as its PSM lays them out (CT32, CT24, CT16, CT16S); false
       if there is none. */
    virtual bool TargetToMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t cols,
                                std::uint32_t rows, std::uint32_t first_row = 0, std::uint32_t first_col = 0) = 0;
    /* A target, made at this size if there is none, loaded from GPU memory. */
    virtual void TargetFromMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t width,
                                  std::uint32_t height) = 0;
    /* The same for the depth buffer at ZBP of this size, laid out by ZPSM
       (Z32, Z24, Z16, Z16S) FBW pages wide. */
    virtual bool DepthToMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                               std::uint32_t zpsm, std::uint32_t cols, std::uint32_t rows,
                               std::uint32_t first_row = 0, std::uint32_t first_col = 0) = 0;
    virtual void DepthFromMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                                 std::uint32_t zpsm) = 0;
    /* A texture decoded from GPU memory, as the host's software GS decodes
       one (GsTextureDecode); replaces what the key named. */
    virtual void TextureFromMemory(std::uint64_t key, const GsTextureDecode& decode) = 0;
    /* The GPU's CLUT - the 256 RGBA entries textures decoded on the GPU with
       no CLUT of their own read - loaded from GPU memory, in order with what
       is recorded: a CLUT the GPU drew never waits to come back. */
    virtual void ClutFromMemory(const GsClutLoad& load) = 0;
    /* Rows of the GPU's CLUT (16 entries each; bit r of `rows` for row r)
       from the host's copy, `clut` being all 256 entries. */
    virtual void ClutRows(const std::uint32_t* clut, std::uint32_t rows) = 0;
    /* The GPU's CLUT, all 256 entries, after what is recorded (runs it, waits) - diagnosis
       (PS2HOST_GPU_CLUT_CHECK); false when this renderer cannot. */
    virtual bool ReadClut(std::uint32_t* entries) { (void)entries; return false; }
    /* Whether draws can look palettized textures up in the shader (GsDrawState::palette). */
    virtual bool CanPaletteInShader() const { return false; }
    /* The CLUT (256 RGBA entries as the GS model holds them) the palette draws that follow name by
       `version` (a value of the caller's: the entries' hash, say), until another. */
    virtual void ClutVersion(std::uint64_t version, const std::uint32_t* entries) { (void)version, (void)entries; }
    /* GsShuffle, on the target's image (and nothing in memory): false when
       this renderer cannot, the draw then made as it is. */
    virtual bool CanShuffle() const { return false; }
    /* ChannelShuffle from a colour image (GsShuffle's src_kind 1 and 2). */
    virtual bool CanShuffle16() const { return false; }
    /* ...and from a depth buffer itself (src_kind 3). */
    virtual bool CanShuffle16Depth() const { return false; }
    virtual void ChannelShuffle(const GsShuffle& shuffle) { (void)shuffle; }
    /* A depth buffer's Z (the GS's, unsigned), rows top-down; false if there
       is none of that size. */
    virtual bool ReadDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height,
                           std::vector<std::uint32_t>* z) = 0;
    /* A texture's texels, RGBA, rows top-down; false if there is none. */
    virtual bool ReadTexture(std::uint64_t key, std::vector<std::uint32_t>* pixels, std::uint32_t* width,
                             std::uint32_t* height) = 0;
    /* A target to show as it is on the GPU (Display::PresentImage): what has
       been drawn is handed to the GPU first, and the target's image (its
       64-bit handle), its layout (a VkImageLayout) and size are given; false
       if there is none or it has not been drawn. */
    /* For the TargetFromMemory / TargetRowsFromMemory calls that follow: an
       image drawn larger (the internal resolution) keeps its own colour
       where memory differs from it in alpha alone - another view's write
       into its alpha (Burnout 3's depth into the frame's alpha, through a
       16-bit view) leaves the picture as fine as it was drawn, rather than
       as memory holds it (a GS pixel a square). Where the colour differs,
       memory's, as ever. */
    virtual void ReloadKeepsColour(bool keep) { (void)keep; }
    /* TargetFromMemory / DepthFromMemory for rows [first_row, first_row +
       rows) alone (the rest of the image as it is) - of a target, columns
       [first_col, end_col) of them. */
    virtual void TargetRowsFromMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t width,
                                      std::uint32_t height, std::uint32_t first_row, std::uint32_t rows,
                                      std::uint32_t first_col = 0, std::uint32_t end_col = ~0u) {
        (void)first_row, (void)rows, (void)first_col, (void)end_col;
        TargetFromMemory(fbp, fbw, psm, width, height);
    }
    virtual void DepthRowsFromMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                                     std::uint32_t zpsm, std::uint32_t first_row, std::uint32_t rows) {
        (void)first_row, (void)rows;
        DepthFromMemory(zbp, width, height, fbw, zpsm);
    }
    /* TargetRowsFromMemory's rows, but from another target over the same memory - another view of it (a 16-bit
       view of a 32-bit target, or the target from its view; the same FBP and FBW) - at the internal resolution,
       not through memory's one pixel a GS pixel. Only where memory holds what that target does there (the
       caller's: written back, nothing newer). A renderer that cannot, or without that target: from memory, as
       TargetRowsFromMemory. */
    virtual bool CanConvert() const { return false; }
    virtual void ConvertTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t width,
                               std::uint32_t height, std::uint32_t first_row, std::uint32_t rows,
                               std::uint32_t src_psm, std::uint32_t src_fbw) {
        (void)src_psm, (void)src_fbw;
        TargetRowsFromMemory(fbp, fbw, psm, width, height, first_row, rows);
    }
    /* The same between a depth buffer and a colour target over its memory (the same base and FBW, 32-bit formats:
       a Z32 / Z24 buffer read as CT32, CT24 or a Z format as colour, and back): the target's rows from the depth
       buffer (z_width x z_height, as DepthFromMemory made it), or the depth buffer's rows from the target (src_psm)
       - at the internal resolution, not through memory's GS pixels (God of War II takes its Z buffer through a
       CT24 view and back several times a frame). Only where memory holds what the source does there. A renderer
       that cannot, or without both images at one scale: from memory, as the RowsFromMemory calls. */
    virtual bool CanConvertDepth() const { return false; }
    /* A Z24 depth buffer's rows [first_row, first_row + rows) changed in place, byte by byte, as a blend through its
       CT24 view would (God of War II's depth "invert": strips of Cs - Cd over whole pages of that view): ops = the
       blend's A (bits 0-1), B (2-3), D (6-7) as 0 Cs, 1 Cd, 2 zero, with C = FIX 0x80; bit 8 COLCLAMP; cs = the
       constant source's RGB. Only where CanPointwiseDepth (the bridge asks first). */
    virtual bool CanPointwiseDepth() const { return false; }
    virtual void PointwiseDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t first_row,
                                std::uint32_t rows, std::uint32_t ops, std::uint32_t cs) {
        (void)zbp, (void)width, (void)height, (void)first_row, (void)rows, (void)ops, (void)cs;
    }
    virtual void ConvertDepthToTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t width,
                                      std::uint32_t height, std::uint32_t first_row, std::uint32_t rows,
                                      std::uint32_t zpsm, std::uint32_t z_width, std::uint32_t z_height,
                                      std::uint32_t z_fbw) {     // (z_fbw: the depth buffer's own FBW)
        (void)zpsm, (void)z_width, (void)z_height, (void)z_fbw;
        TargetRowsFromMemory(fbp, fbw, psm, width, height, first_row, rows);
    }
    virtual void ConvertTargetToDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                                      std::uint32_t zpsm, std::uint32_t first_row, std::uint32_t rows,
                                      std::uint32_t src_psm, std::uint32_t src_fbw) {   // (src_fbw: the target's)
        (void)src_psm, (void)src_fbw;
        DepthRowsFromMemory(zbp, width, height, fbw, zpsm, first_row, rows);
    }
    virtual bool DisplayTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint64_t* image,
                               int* layout, std::uint32_t* width, std::uint32_t* height) {
        (void)fbp, (void)fbw, (void)psm, (void)image, (void)layout, (void)width, (void)height;
        return false;
    }
    /* DisplayTarget's answer handed to `then` (ok, image, layout, width, height), in turn after everything asked
       before: here at once; a renderer on a thread of its own (ThreadedGsRenderer) calls it on that thread when it
       gets there, the caller not held up until the queue is drawn (agent L, 2026-11-21: on an Odin 2 the GS thread
       waited 12-15 ms a frame there, the renderer's thread and it in turn instead of side by side). */
    virtual void DisplayTargetThen(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm,
                                   std::function<void(bool, std::uint64_t, int, std::uint32_t, std::uint32_t)> then) {
        std::uint64_t image = 0;
        int layout = 0;
        std::uint32_t width = 0, height = 0;
        const bool ok = DisplayTarget(fbp, fbw, psm, &image, &layout, &width, &height);
        then(ok, image, layout, width, height);
    }
    /* A target's pixels, RGBA in memory, rows top-down; false if there is none. */
    virtual bool ReadTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm,
                            std::vector<std::uint32_t>* pixels, std::uint32_t* width,
                            std::uint32_t* height) = 0;
    /* The same at the internal resolution, every pixel (a capture). */
    virtual bool ReadTargetFull(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm,
                                std::vector<std::uint32_t>* pixels, std::uint32_t* width, std::uint32_t* height) {
        return ReadTarget(fbp, fbw, psm, pixels, width, height);
    }
};
std::unique_ptr<GsRenderer> CreateGsRenderer(Gpu& gpu, std::string* error);
/* Where the renderer keeps what it learns between runs: a folder (the PC
   settings'), for its pipeline cache (gpu_pipeline_cache.bin) and the
   pipelines the game has drawn with (gpu_pipelines.txt) - made again at the
   start, from the cache, so none is built in the middle of a race. Set
   before CreateGsRenderer; "" (a scripted run) keeps nothing. */
/* The renderer's waits for the GPU queue's lock so far (ns): the present may hold it (the GPU thread log's). */
std::uint64_t QueueWaitNanoseconds();
std::uint64_t GpuWaitNanoseconds();
/* The renderer's thread at work so far (ns, all its chunks played; 0 without the threaded renderer) - the
   fixed-work gate's second number (P/P1 2026-12-06). */
std::uint64_t RendererBusyNanoseconds();
std::uint64_t ShaderStandIns();         /* batches drawn by a stand-in or kept waiting for their pipeline so far */     /* its waits for the GPU (fences) so far */
void SetPipelineCacheDir(const std::string& dir);
/* Pipelines a game is known to draw with (keys as gpu_pipelines.txt has
   them), made by the renderer's worker from the start as the last runs'
   are - a player's first run then makes none in the middle of a race. Keys
   of an older engine are only made in vain. Set before CreateGsRenderer. */
void SetPipelineHints(const std::uint32_t* keys, std::size_t count);
/* SHADER COMPILE (porting guide 4b, option-c's modes): a draw whose pipeline is not made yet, while playing -
   kShaderOff made at once (the frame waits), kShaderSkip not drawn until a worker has made it, kShaderWait the
   frame waits up to 2.5 ms in all for the workers, then as skip, kShaderHybrid (the default) drawn with the whole
   shader meanwhile (the same pictures). Any thread; taken at the next picture shown. A scripted run (no
   SetPipelineCacheDir) makes every pipeline at once whatever is set. */
enum ShaderCompile { kShaderOff = 0, kShaderSkip = 1, kShaderWait = 2, kShaderHybrid = 3 };
/* ANISOTROPIC FILTER (porting guide 4b, a PC enhancement, off by default): the most bilinear taps a texture
   sample takes along its footprint's long axis - 0 or 1 off, 2, 4, 8, 16. Any thread; the next batches take it. */
void SetAnisotropy(int taps);
/* SOFT DATE (a port's GAME ENHANCEMENT, off by default: God of War II's BETTER SHADOWS): blended draws with the
   destination alpha test into the target at `fbp` take, instead of the test's pass or fail, the share of the
   target's pixels around (a disk of `radius` GS pixels) whose alpha bit passes - the result mixed over the
   target by it: soft edges where the GS's are one pixel's step. Where all around agree, the original exactly.
   `multiply` (128ths, 0-128): the draw's darkening taken as the target times (128 - multiply) / 128 instead -
   God of War II's NATURAL SHADOWS: its shadows subtract a fixed colour, black on a dark floor; multiplied they
   keep the floor (the maintainer 2026-12-01). radius and multiply 0: off (the GS's test and blend). Any thread;
   the next batches take it. */
void SetSoftDate(std::uint32_t fbp, std::uint32_t radius, std::uint32_t multiply = 0);
/* ALPHA TEST: false ACCURATE - an alpha test whose failing pixels still write (AFAIL FB_ONLY / ZB_ONLY with depth
   written, RGB_ONLY) is drawn in two passes over a batch, a primitive over one earlier in the batch beginning a
   batch of its own (the GS's order, exactly); true FAST - no such batch ends, as PCSX2's default draws them (its
   "two pass with pass/fail"): where a batch's primitives overlap, a failing pixel can land over a later passing
   one (God of War II's fight, the maintainer 2026-12-03 "A now": ~0.9 % of pixels differ a little, unseen side by
   side; ~1,500 batch ends a frame -> none, GPU -16 points at 1080p). PS2HOST_GPU_ALPHA_TEST_FAST=1: on from the
   start. Any thread; the next batches take it. */
void SetAlphaTestFast(bool fast);
/* FEEDBACK FAST: a primitive whose texture is its own target, reading where its batch drew already, does not end the
   batch (a copy of the target and a render pass end each) - it reads the target as the batch began, as PCSX2 draws
   it: not exact where a batch's primitives read each other's pixels (God of War II's lightning: ~5600 such batch
   ends a picture, heat-haze fans a few pixels off). PS2HOST_GPU_FEEDBACK_FAST=1: on from the start. Any thread. */
void SetFeedbackFast(bool fast);
/* TEXTURE FILTERING: 0 ACCURATE - the GS's own bilinear filter in gs.frag, bit for bit (and ANISOTROPIC FILTER's
   taps of it); 1 FAST - a texture the GPU's sampler can filter as the GS does (a texture from memory, its texels
   RGBA - palettes baked in -, REPEAT or CLAMP, no mipmaps) is filtered by the sampler, ANISOTROPIC FILTER by the
   sampler's own; not bit-exact (the GPU's sub-texel precision, not the GS's 1/16 steps). Any thread; the next
   batches take it; the bridge bakes palettes for FAST (TextureFilteringFast). */
void SetTextureFiltering(int mode);
bool TextureFilteringFast();
void SetShaderCompileMode(int mode);
int ShaderCompileMode();
/* SHADER NOTICE: true while draws are waiting for, skipped for or standing in for pipelines being made (and
   half a second after). Any thread. */
bool BuildingShaders();
/* `inner` on a thread of its own (threaded_renderer.cpp): what only hands
   work over is queued and made there in order; what answers or reads waits
   for the queue to empty first. One caller thread. */
std::unique_ptr<GsRenderer> MakeThreadedGsRenderer(std::unique_ptr<GsRenderer> inner);

/* How often the CPU has waited for the GPU to finish what was submitted, and
   for how long in all: "N submissions, S s waiting". */
std::string SubmitStats();
/* What went into the command buffers since the last call: barriers, layout
   transitions, compute dispatches, draws, rendering passes, feedback copies. */
std::string RendererCounters();
/* The GPU's time on the frames' command buffers, in all (nanoseconds; 0
   where the GPU keeps no time). */
std::uint64_t GpuBusyNanoseconds();
/* PS2HOST_GPU_PROFILE: the GPU's time since the last call, by what it did. */
std::string GpuProfileReport();

}  // namespace ps2gpu

#endif  /* PS2GPU_GS_RENDERER_H */
