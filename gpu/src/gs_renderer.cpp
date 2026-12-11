/*
 * GsRenderer on Vulkan (gs_renderer.h): triangles batched by state and drawn
 * with dynamic rendering into R8G8B8A8 targets, one per (FBP, FBW, PSM).
 *
 * One vertex and one fragment shader (shaders/gs.vert, gs.frag) do the GS's
 * per-pixel work: the texture function, the alpha test. Blending is the
 * fixed-function blender's, with the GS's factor - source alpha or FIX, where
 * 0x80 is 1.0 - as the fragment's second output (dual-source blending): the
 * GS's Cv = (A - B) * C + D becomes a source and a destination factor and an
 * operation, one pipeline per ALPHA setting, made when first used.
 *
 * Everything is synchronous for now - a flush records, submits and waits - which
 * keeps the first steps simple to check; batching across frames and keeping the
 * GPU busy come once the output matches the software GS.
 */

#include <algorithm>
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif
#include <array>
#include <atomic>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "gpu_internal.h"
#include "gs_frag.h"
#include "gs_frag_single.h"
#include "gs_frag_blend.h"
#include "gs_min_frag_dual.h"
#include "gs_min_frag_single.h"
#include "gs_vert.h"
#include "date_frag.h"
#include "date_vert.h"
#include "swizzle_comp.h"
#include "swizzle_image_comp.h"
#include "swizzle_depth_comp.h"
#include "depth_load_frag.h"
#include "decode_comp.h"
#include "decode_image_comp.h"
#include "patch_comp.h"
#include "shuffle_comp.h"
#include "shuffle16_comp.h"
#include "shuffle16_depth_comp.h"
#include "convert_comp.h"
#include "zconvert_comp.h"
#include "zload_frag.h"
#include "zop_frag.h"
#include "zop_frag_table.h"
#include "zop_table_comp.h"
#include "softdate_comp.h"

namespace ps2gpu {

namespace {

/* 32 bytes a vertex (was 64: the draws read every vertex across PCIe from system memory - God of War II at 1x, 236 k
   vertices a frame; and written into memory on the GPU, PS2HOST_GPU_VERTEX_VRAM, the copy cost the CPU, P1 12-04).
   fog_clut: F in bits 0-7, a palettized texture's CLUT in the ring, CSA and 8-bit in 8-31 (the ring entry a multiple
   of 256 - ClutRingEntry: its low byte free; gs.vert reads both from this one word). A sprite's S, T at its first
   and last pixels (gs.vert's range) apart (PendingVertices::Range): only a textured draw onto a target drawn larger
   reads them (gs.frag's snap), and only such a batch hands them to the GPU (Flush). */
struct PackedVertex {
    float x, y;
    std::uint8_t r, g, b, a;
    float s, t, q;
    std::uint32_t z;
    std::uint32_t fog_clut;
};
static_assert(sizeof(PackedVertex) == 32, "gs.vert's vertex: 32 bytes");
struct VertexRange {
    float v[4];
};
/* Each primitive carries its CLUT (PackedVertex::clut), so a new CLUT - or CSA - ends no batch (agent L, 2026-11-22:
   ~70 % of ZOE's batches in a fight ended on a new CLUT, the Odin 2's GPU busy with ~4,500 draws a frame).
   PS2HOST_GPU_CLUT_FLUSH=1: a batch per CLUT, as before (to compare). */
const bool g_clut_per_primitive = std::getenv("PS2HOST_GPU_CLUT_FLUSH") == nullptr;
/* A primitive's CLUT word (gs.vert's clut, gs.frag's draw_clut): its first entry in the ring (a multiple of 256: bits
   8-21, bit 22 of it in bit 28), CSA in bits 22-26, 8-bit in bit 27; the low byte is the vertex's fog. The ring's
   parts past the fourth start at 4 M entries - bit 22 of the entry: before 2026-12-11 it went into CSA's place and
   the 22-bit mask lost it, so at 5 or 6 GPU slots the draws of every fifth and sixth recording read the first part's
   CLUTs (God of War II's dark hand with prompt icons at 5 slots, P1's replay; PS2HOST_GPU_SLOTS 5 by default since
   b09576b). */
inline std::uint32_t ClutWord(std::uint32_t entry, std::uint32_t csa, bool eight) {
    return (entry & 0x3FFF00u) | ((entry >> 22) & 1u) << 28 | (csa & 31u) << 22 | (eight ? 1u : 0u) << 27;
}
// The vertex ring hands out 256-byte aligned runs, a batch's first vertex
// found by its offset: whole vertices to 256 bytes.
static_assert(256 % sizeof(PackedVertex) == 0, "a vertex must divide the ring's alignment");

/* A batch's vertices so far: room handed out a primitive at a time (Grow)
   and its fields written in place - no vertex built and then copied, nor
   its padding cleared (the vertex shader reads none of it). A splitscreen
   race appends ~400,000 a picture: push_back's temporary and copy were a
   twelfth of the GS thread. */
class PendingVertices {
public:
    std::size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    void clear() { size_ = 0; }
    PackedVertex* data() { return data_.get(); }
    PackedVertex& operator[](std::size_t i) { return data_[i]; }
    // Vertex i's range (gs.vert's), beside it.
    float* Range(std::size_t i) { return ranges_[i].v; }
    const VertexRange* ranges() const { return ranges_.get(); }
    PackedVertex* Grow(std::size_t n) {
        if (size_ + n > capacity_) {
            const std::size_t capacity = std::max<std::size_t>(capacity_ * 2, std::max<std::size_t>(size_ + n, 4096));
            std::unique_ptr<PackedVertex[]> data(new PackedVertex[capacity]);
            std::unique_ptr<VertexRange[]> ranges(new VertexRange[capacity]);
            if (size_) {
                std::memcpy(data.get(), data_.get(), size_ * sizeof(PackedVertex));
                std::memcpy(ranges.get(), ranges_.get(), size_ * sizeof(VertexRange));
            }
            data_ = std::move(data);
            ranges_ = std::move(ranges);
            capacity_ = capacity;
        }
        PackedVertex* at = data_.get() + size_;
        size_ += n;
        return at;
    }

private:
    std::unique_ptr<PackedVertex[]> data_;
    std::unique_ptr<VertexRange[]> ranges_;
    std::size_t size_ = 0, capacity_ = 0;
};

/* What the fragment shader is told, after the vertex shader's 16 bytes. */
struct FragmentParams {
    std::uint32_t textured, tfx, tcc, atst, aref, fix_factor, fix, afail, fge, fogcol, pabe;
    std::uint32_t bilinear, wms, wmt, minu, maxu, minv, maxv;
    std::uint32_t tw, th, tex_format;
    std::uint32_t texa;         // TA0 in bits 0-7, TA1 8-15, AEM 16
    std::uint32_t image_size;   // the bound image's pixels: width in bits 0-15, height 16-31
    std::uint32_t logic, keep;
    std::uint32_t scale;        // the texture's pixels to a GS texel (a target drawn larger: GsScale::Packed)
    std::uint32_t blend_ops;    // bits 0-7: blending in the shader, ALPHA's A, B, C, D, two bits each;
                                // 8-15: a sprite on a target drawn larger: 2 (0: none)
    std::uint32_t clut;         // tex_format 5: the CLUT's first entry in the ring (0-21), CSA (22-26), 8-bit (27)
};
static_assert(16 + sizeof(FragmentParams) <= 128, "push constants: 128 bytes is all Vulkan promises");
constexpr std::uint32_t kFragmentOffset = 16;

/* gs.frag's kFeatures: what a draw with these parameters may use (each bit
   as the shader has it), for a pipeline made without the rest. Kept in a
   pipeline key's bits 16-27, inverted: a key without them is the whole
   shader. */
constexpr int kFeatureShift = 16;
constexpr std::uint32_t kFeatureBits = 0xFFFu;
// A copy of the target a batch reads (feedbacks_): copied into, or written by softdate.comp.
constexpr VkImageUsageFlags kFeedbackUsage =
    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
std::uint32_t Features(const FragmentParams& p) {
    std::uint32_t f = 0;
    if (p.textured) {
        f |= 1u;                                                    // kTextured
        if (p.tex_format & 0x100u) f |= 2u;                         // kReplaced
        if (p.bilinear & 2u) f |= 4u | 8u;                          // kMip (its levels may be bilinear)
        if (p.bilinear & 1u) f |= 8u;                               // kLinear
        if (p.tex_format & 0xFFu) f |= 16u;                         // kExpand
        if (p.scale != GsScale{}.Packed()) f |= 32u;                // kFine
        if (((p.blend_ops >> 8) & 255u) > 1u) f |= 64u;             // kSnap
    }
    if (p.fge) f |= 128u;                                           // kFog
    // kAlphaTest: anything discarded by it - never in a pass of all pixels (afail 2), whose pipeline then has
    // no discard at all and the GPU tests depth before the shader.
    // (afail 4, RgbOnlyOnePass: no discard - the shader's own branch, outside kAlphaTest.)
    if (p.afail != 2u && p.afail != 4u && (p.atst != 1u || p.afail == 1u)) f |= 256u;
    if (p.pabe) f |= 512u;                                          // kPabe
    if (p.logic) f |= 1024u;                                        // kLogic
    if ((p.blend_ops >> 16) & 1u) f |= 2048u;                       // kSixteen
    return f;
}

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    // Where in `memory` (ImageMemory: a piece of a block, of a size class -
    // class 0 its own allocation), and of which memory type.
    VkDeviceSize offset = 0;
    std::uint32_t piece_class = 0, memory_type = 0;
    VkImageView view = VK_NULL_HANDLE;
    VkImageView words = VK_NULL_HANDLE;     /* an RGBA8 image's texels as 32-bit words (gs.frag's gather) */
    std::uint32_t width = 0, height = 0;    // in GS pixels
    GsScale scale;                          // the image's pixels to a GS pixel, each way (targets, depth)
    std::uint32_t levels = 1;               // mipmap levels (a texture pack's replacements)
    std::uint32_t pw() const { return ScaleSize(width, scale.x); }
    std::uint32_t ph() const { return ScaleSize(height, scale.y); }
    // GS pixel x's (y's) first image pixel; at the image's end (x = width) the image's end.
    std::uint32_t EdgeX(std::uint32_t x) const { return x >= width ? pw() : std::min(ScaleEdge(x, scale.x), pw()); }
    std::uint32_t EdgeY(std::uint32_t y) const { return y >= height ? ph() : std::min(ScaleEdge(y, scale.y), ph()); }
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageUsageFlags usage = 0;                 /* as made (MakeImage) */
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkDescriptorSet sampled = VK_NULL_HANDLE;   /* a target read by the DATE setup pass */
    VkDescriptorSet storage = VK_NULL_HANDLE;   /* a target as the swizzle's storage image */
    VkImageView depth_view = VK_NULL_HANDLE;    /* a depth buffer's depth alone, to sample */
    VkDescriptorSet depth_sampled = VK_NULL_HANDLE;     /* ...for the swizzle */
};

// Depth with stencil: the stencil carries the destination alpha test.
/* PS2HOST_GPU_WHATIF_D32=1 (diagnosis only - WRONG pictures where DATE tests): depth buffers D32_SFLOAT without the
   stencil (no destination alpha test then) - what the stencil's bytes cost the draws (God of War II at 5x on the
   replay: the draws' floor without the shader's work above PCSX2's whole frame; P 12-04). */
bool WhatIfD32() {
    static const bool d32 = [] {
        const char* e = std::getenv("PS2HOST_GPU_WHATIF_D32");
        return e && *e == '1';
    }();
    return d32;
}
VkFormat DepthFormat() { return WhatIfD32() ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_D32_SFLOAT_S8_UINT; }
VkFormat StencilFormat() { return WhatIfD32() ? VK_FORMAT_UNDEFINED : VK_FORMAT_D32_SFLOAT_S8_UINT; }

struct Texture {
    Image image;
    VkDescriptorSet sets[28] = {};      /* by sampler: samplers_' 8, then FAST's 20 (kHwSampler) */
    /* A texture drawn as a texture pack's replacement (UseReplacement): its
       id, 0 for none. A replacement itself (replacements_): gs.frag's
       tex_format for it - bit 8, levels - 1 in bits 9-11 - when it was last
       drawn (frames, Kick's), its size in memory. */
    std::uint64_t replacement = 0;
    std::uint32_t replaced = 0;
    std::uint64_t last_used = 0;
    VkDeviceSize bytes = 0;
    /* A draw sampled it since it was last decoded: a decode now takes another image (TextureFromMemory), so
       that it need not wait for those draws. */
    bool sampled = false;
};

// What the frames' command buffers hold (RendererCounters, PS2HOST_GPU_LOG).
std::uint64_t g_barriers = 0, g_transitions = 0, g_dispatches = 0, g_draws = 0, g_passes = 0, g_feedback = 0;
// The feedback copies' image pixels, and of them SOFT DATE's: its copies, those whose batch writes alpha (COUNT).
std::uint64_t g_feedback_px = 0, g_soft_copies = 0, g_soft_copy_px = 0, g_soft_alpha_written = 0;
/* g_barriers by where (PS2HOST_GPU_COUNT's "barriers by"): full (MemoryBarrier), transfers/compute written
   (BuffersWrittenBarrier), after compute on the same layout (TransitionAfterCompute), Z16 shuffles, 16-bit
   shuffles, the shuffle table; and g_transitions: a layout changed, or the same layout (a GENERAL target). */
enum BarrierWhy { kBarFull, kBarBuffers, kBarAfterCompute, kBarZ16, kBarShuffle16, kBarTable, kBarWhys };
std::uint64_t g_barrier_by[kBarWhys] = {};
std::uint64_t g_transitions_same = 0;
/* The draws' vertices, dynamic-state calls (vkCmdSet*: depth test/write/compare, stencil test, viewport, scissor, a
   blend change as one), pipeline binds and descriptor-set binds (PS2HOST_GPU_COUNT's line; each draw also one push of
   its fragment parameters). */
std::uint64_t g_vertices = 0, g_state_calls = 0, g_pipeline_binds = 0, g_set_binds = 0;
// Shuffle triplets done as one swap (FuseShuffles; PS2HOST_GPU_COUNT's line).
std::uint64_t g_shuffles_fused = 0;
std::uint64_t g_pixels[3] = {};     // image pixels drawn: all, textured, filtered from memory in the shader (COUNT)
std::mutex g_pixels_lock;
// Whole-image passes (COUNT): Z16 shuffles, 16-bit shuffles, view conversions, depth to colour, colour to depth -
// how many, and the image pixels each visits.
std::uint64_t g_compute[5] = {}, g_compute_px[5] = {};
std::map<std::uint32_t, std::uint64_t> g_pixels_by;     // ... by FBP << 12 | PSM << 6 | sprite 5 | blended 4 | size
std::uint64_t g_partial_decodes = 0, g_partial_texels = 0;     // GsTextureDecode::part_* kept the image
// Why each pass ended (RendererCounters): a draw's destination alpha test,
// its copy of its own target, a source to make readable, another target,
// another depth buffer; anything else recorded (VulkanGpu::end_pass).
enum PassEnd { kEndDate, kEndFeedback, kEndSource, kEndTarget, kEndDepth, kEndOther, kEndWhys };
std::uint64_t g_pass_ends[kEndWhys] = {};
// Passes ended by other work, by the source line of the Record call that brought it (gpu_internal.h).
constexpr unsigned kOtherEndLines = 8192;
std::uint64_t g_other_end_lines[kOtherEndLines] = {};
/* Why a batch ended (M4 groundwork, 2026-11-13): the first group of SameBatch's fields that differed, or the
   overlap rule of DrawTriangles (a feedback / shader-blend / two-pass primitive over the batch so far). */
enum BatchBreak { kBreakTarget, kBreakScissor, kBreakTexture, kBreakTextureMode, kBreakAlphaTest, kBreakBlend,
                  kBreakDepth, kBreakFog, kBreakDate, kBreakSprite, kBreakOverlap, kBreakOverlapFeedback,
                  kBreakOverlapTwoPass, kBreakWhys };   /* kBreakOverlap: a shader-blend primitive */
std::uint64_t g_batch_breaks[kBreakWhys] = {};
std::uint64_t g_clut_flushes = 0;       /* batches ended by a new CLUT (ClutVersion) */
std::atomic<int> g_shader_mode{kShaderHybrid};  // SetShaderCompileMode's wish (the renderer takes it a picture)
std::uint64_t g_shader_skips = 0;               // draws SKIP / WAIT left out (their pipeline not made yet)
std::atomic<int> g_anisotropy{0};               // SetAnisotropy: 0 off, 1 2x .. 4 16x (log2 of the taps)
// SetAlphaTestFast (ALPHA TEST FAST): no two-pass batch ends; PS2HOST_GPU_ALPHA_TEST_FAST=1 (or the old diagnosis
// PS2HOST_GPU_WHATIF=nobreak) on from the start.
std::atomic<bool> g_alpha_test_fast{[] {
    const char* e = std::getenv("PS2HOST_GPU_ALPHA_TEST_FAST");
    const char* w = std::getenv("PS2HOST_GPU_WHATIF");
    return (e && *e && *e != '0') || (w && std::string(w) == "nobreak");
}()};
// A lambda kept out of line (its locals not in the caller's frame): DrawTriangles' rare paths.
#if defined(__clang__) || defined(__GNUC__)
#define GS_OUT_OF_LINE __attribute__((noinline))
#else
#define GS_OUT_OF_LINE
#endif
// SetFeedbackFast (FEEDBACK FAST): no batch end where a primitive's texture - its own target - covers what the batch
// drew already; PS2HOST_GPU_FEEDBACK_FAST=1 (or 0) on (off) from the start.
std::atomic<bool> g_feedback_fast{[] {
    const char* e = std::getenv("PS2HOST_GPU_FEEDBACK_FAST");
    return e && *e && *e != '0';
}()};
// SetSoftDate: FBP in bits 0-8, the radius (GS pixels) 16-23, the multiply (128ths) 24-31; 0 off.
// PS2HOST_GPU_SOFT_DATE=<fbp hex>,<radius>[,<multiply>]: on from the start (a GS replay's, a test's).
std::uint32_t PackSoftDate(std::uint32_t fbp, std::uint32_t radius, std::uint32_t multiply) {
    radius = std::min(radius, 255u);
    multiply = std::min(multiply, 128u);
    return radius || multiply ? (fbp & 0x1FFu) | radius << 16 | multiply << 24 : 0u;
}
std::atomic<std::uint32_t> g_soft_date{[] {
    const char* e = std::getenv("PS2HOST_GPU_SOFT_DATE");
    if (!e) return 0u;
    char* end = nullptr;
    const unsigned long fbp = std::strtoul(e, &end, 16);
    const unsigned long radius = end && *end == ',' ? std::strtoul(end + 1, &end, 10) : 0;
    const unsigned long multiply = end && *end == ',' ? std::strtoul(end + 1, nullptr, 10) : 0;
    return PackSoftDate(std::uint32_t(fbp), std::uint32_t(std::min(radius, 255ul)), std::uint32_t(std::min(multiply, 128ul)));
}()};
std::atomic<int> g_texture_filtering{0};        // SetTextureFiltering: 0 ACCURATE, 1 FAST
std::uint64_t g_hw_filtered = 0;                // batches the sampler filtered (FAST; PS2HOST_GPU_COUNT)
/* TEXTURE FILTERING FAST's samplers, after samplers_' 8 in Texture::sets: linear, the anisotropy (1, 2, 4, 8, 16:
   the level) and CLAMP's two modes (REPEAT / CLAMP each way) - kHwSampler + level * 4 + (clamp_s << 1 | clamp_t). */
constexpr int kHwSampler = 8, kHwLevels = 5;
std::atomic<long long> g_building_at{0};        // when a draw last waited / skipped / stood in (steady ms)
long long SteadyMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
std::atomic<std::uint64_t> g_marked_building{0};   // MarkBuilding's calls (the GPU thread log's: stand-ins and waits)
void MarkBuilding() {
    g_marked_building.fetch_add(1, std::memory_order_relaxed);
    g_building_at.store(SteadyMs(), std::memory_order_relaxed);
}
std::uint64_t g_batches = 0;            /* batches recorded (Flush with something pending) */
/* The two-pass breaks by AFAIL (0 KEEP .. 3 RGB_ONLY) and ZTST (0 NEVER or no depth, 1 ALWAYS, 2 GEQUAL, 3 GREATER). */
std::uint64_t g_two_pass_breaks[4][4] = {};
std::map<std::string, std::uint64_t> g_two_pass_kinds;   /* PS2HOST_GPU_COUNT: what the two-pass breakers are */
std::uint64_t g_two_pass_kept = 0;      /* two-pass primitives kept in the batch: boxes touched, triangles not */
/* DrawTriangles' primitives by the way they took (PS2HOST_GPU_COUNT): alpha folded, feedback / shader blend / two
   passes, sprite, flat (upscaled), the plain rest; and of all, how many came with the state of the one before. */
std::uint64_t g_prim_paths[6] = {};
/* Target breaks by what changed: 0 FBP, 1 FBW/PSM only, 2 FBMSK only; 3: FBP back to the one before the last
   (A, B, A). Texture breaks: 0 only the texture differs (the rest of the state equal), 1 sampling a target is
   involved, 2 the texture and more; 3: the texture used two batches back again. */
std::uint64_t g_target_why[4] = {};
std::uint64_t g_texture_why[4] = {};
/* Texture breaks by the other state groups that changed with the texture (bits: 0 TFX/TCC, 1 filter/mip,
   2 wrap/region, 3 TW/TH, 4 format/TEXA, 5 alpha test, 6 blend, 7 depth, 8 fog/sprite/DATE), and the FBMSK
   changes (from << 32 | to) - diagnostics (PS2HOST_GPU_COUNT=1). */
std::uint64_t g_texture_more[512] = {};
std::map<std::uint64_t, std::uint64_t> g_fbmsk_pairs;

/* PS2HOST_GPU_GENERAL_TARGETS=1 (a trial): colour targets drawn in GENERAL, the layout the shuffles and conversions
   (compute) use - no layout change between them and the draws (God of War II at 2880x2160: 26 shuffles a picture,
   each between draws into the same picture; a layout change may make the GPU decompress the whole image). Then a
   change to GENERAL where it already is still waits for what came before (an image barrier, no layout change). */
bool GeneralTargets() {
    static const bool general = std::getenv("PS2HOST_GPU_GENERAL_TARGETS") != nullptr;
    return general;
}

/* PS2HOST_GPU_WHATIF_NOSTORAGE=1 (diagnosis only - WRONG pictures): colour targets made without STORAGE usage, and
   every compute pass on one (swizzle from and to memory, shuffles, conversions) left out - what the draws cost on
   targets the GPU may keep compressed (a storage image may lose its framebuffer compression; PCSX2's targets are
   no storage images). God of War II at 5x: draws ~11 ms a picture, bandwidth-bound by the estimate (P 12-04). */
bool WhatIfNoStorage() {
    static const bool none = [] {
        const char* e = std::getenv("PS2HOST_GPU_WHATIF_NOSTORAGE");
        return e && *e == '1';
    }();
    return none;
}

/* PS2HOST_GPU_WHATIF_SYNC=1 (diagnosis only - WRONG pictures, races): every barrier that changes no layout left
   out - the full ones (MemoryBarrier), those after transfers and compute (BuffersWrittenBarrier, the same-layout
   TransitionAfterCompute and Transition), and those between compute passes on the same images - the layout changes
   kept. What the GPU's waits cost where the fill does not hide them (God of War II at 1x: ~2.2 ms of draws with a
   trivial shader against PCSX2's 0.7 ms a whole frame; 463 barriers a frame against its 12, P1 12-04). */
bool WhatIfSync() {
    static const bool none = [] {
        const char* e = std::getenv("PS2HOST_GPU_WHATIF_SYNC");
        return e && *e == '1';
    }();
    return none;
}

void Transition(VkCommandBuffer cmd, Image& t, VkImageLayout to, VkAccessFlags dst_access,
                VkPipelineStageFlags dst_stage) {
    if (t.layout == to && (WhatIfSync() || !(to == VK_IMAGE_LAYOUT_GENERAL && GeneralTargets()))) return;
    ++g_transitions;
    if (t.layout == to) ++g_transitions_same;
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = t.layout;
    b.newLayout = to;
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = dst_access;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = t.image;
    b.subresourceRange = {t.aspect, 0, t.levels, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &b);
    t.layout = to;
}

/* Full barriers (MemoryBarrier) of g_barriers, and of them those with nothing recorded since the one before (no
   dispatch, draw or pass: two in a row - one would do). PS2HOST_GPU_COUNT's line. */
std::uint64_t g_full_barriers = 0, g_double_barriers = 0;

/* Everything written so far, visible to everything after.
   PS2HOST_GPU_WHATIF_BARRIERS=0 (diagnosis only - WRONG pictures, races): none of these, to weigh what the full
   barriers cost at most (God of War II at 5x: ~104 barriers a picture against PCSX2's 12, P1 12-04). */
void MemoryBarrier(VkCommandBuffer cmd) {
    static const bool none = [] {
        const char* e = std::getenv("PS2HOST_GPU_WHATIF_BARRIERS");
        return e && *e == '0';
    }();
    static std::uint64_t last_work = ~0ull;
    const std::uint64_t work = g_dispatches + g_draws + g_passes;
    ++g_full_barriers;
    if (work == last_work) ++g_double_barriers;
    last_work = work;
    if (none || WhatIfSync()) return;
    ++g_barriers;
    ++g_barrier_by[kBarFull];
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &b, 0,
                         nullptr, 0, nullptr);
}

/* PS2HOST_GPU_FULL_BARRIERS=1: every barrier of a texture decode and a CLUT write as it was (everything before
   it, visible to everything after - tier E's way, for comparison). */
bool FullBarriers() {
#if PS2HOST_NO_TIER_E
    return false;               // (a tier-E switch: not in a build without tier E)
#else
    static const bool full = std::getenv("PS2HOST_GPU_FULL_BARRIERS") != nullptr;
    return full;
#endif
}

/* Writes by transfers and compute shaders - the only ones that write GPU local memory and the CLUT buffer
   (drawing only reads them) - visible to `dst_stage`, without waiting for the drawing before: a texture
   decode between draws was a full barrier, the GPU idle until every draw before it had finished (ZOE's
   fight: ~100 a picture). */
void BuffersWrittenBarrier(VkCommandBuffer cmd, VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) {
    if (FullBarriers()) return MemoryBarrier(cmd);
    if (WhatIfSync()) return;
    ++g_barriers;
    ++g_barrier_by[kBarBuffers];
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask = dst_access;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst_stage, 0, 1,
                         &b, 0, nullptr, 0, nullptr);
}

/* An image's layout changed after only the transfers and compute shaders before it touched it (a texture's
   image a decode writes that no draw has sampled since it was last written). */
void TransitionAfterCompute(VkCommandBuffer cmd, Image& t, VkImageLayout to, VkAccessFlags dst_access,
                            VkPipelineStageFlags dst_stage) {
    if (FullBarriers()) return Transition(cmd, t, to, dst_access, dst_stage);
    if (t.layout == to) {
        // The same layout: the writes before still ordered with what follows.
        if (WhatIfSync()) return;
        ++g_barriers;
        ++g_barrier_by[kBarAfterCompute];
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        b.dstAccessMask = dst_access;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst_stage, 0,
                             1, &b, 0, nullptr, 0, nullptr);
        return;
    }
    ++g_transitions;
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = t.layout;
    b.newLayout = to;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask = dst_access;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = t.image;
    b.subresourceRange = {t.aspect, 0, t.levels, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst_stage, 0, 0,
                         nullptr, 0, nullptr, 1, &b);
    t.layout = to;
}

/* decode.comp's push constants: GsTextureDecode without the CLUT. */
struct DecodeParams {
    std::uint32_t tbp, tbw, psm, tw, th, wms, wmt, minu, maxu, minv, maxv, texa_lo, ta1, csa;
    std::uint32_t mode = 0;     // 0 a texture, 1 a CLUT load
    std::uint32_t row0 = 0;     // into the image (decode_image_pipeline_): the level's first row
    std::uint32_t x0 = 0, y0 = 0;   // the first texel decoded (a partial re-decode's rectangle)
};

/* swizzle.comp's push constants. */
struct SwizzleParams {
    std::uint32_t bp, bw, psm, cols, rows, stride, to_memory, depth, row0;
    std::uint32_t scale = kScaleOne;    // columns: the image's pixels to a GS pixel (GsScale's x): one taken to
                                        // memory (ScaleMid), the rectangle filled from it (ScaleEdge)
    std::uint32_t keep_colour = 0;  // from memory: the square's colour kept where memory differs in alpha alone
    std::uint32_t col0 = 0;         // the first column moved (`cols` the end): a write-back of the pages drawn
    std::uint32_t scale_y = kScaleOne;  // rows: GsScale's y
};
SwizzleParams Swizzle(std::uint32_t bp, std::uint32_t bw, std::uint32_t psm, std::uint32_t cols, std::uint32_t rows,
                      std::uint32_t stride, std::uint32_t to_memory, std::uint32_t depth, std::uint32_t row0,
                      GsScale scale) {
    SwizzleParams p{bp, bw, psm, cols, rows, stride, to_memory, depth, row0, scale.x};
    p.scale_y = scale.y;
    return p;
}

/* shuffle.comp's push constants (ChannelShuffle). */
struct ShuffleParams {
    std::uint32_t dst_bp, dst_bw, dst_view;
    std::uint32_t view_bp;
    std::uint32_t rx0, ry0, cols, rows;
    std::int32_t qx0, qy0, qx1, qy1;
    std::int32_t period, run;
    std::int32_t du, dv;
    std::uint32_t src_bp, src_bw, src_view;
    std::uint32_t img_bp, img_w, img_h;
    std::uint32_t write16;
    std::uint32_t ta0, ta1, flags;
    std::uint32_t scale_x, scale_y;     // the target's GsScale
};

/* shuffle16.comp's (ChannelShuffle from a colour image's 16-bit view). */
struct Shuffle16Params {
    std::uint32_t dst_bp, dst_bw, dst_view;
    std::uint32_t view_bp;
    std::uint32_t rx0, ry0, cols, rows;
    std::int32_t qx0, qy0, qx1, qy1;
    std::int32_t period, run;
    std::int32_t du, dv;
    std::uint32_t src_bp, src_bw, src_view;
    std::uint32_t img_bp, img_bw, img_w, img_h;
    std::uint32_t write16;
    std::uint32_t ta0, ta1, flags;
    std::uint32_t img_psm;
    std::uint32_t scale_x, scale_y;
    std::uint32_t src_scale_x, src_scale_y;     // the source image's (shuffle16.comp's; the target's with
                                                // PS2HOST_GPU_SHUFFLE_SRC_SCALE=0)
};
static_assert(sizeof(Shuffle16Params) <= 128, "push constants");

constexpr std::uint32_t kDepthRows = 512;   // a depth buffer's rows (DrawTriangles; the bridge's)
constexpr VkDeviceSize kLocalMemory = 4u << 20;
constexpr VkDeviceSize kLinear = VkDeviceSize(2048) * 1024 * 4;    // the largest image, a value a pixel (at scale 1)
constexpr std::uint32_t kMaxScale = 8 * kScaleOne;  // across at most: RENDER RESOLUTION's
// down at most: a game drawing fields (224 lines shown) needs 9.6x for 2160 lines (RENDER RESOLUTION 4K)
constexpr std::uint32_t kMaxScaleY = 10 * kScaleOne;

/* FBMSK as the bits of the target's RGBA bytes it keeps. FBMSK is in RGBA32
   bit positions whatever the format (the GS masks the colour before it is
   made 16-bit, as the software GS and PCSX2 do): a 16-bit format stores the
   top five bits of each colour byte and alpha's top bit (0x80F8F8F8), the
   rest stay 0 either way, so count as kept; a 24-bit format keeps the alpha
   it does not store. (Read as a 16-bit pixel's bits, Burnout 3's FBMSK
   0x3FFF wrote alpha's top two bits alone, not its byte: its depth into the
   picture's alpha - the haze, the sun's halo - came out wrong.) */
std::uint32_t KeptBits(std::uint32_t fbmsk, std::uint32_t psm) {
    if (psm == 0x02 || psm == 0x0A || psm == 0x32 || psm == 0x3A) return fbmsk | ~0x80F8F8F8u;
    if (psm == 0x01 || psm == 0x31) return fbmsk | 0xFF000000u;
    return fbmsk;
}

/* The channels written whole or in part (Vulkan's write mask: R, G, B, A in
   bits 0-3). */
std::uint32_t WriteMask(std::uint32_t kept) {
    std::uint32_t mask = 0;
    for (int channel = 0; channel < 4; ++channel)
        if (((kept >> (8 * channel)) & 0xFF) != 0xFF) mask |= 1u << channel;
    return mask;
}

/* Whether some channel is written only in part. */
bool PartlyMasked(std::uint32_t kept) {
    for (int channel = 0; channel < 4; ++channel) {
        const std::uint32_t byte = (kept >> (8 * channel)) & 0xFF;
        if (byte != 0 && byte != 0xFF) return true;
    }
    return false;
}

/* A blend the blender cannot do: FIX over 0x80 is a factor over 1.0, which
   a fixed-point target clamps to 1 (Burnout 3's glow: (Cs - Cd) * 0xFF/128,
   then Cs * 0xFF/128 - at half its strength). The shader blends instead,
   from a copy of the target. */
bool Is16Bit(std::uint32_t psm) { return psm == 0x02 || psm == 0x0A || psm == 0x32 || psm == 0x3A; }

/* SOFT DATE (SetSoftDate) for this draw: blended, DATE, into the chosen 32-bit target - its radius in GS pixels
   (bits 0-7) and multiply in 128ths (8-15), else 0. Such a draw blends in the shader (the target's copy read around
   each pixel), without DATE's stencil. */
std::uint32_t SoftDateOf(const GsDrawState& s) {
    if (!s.date || !s.blend || Is16Bit(s.psm)) return 0;
    const std::uint32_t soft = g_soft_date.load(std::memory_order_relaxed);
    return soft && (soft & 0x1FFu) == s.fbp ? soft >> 16 : 0;
}

bool ShaderBlend(const GsDrawState& s) {
    if (!s.blend) return false;
    if (SoftDateOf(s)) return true;
    // Into a 16-bit target: the blend's result cut to five bits a channel,
    // as the GS stores it (the blender would keep eight: the next blend over
    // it would read more than the GS has - Burnout 3's picture copied into
    // its 16-bit display buffer, blended over the last, came out 9 brighter
    // in the dark).
    if (Is16Bit(s.psm)) return true;
    if (s.a == s.b) return false;
    // The destination's alpha as the factor (C = Ad): over 128 on the GS,
    // over 255 as the blender reads a byte (DST_ALPHA) - at half its strength.
    // In the shader for a small target (Burnout 3's sky: its 64x32 gradient
    // blended by the alpha laid down first) and for sprites (its full-screen
    // passes - Cs * Ad + Cd over the picture, after a crash: strips side by
    // side, one copy of the picture for all), not for the race's scene: it
    // blends by Ad too, thousands of overlapping triangles, each needing a
    // fresh copy of the picture - 60 frames a second at 3x became 47. There
    // the frame's alpha is small (under 16) while the scene is drawn: half
    // strength of almost nothing.
    if (s.c == BlendAlpha::Dest) return s.fbw <= 2 || s.sprite_prim;
    return s.c == BlendAlpha::Fix && s.fix > 0x80;
}
constexpr std::uint32_t kShaderBlend = 1u << 15;
/* A pipeline key's bit 29: the alpha channel blended by the second output's alpha - 1 for a pixel that passes the
   alpha test, 0 for one that fails: its alpha As or the target's as it was (RgbOnlyOnePass; gs.frag's afail 4). The
   colour's C then from the second output's colour (the same value). Beyond the feature bits (16-27). */
constexpr std::uint32_t kAlphaByPass = 1u << 29;

/* The pipeline a state needs: blending and its operands, and the write mask
   (bits 9-12, inverted so that 0 is the plain pipeline); bit 15 the blend
   in the shader. */
std::uint32_t PipelineKey(const GsDrawState& s) {
    const std::uint32_t masked = (~WriteMask(KeptBits(s.fbmsk, s.psm)) & 0xF) << 9;
    if (!s.blend) return masked;
    return masked | 1u | std::uint32_t(s.a) << 1 | std::uint32_t(s.b) << 3 | std::uint32_t(s.c) << 5 |
           std::uint32_t(s.d) << 7 | (ShaderBlend(s) ? kShaderBlend : 0u);
}

/* Cv = (A - B) * C + D as the blender's src * sf (op) dst * df. Each of Cs and
   Cd ends up with a coefficient (A is it) - (B is it), times C, plus (D is it):
   0, 1, C, -C, 1 - C, or 1 + C (more than the blender's factors reach; taken
   as 1). */
VkPipelineColorBlendAttachmentState Blending(std::uint32_t key, bool dual_source) {
    VkPipelineColorBlendAttachmentState b{};
    b.colorWriteMask = ~(key >> 9) & 0xF;           // R, G, B, A are bits 0-3, as Vulkan has them
    if ((key >> 13) & 3) return b;                  // (a logic op replaces blending)
    if (key & kShaderBlend) return b;               // (the shader blends)
    const bool by_pass = dual_source && (key & kAlphaByPass);
    if (!(key & 1)) {
        if (!by_pass) return b;
        // Not blended: the colour as it is, the alpha by the test's pass.
        b.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        b.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
        b.colorBlendOp = VK_BLEND_OP_ADD;
        b.srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC1_ALPHA;
        b.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
        b.alphaBlendOp = VK_BLEND_OP_ADD;
        b.blendEnable = VK_TRUE;
        return b;
    }
    const auto a = BlendColour((key >> 1) & 3), bb = BlendColour((key >> 3) & 3), d = BlendColour((key >> 7) & 3);
    const auto c = BlendAlpha((key >> 5) & 3);
    const bool dest_alpha = c == BlendAlpha::Dest;
    const VkBlendFactor kC = dest_alpha ? VK_BLEND_FACTOR_DST_ALPHA
                             : by_pass ? VK_BLEND_FACTOR_SRC1_COLOR
                             : dual_source ? VK_BLEND_FACTOR_SRC1_ALPHA : VK_BLEND_FACTOR_SRC_ALPHA;
    const VkBlendFactor kOneMinusC = dest_alpha ? VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA
                                     : by_pass ? VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR
                                     : dual_source ? VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA
                                                   : VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    auto coefficient = [&](BlendColour who, bool* negative) {
        const int m = int(a == who) - int(bb == who);
        const bool plus_one = d == who;
        *negative = false;
        if (m == 0) return plus_one ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ZERO;
        if (m == 1) return plus_one ? VK_BLEND_FACTOR_ONE : kC;
        if (plus_one) return kOneMinusC;
        *negative = true;
        return kC;
    };
    bool src_negative, dst_negative;
    b.srcColorBlendFactor = coefficient(BlendColour::Source, &src_negative);
    b.dstColorBlendFactor = coefficient(BlendColour::Dest, &dst_negative);
    b.colorBlendOp = VK_BLEND_OP_ADD;
    if (!src_negative && dst_negative) b.colorBlendOp = VK_BLEND_OP_SUBTRACT;
    else if (src_negative && !dst_negative) b.colorBlendOp = VK_BLEND_OP_REVERSE_SUBTRACT;
    else if (src_negative && dst_negative) b.srcColorBlendFactor = b.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
    // The GS writes the source alpha as it is; blending is for colour only (kAlphaByPass: As where the alpha test
    // passes, the target's where it fails).
    b.srcAlphaBlendFactor = by_pass ? VK_BLEND_FACTOR_SRC1_ALPHA : VK_BLEND_FACTOR_ONE;
    b.dstAlphaBlendFactor = by_pass ? VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA : VK_BLEND_FACTOR_ZERO;
    b.alphaBlendOp = VK_BLEND_OP_ADD;
    b.blendEnable = VK_TRUE;
    return b;
}

/* AFAIL RGB_ONLY in ONE pass, exactly: no depth written (the failing pixels' only difference is then the alpha they
   leave), so each pixel writes its colour and either its alpha (passing) or the target's (failing) - by blending
   (kAlphaByPass), with no discard (the GPU tests depth before the shader), and none of the two passes' batch breaks
   (God of War II's fight: ~1,450 a frame under ALPHA TEST ACCURATE, its RGB_ONLY draws ~17 % of the GPU at 5x drawn
   twice). 1: the alpha not written anyway (FBMSK) - a plain pass of every pixel; 2: alpha by the pass; 0: two passes
   (depth written, a partly masked channel's logic ops, the shader's blend, PABE, no second output).
   PS2HOST_GPU_RGB_ONLY_ONE_PASS=0: two passes, as before. */
int RgbOnlyOnePass(const GsDrawState& s, bool dual_source, bool logic_op) {
    static const bool off = [] {
        const char* e = std::getenv("PS2HOST_GPU_RGB_ONLY_ONE_PASS");
        return e && *e == '0';
    }();
    if (off || !s.alpha_test || s.atst == 1 || s.afail != 3 || (s.depth && s.depth_write)) return 0;
    const std::uint32_t kept = KeptBits(s.fbmsk, s.psm);
    if (!(WriteMask(kept) & 8u)) return 1;
    if (logic_op && PartlyMasked(kept)) return 0;   // (perhaps drawn with logic ops: as before)
    if (!dual_source || ShaderBlend(s) || (s.blend && s.pabe)) return 0;
    return 2;
}

/* `bytes_differ`: the caller knows the two states' bytes differ (SameStateBytes false) - the whole-state memcmp
   left out (DrawTriangles compares once a primitive). */
bool SameBatch(const GsDrawState& x, const GsDrawState& y, bool bytes_differ = false) {
    // PS2HOST_GPU_WHATIF_MERGE=1 (diagnosis only - WRONG pictures): texture, CLUT and FBMSK changes do not end a
    // batch, as state carried per primitive would let them; the GPU time and batch count it gives are what that
    // work could win at most.
    static const bool what_if = std::getenv("PS2HOST_GPU_WHATIF_MERGE") != nullptr;
    // A few fields any batch must share, first: most asks are about another batch's state (ChooseBatch asks each
    // open one), which these tell at once - the whole-state memcmp below ran to the end for each (the CLUT, last,
    // differs a primitive): ~10 % of the renderer's thread (ZOE's boss fight, 2026-11-22). The same answer.
    if (!what_if && (x.fbp != y.fbp || x.textured != y.textured || (x.textured && x.texture != y.texture) ||
                     x.blend != y.blend || x.alpha_test != y.alpha_test || x.depth != y.depth || x.sprite != y.sprite ||
                     x.fbmsk != y.fbmsk))
        return false;
    // Most primitives come with the very state of the one before (the
    // bridge's fast path): the same bytes are the same fields, at once.
    if (!bytes_differ && SameStateBytes(x, y)) return true;
    if (what_if) {
        GsDrawState a = x, b = y;
        b.fbmsk = a.fbmsk;
        b.texture = a.texture;
        b.tw = a.tw;
        b.th = a.th;
        b.minu = a.minu;
        b.maxu = a.maxu;
        b.minv = a.minv;
        b.maxv = a.maxv;
        b.wms = a.wms;
        b.wmt = a.wmt;
        b.csa = a.csa;
        b.palette_eight = a.palette_eight;
        b.clut_version = a.clut_version;
        b.tex_format = a.tex_format;
        b.palette = a.palette;
        b.ta0 = a.ta0;
        b.ta1 = a.ta1;
        b.aem = a.aem;
        b.tfx = a.tfx;
        b.tcc = a.tcc;
        if (std::memcmp(&a, &b, sizeof a) == 0) return true;
    }
    return x.fbp == y.fbp && x.fbw == y.fbw && x.psm == y.psm && x.fbmsk == y.fbmsk && x.scissor_x0 == y.scissor_x0 &&
           x.scissor_y0 == y.scissor_y0 && x.scissor_x1 == y.scissor_x1 && x.scissor_y1 == y.scissor_y1 &&
           x.textured == y.textured && (!x.textured || (x.texture == y.texture && x.tfx == y.tfx &&
           x.tcc == y.tcc && x.bilinear == y.bilinear && x.mip == y.mip && x.wms == y.wms && x.wmt == y.wmt && x.minu == y.minu &&
           x.maxu == y.maxu && x.minv == y.minv && x.maxv == y.maxv && x.tw == y.tw && x.th == y.th &&
           x.texture_target == y.texture_target && x.tex_fbp == y.tex_fbp && x.tex_fbw == y.tex_fbw &&
           x.tex_target_psm == y.tex_target_psm && x.tex_format == y.tex_format && x.ta0 == y.ta0 &&
           x.ta1 == y.ta1 && x.aem == y.aem && x.palette == y.palette &&
           (!x.palette || g_clut_per_primitive ||
            (x.csa == y.csa && x.palette_eight == y.palette_eight && x.clut_version == y.clut_version)))) &&
           x.alpha_test == y.alpha_test && (!x.alpha_test || (x.atst == y.atst && x.aref == y.aref && x.afail == y.afail)) &&
           // PipelineKey's inputs compared rather than two keys built a
           // primitive: the format, mask, width and sprite kind are compared
           // already, and the blend's operands and FIX are here.
           x.blend == y.blend && (!x.blend || (x.a == y.a && x.b == y.b && x.c == y.c && x.d == y.d &&
           x.fix == y.fix && x.pabe == y.pabe)) && x.depth == y.depth &&
           (!x.depth || (x.zbp == y.zbp && x.ztst == y.ztst && x.depth_write == y.depth_write)) &&
           x.fog == y.fog && (!x.fog || x.fogcol == y.fogcol) && x.date == y.date && (!x.date || x.datm == y.datm) &&
           x.sprite == y.sprite && x.sprite_prim == y.sprite_prim;
}

/* Which of SameBatch's groups ended a batch (only asked when it did). */
BatchBreak BreakWhy(const GsDrawState& x, const GsDrawState& y) {
    if (x.fbp != y.fbp || x.fbw != y.fbw || x.psm != y.psm || x.fbmsk != y.fbmsk) return kBreakTarget;
    if (x.scissor_x0 != y.scissor_x0 || x.scissor_y0 != y.scissor_y0 || x.scissor_x1 != y.scissor_x1 ||
        x.scissor_y1 != y.scissor_y1)
        return kBreakScissor;
    if (x.textured != y.textured) return kBreakTextureMode;
    if (x.textured && (x.texture != y.texture || x.texture_target != y.texture_target || x.tex_fbp != y.tex_fbp))
        return kBreakTexture;
    if (x.alpha_test != y.alpha_test || (x.alpha_test && (x.atst != y.atst || x.aref != y.aref || x.afail != y.afail)))
        return kBreakAlphaTest;
    if (x.blend != y.blend || (x.blend && (x.a != y.a || x.b != y.b || x.c != y.c || x.d != y.d || x.fix != y.fix ||
                                           x.pabe != y.pabe)))
        return kBreakBlend;
    if (x.depth != y.depth || (x.depth && (x.zbp != y.zbp || x.ztst != y.ztst || x.depth_write != y.depth_write)))
        return kBreakDepth;
    if (x.fog != y.fog || (x.fog && x.fogcol != y.fogcol)) return kBreakFog;
    if (x.date != y.date || (x.date && x.datm != y.datm)) return kBreakDate;
    if (x.sprite != y.sprite || x.sprite_prim != y.sprite_prim) return kBreakSprite;
    return kBreakTextureMode;       // the textured state's other fields (tfx, wrap, clamp, TEXA, ...)
}

class VulkanGsRenderer final : public GsRenderer {
public:
    explicit VulkanGsRenderer(VulkanGpu& gpu) : g_(gpu) {}
    ~VulkanGsRenderer() override;
    bool Init(std::string* error);
    void UploadTexture(std::uint64_t key, const std::uint32_t* pixels, std::uint32_t width,
                       std::uint32_t height) override;
    bool UploadReplacement(std::uint64_t id, std::uint32_t format, std::uint32_t width, std::uint32_t height,
                           std::uint32_t levels, const std::uint8_t* data, std::size_t bytes) override;
    bool HasReplacement(std::uint64_t id) const override { return replacements_.count(id) != 0; }
    void UseReplacement(std::uint64_t key, std::uint64_t id) override { textures_[key].replacement = id; }
    bool BlockCompression() const override { return g_.bc; }
    void UploadDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, const std::uint32_t* z) override;
    void UploadTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, const std::uint32_t* pixels,
                      std::uint32_t width, std::uint32_t height) override;
    void ReleaseTexture(std::uint64_t key) override;
    bool HasTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm) const override {
        return targets_.count(Key{fbp, fbw, psm}) != 0;
    }
    void DrawTriangles(const GsDrawState& state, const GsVertex* vertices, std::size_t count) override {
        DrawTop(state, vertices, count, false);
    }
    void DrawTrianglesSame(const GsDrawState& state, const GsVertex* vertices, std::size_t count) override {
        DrawTop(state, vertices, count, !env_.same_hint_off);
    }
    /* DrawTriangles' switches, read once with the renderer (after the port has set them): a function's static
       checked its guard every primitive - ~3.6 % of God of War II's renderer thread (P1's play sample on b039). */
    struct Env {
        static bool Set(const char* name) { return std::getenv(name) != nullptr; }
        static bool Is(const char* name, char c) {
            const char* e = std::getenv(name);
            return e && *e == c;
        }
        const bool same_hint_off = Is("PS2HOST_GPU_SAME_HINT", '0');
        const bool no_texel_fold = Set("PS2HOST_GPU_NO_TEXEL_ALPHA_FOLD");
        const bool no_atest_fold = Set("PS2HOST_GPU_NO_ATEST_FOLD");
        const bool count = Set("PS2HOST_GPU_COUNT");
        const bool two_pass_box = Set("PS2HOST_GPU_TWO_PASS_BOX");
        const bool tris_always = Set("PS2HOST_GPU_TRIS_ALWAYS");
        const bool snap_all = Is("PS2HOST_GPU_SNAP_ALL", '1');
        const bool snap_scalar = Is("PS2HOST_GPU_SNAP_SCALAR", '1');
        const bool snap_one = Is("PS2HOST_GPU_SNAP_ONE", '1');      // the test a triangle at a time (SnapAnyFour)
        const bool snap_check = Is("PS2HOST_GPU_SNAP_CHECK", '1');  // both, their differences said
    };
    const Env env_{};
    /* DrawTriangles: the alpha test's fold (DrawTop), then the primitive (DrawCore). `same_input`: the state's bytes
       those of the last call's (DrawTrianglesSame) - DrawTop's; DrawCore's: those of the last DrawCore's. */
    void DrawTop(const GsDrawState& state, const GsVertex* vertices, std::size_t count, bool same_input);
    void DrawCore(const GsDrawState& state, const GsVertex* vertices, std::size_t count, bool same_input);
    // The last DrawTop's fold (-1 none known, 0 not folded, 1 all passing, 2 all failing), its folded state, and
    // whether state_'s bytes are the last DrawCore's state's (set at its store; SwapBatch clears it) - and that
    // DrawCore's state-only answers (its feedback, shader blend and two passes, before `count >= 3`).
    int last_fold_ = -1;
    GsDrawState folded_;
    bool state_is_last_core_ = false;
    bool last_feedback_ = false, last_shader_blend_ = false, last_two_pass_ = false;
    void Flush() override;          // every open batch, oldest first
    void FlushOne();                // the batch being filled (DrawTriangles)
    void Kick() override {
        Flush();
        g_.Flush();
        // PS2HOST_GPU_KICK_SUBMIT_ONLY=1 (diagnosis, 2026-11-27): the recording handed over and nothing else (no
        // frame count, no replacement eviction, no pipeline cache save) - which part of a Kick at God of War II's
        // glow CLUT load keeps its HUD right (the batches' flush alone did not: P1's NO_KICK=flush).
        static const bool submit_only = std::getenv("PS2HOST_GPU_KICK_SUBMIT_ONLY") != nullptr;
        if (submit_only) return;
        ++frame_;
        EvictReplacements();
        SavePipelineCache();
    }
    void TargetRowsFromMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t width,
                              std::uint32_t height, std::uint32_t first_row, std::uint32_t rows, std::uint32_t first_col,
                              std::uint32_t end_col) override;
    void ReloadKeepsColour(bool keep) override { keep_colour_ = keep; }
    void DepthRowsFromMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                             std::uint32_t zpsm, std::uint32_t first_row, std::uint32_t rows) override;
    bool DisplayTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint64_t* image, int* layout,
                       std::uint32_t* width, std::uint32_t* height) override {
        auto found = targets_.find(Key{fbp, fbw, psm});
        if (found == targets_.end() || !found->second.image || found->second.layout == VK_IMAGE_LAYOUT_UNDEFINED)
            return false;
        Kick();                         // the drawing, on the queue before the picture's copy
        const Image& t = found->second;
        *image = reinterpret_cast<std::uint64_t>(t.image);
        *layout = int(t.layout);
        *width = t.pw();
        *height = t.ph();
        return true;
    }
    bool ReadDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::vector<std::uint32_t>* z) override;
    GsScale Scale() const override { return scale_; }
    void SetScale(GsScale scale) override;
    bool ScaleFits(GsScale scale, std::uint32_t w, std::uint32_t h) const override {
        return ScaleSize(w, scale.x) <= max_image_ && ScaleSize(h, scale.y) <= max_image_;
    }
    bool TakeScaleFailure() override { return scale_failed_.exchange(false); }
    void MemoryWrite(std::uint32_t begin, std::uint32_t end, const std::uint8_t* bytes) override;
    void MemoryRead(std::uint32_t begin, std::uint32_t end, std::uint8_t* bytes) override;
    void MemoryPatch(const std::uint32_t* words, std::size_t count) override;
    bool TargetToMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t cols,
                        std::uint32_t rows, std::uint32_t first_row, std::uint32_t first_col) override;
    void TargetFromMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t width,
                          std::uint32_t height) override;
    bool DepthToMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                       std::uint32_t zpsm, std::uint32_t cols, std::uint32_t rows, std::uint32_t first_row,
                       std::uint32_t first_col) override;
    void DepthFromMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                         std::uint32_t zpsm) override;
    void TextureFromMemory(std::uint64_t key, const GsTextureDecode& decode) override;
    void ClutFromMemory(const GsClutLoad& load) override;
    void ClutRows(const std::uint32_t* clut, std::uint32_t rows) override;
    bool ReadClut(std::uint32_t* entries) override;
    // ClutRows' rows not yet on the GPU (bit r: row r of clut_pending_), written by UploadPendingClut before
    // the GPU next reads the CLUT.
    std::uint32_t clut_pending_[256] = {};
    std::uint32_t clut_pending_rows_ = 0;
    void UploadPendingClut(VkCommandBuffer cmd);
    bool CanShuffle() const override { return shuffle_pipeline_ != VK_NULL_HANDLE; }
    bool CanShuffle16Depth() const override {
        return CanShuffle16() && shuffle16_depth_pipeline_ != VK_NULL_HANDLE && swizzle_set_ != VK_NULL_HANDLE;
    }
    bool CanShuffle16() const override {
        static const bool off = std::getenv("PS2HOST_GPU_NO_SHUFFLE16") != nullptr;     // (diagnosis: as before)
        return shuffle16_pipeline_ != VK_NULL_HANDLE && !off;
    }
    void ChannelShuffle(const GsShuffle& shuffle) override;
    bool ReadTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::vector<std::uint32_t>* pixels,
                    std::uint32_t* width, std::uint32_t* height) override;
    bool ReadTargetFull(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::vector<std::uint32_t>* pixels,
                        std::uint32_t* width, std::uint32_t* height) override;
    bool ReadTexture(std::uint64_t key, std::vector<std::uint32_t>* pixels, std::uint32_t* width,
                     std::uint32_t* height) override;
    bool ReadImage(Image& image, std::vector<std::uint32_t>* pixels);

private:
    using Key = std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>;
    Image* TargetFor(const GsDrawState& state);
    /* The depth buffer a draw uses: ZBP's, or the target's own when it tests
       nothing (dynamic rendering wants one attachment layout throughout). */
    Image* DepthFor(std::uint32_t key, std::uint32_t width, std::uint32_t height);
    bool MakeImage(Image& image, std::uint32_t width, std::uint32_t height, VkImageUsageFlags usage,
                   VkFormat format = VK_FORMAT_R8G8B8A8_UNORM, GsScale scale = GsScale{}, std::uint32_t levels = 1);
    void DestroyImage(Image& image);
    /* Device-local memory for images: pieces of 64 MB blocks, a power of two
       (64 KB to 16 MB) each, kept for reuse once freed - the textures that
       come and go a frame (a full cache, a new area of a track) made no
       allocation of the driver's each (vkAllocateMemory goes to the system's
       kernel). Larger, an allocation of its own. */
    bool ImageMemory(const VkMemoryRequirements& req, std::uint32_t type, Image& image);
    void FreeImageMemory(VkDeviceMemory memory, VkDeviceSize offset, std::uint32_t piece_class, std::uint32_t type);
    std::map<std::uint64_t, std::vector<std::pair<VkDeviceMemory, VkDeviceSize>>> image_pieces_;   // (type, class) -> free
    std::vector<VkDeviceMemory> image_blocks_;
    void Fill(Texture& texture, const std::uint32_t* pixels);
    VkPipeline PipelineFor(std::uint32_t key);
    /* g_dynamic_blend: blending and the write mask (a key's bits 0-12) set per draw, not made into the pipeline -
       a key's pipeline without them (Pipeline); the functions from the device. */
    static constexpr std::uint32_t kDynamicBlendBits = (1u << 13) - 1;
    bool dynamic_blend_ = false;
    PFN_vkCmdSetColorBlendEnableEXT set_blend_enable_ = nullptr;
    PFN_vkCmdSetColorBlendEquationEXT set_blend_equation_ = nullptr;
    PFN_vkCmdSetColorWriteMaskEXT set_write_mask_ = nullptr;
    std::uint32_t Pipeline(std::uint32_t key) const { return dynamic_blend_ ? key & ~kDynamicBlendBits : key; }
    /* The pipeline cache (SetPipelineCacheDir): every pipeline is made
       through it; the keys PipelineFor has made, kept to make again at the
       next start (WarmPipelines); written back now and then as they grow
       (SavePipelineCache: on a thread of its own, the frame not waiting). */
    VkPipelineCache cache_ = VK_NULL_HANDLE;
    std::set<std::uint32_t> known_keys_;
    bool cache_dirty_ = false;
    std::chrono::steady_clock::time_point cache_saved_{};
    std::atomic<bool> cache_saving_{false};
    void OpenPipelineCache();
    void WarmPipelines();
    void SavePipelineCache();
    /* The destination alpha test's setup pass: stencil 1 where the target's
       alpha bit equals DATM. */
    bool MakeDatePipeline();
    void DateSetup(VkCommandBuffer cmd, Image& target, Image& depth, std::uint32_t datm);
    /* A target's descriptor for sampling it. */
    VkDescriptorSet SampledSet(Image& image);
    /* Copies of the target being drawn, when it is also the texture: one a
       size, kept (one image resized in turn - the race alternates targets of
       several sizes - waited for the GPU each time: 32 s of a race script). */
    std::map<std::pair<std::uint32_t, std::uint32_t>, Image> feedbacks_;
    Image* feedback_ = nullptr;     /* the one the batch being recorded copies into */
    /* A batch that samples its own target reads one copy, made as it begins;
       the GS reads each primitive's texels as the ones before it left them.
       What the batch has drawn so far (GS pixels), so a primitive that reads
       there starts a batch of its own, with a new copy (Burnout 3's speed
       blur: layers each drawn over the last, as one batch read all from the
       picture before them - a fainter blur). */
    bool drawn_any_ = false;
    bool batch_snap_ = false;       // a primitive of the batch may need gs.frag's snap (kSnap; DrawTriangles)
    // The batch's triangles (pending_'s vertices first to end) whose snap test waits for FlushOne (SnapAnyFour).
    struct SnapRun {
        std::uint32_t first, end;
        float tw, th;
    };
    std::vector<SnapRun> snap_runs_;
    int drawn_x0_ = 0, drawn_y0_ = 0, drawn_x1_ = 0, drawn_y1_ = 0;     /* pixels, inclusive */
    /* The two-pass triangles the batch drew (GS coordinates) and their boxes (M4, 2026-11-13). A two-pass
       primitive must start a batch of its own only where it overlaps one of them: 63 % of ZOE's two-pass breaks
       were boxes that only touched - a mesh's neighbouring triangles share an edge, not an inch of area. */
    struct BatchTri {
        double x[3], y[3];
        float x0, y0, x1, y1;
    };
    /* A batch's two-pass triangles, and a grid over them (32-pixel cells): OverlapsBatch tests a new triangle
       against those in the cells its box reaches, not the whole batch - the same answer (two boxes that overlap
       share a point, so a cell), where the whole batch, up to 2,048 a primitive, was ~11 % of God of War II's
       renderer thread at 120 Hz (P1's --sample-render on d9bdaaf, 2026-11-27). A triangle reaching more than
       kWide cells goes to a list every test reads instead. Kept with the batch (swapped, emptied with it). */
    struct TriSet {
        static constexpr int kSide = 64, kCell = 32, kWide = 64;
        std::vector<BatchTri> tris;
        std::vector<int> head;                      // per cell: its last entry, -1 none (made on the first push)
        std::vector<std::pair<int, int>> entries;   // (triangle, the cell's entry before)
        std::vector<int> touched, wide;
        // Some of the batch's two-pass triangles not pushed (ALPHA TEST FAST: no overlap test asks them): an overlap
        // test after a switch back finds overlap (the batch ends, as for one too long) - never a missed one.
        bool partial = false;
        std::size_t size() const { return tris.size(); }
        static int CellOf(float c) {
            const float k = c / float(kCell);
            return !(k >= 0.0f) ? 0 : k >= float(kSide - 1) ? kSide - 1 : int(k);     // (NaN: cell 0, overlapping nothing)
        }
        void clear() {
            for (int c : touched) head[std::size_t(c)] = -1;
            touched.clear();
            entries.clear();
            wide.clear();
            tris.clear();
            partial = false;
        }
        void push(const BatchTri& t) {
            const int index = int(tris.size());
            tris.push_back(t);
            const int cx0 = CellOf(t.x0), cx1 = CellOf(t.x1), cy0 = CellOf(t.y0), cy1 = CellOf(t.y1);
            if ((cx1 - cx0 + 1) * (cy1 - cy0 + 1) > kWide) {
                wide.push_back(index);
                return;
            }
            if (head.empty()) head.assign(std::size_t(kSide) * kSide, -1);
            for (int cy = cy0; cy <= cy1; ++cy)
                for (int cx = cx0; cx <= cx1; ++cx) {
                    int& h = head[std::size_t(cy) * kSide + cx];
                    if (h < 0) touched.push_back(cy * kSide + cx);
                    entries.emplace_back(index, h);
                    h = int(entries.size()) - 1;
                }
        }
        /* Whether `test` holds for a triangle whose box may overlap `n`'s (each such one asked, some twice). */
        template <typename Test>
        bool Any(const BatchTri& n, Test test) const {
            for (int i : wide)
                if (test(tris[std::size_t(i)])) return true;
            if (head.empty()) return false;
            const int cx0 = CellOf(n.x0), cx1 = CellOf(n.x1), cy0 = CellOf(n.y0), cy1 = CellOf(n.y1);
            for (int cy = cy0; cy <= cy1; ++cy)
                for (int cx = cx0; cx <= cx1; ++cx)
                    for (int e = head[std::size_t(cy) * kSide + cx]; e >= 0; e = entries[std::size_t(e)].second)
                        if (test(tris[std::size_t(entries[std::size_t(e)].first)])) return true;
            return false;
        }
    };
    TriSet batch_tris_;
    static BatchTri MakeTri(const GsVertex* v) {
        BatchTri t{{v[0].x, v[1].x, v[2].x}, {v[0].y, v[1].y, v[2].y}, 0, 0, 0, 0};
        // Nested std::min / max: the initializer-list form went out of line to the STL's vectorised min/max_element
        // dispatch for every triangle - ~11 % of God of War II's renderer thread at 120 Hz, the thread its GS
        // thread waits for (P1's --sample-render, 2026-11-27).
        t.x0 = std::min(std::min(v[0].x, v[1].x), v[2].x), t.x1 = std::max(std::max(v[0].x, v[1].x), v[2].x);
        t.y0 = std::min(std::min(v[0].y, v[1].y), v[2].y), t.y1 = std::max(std::max(v[0].y, v[1].y), v[2].y);
        return t;
    }
    /* Whether the interiors of two triangles overlap (separating axes, in double: exact for GS coordinates).
       Touching - a shared edge, a vertex, collinear edges from either side - is no overlap: on such a boundary
       the rasterizer gives each sample to one triangle only (the top-left rule), so their order cannot matter
       there. A triangle without area draws nothing and overlaps nothing. */
    static bool InteriorsOverlap(const BatchTri& a, const BatchTri& b) {
        auto separated = [](const BatchTri& p, const BatchTri& q) {
            for (int e = 0; e < 3; ++e) {
                const int f = (e + 1) % 3;
                const double nx = p.y[f] - p.y[e], ny = p.x[e] - p.x[f];          // the edge's normal
                double pmin = 1e300, pmax = -1e300, qmin = 1e300, qmax = -1e300;
                for (int k = 0; k < 3; ++k) {
                    const double s = p.x[k] * nx + p.y[k] * ny, t = q.x[k] * nx + q.y[k] * ny;
                    pmin = std::min(pmin, s), pmax = std::max(pmax, s);
                    qmin = std::min(qmin, t), qmax = std::max(qmax, t);
                }
                if (pmax <= qmin || qmax <= pmin) return true;
            }
            return false;
        };
        return !separated(a, b) && !separated(b, a);
    }
    bool OverlapsBatch(const GsVertex* v, std::size_t count) const {
        if (batch_tris_.size() > 2048) return true;     // the test is per pair: a batch this long breaks as before
        if (batch_tris_.partial) return true;           // (triangles left out under ALPHA TEST FAST: TriSet)
        for (std::size_t i = 0; i + 2 < count; i += 3) {
            const BatchTri n = MakeTri(v + i);
            if (batch_tris_.Any(n, [&](const BatchTri& t) {
                    return n.x1 > t.x0 && n.x0 < t.x1 && n.y1 > t.y0 && n.y0 < t.y1 && InteriorsOverlap(n, t);
                }))
                return true;
        }
        return false;
    }
    /* The batch's sprites (DrawTriangles: those meeting another edge to edge
       reach that edge): where on the screen and in the texture, and their
       first vertex in pending_. */
    struct SpriteSpan {
        float x0, x1, y0, y1, s0, s1, t0, t1;
        std::size_t vertex;
    };
    std::vector<SpriteSpan> sprites_;
    /* A flat triangle (one Z, one Q: text, a HUD) on a target drawn larger,
       the last one (a quad is two, sharing a diagonal), and the batch's
       quads: each kept half a texel inside its texels (a letter of a font
       page off its neighbour's: dark lines along italic letters' edges),
       but for an edge it shares with another (a mesh of one picture). */
    struct FlatTriangle {
        GsVertex v[3];
        std::size_t vertex;
    };
    FlatTriangle last_flat_{};
    bool last_flat_valid_ = false;
    struct FlatQuad {
        GsVertex v[4];
        std::size_t vertex[2];          // its triangles' first vertices in pending_
        float lo[2], hi[2];             // S, T: its texels' extent
        float range[4];                 // ...and what it keeps to
    };
    std::vector<FlatQuad> quads_;
    void FlatQuadRange(FlatQuad& q, const GsDrawState& state);
    /* ...and what it reads of its target (texels; for blending in the shader
       the pixels it draws), so the copy is of that alone - a whole target a
       copy was 60 a race frame, ten megabytes each at 3x. read_all_: what it
       reads is not a rectangle (REPEAT past the texture, REGION_REPEAT). */
    bool read_any_ = false, read_all_ = false;
    int read_x0_ = 0, read_y0_ = 0, read_x1_ = 0, read_y1_ = 0;
    void Reads(int x0, int y0, int x1, int y1) {
        if (!read_any_) {
            read_x0_ = x0;
            read_y0_ = y0;
            read_x1_ = x1;
            read_y1_ = y1;
            read_any_ = true;
            return;
        }
        read_x0_ = std::min(read_x0_, x0);
        read_y0_ = std::min(read_y0_, y0);
        read_x1_ = std::max(read_x1_, x1);
        read_y1_ = std::max(read_y1_, y1);
    }
    /* The rendering pass the last batch left open, so the next one into the
       same target and depth buffer goes on in it (thousands of batches a
       frame, each beginning and ending its own, cost the GPU most of its
       time); anything else recorded ends it (VulkanGpu::end_pass). */
    GsScale scale_;                  // the internal resolution: targets' pixels to a GS pixel
    std::uint32_t max_image_ = 4096; // the device's largest 2D image (maxImageDimension2D, Init)
    std::atomic<bool> scale_failed_{false};     // TakeScaleFailure's: MakeImage failed on an image drawn larger
    /* The scale an image of this width is drawn at (targets and depth
       buffers alike: one width, one scale, so the images a key names agree):
       the internal resolution, but a small one's - 320 wide or less: a
       game's scratch targets for its glow, blur and reflections, which it
       only reads blurred - at the PS2's own. Burnout 3's glow bounces
       through 64-320-wide views of one memory some fifty times a frame,
       each brought back from memory: at 4x those were a third of the GPU's
       time, and the upscaled glow ghosted (a second, offset outline around
       its words). 1024 wide or more (FBW 16 and up) too: wider than any
       picture the GS shows, a view of memory as texture pages - Burnout 3's
       1024x256 over its glow's memory, read as PSMT8H, brought back from
       memory 18 times a splitscreen frame and never drawn into: at 3x its
       reloads were a third of the swizzles. */
    GsScale ScaleOf(std::uint32_t width) const { return width <= 320 || width >= 1024 ? GsScale{} : scale_; }
    /* PS2HOST_GPU_WHATIF_NATIVE=108,88 (FBPs in hex; diagnosis only - timing, the pictures may be wrong): those
       targets at the PS2's own scale, and the depth buffers drawn with them their own (kNativeDepth past the key) -
       what drawing a game's effect images (God of War II's bloom / blur chain, full-screen blended sprites: ~47 M of
       its ~124 M image pixels a picture at 5x, P1 12-04) at native would save. */
    static constexpr std::uint32_t kNativeDepth = 0x20000u;
    static bool NativeListed(std::uint32_t fbp) {
        static const std::vector<std::uint32_t> list = [] {
            std::vector<std::uint32_t> v;
            if (const char* e = std::getenv("PS2HOST_GPU_WHATIF_NATIVE")) {
                for (const char* s = e; *s;) {
                    char* end = nullptr;
                    const unsigned long n = std::strtoul(s, &end, 16);
                    if (end == s) break;
                    v.push_back(std::uint32_t(n));
                    s = *end == ',' ? end + 1 : end;
                }
                std::fprintf(stderr, "[ps2gpu] WHATIF native: %zu target(s) at the PS2's own scale (%s)\n", v.size(), e);
            }
            return v;
        }();
        return std::find(list.begin(), list.end(), fbp) != list.end();
    }
    Image* open_target_ = nullptr;
    Image* open_depth_ = nullptr;
    void EndPass(VkCommandBuffer cmd, PassEnd why = kEndOther) {
        if (!open_target_) return;
        ++g_pass_ends[why];
        if (why == kEndOther) ++g_other_end_lines[unsigned(g_record_line) % kOtherEndLines];
        vkCmdEndRendering(cmd);
        open_target_ = open_depth_ = nullptr;
    }
    VkPipeline date_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSet SetFor(Texture& texture, int sampler);
    void WriteTextureSet(VkDescriptorSet set, VkSampler sampler, const Image& image);
    bool Buffer(VkDeviceSize bytes, VkBufferUsageFlags usage, VkBuffer* buffer, VkDeviceMemory* memory, void** mapped);

    VulkanGpu& g_;
    VkShaderModule vert_ = VK_NULL_HANDLE, frag_ = VK_NULL_HANDLE, frag_blend_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    bool keep_colour_ = false;      /* ReloadKeepsColour */
    VkSampler samplers_[8] = {};    /* bilinear << 2 | clamp_s << 1 | clamp_t */
    VkSampler hw_samplers_[kHwLevels * 4] = {};     /* TEXTURE FILTERING FAST's (kHwSampler): level * 4 + clamps */
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    std::map<std::uint32_t, VkPipeline> pipelines_;
    std::uint32_t last_pipeline_key_ = ~0u;
    VkPipeline last_pipeline_ = VK_NULL_HANDLE;
    /* A pipeline for a kind of draw (a key with features, Features) made by
       a thread of its own while playing: until it is ready the batch draws
       with the whole shader (the same pictures) - none made in the middle of
       a frame. Scripted runs (no pipeline cache) make them at once. */
    bool async_pipelines_ = false;
    /* SHADER COMPILE as taken (g_shader_mode, PipelineFor), and what is left of WAIT's 2.5 ms for the recording
       under way. */
    int shader_mode_ = kShaderHybrid;
    double wait_left_us_ = 2500.0;
    std::uint64_t wait_recording_ = ~0ull;
    /* Up to four workers (half the CPU's threads): a cold driver takes tens
       of milliseconds to seconds a pipeline, one worker made ZOE's 102 in
       8.3 s (2026-11-18). */
    std::vector<std::thread> pipeline_workers_;
    std::mutex pipeline_lock_;
    std::condition_variable pipeline_wake_;
    std::condition_variable pipeline_done_;     // a worker finished one (TakeFromWorkers waits on it)
    std::deque<std::uint32_t> pipeline_queue_;
    std::set<std::uint32_t> pipelines_in_flight_;  // being made by a worker now
    std::vector<std::pair<std::uint32_t, VkPipeline>> pipelines_made_;
    std::set<std::uint32_t> pipelines_asked_;
    std::atomic<bool> pipelines_ready_{false};
    bool pipeline_stop_ = false;
    VkPipeline MakePipeline(std::uint32_t key);
    void AskWorker(std::uint32_t key, bool soon);
    void StartPipelineWorkers();
    VkPipeline TakeFromWorkers(std::uint32_t key);
    void WarmOneDone();
    std::size_t warm_left_ = 0;         // WarmPipelines' still to come
    std::chrono::steady_clock::time_point warm_began_{};
    void KeepPipeline(std::uint32_t key, VkPipeline pipeline, double ms);
    void TakeMadePipelines();
    std::map<Key, Image> targets_;
    std::map<Key, Image> depths_;   /* by (ZBP or a target's own, width, height) */
    std::map<std::uint64_t, Texture> textures_;
    /* A texture pack's replacements, by id (UploadReplacement); those not
       drawn for the longest go when they come to over kReplacementBudget. */
    std::unordered_map<std::uint64_t, Texture> replacements_;
    VkDeviceSize replacement_bytes_ = 0;
    std::uint64_t frame_ = 0;
    static constexpr VkDeviceSize kReplacementBudget = VkDeviceSize(1536) << 20;
    void EvictReplacements();
    void DestroyTexture(Texture texture);
    Texture blank_;                 /* bound when nothing is textured */
    GsDrawState state_;
    PendingVertices pending_;
    /* Batches open beside the one being filled (agent L, 2026-11-22): a primitive goes to the newest open batch of
       its state that nothing opened after it covers - draws of two kinds taking turns (ZOE: an object's body and its
       glow, A B A B) become A A ... B B: fewer draws, and on a tile GPU (Turnip: each draw's state change is what
       costs) ~28 % fewer batches in ZOE's boss fight. Its order kept: a batch is recorded only after every batch
       opened before it, and a primitive joins an older batch only where it overlaps nothing in the newer ones (their
       boxes). A batch reading its target (a copy, blending in the shader), sampling a target or with DATE: the one
       batch open, as before. PS2HOST_GPU_OPEN_BATCHES=N (1: one batch, as before). */
    struct OpenBatch {
        GsDrawState state;
        PendingVertices pending;
        bool drawn_any = false;
        bool snap = false;
        std::vector<SnapRun> snap_runs;
        int drawn_x0 = 0, drawn_y0 = 0, drawn_x1 = 0, drawn_y1 = 0;
        TriSet tris;
        std::vector<SpriteSpan> sprites;
        FlatTriangle last_flat{};
        bool last_flat_valid = false;
        std::vector<FlatQuad> quads;
        bool read_any = false, read_all = false;
        int read_x0 = 0, read_y0 = 0, read_x1 = 0, read_y1 = 0;
        std::uint64_t clut_recording = ~0ull;
        float box[4] = {1e30f, 1e30f, -1e30f, -1e30f};     // what its primitives cover (GS pixels: x0, y0, x1, y1)
        std::uint64_t order = 0;                            // when it was opened
    };
    std::vector<OpenBatch> parked_;                         // the open batches but the one being filled
    // Batches closed, kept with their buffers (vertices, triangles, sprites, quads) for the next to open: an erase
    // freed them and the next batch grew them again - ~9 % of the renderer's thread (ZOE's boss fight, 2026-11-22).
    std::vector<OpenBatch> spare_batches_;
    void DropParked(std::size_t i) {
        OpenBatch& b = parked_[i];
        // Its buffers kept (emptied), everything else as a new OpenBatch has it.
        PendingVertices pending = std::move(b.pending);
        TriSet tris = std::move(b.tris);
        std::vector<SpriteSpan> sprites = std::move(b.sprites);
        std::vector<FlatQuad> quads = std::move(b.quads);
        b = OpenBatch{};
        pending.clear();
        tris.clear();
        sprites.clear();
        quads.clear();
        b.pending = std::move(pending);
        b.tris = std::move(tris);
        b.sprites = std::move(sprites);
        b.quads = std::move(quads);
        if (i + 1 != parked_.size()) std::swap(b, parked_.back());   // (the order is by `order`, not place)
        spare_batches_.push_back(std::move(parked_.back()));
        parked_.pop_back();
    }
    void ParkNew() {
        if (spare_batches_.empty()) {
            parked_.emplace_back();
            return;
        }
        parked_.push_back(std::move(spare_batches_.back()));
        spare_batches_.pop_back();
    }
    float box_[4] = {1e30f, 1e30f, -1e30f, -1e30f};         // the batch being filled's (OpenBatch::box)
    std::uint64_t order_ = 0, next_order_ = 1;
    const int open_batches_ = [] {
        const char* n = std::getenv("PS2HOST_GPU_OPEN_BATCHES");
        return n ? std::clamp(std::atoi(n), 1, 16) : 4;      // (ChooseBatch looks at 16 at most)
    }();
    void SwapBatch(OpenBatch& b);
    // (`known_same`: the state's bytes known to be the batch being filled's - no comparing first.)
    void ChooseBatch(const GsDrawState& state, const float* box, bool& same, bool known_same = false);
    /* Vertex data for what is recorded: appended to chunks of host-visible
       memory, all reusable once the submission that reads them has run. */
    struct VertexChunk {
        VkBuffer buffer;
        VkDeviceMemory memory;
        void* mapped;
        VkDeviceSize size;
    };
    // One ring a command buffer slot: a slot's vertices are free again once
    // its submission has run, whatever the others are doing.
    struct VertexRing {
        std::vector<VertexChunk> chunks;
        std::size_t chunk = 0;
        VkDeviceSize used = 0;
        bool reset_pending = false;
    };
    VertexRing vertex_rings_[VulkanGpu::kSlots];
    void* Vertices(VkDeviceSize bytes, VkBuffer* buffer, VkDeviceSize* offset);
    /* Upload data, the same way: a slot's chunks, free again once its
       submission has run. A staging buffer an upload, freed (or kept, 64 at
       most, of one size) after the submission, was the driver allocating and
       freeing memory hundreds of times a frame in a race. */
    VertexRing staging_rings_[VulkanGpu::kSlots];
    /* Released textures by size (width << 32 | height), image, memory, view and
       descriptor sets whole, for the next texture of that size: a race releases
       and makes textures by the hundred a frame, and each made one was a driver
       allocation and each released one a free. At most kPooledTextures kept. */
    std::unordered_map<std::uint64_t, std::vector<Texture>> texture_pool_;
    std::size_t pooled_textures_ = 0;
    static constexpr std::size_t kPooledTextures = 1024;
    void* Staging(VkDeviceSize bytes, VkBuffer* buffer, VkDeviceSize* offset);
    void* RingAlloc(VertexRing* rings, VkBufferUsageFlags usage, VkDeviceSize bytes, VkBuffer* buffer,
                    VkDeviceSize* offset);
    /* A staging buffer, freed once the submission that reads it has run. */
    void FreeAfterSubmit(VkBuffer buffer, VkDeviceMemory memory);
    /* Staging buffers for uploads, kept mapped and used again once the GPU
       is done with them: allocating and freeing one an upload (the race
       uploads to GPU memory tens of thousands of times) was 3% of the run
       in the driver. By size class (a power of two, 64 KB at least). */
    struct Staged {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        void* mapped = nullptr;
        VkDeviceSize size = 0;
    };
    std::vector<Staged> staging_free_;
    std::unordered_map<VkBuffer, Staged> staging_live_;

    /* GS local memory on the GPU (swizzle.comp): the memory itself, and the
       linear buffer texture decodes go through (images go to and from
       memory straight: SwizzleImage, DepthOut, DepthIn). */
    bool InitMemory(std::string* error);
    bool DeviceBuffer(VkDeviceSize bytes, VkBufferUsageFlags usage, VkBuffer* buffer, VkDeviceMemory* memory);
    /* A texture image of this size under `key`, made (or made again) if need be. */
    Texture* TextureImage(std::uint64_t key, std::uint32_t width, std::uint32_t height);
    void RetireTexture(Texture texture);
    /* A draw read the CLUT buffer in the fragment shader (PSMT8H through a target) since it was last
       written: its next write waits for the drawing (UploadPendingClut), else only for compute. */
    bool clut_read_ = false;
    /* The ring of CLUTs palette draws read (ClutVersion, gs.frag's tex_format 5): a part a command buffer
       slot, kClutRingVersions CLUTs each, the same CLUT placed once in a part (by version). A part starts
       empty with the recording that goes into its slot - the slot's last recording has run by then. */
    static constexpr std::uint32_t kClutRingVersions = 4096;
    VkBuffer clut_ring_ = VK_NULL_HANDLE;
    VkDeviceMemory clut_ring_memory_ = VK_NULL_HANDLE;
    std::uint32_t* clut_ring_mapped_ = nullptr;
    std::uint64_t clut_ring_recording_ = ~0ull;  // the recording the part in use is filled for
    std::uint64_t pending_clut_recording_ = ~0ull;  // the recording the pending batch's CLUTs were placed for
    std::uint32_t clut_ring_used_ = 0;
    // Version -> its first entry, this recording's: an open-addressed table whose slots count as empty unless
    // stamped with the recording's generation (a new recording clears nothing), and the last one looked up.
    // (An unordered_map before: a node allocated per CLUT, freed per recording - ~8 % of the renderer thread
    // in ZOE's boss fight, 2026-11-22.)
    struct ClutPlaced {
        std::uint64_t version = 0;
        std::uint32_t entry = 0, generation = 0;
    };
    static constexpr std::uint32_t kClutPlacedSlots = kClutRingVersions * 2;    // a power of two
    std::vector<ClutPlaced> clut_ring_placed_ = std::vector<ClutPlaced>(kClutPlacedSlots);
    std::uint32_t clut_ring_generation_ = 1;
    std::uint64_t clut_last_version_ = 0;
    std::uint32_t clut_last_entry_ = 0, clut_last_generation_ = 0;
    std::uint64_t clut_version_ = 0;            // ClutVersion's latest, and its entries
    std::uint32_t clut_version_entries_[256] = {};
    bool CanPaletteInShader() const override { return clut_ring_mapped_ != nullptr; }
    bool DrawsInTwoPasses(const GsDrawState& s) const override {
        return GsRenderer::DrawsInTwoPasses(s) && !(s.afail == 3 && RgbOnlyOnePass(s, g_.dual_source, g_.logic_op));
    }
    void ClutVersion(std::uint64_t version, const std::uint32_t* entries) override;
    std::uint32_t ClutRingEntry();
    /* The state a command buffer's draws last set: set again only when it
       changes (a race records ~2,000 batches a picture, and most set what
       the one before did - a dozen calls into the driver each). */
    struct DrawState {
        std::uint64_t recording = ~0ull;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkDescriptorSet sets[2] = {};
        int depth_test = -1, stencil_test = -1, compare = -1, depth_write = -1;
        VkViewport viewport{};
        VkRect2D scissor{};
        float size[2] = {-1, -1};
        VkBuffer vertices = VK_NULL_HANDLE;
        VkBuffer ranges = VK_NULL_HANDLE;           // binding 1 (Flush)
        VkDeviceSize range_offset = ~VkDeviceSize(0);
        std::uint32_t blend_key = ~0u;      // dynamic blending: the key bits 0-12 (+ 13-15) last set
    } drawn_;
    // The CLUT for the draws (gs.frag's set 1): a target read as PSMT8H.
    VkDescriptorSetLayout clut_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSet clut_set_ = VK_NULL_HANDLE;
    VkBuffer gsmem_ = VK_NULL_HANDLE, linear_ = VK_NULL_HANDLE, clut_ = VK_NULL_HANDLE, tables_ = VK_NULL_HANDLE;
    VkDeviceMemory gsmem_memory_ = VK_NULL_HANDLE, linear_memory_ = VK_NULL_HANDLE, clut_memory_ = VK_NULL_HANDLE,
                   tables_memory_ = VK_NULL_HANDLE;     // decode.comp's layout tables
    VkShaderModule decode_ = VK_NULL_HANDLE;
    /* The decode into a texture's own image (storage image, set 1 - the
       swizzle's image layout), each texture's set from texture_storage_pool_;
       null where it would not build: the staging buffer and a copy then. */
    VkShaderModule decode_image_ = VK_NULL_HANDLE;
    VkPipeline decode_image_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorPool texture_storage_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet TextureStorageSet(Image& image);
    VkPipeline decode_pipeline_ = VK_NULL_HANDLE;
    VkShaderModule swizzle_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout swizzle_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool swizzle_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet swizzle_set_ = VK_NULL_HANDLE;
    VkPipelineLayout swizzle_layout_ = VK_NULL_HANDLE;
    VkPipeline swizzle_pipeline_ = VK_NULL_HANDLE;
    /* The swizzle straight to and from a colour target (StorageSet). */
    VkShaderModule swizzle_image_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout image_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool storage_pool_ = VK_NULL_HANDLE;
    VkPipelineLayout swizzle_image_layout_ = VK_NULL_HANDLE;
    // MemoryPatch's: memory's set (the swizzle's), eight words in the push constants.
    VkShaderModule patch_ = VK_NULL_HANDLE;
    VkPipelineLayout patch_layout_ = VK_NULL_HANDLE;
    VkPipeline patch_pipeline_ = VK_NULL_HANDLE;
    VkPipeline swizzle_image_pipeline_ = VK_NULL_HANDLE;
    /* The same for a colour format, direction and scale (InitMemory): by
       kSpecialisedFormats' index, to memory or not, scale - 1. */
    static constexpr std::uint32_t kSpecialisedFormats[4] = {0x00, 0x01, 0x02, 0x0A};    // CT32, CT24, CT16, CT16S
    VkPipeline swizzle_image_specialised_[4][2][4] = {};
    VkDescriptorSet StorageSet(Image& image);
    void SwizzleImage(VkCommandBuffer cmd, const SwizzleParams& params, Image& image);
    /* Depth buffers: to memory sampled (the swizzle's DEPTH_IMAGE), back drawn
       (depth_load.frag) - no copy through a linear buffer either way. */
    VkShaderModule swizzle_depth_ = VK_NULL_HANDLE, depth_load_vert_ = VK_NULL_HANDLE,
                   depth_load_frag_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout depth_set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout swizzle_depth_layout_ = VK_NULL_HANDLE, depth_load_layout_ = VK_NULL_HANDLE;
    VkPipeline swizzle_depth_pipeline_ = VK_NULL_HANDLE, depth_load_pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSet DepthSampledSet(Image& image);
    void DepthOut(VkCommandBuffer cmd, const SwizzleParams& params, Image& depth);
    void DepthIn(VkCommandBuffer cmd, const SwizzleParams& params, Image& depth);
    bool MakeDepthPipelines();
    /* The channel shuffle (shuffle.comp): the target as storage (set 0), the
       depth buffer sampled (set 1). None if it did not build: shuffles are
       then drawn as they are. */
    VkShaderModule shuffle_ = VK_NULL_HANDLE;
    VkPipelineLayout shuffle_layout_ = VK_NULL_HANDLE;
    VkPipeline shuffle_pipeline_ = VK_NULL_HANDLE;
    /* The same from a colour image's 16-bit view (shuffle16.comp): the destination (set 0) and the source (set 1),
       both storage. None if it did not build: those shuffles are drawn as they are (CanShuffle16). */
    VkShaderModule shuffle16_ = VK_NULL_HANDLE;
    VkPipelineLayout shuffle16_layout_ = VK_NULL_HANDLE;
    VkPipeline shuffle16_pipeline_ = VK_NULL_HANDLE;
    // Its DEPTH_SOURCE build (src_kind 3: from a depth buffer itself). None: those taken from a view (the bridge).
    VkShaderModule shuffle16_depth_ = VK_NULL_HANDLE;
    VkPipelineLayout shuffle16_depth_layout_ = VK_NULL_HANDLE;
    VkPipeline shuffle16_depth_pipeline_ = VK_NULL_HANDLE;
    /* shuffle16.comp's GS pixels' table (its set 2): two entries a GS pixel of the visit, kShuffleTableW x
       kShuffleTableH, made at the first 16-bit shuffle. */
    static constexpr std::uint32_t kShuffleTableW = 2048, kShuffleTableH = 1024;
    Image shuffle_table_{};
    void MakeShufflePipeline();
    /* Shuffles one after another, alike but for their columns - a comb of
       sprites, `run` wide every `period` (Burnout 3's fog: 40, 8 wide every
       16) - wait to be one dispatch: recorded by the next anything else
       (Flush, DrawTriangles). */
    bool shuffle_pending_ = false;
    GsShuffle shuffle_wait_;
    std::int32_t shuffle_period_ = 0, shuffle_count_ = 0;
    // Shuffles before the waiting one, not recorded yet (RecordShuffle: all of them, a chain fused first).
    struct QueuedShuffle {
        GsShuffle s;                // its x1 the last sprite's end
        std::int32_t run = 0, period = 0;
        bool swap = false;          // FuseShuffles: each covered word's two halves swapped (shuffle16.comp flags 1024)
    };
    std::vector<QueuedShuffle> shuffle_queue_;
    /* The last shuffle RecordShuffle recorded (as it came, unfused), and the draws + dispatches after it: a chain's
       first scratch write split there (its first sprite recorded before the rest came - God of War II's comb, one
       triplet of 8, P1 12-04) still matches its triplet with that part when nothing else was drawn since. */
    QueuedShuffle last_recorded_{};
    std::uint64_t last_recorded_work_ = ~0ull;
    void QueueWaitingShuffle();
    void FuseShuffles(std::vector<QueuedShuffle>& list);
    void RecordOneShuffle(const QueuedShuffle& q);
    void RecordShuffle();
    void RecordShuffle16(const GsShuffle& s, std::int32_t run, std::int32_t period, bool swap = false);
    /* ConvertTarget (convert.comp): the target brought up to date as storage (set 0), the view it comes from
       (set 1). None if it did not build: from memory then. */
    VkShaderModule convert_ = VK_NULL_HANDLE;
    VkPipelineLayout convert_layout_ = VK_NULL_HANDLE;
    VkPipeline convert_pipeline_ = VK_NULL_HANDLE;
    void MakeConvertPipeline();
    /* A depth buffer read as a colour target and back at the internal resolution: ConvertDepthToTarget
       (zconvert.comp: the target as storage, set 0; the depth buffer sampled, set 1) and ConvertTargetToDepth
       (zload.frag drawn into the depth buffer, the target sampled as set 0). None if they did not build. */
    VkShaderModule zconvert_ = VK_NULL_HANDLE, zload_frag_ = VK_NULL_HANDLE;
    VkPipelineLayout zconvert_layout_ = VK_NULL_HANDLE, zload_layout_ = VK_NULL_HANDLE;
    VkPipeline zconvert_pipeline_ = VK_NULL_HANDLE, zload_pipeline_ = VK_NULL_HANDLE;
    /* PointwiseDepth: zop.frag drawn into the depth buffer, its depth before sampled from a copy (zop_copies_, one
       for each depth image's key). */
    VkShaderModule zop_frag_ = VK_NULL_HANDLE;
    VkPipelineLayout zop_layout_ = VK_NULL_HANDLE;
    VkPipeline zop_pipeline_ = VK_NULL_HANDLE;
    std::map<Key, Image> zop_copies_;
    /* ...its mapping worked out once (zop_table.comp) into a table (R32_UINT, the depth image's size) by the depth
       buffer's base and FBW, size, and scale, kept; the pass then reads it (zop.frag's ZOP_TABLE).
       PS2HOST_GPU_ZOP_TABLE=0: the mapping worked out in the pass, as before. */
    VkShaderModule zop_frag_table_ = VK_NULL_HANDLE, zop_table_comp_ = VK_NULL_HANDLE;
    VkPipelineLayout zop_table_layout_ = VK_NULL_HANDLE, zop_table_comp_layout_ = VK_NULL_HANDLE;
    VkPipeline zop_table_pipeline_ = VK_NULL_HANDLE, zop_table_comp_pipeline_ = VK_NULL_HANDLE;
    /* SOFT DATE's count of passing taps a pixel over the target's copy (softdate.comp), a count image (R8_UINT) a feedback copy's size - its `sampled` the draw's set 2 (the copy, the count). */
    VkShaderModule softdate_comp_ = VK_NULL_HANDLE;
    VkPipelineLayout softdate_layout_ = VK_NULL_HANDLE;
    VkPipeline softdate_pipeline_ = VK_NULL_HANDLE;
    std::map<std::pair<std::uint32_t, std::uint32_t>, Image> soft_counts_;
    void MakeSoftDatePipeline();
    VkDescriptorSet SoftDateSet(Image& copy, Image& counts);
    std::map<Key, Image> zop_tables_;
    bool CanPointwiseDepth() const override { return zop_pipeline_ != VK_NULL_HANDLE && !WhatIfD32(); }
    void PointwiseDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t first_row,
                        std::uint32_t rows, std::uint32_t ops, std::uint32_t cs) override;
    void MakeZConvertPipelines();

public:
    bool CanConvert() const override { return convert_pipeline_ != VK_NULL_HANDLE; }
    void ConvertTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t width,
                       std::uint32_t height, std::uint32_t first_row, std::uint32_t rows,
                       std::uint32_t src_psm, std::uint32_t src_fbw) override;
    bool CanConvertDepth() const override {
        return zconvert_pipeline_ != VK_NULL_HANDLE && zload_pipeline_ != VK_NULL_HANDLE;
    }
    void ConvertDepthToTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t width,
                              std::uint32_t height, std::uint32_t first_row, std::uint32_t rows, std::uint32_t zpsm,
                              std::uint32_t z_width, std::uint32_t z_height, std::uint32_t z_fbw) override;
    void ConvertTargetToDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                              std::uint32_t zpsm, std::uint32_t first_row, std::uint32_t rows,
                              std::uint32_t src_psm, std::uint32_t src_fbw) override;
};

void* VulkanGsRenderer::Vertices(VkDeviceSize bytes, VkBuffer* buffer, VkDeviceSize* offset) {
    return RingAlloc(vertex_rings_, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, bytes, buffer, offset);
}

void* VulkanGsRenderer::Staging(VkDeviceSize bytes, VkBuffer* buffer, VkDeviceSize* offset) {
    // (Not Buffer's pooled staging path: that is for TRANSFER_SRC alone.)
    return RingAlloc(staging_rings_, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, bytes,
                     buffer, offset);
}

void* VulkanGsRenderer::RingAlloc(VertexRing* rings, VkBufferUsageFlags usage, VkDeviceSize bytes,
                                  VkBuffer* buffer, VkDeviceSize* offset) {
    // The slot the commands using these are recorded into.
    VertexRing& ring = rings[g_.slot()];
    if (!ring.reset_pending) {
        ring.reset_pending = true;
        g_.AfterSubmit([&ring] {
            ring.chunk = 0;
            ring.used = 0;
            ring.reset_pending = false;
        });
    }
    const VkDeviceSize aligned = (bytes + 255) & ~VkDeviceSize(255);
    while (ring.chunk < ring.chunks.size() && ring.used + aligned > ring.chunks[ring.chunk].size) {
        ++ring.chunk;
        ring.used = 0;
    }
    if (ring.chunk == ring.chunks.size()) {
        VertexChunk chunk{};
        chunk.size = std::max<VkDeviceSize>(VkDeviceSize(8) << 20, aligned);
        if (!Buffer(chunk.size, usage, &chunk.buffer, &chunk.memory, &chunk.mapped))
            return nullptr;
        ring.chunks.push_back(chunk);
        ring.used = 0;
    }
    VertexChunk& chunk = ring.chunks[ring.chunk];
    *buffer = chunk.buffer;
    *offset = ring.used;
    void* at = static_cast<std::uint8_t*>(chunk.mapped) + ring.used;
    ring.used += aligned;
    return at;
}

void VulkanGsRenderer::FreeAfterSubmit(VkBuffer buffer, VkDeviceMemory memory) {
    auto live = staging_live_.find(buffer);
    if (live != staging_live_.end()) {
        const Staged staged = live->second;
        staging_live_.erase(live);
        g_.AfterSubmit([this, staged] {
            if (staging_free_.size() < 64) {
                staging_free_.push_back(staged);
                return;
            }
            vkUnmapMemory(g_.device, staged.memory);
            vkDestroyBuffer(g_.device, staged.buffer, nullptr);
            vkFreeMemory(g_.device, staged.memory, nullptr);
        });
        return;
    }
    VkDevice device = g_.device;
    g_.AfterSubmit([device, buffer, memory] {
        vkUnmapMemory(device, memory);
        vkDestroyBuffer(device, buffer, nullptr);
        vkFreeMemory(device, memory, nullptr);
    });
}

bool VulkanGsRenderer::Buffer(VkDeviceSize bytes, VkBufferUsageFlags usage, VkBuffer* buffer,
                              VkDeviceMemory* memory, void** mapped) {
    if (usage == VK_BUFFER_USAGE_TRANSFER_SRC_BIT) {
        VkDeviceSize size = 64 * 1024;
        while (size < bytes) size *= 2;
        for (std::size_t i = 0; i < staging_free_.size(); ++i)
            if (staging_free_[i].size == size) {
                const Staged staged = staging_free_[i];
                staging_free_[i] = staging_free_.back();
                staging_free_.pop_back();
                staging_live_[staged.buffer] = staged;
                *buffer = staged.buffer;
                *memory = staged.memory;
                *mapped = staged.mapped;
                return true;
            }
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = size;
        bci.usage = usage;
        if (vkCreateBuffer(g_.device, &bci, nullptr, buffer) != VK_SUCCESS) return false;
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(g_.device, *buffer, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = g_.FindMemory(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (vkAllocateMemory(g_.device, &mai, nullptr, memory) != VK_SUCCESS) return false;
        vkBindBufferMemory(g_.device, *buffer, *memory, 0);
        if (vkMapMemory(g_.device, *memory, 0, size, 0, mapped) != VK_SUCCESS) return false;
        staging_live_[*buffer] = Staged{*buffer, *memory, *mapped, size};
        return true;
    }
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes;
    bci.usage = usage;
    if (vkCreateBuffer(g_.device, &bci, nullptr, buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g_.device, *buffer, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    mai.memoryTypeIndex = ~0u;
    // The vertex rings in memory both on the GPU and mapped (the BAR / ReBAR heap), where there is one - not in
    // system memory, each vertex read across PCIe by the draws (God of War II at 1x: 236 k vertices a frame; ~1.25 ms
    // of draws with a 1x1 scissor that three vertices a draw do not cost). The CPU only writes them, a batch in one
    // memcpy (write-combined is fine); with 32-byte vertices God of War II neutral at native, +12 % at 5x (P1 12-04,
    // live fight: 47.0 -> 52.7 pictures a second).
    // Since 2026-12-06 in system memory by default again: with the renderer's thread the wall (God of War II at
    // 1080/120, ~95 % busy), that memcpy into write-combined PCIe memory was ~11 % of it - system memory 103.4 ->
    // 113.6 pictures a second at 1080, 112.6 -> 114.6 at 4x, pixel exact (P1, d5b6bb6). PS2HOST_GPU_VERTEX_VRAM=1:
    // on the GPU, mapped, as 12-04 to 12-06.
    static const bool vertex_vram = [] {
        const char* e = std::getenv("PS2HOST_GPU_VERTEX_VRAM");
        return e && *e == '1';
    }();
    if (vertex_vram && (usage & VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)) {
        mai.memoryTypeIndex = g_.FindMemory(req.memoryTypeBits, host | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        static bool said = false;
        if (!said) {
            said = true;
            std::fprintf(stderr, "[ps2gpu] vertex rings: %s (memory type %u)\n",
                         mai.memoryTypeIndex != ~0u ? "on the GPU, mapped" : "no such memory - in system memory",
                         mai.memoryTypeIndex);
        }
    }
    if (mai.memoryTypeIndex == ~0u) mai.memoryTypeIndex = g_.FindMemory(req.memoryTypeBits, host);
    if (vkAllocateMemory(g_.device, &mai, nullptr, memory) != VK_SUCCESS) {
        if (!(vertex_vram && (usage & VK_BUFFER_USAGE_VERTEX_BUFFER_BIT))) return false;
        // (The heap full: system memory after all.)
        mai.memoryTypeIndex = g_.FindMemory(req.memoryTypeBits, host);
        if (vkAllocateMemory(g_.device, &mai, nullptr, memory) != VK_SUCCESS) return false;
    }
    vkBindBufferMemory(g_.device, *buffer, *memory, 0);
    return vkMapMemory(g_.device, *memory, 0, bytes, 0, mapped) == VK_SUCCESS;
}

bool VulkanGsRenderer::MakeImage(Image& t, std::uint32_t width, std::uint32_t height, VkImageUsageFlags usage,
                                 VkFormat format, GsScale scale, std::uint32_t levels) {
    t.width = width;
    t.height = height;
    t.scale = GsScale{std::max(kScaleOne, scale.x), std::max(kScaleOne, scale.y)};
    t.levels = std::max(1u, levels);
    t.aspect = format == VK_FORMAT_D32_SFLOAT_S8_UINT ? VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT
               : format == VK_FORMAT_D32_SFLOAT       ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                      : VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {t.pw(), t.ph(), 1};
    ici.mipLevels = t.levels;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    t.usage = usage;
    // An RGBA8 image a draw reads is read as 32-bit words as well: four
    // texels in one gather (gs.frag's Sample). The two formats named, so a
    // driver can keep its compression.
    const bool words = format == VK_FORMAT_R8G8B8A8_UNORM && (usage & VK_IMAGE_USAGE_SAMPLED_BIT);
    const VkFormat both[2] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R32_UINT};
    VkImageFormatListCreateInfo formats{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
    formats.viewFormatCount = 2;
    formats.pViewFormats = both;
    if (words) {
        ici.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        ici.pNext = &formats;
    }
    if (vkCreateImage(g_.device, &ici, nullptr, &t.image) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(g_.device, t.image, &req);
    if (!ImageMemory(req, g_.FindMemory(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), t)) return false;
    vkBindImageMemory(g_.device, t.image, t.memory, t.offset);
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = t.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = format;
    vci.subresourceRange = {t.aspect, 0, t.levels, 0, 1};
    if (vkCreateImageView(g_.device, &vci, nullptr, &t.view) != VK_SUCCESS) return false;
    if (words) {
        vci.format = VK_FORMAT_R32_UINT;
        if (vkCreateImageView(g_.device, &vci, nullptr, &t.words) != VK_SUCCESS) return false;
        vci.format = format;
    }
    if (format == DepthFormat() && (usage & VK_IMAGE_USAGE_SAMPLED_BIT)) {
        vci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(g_.device, &vci, nullptr, &t.depth_view) != VK_SUCCESS) return false;
    }
    return true;
}

void VulkanGsRenderer::DestroyImage(Image& t) {
    if (t.view) vkDestroyImageView(g_.device, t.view, nullptr);
    if (t.words) vkDestroyImageView(g_.device, t.words, nullptr);
    if (t.depth_view) vkDestroyImageView(g_.device, t.depth_view, nullptr);
    if (t.image) vkDestroyImage(g_.device, t.image, nullptr);
    if (t.memory) FreeImageMemory(t.memory, t.offset, t.piece_class, t.memory_type);
    t = Image{};
}

bool VulkanGsRenderer::ImageMemory(const VkMemoryRequirements& req, std::uint32_t type, Image& t) {
    constexpr VkDeviceSize kBlock = VkDeviceSize(64) << 20, kLargest = VkDeviceSize(16) << 20;
    std::uint32_t piece_class = 16;                 // 64 KB
    while ((VkDeviceSize(1) << piece_class) < std::max(req.size, req.alignment)) ++piece_class;
    t.memory_type = type;
    if ((VkDeviceSize(1) << piece_class) > kLargest) {
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = type;
        t.piece_class = 0;
        t.offset = 0;
        return vkAllocateMemory(g_.device, &mai, nullptr, &t.memory) == VK_SUCCESS;
    }
    auto& free = image_pieces_[std::uint64_t(type) << 32 | piece_class];
    if (free.empty()) {
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = kBlock;
        mai.memoryTypeIndex = type;
        VkDeviceMemory block = VK_NULL_HANDLE;
        if (vkAllocateMemory(g_.device, &mai, nullptr, &block) != VK_SUCCESS) return false;
        image_blocks_.push_back(block);
        const VkDeviceSize piece = VkDeviceSize(1) << piece_class;
        for (VkDeviceSize at = kBlock; at >= piece; at -= piece) free.emplace_back(block, at - piece);
    }
    t.memory = free.back().first;
    t.offset = free.back().second;
    t.piece_class = piece_class;
    free.pop_back();
    return true;
}

void VulkanGsRenderer::FreeImageMemory(VkDeviceMemory memory, VkDeviceSize offset, std::uint32_t piece_class,
                                       std::uint32_t type) {
    if (!piece_class) {
        vkFreeMemory(g_.device, memory, nullptr);
        return;
    }
    image_pieces_[std::uint64_t(type) << 32 | piece_class].emplace_back(memory, offset);
}

bool VulkanGsRenderer::Init(std::string* error) {
    if (g_dynamic_blend.load()) {
        set_blend_enable_ = reinterpret_cast<PFN_vkCmdSetColorBlendEnableEXT>(
            vkGetDeviceProcAddr(g_.device, "vkCmdSetColorBlendEnableEXT"));
        set_blend_equation_ = reinterpret_cast<PFN_vkCmdSetColorBlendEquationEXT>(
            vkGetDeviceProcAddr(g_.device, "vkCmdSetColorBlendEquationEXT"));
        set_write_mask_ = reinterpret_cast<PFN_vkCmdSetColorWriteMaskEXT>(
            vkGetDeviceProcAddr(g_.device, "vkCmdSetColorWriteMaskEXT"));
        dynamic_blend_ = set_blend_enable_ && set_blend_equation_ && set_write_mask_;
    }
    std::fprintf(stderr, "[gpu] blending: %s (%s)\n",
                 dynamic_blend_ ? "dynamic state (VK_EXT_extended_dynamic_state3)" : "in each pipeline",
                 g_dynamic_blend_why.load());
    OpenPipelineCache();
    {
        VkPhysicalDeviceProperties properties;
        vkGetPhysicalDeviceProperties(g_.gpu, &properties);
        max_image_ = properties.limits.maxImageDimension2D;
    }
    auto module = [&](const std::uint32_t* code, std::size_t bytes) {
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = bytes;
        ci.pCode = code;
        VkShaderModule m = VK_NULL_HANDLE;
        vkCreateShaderModule(g_.device, &ci, nullptr, &m);
        return m;
    };
    vert_ = module(spirv_gs_vert, sizeof spirv_gs_vert);
    // PS2HOST_GPU_WHATIF=minfrag (diagnosis only - WRONG pictures): gs_min.frag in every draw pipeline.
    const char* whatif = std::getenv("PS2HOST_GPU_WHATIF");
    if (whatif && std::strcmp(whatif, "minfrag") == 0) {
        std::fprintf(stderr, "[ps2gpu] WHATIF minfrag: the draws' fragment shader the least one (gs_min.frag)\n");
        frag_ = g_.dual_source ? module(spirv_gs_min_frag_dual, sizeof spirv_gs_min_frag_dual)
                               : module(spirv_gs_min_frag_single, sizeof spirv_gs_min_frag_single);
        frag_blend_ = module(spirv_gs_min_frag_single, sizeof spirv_gs_min_frag_single);
    } else {
        frag_ = g_.dual_source ? module(spirv_gs_frag, sizeof spirv_gs_frag)
                               : module(spirv_gs_frag_single, sizeof spirv_gs_frag_single);
        frag_blend_ = module(spirv_gs_frag_blend, sizeof spirv_gs_frag_blend);
    }
    if (!vert_ || !frag_ || !frag_blend_) {
        if (error) *error = "the GS shaders did not load";
        return false;
    }
    // The image a draw reads, and the same as 32-bit words (an image that
    // has none: the blank texture's).
    VkDescriptorSetLayoutBinding bindings[2] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = 2;
    dli.pBindings = bindings;
    vkCreateDescriptorSetLayout(g_.device, &dli, nullptr, &set_layout_);
    // The GPU's CLUT and the ring of the GS model's (ClutVersion).
    VkDescriptorSetLayoutBinding clut_bindings[2] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
    VkDescriptorSetLayoutCreateInfo cli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    cli.bindingCount = 2;
    cli.pBindings = clut_bindings;
    vkCreateDescriptorSetLayout(g_.device, &cli, nullptr, &clut_set_layout_);
    // (Twice the sets since TEXTURE FILTERING FAST: a texture may have its sampled set for the shader's own
    // filter and one for the sampler's.)
    VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2 * 16384},
                                     {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8}};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpi.maxSets = 16384 + 4;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = sizes;
    vkCreateDescriptorPool(g_.device, &dpi, nullptr, &pool_);
    for (int i = 0; i < 8; ++i) {
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = sci.minFilter = (i & 4) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = (i & 2) ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.addressModeV = (i & 1) ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxLod = 0.0f;
        vkCreateSampler(g_.device, &sci, nullptr, &samplers_[i]);
    }
    // TEXTURE FILTERING FAST: the GPU's bilinear filter (one level: the GS's mipmapping stays the shader's), the
    // anisotropic filter where the device has it, 1x to 16x (capped at its limit).
    for (int level = 0; level < kHwLevels; ++level)
        for (int clamps = 0; clamps < 4; ++clamps) {
            VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
            sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
            sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            sci.addressModeU = (clamps & 2) ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
            sci.addressModeV = (clamps & 1) ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
            sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.maxLod = 0.0f;
            if (level > 0 && g_.sampler_anisotropy) {
                sci.anisotropyEnable = VK_TRUE;
                sci.maxAnisotropy = std::min(float(1 << level), g_.max_anisotropy);
            }
            vkCreateSampler(g_.device, &sci, nullptr, &hw_samplers_[level * 4 + clamps]);
        }
    VkPushConstantRange push[2] = {{VK_SHADER_STAGE_VERTEX_BIT, 0, 8},
                                   {VK_SHADER_STAGE_FRAGMENT_BIT, kFragmentOffset, sizeof(FragmentParams)}};
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    // Set 2: the target's copy that blending in the shader reads (a texture's
    // layout, so a target's sampled set binds there too).
    const VkDescriptorSetLayout set_layouts[3] = {set_layout_, clut_set_layout_, set_layout_};
    lci.setLayoutCount = 3;
    lci.pSetLayouts = set_layouts;
    lci.pushConstantRangeCount = 2;
    lci.pPushConstantRanges = push;
    vkCreatePipelineLayout(g_.device, &lci, nullptr, &layout_);
    if (!PipelineFor(0) || !MakeDatePipeline()) {
        if (error) *error = "vkCreateGraphicsPipelines failed";
        return false;
    }
    const std::uint32_t white = 0xFFFFFFFFu;
    if (!MakeImage(blank_.image, 1, 1, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
        if (error) *error = "no image for the blank texture";
        return false;
    }
    Fill(blank_, &white);
    g_.end_pass = [this](VkCommandBuffer cmd) { EndPass(cmd); };
    if (!InitMemory(error)) return false;
    WarmPipelines();
    return true;
}

bool VulkanGsRenderer::DeviceBuffer(VkDeviceSize bytes, VkBufferUsageFlags usage, VkBuffer* buffer,
                                    VkDeviceMemory* memory) {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes;
    bci.usage = usage;
    if (vkCreateBuffer(g_.device, &bci, nullptr, buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g_.device, *buffer, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = g_.FindMemory(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (vkAllocateMemory(g_.device, &mai, nullptr, memory) != VK_SUCCESS) return false;
    return vkBindBufferMemory(g_.device, *buffer, *memory, 0) == VK_SUCCESS;
}

bool VulkanGsRenderer::InitMemory(std::string* error) {
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (!DeviceBuffer(kLocalMemory, usage, &gsmem_, &gsmem_memory_) ||
        !DeviceBuffer(kLinear, usage, &linear_, &linear_memory_) ||
        !DeviceBuffer(1024, usage, &clut_, &clut_memory_) ||
        !DeviceBuffer(4096, usage, &tables_, &tables_memory_)) {
        if (error) *error = "no GPU memory for GS local memory";
        return false;
    }
    {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pool_;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &clut_set_layout_;
        if (vkAllocateDescriptorSets(g_.device, &ai, &clut_set_) != VK_SUCCESS) {
            if (error) *error = "no descriptor set for the CLUT";
            return false;
        }
        // The ring of CLUTs: host-visible, written as draws are recorded (no copy, no barrier, no end to a
        // rendering pass), a part for each command buffer of the GPU's (kClutRingVersions CLUTs each).
        if (!Buffer(VkDeviceSize(VulkanGpu::kSlots) * kClutRingVersions * 1024, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    &clut_ring_, &clut_ring_memory_, reinterpret_cast<void**>(&clut_ring_mapped_))) {
            if (error) *error = "no memory for the CLUT ring";
            return false;
        }
        const VkDescriptorBufferInfo infos[2] = {{clut_, 0, VK_WHOLE_SIZE}, {clut_ring_, 0, VK_WHOLE_SIZE}};
        VkWriteDescriptorSet writes[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
        for (std::uint32_t i = 0; i < 2; ++i) {
            writes[i].dstSet = clut_set_;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(g_.device, 2, writes, 0, nullptr);
    }
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = sizeof spirv_swizzle_comp;
    ci.pCode = spirv_swizzle_comp;
    vkCreateShaderModule(g_.device, &ci, nullptr, &swizzle_);
    const VkShaderStageFlags memory_stages = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutBinding bindings[4] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, memory_stages, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, memory_stages, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, memory_stages, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, memory_stages, nullptr}};     // decode.comp's tables
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = 4;
    dli.pBindings = bindings;
    vkCreateDescriptorSetLayout(g_.device, &dli, nullptr, &swizzle_set_layout_);
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &size;
    vkCreateDescriptorPool(g_.device, &dpi, nullptr, &swizzle_pool_);
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = swizzle_pool_;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &swizzle_set_layout_;
    if (vkAllocateDescriptorSets(g_.device, &dai, &swizzle_set_) != VK_SUCCESS) {
        if (error) *error = "no descriptor set for GS local memory";
        return false;
    }
    VkDescriptorBufferInfo infos[4] = {{gsmem_, 0, VK_WHOLE_SIZE}, {linear_, 0, VK_WHOLE_SIZE},
                                       {clut_, 0, VK_WHOLE_SIZE}, {tables_, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet writes[4] = {};
    for (int i = 0; i < 4; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = swizzle_set_;
        writes[i].dstBinding = std::uint32_t(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(g_.device, 4, writes, 0, nullptr);
    VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0,
                             std::uint32_t(std::max(sizeof(SwizzleParams), sizeof(DecodeParams)))};
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci.setLayoutCount = 1;
    lci.pSetLayouts = &swizzle_set_layout_;
    lci.pushConstantRangeCount = 1;
    lci.pPushConstantRanges = &push;
    vkCreatePipelineLayout(g_.device, &lci, nullptr, &swizzle_layout_);
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = swizzle_;
    cpi.stage.pName = "main";
    cpi.layout = swizzle_layout_;
    if (!swizzle_ ||
        vkCreateComputePipelines(g_.device, cache_, 1, &cpi, nullptr, &swizzle_pipeline_) != VK_SUCCESS) {
        if (error) *error = "the swizzle shader did not load";
        return false;
    }
    {
        // The swizzle on a target's image: set 1 the image.
        VkShaderModuleCreateInfo ii{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ii.codeSize = sizeof spirv_swizzle_image_comp;
        ii.pCode = spirv_swizzle_image_comp;
        vkCreateShaderModule(g_.device, &ii, nullptr, &swizzle_image_);
        // (Fragment too: zop.frag's ZOP_TABLE reads PointwiseDepth's table through it.)
        VkDescriptorSetLayoutBinding image_binding{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                                                   VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo il{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        il.bindingCount = 1;
        il.pBindings = &image_binding;
        vkCreateDescriptorSetLayout(g_.device, &il, nullptr, &image_set_layout_);
        VkDescriptorPoolSize image_size{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1024};
        VkDescriptorPoolCreateInfo ip{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        ip.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        ip.maxSets = 1024;
        ip.poolSizeCount = 1;
        ip.pPoolSizes = &image_size;
        vkCreateDescriptorPool(g_.device, &ip, nullptr, &storage_pool_);
        const VkDescriptorSetLayout layouts[2] = {swizzle_set_layout_, image_set_layout_};
        VkPipelineLayoutCreateInfo pl = lci;
        pl.setLayoutCount = 2;
        pl.pSetLayouts = layouts;
        vkCreatePipelineLayout(g_.device, &pl, nullptr, &swizzle_image_layout_);
        VkComputePipelineCreateInfo pi = cpi;
        pi.stage.module = swizzle_image_;
        pi.layout = swizzle_image_layout_;
        if (!swizzle_image_ ||
            vkCreateComputePipelines(g_.device, cache_, 1, &pi, nullptr, &swizzle_image_pipeline_) !=
                VK_SUCCESS) {
            if (error) *error = "the swizzle shader (images) did not load";
            return false;
        }
        // The common colour transfers (CT32, CT24, CT16, CT16S; each way; at
        // 1x-4x) made at start as pipelines of their own, the format,
        // direction and scale constants (swizzle.comp's specialisation) so
        // the driver drops the branches the rest take. One that fails to
        // build leaves that transfer to the general pipeline.
        const VkSpecializationMapEntry entries[] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}, {3, 12, 4}};
        for (std::uint32_t f = 0; f < 4; ++f)
            for (std::uint32_t direction = 0; direction < 2; ++direction)
                for (std::uint32_t scale = 1; scale <= 4; ++scale) {
                    const std::uint32_t values[] = {kSpecialisedFormats[f], direction, scale, 0};
                    const VkSpecializationInfo info{4, entries, sizeof values, values};
                    pi.stage.pSpecializationInfo = &info;
                    vkCreateComputePipelines(g_.device, cache_, 1, &pi, nullptr,
                                             &swizzle_image_specialised_[f][direction][scale - 1]);
                }
    }
    if (!MakeDepthPipelines()) {
        if (error) *error = "the depth buffer shaders did not load";
        return false;
    }
    MakeShufflePipeline();
    MakeConvertPipeline();
    {
        VkShaderModuleCreateInfo pi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        pi.codeSize = sizeof spirv_patch_comp;
        pi.pCode = spirv_patch_comp;
        vkCreateShaderModule(g_.device, &pi, nullptr, &patch_);
        VkPushConstantRange words{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &swizzle_set_layout_;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &words;
        vkCreatePipelineLayout(g_.device, &pl, nullptr, &patch_layout_);
        VkComputePipelineCreateInfo pp = cpi;
        pp.stage.module = patch_;
        pp.layout = patch_layout_;
        if (!patch_ || vkCreateComputePipelines(g_.device, cache_, 1, &pp, nullptr, &patch_pipeline_) != VK_SUCCESS) {
            if (error) *error = "the memory patch shader did not load";
            return false;
        }
    }
    ci.codeSize = sizeof spirv_decode_comp;
    ci.pCode = spirv_decode_comp;
    vkCreateShaderModule(g_.device, &ci, nullptr, &decode_);
    cpi.stage.module = decode_;
    if (!decode_ ||
        vkCreateComputePipelines(g_.device, cache_, 1, &cpi, nullptr, &decode_pipeline_) != VK_SUCCESS) {
        if (error) *error = "the texture decode shader did not load";
        return false;
    }
    if (swizzle_image_layout_) {
        VkShaderModuleCreateInfo di{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        di.codeSize = sizeof spirv_decode_image_comp;
        di.pCode = spirv_decode_image_comp;
        vkCreateShaderModule(g_.device, &di, nullptr, &decode_image_);
        VkComputePipelineCreateInfo dp = cpi;
        dp.stage.module = decode_image_;
        dp.layout = swizzle_image_layout_;
        if (!decode_image_ ||
            vkCreateComputePipelines(g_.device, cache_, 1, &dp, nullptr, &decode_image_pipeline_) != VK_SUCCESS)
            decode_image_pipeline_ = VK_NULL_HANDLE;
        // A set for every texture there may be: the bridge's cache, the pool of
        // spare images, and room.
        VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 8192};
        VkDescriptorPoolCreateInfo tp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        tp.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        tp.maxSets = 8192;
        tp.poolSizeCount = 1;
        tp.pPoolSizes = &size;
        if (vkCreateDescriptorPool(g_.device, &tp, nullptr, &texture_storage_pool_) != VK_SUCCESS)
            decode_image_pipeline_ = VK_NULL_HANDLE;
    }
    // Local memory starts as zeros, the CPU's copy too; decode.comp's
    // tables copied to their buffer (mode 2), once.
    g_.Record([&](VkCommandBuffer cmd) {
        vkCmdFillBuffer(cmd, gsmem_, 0, kLocalMemory, 0);
        DecodeParams params{};
        params.mode = 2;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, decode_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, swizzle_layout_, 0, 1, &swizzle_set_, 0, nullptr);
        vkCmdPushConstants(cmd, swizzle_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof params, &params);
        vkCmdDispatch(cmd, 768 / 8, 1, 1);
        MemoryBarrier(cmd);
    });
    return true;
}

void VulkanGsRenderer::MakeShufflePipeline() {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = sizeof spirv_shuffle_comp;
    ci.pCode = spirv_shuffle_comp;
    if (vkCreateShaderModule(g_.device, &ci, nullptr, &shuffle_) != VK_SUCCESS) return;
    const VkDescriptorSetLayout layouts[2] = {image_set_layout_, depth_set_layout_};
    const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ShuffleParams)};
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci.setLayoutCount = 2;
    lci.pSetLayouts = layouts;
    lci.pushConstantRangeCount = 1;
    lci.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(g_.device, &lci, nullptr, &shuffle_layout_) != VK_SUCCESS) return;
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = shuffle_;
    cpi.stage.pName = "main";
    cpi.layout = shuffle_layout_;
    if (vkCreateComputePipelines(g_.device, cache_, 1, &cpi, nullptr, &shuffle_pipeline_) != VK_SUCCESS)
        shuffle_pipeline_ = VK_NULL_HANDLE;
    // shuffle16.comp: three storage images (target, source, the GS pixels' table).
    VkShaderModuleCreateInfo ci16{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci16.codeSize = sizeof spirv_shuffle16_comp;
    ci16.pCode = spirv_shuffle16_comp;
    if (vkCreateShaderModule(g_.device, &ci16, nullptr, &shuffle16_) != VK_SUCCESS) return;
    const VkDescriptorSetLayout layouts16[3] = {image_set_layout_, image_set_layout_, image_set_layout_};
    const VkPushConstantRange push16{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Shuffle16Params)};
    VkPipelineLayoutCreateInfo lci16{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci16.setLayoutCount = 3;
    lci16.pSetLayouts = layouts16;
    lci16.pushConstantRangeCount = 1;
    lci16.pPushConstantRanges = &push16;
    if (vkCreatePipelineLayout(g_.device, &lci16, nullptr, &shuffle16_layout_) != VK_SUCCESS) return;
    VkComputePipelineCreateInfo cpi16{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi16.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi16.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi16.stage.module = shuffle16_;
    cpi16.stage.pName = "main";
    cpi16.layout = shuffle16_layout_;
    if (vkCreateComputePipelines(g_.device, cache_, 1, &cpi16, nullptr, &shuffle16_pipeline_) != VK_SUCCESS)
        shuffle16_pipeline_ = VK_NULL_HANDLE;
    // The same from a depth buffer (src_kind 3, shuffle16.comp's DEPTH_SOURCE): set 1 the depth sampled, set 3 local
    // memory (a Z24 word's top byte).
    VkShaderModuleCreateInfo ciz{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ciz.codeSize = sizeof spirv_shuffle16_depth_comp;
    ciz.pCode = spirv_shuffle16_depth_comp;
    if (vkCreateShaderModule(g_.device, &ciz, nullptr, &shuffle16_depth_) != VK_SUCCESS) return;
    const VkDescriptorSetLayout layoutsz[4] = {image_set_layout_, depth_set_layout_, image_set_layout_,
                                               swizzle_set_layout_};
    VkPipelineLayoutCreateInfo lciz = lci16;
    lciz.setLayoutCount = 4;
    lciz.pSetLayouts = layoutsz;
    if (vkCreatePipelineLayout(g_.device, &lciz, nullptr, &shuffle16_depth_layout_) != VK_SUCCESS) return;
    VkComputePipelineCreateInfo cpiz = cpi16;
    cpiz.stage.module = shuffle16_depth_;
    cpiz.layout = shuffle16_depth_layout_;
    if (vkCreateComputePipelines(g_.device, cache_, 1, &cpiz, nullptr, &shuffle16_depth_pipeline_) != VK_SUCCESS)
        shuffle16_depth_pipeline_ = VK_NULL_HANDLE;
}

void VulkanGsRenderer::MakeConvertPipeline() {
    static const bool off = std::getenv("PS2HOST_GPU_NO_CONVERT") != nullptr;     // (diagnosis: through memory)
    if (off) return;
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = sizeof spirv_convert_comp;
    ci.pCode = spirv_convert_comp;
    if (vkCreateShaderModule(g_.device, &ci, nullptr, &convert_) != VK_SUCCESS) return;
    const VkDescriptorSetLayout layouts[2] = {image_set_layout_, image_set_layout_};
    const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 14 * sizeof(std::uint32_t)};
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci.setLayoutCount = 2;
    lci.pSetLayouts = layouts;
    lci.pushConstantRangeCount = 1;
    lci.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(g_.device, &lci, nullptr, &convert_layout_) != VK_SUCCESS) return;
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = convert_;
    cpi.stage.pName = "main";
    cpi.layout = convert_layout_;
    if (vkCreateComputePipelines(g_.device, cache_, 1, &cpi, nullptr, &convert_pipeline_) != VK_SUCCESS)
        convert_pipeline_ = VK_NULL_HANDLE;
    MakeZConvertPipelines();
    MakeSoftDatePipeline();
}

void VulkanGsRenderer::MakeSoftDatePipeline() {
    // (R8_UINT as a storage image: an optional format - without it SOFT DATE's taps stay in the draw.)
    VkFormatProperties props{};
    vkGetPhysicalDeviceFormatProperties(g_.gpu, VK_FORMAT_R8_UINT, &props);
    const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    if ((props.optimalTilingFeatures & need) != need || !image_set_layout_) return;
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = sizeof spirv_softdate_comp;
    ci.pCode = spirv_softdate_comp;
    if (vkCreateShaderModule(g_.device, &ci, nullptr, &softdate_comp_) != VK_SUCCESS) return;
    const VkDescriptorSetLayout sets[2] = {image_set_layout_, image_set_layout_};
    const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 2 * sizeof(std::uint32_t)};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.setLayoutCount = 2;
    li.pSetLayouts = sets;
    li.pushConstantRangeCount = 1;
    li.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(g_.device, &li, nullptr, &softdate_layout_) != VK_SUCCESS) return;
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT,
                 softdate_comp_, "main", nullptr};
    cpi.layout = softdate_layout_;
    if (vkCreateComputePipelines(g_.device, cache_, 1, &cpi, nullptr, &softdate_pipeline_) != VK_SUCCESS)
        softdate_pipeline_ = VK_NULL_HANDLE;
}

/* The draw's set 2 for SOFT DATE through softdate.comp: the copy (binding 0) and the count (binding 1). */
VkDescriptorSet VulkanGsRenderer::SoftDateSet(Image& copy, Image& counts) {
    if (counts.sampled) return counts.sampled;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool_;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &set_layout_;
    if (vkAllocateDescriptorSets(g_.device, &ai, &counts.sampled) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkDescriptorImageInfo info[2] = {{samplers_[3], copy.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                     {samplers_[3], counts.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
    VkWriteDescriptorSet writes[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
    for (int i = 0; i < 2; ++i) {
        writes[i].dstSet = counts.sampled;
        writes[i].dstBinding = std::uint32_t(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[i].pImageInfo = &info[i];
    }
    vkUpdateDescriptorSets(g_.device, 2, writes, 0, nullptr);
    return counts.sampled;
}

/* (After MakeDepthPipelines: depth_set_layout_, depth_load_vert_; PS2HOST_GPU_NO_CONVERT leaves them out too.) */
void VulkanGsRenderer::MakeZConvertPipelines() {
    if (!depth_set_layout_ || !depth_load_vert_) return;
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = sizeof spirv_zconvert_comp;
    ci.pCode = spirv_zconvert_comp;
    if (vkCreateShaderModule(g_.device, &ci, nullptr, &zconvert_) != VK_SUCCESS) return;
    ci.codeSize = sizeof spirv_zload_frag;
    ci.pCode = spirv_zload_frag;
    if (vkCreateShaderModule(g_.device, &ci, nullptr, &zload_frag_) != VK_SUCCESS) return;
    // Z -> colour: compute, the target as storage, the depth buffer sampled.
    {
        const VkDescriptorSetLayout layouts[2] = {image_set_layout_, depth_set_layout_};
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 11 * sizeof(std::uint32_t)};
        VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        lci.setLayoutCount = 2;
        lci.pSetLayouts = layouts;
        lci.pushConstantRangeCount = 1;
        lci.pPushConstantRanges = &push;
        if (vkCreatePipelineLayout(g_.device, &lci, nullptr, &zconvert_layout_) != VK_SUCCESS) return;
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = zconvert_;
        cpi.stage.pName = "main";
        cpi.layout = zconvert_layout_;
        if (vkCreateComputePipelines(g_.device, cache_, 1, &cpi, nullptr, &zconvert_pipeline_) != VK_SUCCESS) {
            zconvert_pipeline_ = VK_NULL_HANDLE;
            return;
        }
    }
    // Colour -> Z: drawn (a depth image is no storage image), every pixel's depth written (ALWAYS), the
    // stencil as it was; the target sampled as the draws' texture set.
    const VkPushConstantRange push{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 11 * sizeof(std::uint32_t)};
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci.setLayoutCount = 1;
    lci.pSetLayouts = &set_layout_;
    lci.pushConstantRangeCount = 1;
    lci.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(g_.device, &lci, nullptr, &zload_layout_) != VK_SUCCESS) return;
    VkPipelineShaderStageCreateInfo stages[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                                 {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = depth_load_vert_;
    stages[0].pName = "main";
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = zload_frag_;
    stages[1].pName = "main";
    VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = VK_TRUE;
    depth.depthWriteEnable = VK_TRUE;
    depth.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    VkPipelineColorBlendStateCreateInfo blending{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = dynamic_states;
    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.depthAttachmentFormat = DepthFormat();
    rendering.stencilAttachmentFormat = StencilFormat();
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pci.pNext = &rendering;
    pci.stageCount = 2;
    pci.pStages = stages;
    pci.pVertexInputState = &input;
    pci.pInputAssemblyState = &assembly;
    pci.pViewportState = &viewport;
    pci.pRasterizationState = &raster;
    pci.pMultisampleState = &multisample;
    pci.pColorBlendState = &blending;
    pci.pDepthStencilState = &depth;
    pci.pDynamicState = &dynamic;
    pci.layout = zload_layout_;
    if (vkCreateGraphicsPipelines(g_.device, cache_, 1, &pci, nullptr, &zload_pipeline_) != VK_SUCCESS)
        zload_pipeline_ = VK_NULL_HANDLE;
    // PointwiseDepth: zop.frag the same way, its depth before sampled from a copy (the depth set).
    ci.codeSize = sizeof spirv_zop_frag;
    ci.pCode = spirv_zop_frag;
    if (vkCreateShaderModule(g_.device, &ci, nullptr, &zop_frag_) != VK_SUCCESS) return;
    const VkPushConstantRange zop_push{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 8 * sizeof(std::uint32_t)};
    VkPipelineLayoutCreateInfo zli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    zli.setLayoutCount = 1;
    zli.pSetLayouts = &depth_set_layout_;
    zli.pushConstantRangeCount = 1;
    zli.pPushConstantRanges = &zop_push;
    if (vkCreatePipelineLayout(g_.device, &zli, nullptr, &zop_layout_) != VK_SUCCESS) return;
    stages[1].module = zop_frag_;
    pci.layout = zop_layout_;
    if (vkCreateGraphicsPipelines(g_.device, cache_, 1, &pci, nullptr, &zop_pipeline_) != VK_SUCCESS)
        zop_pipeline_ = VK_NULL_HANDLE;
    // ...and from a table (zop.frag's ZOP_TABLE, set 1 the table), the table made by zop_table.comp (set 0).
    ci.codeSize = sizeof spirv_zop_frag_table;
    ci.pCode = spirv_zop_frag_table;
    if (vkCreateShaderModule(g_.device, &ci, nullptr, &zop_frag_table_) != VK_SUCCESS) return;
    const VkDescriptorSetLayout table_sets[2] = {depth_set_layout_, image_set_layout_};
    zli.setLayoutCount = 2;
    zli.pSetLayouts = table_sets;
    if (vkCreatePipelineLayout(g_.device, &zli, nullptr, &zop_table_layout_) != VK_SUCCESS) return;
    stages[1].module = zop_frag_table_;
    pci.layout = zop_table_layout_;
    if (vkCreateGraphicsPipelines(g_.device, cache_, 1, &pci, nullptr, &zop_table_pipeline_) != VK_SUCCESS)
        zop_table_pipeline_ = VK_NULL_HANDLE;
    ci.codeSize = sizeof spirv_zop_table_comp;
    ci.pCode = spirv_zop_table_comp;
    if (vkCreateShaderModule(g_.device, &ci, nullptr, &zop_table_comp_) != VK_SUCCESS) return;
    const VkPushConstantRange table_push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8 * sizeof(std::uint32_t)};
    VkPipelineLayoutCreateInfo tli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    tli.setLayoutCount = 1;
    tli.pSetLayouts = &image_set_layout_;
    tli.pushConstantRangeCount = 1;
    tli.pPushConstantRanges = &table_push;
    if (vkCreatePipelineLayout(g_.device, &tli, nullptr, &zop_table_comp_layout_) != VK_SUCCESS) return;
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT,
                 zop_table_comp_, "main", nullptr};
    cpi.layout = zop_table_comp_layout_;
    if (vkCreateComputePipelines(g_.device, cache_, 1, &cpi, nullptr, &zop_table_comp_pipeline_) != VK_SUCCESS)
        zop_table_comp_pipeline_ = VK_NULL_HANDLE;
}

std::uint32_t ConvertTag(std::uint32_t way, std::uint32_t from_psm, std::uint32_t to_psm, std::uint32_t from_fbw,
                         std::uint32_t to_fbw, std::uint32_t rows);

void VulkanGsRenderer::PointwiseDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height,
                                      std::uint32_t first_row, std::uint32_t rows, std::uint32_t ops,
                                      std::uint32_t cs) {
    // (Each way it is not made said, the first 20 - the bridge has left the batch's draws out by then.)
    static int complaints = 0;
    const auto not_made = [&](const char* why) {
        if (complaints++ < 20)
            std::fprintf(stderr, "[ps2gpu] PointwiseDepth NOT made (%s): Z %X %ux%u rows %u+%u; depth images:%s\n",
                         why, unsigned(zbp), unsigned(width), unsigned(height), unsigned(first_row), unsigned(rows),
                         [&] {
                             std::string s;
                             for (const auto& [key, image] : depths_)
                                 s += " " + std::to_string(std::get<0>(key)) + "/" + std::to_string(std::get<1>(key)) +
                                      "x" + std::to_string(std::get<2>(key));
                             return s;
                         }().c_str());
    };
    static const bool log = std::getenv("PS2HOST_GPU_LOG") != nullptr;
    static int said = 0;
    if (log && said++ < 20)
        std::fprintf(stderr, "[ps2gpu] PointwiseDepth: Z %X %ux%u rows %u+%u ops %X cs %06X\n", unsigned(zbp),
                     unsigned(width), unsigned(height), unsigned(first_row), unsigned(rows), unsigned(ops),
                     unsigned(cs));
    auto z = depths_.find(Key{zbp, width, height});
    if (!zop_pipeline_ || WhatIfD32()) return not_made("no pipeline");
    if (z == depths_.end()) return not_made("no such depth image");
    Image& d = z->second;
    if (first_row >= d.height) return not_made("rows past the image");
    rows = std::min(rows, d.height - first_row);
    Flush();
    // The copy its pass samples: one for each depth image (by its key), kept - none destroyed while work may use it.
    Image& copy = zop_copies_[Key{zbp, width, height}];
    if (copy.image && (copy.pw() != d.pw() || copy.ph() != d.ph())) return not_made("copy of another size");
    // (Made as a depth buffer is - DepthFor's usage: with the whole image changed, the two trade places.)
    if (!copy.image &&
        !MakeImage(copy, d.width, d.height,
                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                   DepthFormat(), d.scale))
        return not_made("no copy image");
    if (copy.pw() != d.pw() || copy.ph() != d.ph()) return not_made("copy made at another size");
    const std::uint32_t y0 = d.EdgeY(first_row), y1 = d.EdgeY(std::min(first_row + rows, d.height));
    /* The whole image changed (God of War II's: rows 0-512 of 512): no copy - the pass draws into the other image
       from this one, and the two trade places (depths_' entry the one drawn, the copy the one before). Its 0.64 ms
       a picture at 5x was a third of PointwiseDepth's cost (P1's profile, 12-04). The stencil not carried over: a
       destination alpha test sets it up afresh (DateSetup clears it). PS2HOST_GPU_ZOP_PINGPONG=0: the copy always. */
    static const bool pingpong_on = [] {
        const char* e = std::getenv("PS2HOST_GPU_ZOP_PINGPONG");
        return !(e && *e == '0');
    }();
    const bool pingpong = pingpong_on && y0 == 0 && y1 >= d.ph() && (copy.usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    Image& read = pingpong ? d : copy;       // sampled
    Image& drawn = pingpong ? copy : d;     // the attachment
    const VkDescriptorSet set = DepthSampledSet(read);
    if (!set) return not_made("no descriptor set");
    // zop.frag's: the blend, the source, the depth buffer's base, FBW (ops bits 16-21: the bridge's; else its width's
    // pages), size and scale - each image pixel the depth the round trip through its CT24 view would give it.
    const std::uint32_t fbw = (ops >> 16) & 63u ? (ops >> 16) & 63u : std::max(1u, (width + 63) / 64);
    const std::uint32_t params[8] = {ops & 0xFFFFu, cs, zbp * 32, fbw, d.width, d.height, d.scale.x, d.scale.y};
    // The mapping's table for this depth buffer (made at its first trip, kept).
    static const bool table_on = [] {
        const char* e = std::getenv("PS2HOST_GPU_ZOP_TABLE");
        return !(e && *e == '0');
    }();
    Image* table = nullptr;
    if (table_on && zop_table_pipeline_ && zop_table_comp_pipeline_) {
        Image& made = zop_tables_[Key{zbp << 6 | (fbw & 63u), d.width << 16 | d.height,
                                      (d.scale.x & 0xFFFFu) << 16 | (d.scale.y & 0xFFFFu)}];
        if (!made.image) MakeImage(made, d.width, d.height, VK_IMAGE_USAGE_STORAGE_BIT, VK_FORMAT_R32_UINT, d.scale);
        if (made.image && made.pw() == d.pw() && made.ph() == d.ph() && StorageSet(made)) table = &made;
    }
    g_.Record([&](VkCommandBuffer cmd) {
        drawn_ = DrawState{};
        // (A table not filled yet - never in GENERAL: filled now.)
        if (table && table->layout != VK_IMAGE_LAYOUT_GENERAL) {
            Transition(cmd, *table, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            const VkDescriptorSet table_set = StorageSet(*table);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, zop_table_comp_pipeline_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, zop_table_comp_layout_, 0, 1, &table_set, 0,
                                    nullptr);
            vkCmdPushConstants(cmd, zop_table_comp_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof params, params);
            vkCmdDispatch(cmd, (table->pw() + 7) / 8, (table->ph() + 7) / 8, 1);
            ++g_dispatches;
        }
        MemoryBarrier(cmd);         // (the table's writes too, visible to the pass)
        if (!pingpong) {
            Transition(cmd, d, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT);
            Transition(cmd, copy, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT);
            VkImageCopy region{};
            region.srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
            region.dstSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
            region.srcOffset = {0, std::int32_t(y0), 0};
            region.dstOffset = {0, std::int32_t(y0), 0};
            region.extent = {d.pw(), y1 - std::min(y0, y1), 1};
            vkCmdCopyImage(cmd, d.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, copy.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            // (The profile's conversions, way 3: the copy Z24 -> Z24, then the pass Z24 -> CT24 -> Z24 as 0x31 -> 0x01.)
            g_.MarkTagged(cmd, kProfConvert, ConvertTag(3, 0x31, 0x31, fbw, fbw, rows));
        }
        Transition(cmd, read, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT,
                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        Transition(cmd, drawn, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                   VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                   VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
        VkRenderingAttachmentInfo za{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        za.imageView = drawn.view;
        za.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        // (Ping-pong: every pixel drawn - zop.frag writes each one's depth, changed or as it was.)
        za.loadOp = pingpong ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_LOAD;
        za.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {d.pw(), d.ph()}};
        ri.layerCount = 1;
        ri.pDepthAttachment = &za;
        ri.pStencilAttachment = &za;
        vkCmdBeginRendering(cmd, &ri);
        const VkPipelineLayout zop_layout = table ? zop_table_layout_ : zop_layout_;
        const VkDescriptorSet sets[2] = {set, table ? StorageSet(*table) : VK_NULL_HANDLE};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, table ? zop_table_pipeline_ : zop_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, zop_layout, 0, table ? 2 : 1, sets, 0, nullptr);
        vkCmdPushConstants(cmd, zop_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof params, params);
        const VkViewport vp{0, 0, float(d.pw()), float(d.ph()), 0, 1};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        const VkRect2D sc{{0, std::int32_t(y0)}, {d.pw(), y1 - std::min(y0, y1)}};
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
        g_.MarkTagged(cmd, kProfConvert, ConvertTag(3, 0x31, 0x01, fbw, fbw, rows));
        MemoryBarrier(cmd);
    });
    // Ping-pong: the image drawn is the depth buffer now (its views and sets with it), the one before the copy.
    if (pingpong) std::swap(d, copy);
    return;
}

bool VulkanGsRenderer::MakeDepthPipelines() {
    auto module = [&](const std::uint32_t* code, std::size_t bytes) {
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = bytes;
        ci.pCode = code;
        VkShaderModule m = VK_NULL_HANDLE;
        vkCreateShaderModule(g_.device, &ci, nullptr, &m);
        return m;
    };
    swizzle_depth_ = module(spirv_swizzle_depth_comp, sizeof spirv_swizzle_depth_comp);
    depth_load_vert_ = module(spirv_date_vert, sizeof spirv_date_vert);
    depth_load_frag_ = module(spirv_depth_load_frag, sizeof spirv_depth_load_frag);
    if (!swizzle_depth_ || !depth_load_vert_ || !depth_load_frag_) return false;
    // To memory: the swizzle with the depth buffer sampled as set 1 (and zop.frag's, PointwiseDepth).
    VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                                         VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = 1;
    dli.pBindings = &binding;
    if (vkCreateDescriptorSetLayout(g_.device, &dli, nullptr, &depth_set_layout_) != VK_SUCCESS) return false;
    const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   std::uint32_t(std::max(sizeof(SwizzleParams), sizeof(DecodeParams)))};
    const VkDescriptorSetLayout layouts[2] = {swizzle_set_layout_, depth_set_layout_};
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci.setLayoutCount = 2;
    lci.pSetLayouts = layouts;
    lci.pushConstantRangeCount = 1;
    lci.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(g_.device, &lci, nullptr, &swizzle_depth_layout_) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = swizzle_depth_;
    cpi.stage.pName = "main";
    cpi.layout = swizzle_depth_layout_;
    if (vkCreateComputePipelines(g_.device, cache_, 1, &cpi, nullptr, &swizzle_depth_pipeline_) !=
        VK_SUCCESS)
        return false;
    // Back: drawn, Z from memory as the depth, every pixel (ALWAYS) - the
    // stencil as it was.
    const VkPushConstantRange fragment_push{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(SwizzleParams)};
    VkPipelineLayoutCreateInfo fli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    fli.setLayoutCount = 1;
    fli.pSetLayouts = &swizzle_set_layout_;
    fli.pushConstantRangeCount = 1;
    fli.pPushConstantRanges = &fragment_push;
    if (vkCreatePipelineLayout(g_.device, &fli, nullptr, &depth_load_layout_) != VK_SUCCESS) return false;
    VkPipelineShaderStageCreateInfo stages[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                                 {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = depth_load_vert_;
    stages[0].pName = "main";
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = depth_load_frag_;
    stages[1].pName = "main";
    VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = VK_TRUE;
    depth.depthWriteEnable = VK_TRUE;
    depth.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    VkPipelineColorBlendStateCreateInfo blending{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = dynamic_states;
    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.depthAttachmentFormat = DepthFormat();
    rendering.stencilAttachmentFormat = StencilFormat();
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pci.pNext = &rendering;
    pci.stageCount = 2;
    pci.pStages = stages;
    pci.pVertexInputState = &input;
    pci.pInputAssemblyState = &assembly;
    pci.pViewportState = &viewport;
    pci.pRasterizationState = &raster;
    pci.pMultisampleState = &multisample;
    pci.pColorBlendState = &blending;
    pci.pDepthStencilState = &depth;
    pci.pDynamicState = &dynamic;
    pci.layout = depth_load_layout_;
    return vkCreateGraphicsPipelines(g_.device, cache_, 1, &pci, nullptr, &depth_load_pipeline_) ==
           VK_SUCCESS;
}

VkDescriptorSet VulkanGsRenderer::DepthSampledSet(Image& image) {
    if (image.depth_sampled) return image.depth_sampled;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool_;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &depth_set_layout_;
    if (vkAllocateDescriptorSets(g_.device, &ai, &image.depth_sampled) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkDescriptorImageInfo info{samplers_[3], image.depth_view,
                               VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = image.depth_sampled;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &info;
    vkUpdateDescriptorSets(g_.device, 1, &write, 0, nullptr);
    return image.depth_sampled;
}

void VulkanGsRenderer::DepthOut(VkCommandBuffer cmd, const SwizzleParams& params, Image& d) {
    drawn_ = DrawState{};
    Transition(cmd, d, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT,
               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    const VkDescriptorSet sets[2] = {swizzle_set_, DepthSampledSet(d)};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, swizzle_depth_pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, swizzle_depth_layout_, 0, 2, sets, 0, nullptr);
    vkCmdPushConstants(cmd, swizzle_depth_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof params, &params);
    ++g_dispatches;
    vkCmdDispatch(cmd, (params.cols - params.col0 + 7) / 8, (params.rows + 7) / 8, 1);
    g_.Mark(cmd, kProfDepthOut);
}

void VulkanGsRenderer::DepthIn(VkCommandBuffer cmd, const SwizzleParams& params, Image& d) {
    drawn_ = DrawState{};
    Transition(cmd, d, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
               VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
               VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
    VkRenderingAttachmentInfo z{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    z.imageView = d.view;
    z.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    z.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    z.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {d.pw(), d.ph()}};
    ri.layerCount = 1;
    ri.pDepthAttachment = &z;
    ri.pStencilAttachment = WhatIfD32() ? nullptr : &z;
    vkCmdBeginRendering(cmd, &ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, depth_load_pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, depth_load_layout_, 0, 1, &swizzle_set_, 0,
                            nullptr);
    vkCmdPushConstants(cmd, depth_load_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof params, &params);
    const VkViewport vp{0, 0, float(d.pw()), float(d.ph()), 0, 1};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    const std::uint32_t y0 = d.EdgeY(std::min(params.row0, d.height));
    const std::uint32_t y1 = d.EdgeY(std::min(params.row0 + params.rows, d.height));
    const VkRect2D sc{{0, std::int32_t(y0)}, {d.EdgeX(std::min(params.cols, d.width)), y1 - std::min(y0, y1)}};
    vkCmdSetScissor(cmd, 0, 1, &sc);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);
    g_.Mark(cmd, kProfDepthIn);
}

VkDescriptorSet VulkanGsRenderer::StorageSet(Image& image) {
    if (image.storage) return image.storage;
    if (!(image.usage & VK_IMAGE_USAGE_STORAGE_BIT)) return VK_NULL_HANDLE;    // (WhatIfNoStorage's targets)
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = storage_pool_;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &image_set_layout_;
    if (vkAllocateDescriptorSets(g_.device, &ai, &image.storage) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkDescriptorImageInfo info{VK_NULL_HANDLE, image.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = image.storage;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    write.pImageInfo = &info;
    vkUpdateDescriptorSets(g_.device, 1, &write, 0, nullptr);
    return image.storage;
}

/* A texture's image as the decode's storage image (TextureFromMemory). */
VkDescriptorSet VulkanGsRenderer::TextureStorageSet(Image& image) {
    if (image.storage) return image.storage;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = texture_storage_pool_;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &image_set_layout_;
    if (vkAllocateDescriptorSets(g_.device, &ai, &image.storage) != VK_SUCCESS) return image.storage = VK_NULL_HANDLE;
    VkDescriptorImageInfo info{VK_NULL_HANDLE, image.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = image.storage;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    write.pImageInfo = &info;
    vkUpdateDescriptorSets(g_.device, 1, &write, 0, nullptr);
    return image.storage;
}

/* The swizzle on a colour target's image itself (GENERAL, as storage). */
void VulkanGsRenderer::SwizzleImage(VkCommandBuffer cmd, const SwizzleParams& params, Image& image) {
    if (!StorageSet(image)) return;     // (WhatIfNoStorage)
    drawn_ = DrawState{};
    Transition(cmd, image, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    const VkDescriptorSet sets[2] = {swizzle_set_, StorageSet(image)};
    VkPipeline pipeline = swizzle_image_pipeline_;
    // A whole factor, the same each way: its own pipeline (a fractional one: the general one).
    const std::uint32_t whole =
        params.scale == params.scale_y && params.scale % kScaleOne == 0 ? params.scale / kScaleOne : 0;
    if (params.depth == 0 && params.to_memory <= 1 && whole >= 1 && whole <= 4)
        for (std::uint32_t f = 0; f < 4; ++f)
            if (params.psm == kSpecialisedFormats[f] && swizzle_image_specialised_[f][params.to_memory][whole - 1])
                pipeline = swizzle_image_specialised_[f][params.to_memory][whole - 1];
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, swizzle_image_layout_, 0, 2, sets, 0, nullptr);
    vkCmdPushConstants(cmd, swizzle_image_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof params, &params);
    ++g_dispatches;
    vkCmdDispatch(cmd, (params.cols - params.col0 + 7) / 8, (params.rows + 7) / 8, 1);
    g_.Mark(cmd, params.to_memory ? kProfSwizzle : kProfFromMemory);
}

void VulkanGsRenderer::MemoryWrite(std::uint32_t begin, std::uint32_t end, const std::uint8_t* bytes) {
    if (end <= begin) return;
    Flush();
    const VkDeviceSize size = VkDeviceSize(end - begin) * 256;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    void* mapped = Staging(size, &buffer, &offset);
    if (!mapped) return;
    std::memcpy(mapped, bytes, std::size_t(size));
    g_.Record([&](VkCommandBuffer cmd) {
        MemoryBarrier(cmd);
        const VkBufferCopy copy{offset, VkDeviceSize(begin) * 256, size};
        vkCmdCopyBuffer(cmd, buffer, gsmem_, 1, &copy);
        g_.Mark(cmd, kProfMemory);
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::MemoryPatch(const std::uint32_t* words, std::size_t count) {
    if (!count || !patch_pipeline_) return;
    Flush();
    g_.Record([&](VkCommandBuffer cmd) {
        MemoryBarrier(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, patch_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, patch_layout_, 0, 1, &swizzle_set_, 0, nullptr);
        for (std::size_t i = 0; i < count; i += 8) {
            std::uint32_t push[32] = {};
            for (std::size_t k = 0; k < 8 && i + k < count; ++k) {
                push[4 * k + 0] = words[3 * (i + k) + 0];
                push[4 * k + 1] = words[3 * (i + k) + 1];
                push[4 * k + 2] = words[3 * (i + k) + 2];
            }
            vkCmdPushConstants(cmd, patch_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, push);
            ++g_dispatches;
            vkCmdDispatch(cmd, 1, 1, 1);
        }
        g_.Mark(cmd, kProfMemory);
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::MemoryRead(std::uint32_t begin, std::uint32_t end, std::uint8_t* bytes) {
    if (end <= begin) return;
    Flush();
    const VkDeviceSize size = VkDeviceSize(end - begin) * 256;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    if (!Buffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &buffer, &memory, &mapped)) return;
    g_.Run([&](VkCommandBuffer cmd) {
        MemoryBarrier(cmd);
        const VkBufferCopy copy{VkDeviceSize(begin) * 256, 0, size};
        vkCmdCopyBuffer(cmd, gsmem_, buffer, 1, &copy);
        g_.Mark(cmd, kProfMemory);
        MemoryBarrier(cmd);
    }, "a memory read-back");
    std::memcpy(bytes, mapped, std::size_t(size));
    vkUnmapMemory(g_.device, memory);
    vkDestroyBuffer(g_.device, buffer, nullptr);
    vkFreeMemory(g_.device, memory, nullptr);
}

/* PS2HOST_GPU_CLUT_CHECK (diagnosis, 2026-11-26): the GPU's CLUT as the next texture decode on the GPU would read
   it - rows ClutRows left pending uploaded first, as such a decode does. */
bool VulkanGsRenderer::ReadClut(std::uint32_t* entries) {
    Flush();
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    if (!Buffer(1024, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &buffer, &memory, &mapped)) return false;
    g_.Run([&](VkCommandBuffer cmd) {
        UploadPendingClut(cmd);
        MemoryBarrier(cmd);
        const VkBufferCopy copy{0, 0, 1024};
        vkCmdCopyBuffer(cmd, clut_, buffer, 1, &copy);
        g_.Mark(cmd, kProfMemory);
        MemoryBarrier(cmd);
    }, "a CLUT read-back");
    std::memcpy(entries, mapped, 1024);
    vkUnmapMemory(g_.device, memory);
    vkDestroyBuffer(g_.device, buffer, nullptr);
    vkFreeMemory(g_.device, memory, nullptr);
    return true;
}

bool VulkanGsRenderer::TargetToMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t cols,
                                      std::uint32_t rows, std::uint32_t first_row, std::uint32_t first_col) {
    // The batch pending first: a target it draws into for the first time is
    // made as it goes (and the answer is the same however far behind a
    // threaded caller's queue is - MakeThreadedGsRenderer).
    Flush();
    auto found = targets_.find(Key{fbp, fbw, psm});
    if (found == targets_.end()) return false;
    Image& t = found->second;
    cols = std::min(cols, t.width);
    rows = std::min(rows, t.height);
    if (first_row >= rows) return true;
    rows -= first_row;
    if (first_col >= cols) return true;
    g_.Record([&](VkCommandBuffer cmd) {
        SwizzleParams params = Swizzle(fbp * 32, fbw, psm, cols, rows, t.pw(), 1, 0, first_row, t.scale);
        params.col0 = first_col;
        SwizzleImage(cmd, params, t);
        MemoryBarrier(cmd);
    });
    return true;
}

void VulkanGsRenderer::TargetFromMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm,
                                        std::uint32_t width, std::uint32_t height) {
    Flush();
    GsDrawState state;
    state.fbp = fbp;
    state.fbw = fbw;
    state.psm = psm;
    state.width = width;
    state.height = height;
    const bool existed = targets_.count(Key{fbp, fbw, psm}) != 0;
    Image* t = TargetFor(state);
    SwizzleParams params = Swizzle(fbp * 32, fbw, psm, t->width, t->height, t->pw(), 0, 0, 0, t->scale);
    params.keep_colour = existed && keep_colour_ && t->scale.Upscaled();
    g_.Record([&](VkCommandBuffer cmd) {
        MemoryBarrier(cmd);
        SwizzleImage(cmd, params, *t);
        MemoryBarrier(cmd);
    });
}

bool VulkanGsRenderer::DepthToMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                                     std::uint32_t zpsm, std::uint32_t cols, std::uint32_t rows,
                                     std::uint32_t first_row, std::uint32_t first_col) {
    Flush();                        // (as TargetToMemory)
    auto found = depths_.find(Key{zbp, width, height});
    if (found == depths_.end()) return false;
    Image& d = found->second;
    cols = std::min(cols, d.width);
    rows = std::min(rows, d.height);
    if (first_row >= rows) return true;
    rows -= first_row;
    if (first_col >= cols) return true;
    g_.Record([&](VkCommandBuffer cmd) {
        SwizzleParams params = Swizzle(zbp * 32, fbw, zpsm, cols, rows, d.pw(), 1, 1, first_row, d.scale);
        params.col0 = first_col;
        DepthOut(cmd, params, d);
        MemoryBarrier(cmd);
    });
    return true;
}

void VulkanGsRenderer::ChannelShuffle(const GsShuffle& s) {
    if (shuffle_pending_) {
        const GsShuffle& p = shuffle_wait_;
        const bool alike = s.fbp == p.fbp && s.fbw == p.fbw && s.view_fbp == p.view_fbp &&
                           s.view_psm == p.view_psm && s.y0 == p.y0 &&
                           s.y1 == p.y1 && s.du == p.du && s.dv == p.dv && s.tbp == p.tbp && s.tbw == p.tbw &&
                           s.tex_psm == p.tex_psm && s.zbp == p.zbp && s.zwidth == p.zwidth &&
                           s.zheight == p.zheight && s.write16 == p.write16 && s.ta0 == p.ta0 && s.ta1 == p.ta1 &&
                           s.aem == p.aem && s.fba == p.fba && s.src_kind == p.src_kind && s.img_fbp == p.img_fbp &&
                           s.img_fbw == p.img_fbw && s.img_psm == p.img_psm && s.img_width == p.img_width &&
                           s.img_height == p.img_height && s.dst16 == p.dst16;
        const std::int32_t run = shuffle_wait_.x1 - shuffle_wait_.x0;
        const std::int32_t at = shuffle_wait_.x0 + shuffle_count_ * shuffle_period_;
        if (alike && s.x1 - s.x0 == run &&
            (shuffle_count_ == 1 ? s.x0 >= shuffle_wait_.x0 + run : s.x0 == at)) {
            if (shuffle_count_ == 1) shuffle_period_ = s.x0 - shuffle_wait_.x0;
            ++shuffle_count_;
            return;
        }
        // Another shuffle: the one waiting queued behind those before it, recorded together (RecordShuffle - any
        // draw or other work records them first), so that a chain of them can be done as fewer (FuseShuffles).
        QueueWaitingShuffle();
    } else {
        Flush();                    // (the draws before it first)
    }
    shuffle_wait_ = s;
    shuffle_period_ = s.x1 - s.x0;
    shuffle_count_ = 1;
    shuffle_pending_ = true;
}

/* PS2HOST_GPU_WHATIF=noshuffle / noconvert (diagnosis only - WRONG pictures): no channel shuffles / no conversion
   between depth and colour images (neither from memory) - what each costs at most, beyond the profile's share. */
int WhatIfPasses() {
    static const int which = [] {
        const char* w = std::getenv("PS2HOST_GPU_WHATIF");
        // (noz16 / no16, P1 2026-12-11: only the Z16 shuffles from the depth buffer, or only the 16-bit ones.)
        return !w ? 0 : std::string(w) == "noshuffle" ? 1 : std::string(w) == "noconvert" ? 2
                      : std::string(w) == "noz16" ? 3 : std::string(w) == "no16" ? 4 : 0;
    }();
    return which;
}

void VulkanGsRenderer::QueueWaitingShuffle() {
    if (!shuffle_pending_) return;
    shuffle_pending_ = false;
    QueuedShuffle q;
    q.s = shuffle_wait_;
    q.run = q.s.x1 - q.s.x0;
    q.period = shuffle_period_;
    q.s.x1 = q.s.x0 + (shuffle_count_ - 1) * q.period + q.run;
    shuffle_queue_.push_back(q);
}

namespace {

// The columns a queued shuffle covers in its 16-bit view, as one range (its runs within it).
bool SameRows(const GsShuffle& a, const GsShuffle& b) { return a.y0 == b.y0 && a.y1 == b.y1 && a.dv == 0 && b.dv == 0; }
bool SameTexa(const GsShuffle& a, const GsShuffle& b) {
    return a.write16 == b.write16 && a.ta0 == b.ta0 && a.ta1 == b.ta1 && a.aem == b.aem && a.fba == b.fba;
}
// TEXA that gives back each 16-bit texel as it is (Written: the alpha bit the texel's own).
bool TexaKeeps(const GsShuffle& s) { return !s.aem && !s.fba && s.ta0 < 0x80 && s.ta1 >= 0x80; }

}  // namespace

/* A chain of 16-bit shuffles done as fewer (PS2HOST_GPU_SHUFFLE_FUSE=0: each as it came). God of War II's
   comb (P1's log, 12-04): 8 triplets a picture, each a) a 16-bit scratch image's odd 8-column groups <- the picture's
   view's even ones of a 64-column block, b) the block's even groups <- its odd ones (in place: each 16-bit pixel's
   texel the other half of its own 32-bit word), c) the block's odd groups <- the scratch's - the high bytes of each
   word's two halves swapped through the scratch, 24 passes. Here: b and c one pass that swaps each word's halves
   (shuffle16.comp's flags 1024) - c's texel, through a, is b's pixel's other half, and the TEXA gives the texel back as
   it is; a left out where the next shuffle is an a over the same scratch pixels (its writes read by c alone, done
   without them); the last a moved before the swaps when it reads none of their columns; the swaps of consecutive
   blocks one pass. */
void VulkanGsRenderer::FuseShuffles(std::vector<QueuedShuffle>& list) {
    // (On by default since 12-04 with SRC_SCALE - his OK, the 5x reference rgb2 made with both; upscaled, the old
    // unfused pictures read each image at the other's scale and lost God of War II's shadows.)
    static const bool off = [] {
        const char* e = std::getenv("PS2HOST_GPU_SHUFFLE_FUSE");
        return e && *e == '0';
    }();
    // PS2HOST_GPU_SHUFFLE_FUSE_LOG=1: a scratch write (an a) not fused - why, the first 20 times.
    static const bool fuse_log = [] {
        const char* e = std::getenv("PS2HOST_GPU_SHUFFLE_FUSE_LOG");
        return e && *e == '1';
    }();
    if (off || (list.size() < 3 && !fuse_log)) return;
    auto triplet = [](const QueuedShuffle& qa, const QueuedShuffle& qb, const QueuedShuffle& qc) {
        const GsShuffle &a = qa.s, &b = qb.s, &c = qc.s;
        // b: in place on a 32-bit target's 16-bit view (texture = the view; the bridge checked each texel is in its
        // pixel's own word).
        const bool b_ok = b.src_kind == 1 && !b.dst16 && b.img_fbp == b.fbp && b.img_fbw == b.fbw &&
                          b.tbp == b.view_fbp * 32 && b.tbw == b.fbw && b.tex_psm == b.view_psm && b.du != 0;
        // c: into the same view, its odd groups b's pixels' partners, from a 16-bit image (the scratch).
        const bool c_ok = c.src_kind == 2 && !c.dst16 && c.fbp == b.fbp && c.fbw == b.fbw &&
                          c.view_fbp == b.view_fbp && c.view_psm == b.view_psm && qc.run == qb.run &&
                          qc.period == qb.period && c.x0 == b.x0 + b.du && c.x1 == b.x1 + b.du;
        // a: the scratch itself, from the same view, its pixels those c reads - each c texel a's from b's pixel.
        const bool a_ok = a.src_kind == 1 && a.dst16 && a.view_fbp == a.fbp && a.img_fbp == b.fbp &&
                          a.img_fbw == b.fbw && a.tbp == b.tbp && a.tbw == b.tbw && a.tex_psm == b.tex_psm &&
                          c.img_fbp == a.fbp && c.img_fbw == a.fbw && c.img_psm == a.view_psm &&
                          c.tbp == a.fbp * 32 && c.tbw == a.fbw && c.tex_psm == a.view_psm && qa.run == qc.run &&
                          qa.period == qc.period && a.x0 == c.x0 + c.du && a.x1 == c.x1 + c.du &&
                          c.du + a.du == -b.du;
        const bool rest = SameRows(a, b) && SameRows(b, c) && SameTexa(a, b) && SameTexa(b, c) && TexaKeeps(a) &&
                          TexaKeeps(c);
        // (0: a triplet; else the checks that failed - bit 0 a, 1 b, 2 c, 3 rows / TEXA.)
        return (a_ok ? 0 : 1) | (b_ok ? 0 : 2) | (c_ok ? 0 : 4) | (rest ? 0 : 8);
    };
    static int fuse_logged = 0;
    auto same_scratch = [](const QueuedShuffle& qa, const QueuedShuffle& qn) {
        const GsShuffle &a = qa.s, &n = qn.s;
        return n.dst16 && n.fbp == a.fbp && n.fbw == a.fbw && n.view_fbp == a.view_fbp && n.view_psm == a.view_psm &&
               n.x0 == a.x0 && n.x1 == a.x1 && n.y0 == a.y0 && n.y1 == a.y1 && qn.run == qa.run &&
               qn.period == qa.period && n.write16 == a.write16;
    };
    std::vector<QueuedShuffle> out;
    std::size_t fused = 0;
    for (std::size_t i = 0; i < list.size();) {
        int why = i + 2 < list.size() ? triplet(list[i], list[i + 1], list[i + 2]) : 16;
        // The first item a scratch write whose first sprites were recorded just before (RecordShuffle's
        // last_recorded_, nothing drawn or dispatched since): matched with them - the scratch holds what they wrote.
        QueuedShuffle joined = list[i];
        if (why != 0 && why != 16 && i == 0 && last_recorded_work_ == g_draws + g_dispatches) {
            const QueuedShuffle& p = last_recorded_;
            const QueuedShuffle& a = list[0];
            const std::int32_t period = a.period;
            const bool before = p.s.dst16 && a.s.dst16 && p.s.fbp == a.s.fbp && p.s.fbw == a.s.fbw &&
                                p.s.view_fbp == a.s.view_fbp && p.s.view_psm == a.s.view_psm && p.s.du == a.s.du &&
                                p.s.tbp == a.s.tbp && p.s.tbw == a.s.tbw && p.s.tex_psm == a.s.tex_psm &&
                                p.s.src_kind == a.s.src_kind && p.s.img_fbp == a.s.img_fbp &&
                                p.s.img_fbw == a.s.img_fbw && SameRows(p.s, a.s) && SameTexa(p.s, a.s) &&
                                p.run == a.run && period > 0 && p.s.x0 < a.s.x0 &&
                                (a.s.x0 - p.s.x0) % period == 0 && p.s.x1 == a.s.x0 - (period - a.run) &&
                                (p.period == period || p.s.x1 - p.s.x0 == p.run);
            if (before) {
                joined.s.x0 = p.s.x0;
                if (triplet(joined, list[1], list[2]) == 0) why = 0;
                else joined = list[i];
            }
        }
        if (why != 0 && fuse_log && fuse_logged < 20 && list[i].s.dst16 && list[i].s.src_kind == 1) {
            ++fuse_logged;
            const GsShuffle& a = list[i].s;
            const GsShuffle& p = last_recorded_.s;
            std::fprintf(stderr, "[ps2gpu] fuse: an a (into %X x %d-%d du %d) not fused: item %zu of %zu, why %d "
                         "(1 a, 2 b, 4 c, 8 rows/TEXA, 16 the list ends - recorded before its b and c came); the last "
                         "recorded: into %X x %d-%d du %d run %d period %d, draws + dispatches since %lld\n",
                         unsigned(a.fbp), a.x0, a.x1, a.du, i, list.size(), why, unsigned(p.fbp), p.x0, p.x1, p.du,
                         last_recorded_.run, last_recorded_.period,
                         (long long)(g_draws + g_dispatches - last_recorded_work_));
        }
        if (why == 0) {
            if (!(i + 3 < list.size() && same_scratch(joined, list[i + 3]))) out.push_back(list[i]);
            QueuedShuffle swap = list[i + 1];
            swap.swap = true;
            out.push_back(swap);
            ++fused;
            i += 3;
            continue;
        }
        out.push_back(list[i]);
        ++i;
    }
    if (!fused) return;
    g_shuffles_fused += fused;
    // The swaps of consecutive blocks one pass - a shuffle between two of them (the last a) moved before the first
    // when it writes another image and reads none of the columns the swaps so far cover.
    std::vector<QueuedShuffle> merged;
    for (std::size_t i = 0; i < out.size(); ++i) {
        QueuedShuffle q = out[i];
        if (q.swap && !merged.empty()) {
            // The swap being built: the last one in merged, or the one before a moved shuffle.
            std::size_t w = merged.size() - 1;
            if (!merged[w].swap && w > 0 && merged[w - 1].swap) --w;
            QueuedShuffle& m = merged[w];
            const GsShuffle &p = m.s, &s = q.s;
            const bool alike = m.swap && s.fbp == p.fbp && s.fbw == p.fbw && s.view_fbp == p.view_fbp &&
                               s.view_psm == p.view_psm && s.du == p.du && s.tbp == p.tbp && s.tbw == p.tbw &&
                               s.tex_psm == p.tex_psm && SameRows(s, p) && SameTexa(s, p) && q.run == m.run &&
                               q.period == m.period && s.x0 == p.x1 + (m.period - m.run) &&
                               (s.x0 - p.x0) % m.period == 0;
            bool movable = true;
            if (w != merged.size() - 1) {
                // The shuffle after the swap: another image written, none of the swaps' columns read.
                const GsShuffle& x = merged.back().s;
                // (The swaps' columns, their partners too; the columns the shuffle reads.)
                const std::int32_t lo = std::min(p.x0, p.x0 + p.du), hi = std::max(p.x1, p.x1 + p.du);
                const std::int32_t rlo = x.x0 + x.du, rhi = x.x1 + x.du;
                movable = x.dst16 && x.fbp != p.fbp && x.img_fbp == p.fbp && SameRows(x, p) &&
                          (rhi <= lo || rlo >= hi);
            }
            if (alike && movable) {
                m.s.x1 = s.x1;
                if (w != merged.size() - 1) std::swap(merged[w], merged[w + 1]);     // the moved one first
                continue;
            }
        }
        merged.push_back(q);
    }
    list.swap(merged);
}

void VulkanGsRenderer::RecordShuffle() {
    QueueWaitingShuffle();
    if (shuffle_queue_.empty()) return;
    std::vector<QueuedShuffle> list;
    list.swap(shuffle_queue_);
    const QueuedShuffle tail = list.back();
    FuseShuffles(list);
    for (const QueuedShuffle& q : list) RecordOneShuffle(q);
    last_recorded_ = tail;
    last_recorded_work_ = g_draws + g_dispatches;
}

void VulkanGsRenderer::RecordOneShuffle(const QueuedShuffle& q) {
    if (WhatIfPasses() == 1) return;
    GsShuffle s = q.s;
    const std::int32_t run = q.run, period = q.period;
    if (s.src_kind != 0) {
        if (WhatIfPasses() == 4) return;
        return RecordShuffle16(s, run, period, q.swap);
    }
    if (WhatIfPasses() == 3) return;
    // PS2HOST_GPU_LOG_Z16=<n> (P1 2026-12-11, shuffle-draw branch): the n-th Z16 shuffle and the 60 after it, one line
    // each - which halves and bits a game's shuffles write (FRAME's mask), their rectangles, run/period and offsets.
    {
        static const long log_from = [] {
            const char* e = std::getenv("PS2HOST_GPU_LOG_Z16");
            return e ? std::atol(e) : -1L;
        }();
        static long seen = 0;
        if (log_from >= 0 && seen >= log_from && seen < log_from + 60)
            std::fprintf(stderr, "[ps2gpu] z16 #%ld: into %X/%u view %X/%02X x %d-%d y %d-%d run %d period %d du %d "
                         "dv %d tex %X/%u/%02X z %X %ux%u write16 %04X ta %02X/%02X flags %s%s\n",
                         seen, unsigned(s.fbp), unsigned(s.fbw), unsigned(s.view_fbp), unsigned(s.view_psm),
                         int(s.x0), int(s.x1), int(s.y0), int(s.y1), int(run), int(period), int(s.du), int(s.dv),
                         unsigned(s.tbp), unsigned(s.tbw), unsigned(s.tex_psm), unsigned(s.zbp),
                         unsigned(s.zwidth), unsigned(s.zheight), unsigned(s.write16), unsigned(s.ta0),
                         unsigned(s.ta1), s.aem ? "AEM " : "", s.fba ? "FBA" : "");
        ++seen;
    }
    auto target = targets_.find(Key{s.fbp, s.fbw, 0x00});
    auto depth = depths_.find(Key{s.zbp, s.zwidth, s.zheight});
    if (!shuffle_pipeline_ || target == targets_.end() || depth == depths_.end()) return;
    Image& t = target->second;
    Image& d = depth->second;
    // The pixels to visit: the 32-bit pages the sprite's 16-bit pages are
    // (a page is 64 by 64 16-bit pixels, 64 by 32 32-bit ones, the same
    // memory) - its pixels lie among them; the view's rows into the target.
    const std::uint32_t down = s.view_fbp > s.fbp ? (s.view_fbp - s.fbp) / std::max(1u, s.fbw) * 32 : 0;
    const std::uint32_t px0 = std::uint32_t(std::max(s.x0, 0)) / 64, px1 = (std::uint32_t(std::max(s.x1, 0)) + 63) / 64;
    const std::uint32_t py0 = std::uint32_t(std::max(s.y0, 0)) / 64, py1 = (std::uint32_t(std::max(s.y1, 0)) + 63) / 64;
    const std::uint32_t rx0 = std::min(px0 * 64, t.width), rx1 = std::min(px1 * 64, t.width);
    const std::uint32_t ry0 = std::min(down + py0 * 32, t.height), ry1 = std::min(down + py1 * 32, t.height);
    if (rx1 <= rx0 || ry1 <= ry0) return;
    const ShuffleParams params{s.fbp * 32, s.fbw, s.view_psm, s.view_fbp * 32, rx0, ry0, rx1 - rx0, ry1 - ry0,
                               s.x0, s.y0, s.x1, s.y1, std::max(period, 1), run, s.du, s.dv, s.tbp, s.tbw, s.tex_psm,
                               s.zbp * 32, d.width, d.height, s.write16, s.ta0, s.ta1,
                               (s.aem ? 1u : 0u) | (s.fba ? 2u : 0u), t.scale.x, t.scale.y};
    g_.Record([&](VkCommandBuffer cmd) {
        drawn_ = DrawState{};
        // One after another on the same image (two sprites can write the two
        // halves of a pixel): what the one before wrote, first.
        if (t.layout == VK_IMAGE_LAYOUT_GENERAL && !WhatIfSync()) {
            ++g_barriers;
            ++g_barrier_by[kBarZ16];
            VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                 1, &b, 0, nullptr, 0, nullptr);
        }
        Transition(cmd, d, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        Transition(cmd, t, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        const VkDescriptorSet sets[2] = {StorageSet(t), DepthSampledSet(d)};
        if (!sets[0]) return;           // (WhatIfNoStorage)
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, shuffle_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, shuffle_layout_, 0, 2, sets, 0, nullptr);
        vkCmdPushConstants(cmd, shuffle_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof params, &params);
        ++g_dispatches;
        vkCmdDispatch(cmd, (t.EdgeX(rx1) - t.EdgeX(rx0) + 7) / 8, (t.EdgeY(ry1) - t.EdgeY(ry0) + 7) / 8, 1);
        g_.Mark(cmd, kProfShuffle);
        ++g_compute[0];
        g_compute_px[0] += std::uint64_t(t.EdgeX(rx1) - t.EdgeX(rx0)) * (t.EdgeY(ry1) - t.EdgeY(ry0));
    });
}

/* PS2HOST_GPU_SHUFFLE_MOVE (P1 2026-12-11, item C): a 16-bit shuffle from a 32-bit image's view into a 32-bit target
   that is a plain move - every target word it touches has the same half covered, filled from one half of the
   source's word at the SAME pixel, and those words a whole rectangle. shuffle16.comp's address arithmetic (Word32,
   Pixel16, Covered, Half16, Pixel32 and the source's bounds) run here once per shape over the pixels the dispatch
   would visit; the answer kept (the shapes repeat each frame). God of War II's comb: 7 of its 15 shuffles a frame
   (G into A and back over the whole picture), all moves (tools/m1/shuffle16_classify.py on a fight frame). */
namespace shufflemove {
inline std::uint32_t Bit(std::uint32_t v, std::uint32_t i) { return (v >> i) & 1u; }
inline std::uint32_t Word32(std::uint32_t bp, std::uint32_t bw, std::uint32_t x, std::uint32_t y) {
    const std::uint32_t bx = (x >> 3) & 7u, by = (y >> 3) & 3u;
    const std::uint32_t b = (bx & 1u) | ((bx & 2u) << 1) | ((bx & 4u) << 2) | ((by & 1u) << 1) | ((by & 2u) << 2);
    const std::uint32_t block = bp + 32u * ((y / 32u) * std::max(bw, 1u) + x / 64u) + b;
    const std::uint32_t column = (x & 1u) | ((x & 6u) << 1) | ((y & 1u) << 1) | ((y & 6u) << 3);
    return (block * 64u + column) & ((1u << 20) - 1u);
}
inline void Pixel32(std::uint32_t word, std::uint32_t bp, std::uint32_t bw, std::uint32_t* px, std::uint32_t* py) {
    const std::uint32_t rel = (word - bp * 64u) & ((1u << 20) - 1u);
    const std::uint32_t page = rel / 2048u, inside = rel % 2048u;
    const std::uint32_t b = inside / 64u, c = inside % 64u;
    const std::uint32_t bx = Bit(b, 0) | (Bit(b, 2) << 1) | (Bit(b, 4) << 2);
    const std::uint32_t by = Bit(b, 1) | (Bit(b, 3) << 1);
    const std::uint32_t x = Bit(c, 0) | (Bit(c, 2) << 1) | (Bit(c, 3) << 2);
    const std::uint32_t y = Bit(c, 1) | (Bit(c, 4) << 1) | (Bit(c, 5) << 2);
    const std::uint32_t w = std::max(bw, 1u), row = page / w;
    *px = (page - row * w) * 64u + bx * 8u + x;
    *py = row * 32u + by * 8u + y;
}
constexpr std::uint32_t kCT16S = 0x0Au, kZ16 = 0x32u, kZ16S = 0x3Au;
inline std::uint32_t Half16(std::uint32_t bp, std::uint32_t bw, std::uint32_t psm, std::uint32_t x, std::uint32_t y) {
    const std::uint32_t bx = (x >> 4) & 3u, by = (y >> 3) & 7u;
    const bool s = psm == kCT16S || psm == kZ16S;
    std::uint32_t b = ((bx & 1u) << 1) | (by & 1u);
    b |= s ? ((bx & 2u) << 3) | ((by & 2u) << 2) | (by & 4u) : ((bx & 2u) << 2) | ((by & 2u) << 1) | ((by & 4u) << 2);
    if (psm == kZ16 || psm == kZ16S) b ^= 24u;
    const std::uint32_t block = bp + 32u * ((y / 64u) * std::max(bw, 1u) + x / 64u) + b;
    const std::uint32_t column = ((x & 1u) << 1) | ((x & 6u) << 2) | ((x & 8u) >> 3) | ((y & 1u) << 2) | ((y & 6u) << 4);
    return (block * 128u + column) & ((1u << 21) - 1u);
}
inline void Pixel16(std::uint32_t half_word, std::uint32_t bp, std::uint32_t bw, std::uint32_t psm, std::uint32_t* px,
                    std::uint32_t* py) {
    const std::uint32_t rel = (half_word - bp * 128u) & ((1u << 21) - 1u);
    const std::uint32_t page = rel / 4096u, inside = rel % 4096u;
    const std::uint32_t b = inside / 128u, c = inside % 128u;
    std::uint32_t bx, by;
    if (psm == kCT16S) {
        by = Bit(b, 0) | (Bit(b, 3) << 1) | (Bit(b, 2) << 2);
        bx = Bit(b, 1) | (Bit(b, 4) << 1);
    } else {
        by = Bit(b, 0) | (Bit(b, 2) << 1) | (Bit(b, 4) << 2);
        bx = Bit(b, 1) | (Bit(b, 3) << 1);
    }
    const std::uint32_t x = Bit(c, 1) | (Bit(c, 3) << 1) | (Bit(c, 4) << 2) | (Bit(c, 0) << 3);
    const std::uint32_t y = Bit(c, 2) | (Bit(c, 5) << 1) | (Bit(c, 6) << 2);
    const std::uint32_t w = std::max(bw, 1u), row = page / w;
    *px = (page - row * w) * 64u + bx * 16u + x;
    *py = row * 64u + by * 8u + y;
}
struct Move {
    bool ok = false;
    std::uint32_t half = 0, source_half = 0;        // the target's half written, the source's read
    std::uint32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;   // the words' rectangle, GS pixels (ends exclusive)
    const char* why = "";                           // not a move: the first reason found, at (wx, wy)
    std::uint32_t wx = 0, wy = 0;
    // A depth source (src_kind 3): the texel's CT32-view pixel is the target pixel XOR (xor_x, xor_y) - God of War
    // II's Z16-over-Z24 view: x ^ 32, y ^ 16, the Z formats' block XOR 24 - the same for all (0 for src_kind 1).
    std::uint32_t xor_x = 0, xor_y = 0;
};
inline std::uint64_t g_misses = 0;                  // shapes worked out (cache misses)
// The shape's answer over the target's GS pixels [rx0, rx1) x [ry0, ry1) - the dispatch's, as shuffle16.comp's main
// (its 32-bit-target path, not a swap, not a 16-bit source or destination).
inline Move Of(const ps2gpu::GsShuffle& s, std::int32_t run, std::int32_t period, std::uint32_t rx0, std::uint32_t ry0,
               std::uint32_t rx1, std::uint32_t ry1) {
    using Key = std::array<std::uint32_t, 25>;
    static std::map<Key, Move> known;
    const Key key{s.fbp, s.fbw, s.view_fbp, s.view_psm, std::uint32_t(s.x0), std::uint32_t(s.y0), std::uint32_t(s.x1),
                  std::uint32_t(s.y1), std::uint32_t(s.du), std::uint32_t(s.dv), s.tbp, s.tbw, s.tex_psm, s.img_fbp,
                  s.img_fbw, s.img_psm, s.img_width, s.img_height, std::uint32_t(run), std::uint32_t(period), rx0,
                  ry0, rx1, ry1, s.src_kind};
    if (auto it = known.find(key); it != known.end()) return it->second;
    ++g_misses;
    Move m;
    bool fine = period > 0;
    if (!fine) m.why = "period 0";
    auto fail = [&](const char* why, std::uint32_t x, std::uint32_t y) {
        if (fine) m.why = why, m.wx = x, m.wy = y;
        fine = false;
    };
    int half = -1, source_half = -1;
    std::uint32_t lx = ~0u, ly = ~0u, hx = 0, hy = 0;
    std::uint64_t words = 0;
    for (std::uint32_t y = ry0; fine && y < ry1; ++y)
        for (std::uint32_t x = rx0; fine && x < rx1; ++x) {
            const std::uint32_t word = Word32(s.fbp * 32u, s.fbw, x, y);
            int covered_halves = 0;
            for (std::uint32_t h = 0; h < 2u; ++h) {
                std::uint32_t qx, qy;
                Pixel16(word * 2u + h, s.view_fbp * 32u, s.fbw, s.view_psm, &qx, &qy);
                const std::int32_t ix = std::int32_t(qx), iy = std::int32_t(qy);
                if (!(ix >= s.x0 && ix < s.x1 && iy >= s.y0 && iy < s.y1)) continue;
                if (std::int32_t(std::uint32_t(ix - s.x0) % std::uint32_t(period)) >= run) continue;
                const std::int32_t tx = ix + s.du, ty = iy + s.dv;
                if (tx < 0 || ty < 0) continue;
                const std::uint32_t texel_half = Half16(s.tbp, s.tbw, s.tex_psm, std::uint32_t(tx), std::uint32_t(ty));
                std::uint32_t sx, sy;
                Pixel32(texel_half >> 1, s.img_fbp * 32u, s.img_fbw, &sx, &sy);
                if (sx >= s.img_width || sy >= s.img_height) continue;
                // A covered half: from the same pixel (a depth source: the same XOR of it throughout), one half
                // into one half throughout.
                if (half < 0) m.xor_x = sx ^ x, m.xor_y = sy ^ y;
                if (s.src_kind != 3 ? sx != x || sy != y : (sx ^ x) != m.xor_x || (sy ^ y) != m.xor_y)
                    fail("texel from another pixel", x, y);
                if (half < 0) half = int(h), source_half = int(texel_half & 1u);
                if (half != int(h) || source_half != int(texel_half & 1u)) fail("halves differ", x, y);
                ++covered_halves;
            }
            if (covered_halves > 1) fail("both halves", x, y);
            if (covered_halves == 1) {
                lx = std::min(lx, x), ly = std::min(ly, y), hx = std::max(hx, x), hy = std::max(hy, y);
                ++words;
            }
        }
    if (fine && half < 0) m.why = "nothing covered";
    else if (fine && words != std::uint64_t(hx - lx + 1) * (hy - ly + 1)) m.why = "not a whole rectangle";
    if (fine && half >= 0 && words == std::uint64_t(hx - lx + 1) * (hy - ly + 1)) {
        m.ok = true;
        m.half = std::uint32_t(half), m.source_half = std::uint32_t(source_half);
        m.x0 = lx, m.y0 = ly, m.x1 = hx + 1, m.y1 = hy + 1;
    }
    if (known.size() > 4096) known.clear();
    known.emplace(key, m);
    return m;
}
}  // namespace shufflemove
std::uint64_t g_shuffle_moves = 0, g_shuffle_not_moves = 0, g_shuffle_not_tried[5] = {};

/* A shuffle from a colour image's 16-bit view (src_kind 1, 2): shuffle16.comp on the destination - a 32-bit target
   (its view's 16-bit pixels) or a 16-bit image itself (dst16) - from the source image. */
void VulkanGsRenderer::RecordShuffle16(const GsShuffle& s, std::int32_t run, std::int32_t period, bool swap) {
    // PS2HOST_GPU_LOG_SHUFFLES=<n>: the n-th 16-bit shuffle recorded and the 80 after it, one line each - a frame's
    // sequence of them (God of War II's comb: 26 a picture), to see which could be one pass.
    static const long log_from = [] {
        const char* e = std::getenv("PS2HOST_GPU_LOG_SHUFFLES");
        return e ? std::atol(e) : -1L;
    }();
    static long recorded = 0;
    if (log_from >= 0 && recorded >= log_from && recorded < log_from + 80)
        std::fprintf(stderr, "[ps2gpu] shuffle16 #%ld: into %X/%u/%02X%s view %X/%02X x %d-%d y %d-%d run %d period %d "
                     "du %d dv %d from tex %X/%u/%02X img %X/%u/%02X %ux%u write16 %04X ta %02X/%02X flags %s%s\n",
                     recorded, unsigned(s.fbp), unsigned(s.fbw), unsigned(s.dst16 ? s.view_psm : 0u),
                     s.dst16 ? " (16-bit)" : "", unsigned(s.view_fbp), unsigned(s.view_psm), int(s.x0), int(s.x1),
                     int(s.y0), int(s.y1), int(run), int(period), int(s.du), int(s.dv), unsigned(s.tbp), unsigned(s.tbw),
                     unsigned(s.tex_psm), unsigned(s.img_fbp), unsigned(s.img_fbw), unsigned(s.img_psm),
                     unsigned(s.img_width), unsigned(s.img_height), unsigned(s.write16), unsigned(s.ta0),
                     unsigned(s.ta1), s.aem ? "AEM " : "", s.fba ? "FBA" : "");
    ++recorded;
    auto target = targets_.find(Key{s.fbp, s.fbw, s.dst16 ? s.view_psm : 0x00u});
    // (src_kind 3: the depth buffer's image.)
    const bool from_depth = s.src_kind == 3;
    auto depth_source = from_depth ? depths_.find(Key{s.zbp, s.zwidth, s.zheight}) : depths_.end();
    auto source = from_depth ? targets_.end() : targets_.find(Key{s.img_fbp, s.img_fbw, s.img_psm});
    const bool found = from_depth ? depth_source != depths_.end() && shuffle16_depth_pipeline_
                                  : source != targets_.end();
    static int complaints = 0;
    if (!shuffle16_pipeline_ || target == targets_.end() || !found) {
        if (complaints < 5) {
            ++complaints;
            std::fprintf(stderr, "[ps2gpu] a 16-bit shuffle was dropped: no %s (%X/%u/%02X <- %X/%u/%02X)\n",
                         !shuffle16_pipeline_ ? "pipeline" : target == targets_.end() ? "target" : "source",
                         unsigned(s.fbp), unsigned(s.fbw), unsigned(s.dst16 ? s.view_psm : 0u), unsigned(s.img_fbp),
                         unsigned(s.img_fbw), unsigned(s.img_psm));
        }
        return;
    }
    Image& t = target->second;
    Image& src = from_depth ? depth_source->second : swap ? t : source->second;
    if (!(t.scale == src.scale) && complaints < 5) {
        ++complaints;
        std::fprintf(stderr, "[ps2gpu] a 16-bit shuffle between images at two scales (%X/%u and %X/%u)\n",
                     unsigned(s.fbp), unsigned(s.fbw), unsigned(s.img_fbp), unsigned(s.img_fbw));
    }
    // The pixels to visit: a 16-bit image's own (the sprites), or the 32-bit pages the 16-bit ones are (a page is 64
    // by 64 16-bit pixels, 64 by 32 32-bit ones, the same memory) and the view's rows into the target.
    std::uint32_t rx0, rx1, ry0, ry1;
    if (s.dst16) {
        rx0 = std::min(std::uint32_t(std::max(s.x0, 0)), t.width), rx1 = std::min(std::uint32_t(std::max(s.x1, 0)), t.width);
        ry0 = std::min(std::uint32_t(std::max(s.y0, 0)), t.height), ry1 = std::min(std::uint32_t(std::max(s.y1, 0)), t.height);
    } else {
        const std::uint32_t down = s.view_fbp > s.fbp ? (s.view_fbp - s.fbp) / std::max(1u, s.fbw) * 32 : 0;
        const std::uint32_t px0 = std::uint32_t(std::max(s.x0, 0)) / 64, px1 = (std::uint32_t(std::max(s.x1, 0)) + 63) / 64;
        const std::uint32_t py0 = std::uint32_t(std::max(s.y0, 0)) / 64, py1 = (std::uint32_t(std::max(s.y1, 0)) + 63) / 64;
        rx0 = std::min(px0 * 64, t.width), rx1 = std::min(px1 * 64, t.width);
        ry0 = std::min(down + py0 * 32, t.height), ry1 = std::min(down + py1 * 32, t.height);
    }
    if (rx1 <= rx0 || ry1 <= ry0) return;
    // shuffle16.comp's PerTile (flags 16): each GS pixel's addresses once, in shared memory, for its image pixels.
    // Exact (pixel 63/63) but SLOWER in God of War II at 5x (P1 12-04 on ab249cb: 39.5 vs 41.8 pictures a second,
    // shuffles 5.2 vs 4.0 ms a picture), so off by default: each image pixel works them out itself.
    // PS2HOST_GPU_SHUFFLE_PER_GS_PIXEL=1: the shared-memory tile (to compare).
    static const bool per_gs_pixel = [] {
        const char* e = std::getenv("PS2HOST_GPU_SHUFFLE_PER_GS_PIXEL");
        return e && *e == '1';
    }();
    // PS2HOST_GPU_WHATIF_SHUFFLE=copy (diagnosis only - WRONG pictures): the same passes over the same pixels, their
    // layouts and barriers as they are, but each image pixel only copies the source's pixel at the same place - what
    // the shuffles' address arithmetic costs against their memory traffic (God of War II at 5x: ~4.1 ms a picture
    // for ~23 M image pixels, ~10x the traffic's own time; P 12-04).
    static const bool whatif_copy = [] {
        const char* e = std::getenv("PS2HOST_GPU_WHATIF_SHUFFLE");
        return e && std::strcmp(e, "copy") == 0;
    }();
    /* The source's squares at the source's own scale (PS2HOST_GPU_SHUFFLE_SRC_SCALE=0: the target's, as before 12-04
       - wrong where the two differ (ScaleOf: a 320-wide or narrower image stays native): God of War II's comb goes
       through a 64x1024 native scratch next to its upscaled picture (the log's "between images at two scales"), so
       each read its source at the other's scale and the shadows were lost upscaled - P1's crops; rgb1 held that). */
    static const bool src_scale = [] {
        const char* e = std::getenv("PS2HOST_GPU_SHUFFLE_SRC_SCALE");
        return !(e && *e == '0');
    }();
    const GsScale ss = src_scale && !from_depth ? src.scale : t.scale;
    // PS2HOST_GPU_SHUFFLE_EXACT_DIV=1: shuffle16.comp's divisions by FBW and the scale as the GPU's integer division,
    // as before (to compare; the default's float quotient made exact gives the same pixels).
    static const bool exact_div = [] {
        const char* e = std::getenv("PS2HOST_GPU_SHUFFLE_EXACT_DIV");
        return e && *e == '1';
    }();
    // THE GS PIXELS' TABLE (shuffle16.comp): on an upscaled target, a first dispatch of one invocation a GS pixel
    // works out its addresses into shuffle_table_, and the image pixels read them - not each image pixel its own (God
    // of War II at 5x: 2.6 of the shuffles' 4.1 ms a picture, P1's what-if on 87de4a4). PS2HOST_GPU_SHUFFLE_TABLE=0:
    // each image pixel its own (as before, to compare). (A table always made: the pipeline's set 2.)
    static const bool no_table = [] {
        const char* e = std::getenv("PS2HOST_GPU_SHUFFLE_TABLE");
        return e && *e == '0';
    }();
    if (!shuffle_table_.image &&
        !MakeImage(shuffle_table_, kShuffleTableW, kShuffleTableH, VK_IMAGE_USAGE_STORAGE_BIT)) {
        if (complaints < 5) {
            ++complaints;
            std::fprintf(stderr, "[ps2gpu] a 16-bit shuffle was dropped: no table image\n");
        }
        return;
    }
    // (A swap - FuseShuffles - its own way through each image pixel: no table, no shared tile.)
    const bool tile = per_gs_pixel && !swap;
    const bool use_table = !no_table && !tile && !swap && !whatif_copy && t.scale.Upscaled() &&
                           2 * (rx1 - rx0) <= kShuffleTableW && ry1 - ry0 <= kShuffleTableH;
    const Shuffle16Params params{s.fbp * 32, s.fbw, s.view_psm, s.view_fbp * 32, rx0, ry0, rx1 - rx0, ry1 - ry0,
                                 s.x0, s.y0, s.x1, s.y1, std::max(period, 1), run, s.du, s.dv, s.tbp, s.tbw, s.tex_psm,
                                 s.img_fbp * 32, s.img_fbw, s.img_width, s.img_height, s.write16, s.ta0, s.ta1,
                                 (s.aem ? 1u : 0u) | (s.fba ? 2u : 0u) | (s.dst16 ? 4u : 0u) |
                                     (s.src_kind == 2 ? 8u : 0u) | (tile ? 16u : 0u) |
                                     (whatif_copy && !swap ? 32u : 0u) | (exact_div ? 64u : 0u) |
                                     (use_table ? 512u : 0u) | (swap ? 1024u : 0u),
                                 s.img_psm, t.scale.x, t.scale.y, ss.x, ss.y};
    Shuffle16Params table_params = params;
    table_params.flags = (params.flags & ~512u) | 256u;
    // THE SHUFFLE MOVES (P1 2026-12-11, item C; reviewed by P): a plain move (shufflemove::Of) dispatched over its
    // rectangle as shuffle16.comp's flags 2048 - no table pass, no arithmetic. On by default: pictures byte-identical
    // (56 replays), God of War II's fight (fast, his settings) 67 % of the 16-bit shuffles moves, the shuffles' GPU time
    // -24 to -27 % (~0.2 ms a picture), worst windows +2.4 to +3.5 pics/s, the mean unchanged (stage 2 the limit).
    // PS2HOST_GPU_SHUFFLE_MOVE=0: each shuffle as before (to compare).
    static const bool move_on = [] {
        const char* e = std::getenv("PS2HOST_GPU_SHUFFLE_MOVE");
        return !(e && *e == '0');
    }();
    Shuffle16Params move_params = params;
    bool move = false;
    // Its lines (the counts, the first rejections) only with PS2HOST_GPU_LOG - not in a player's log.
    static const bool move_log = std::getenv("PS2HOST_GPU_LOG") != nullptr;
    // (src_kind 3, a depth source, the same: the CT32 view's word at the same GS pixel, which SourceWord converts.)
    if (move_on && !swap && !tile && !whatif_copy && !s.dst16 && (s.src_kind == 1 || s.src_kind == 3) &&
        ss == t.scale) {
        const shufflemove::Move m = shufflemove::Of(s, run, period, rx0, ry0, rx1, ry1);
        if (m.ok) {
            move = true;
            move_params.rx0 = m.x0, move_params.ry0 = m.y0;
            move_params.cols = m.x1 - m.x0, move_params.rows = m.y1 - m.y0;
            move_params.du = std::int32_t(m.half), move_params.dv = std::int32_t(m.source_half);
            move_params.qx0 = std::int32_t(m.xor_x), move_params.qy0 = std::int32_t(m.xor_y);
            move_params.flags = (params.flags & ~512u) | 2048u;
        }
        else if (move_log && g_shuffle_not_moves < 40)
            std::fprintf(stderr, "[ps2gpu] SHUFFLE MOVE no: %s at %u,%u - into %X/%u view %X/%02X x %d-%d y %d-%d run %d "
                         "period %d du %d dv %d from tex %X/%u/%02X img %X/%u/%02X %ux%u kind %u, visited %u-%u x %u-%u\n",
                         m.why, m.wx, m.wy, s.fbp, s.fbw, s.view_fbp, s.view_psm, s.x0, s.x1, s.y0, s.y1, run, period,
                         s.du, s.dv, s.tbp, s.tbw, s.tex_psm, s.img_fbp, s.img_fbw, s.img_psm, s.img_width,
                         s.img_height, s.src_kind, rx0, rx1, ry0, ry1);
        ++(move ? g_shuffle_moves : g_shuffle_not_moves);
    } else if (move_on) {
        // Not tried: why (counted).
        ++g_shuffle_not_tried[swap ? 0 : s.dst16 ? 1 : (s.src_kind != 1 && s.src_kind != 3) ? 2 : !(ss == t.scale) ? 3 : 4];
    }
    if (move_on && move_log) {
        static std::uint64_t seen = 0;
        ++seen;
        if (seen == 1 || seen == 100 || seen == 1000 || seen % 10000 == 0)
            std::fprintf(stderr, "[ps2gpu] SHUFFLE MOVE: %llu 16-bit shuffles: %llu moves, %llu tried and not moves (%llu "
                         "shapes worked out); not tried: swap %llu, 16-bit target %llu, 16-bit source %llu, scales "
                         "differ %llu, other %llu\n", (unsigned long long)seen, (unsigned long long)g_shuffle_moves,
                         (unsigned long long)g_shuffle_not_moves, (unsigned long long)shufflemove::g_misses,
                         (unsigned long long)g_shuffle_not_tried[0], (unsigned long long)g_shuffle_not_tried[1],
                         (unsigned long long)g_shuffle_not_tried[2], (unsigned long long)g_shuffle_not_tried[3],
                         (unsigned long long)g_shuffle_not_tried[4]);
    }
    g_.Record([&](VkCommandBuffer cmd) {
        drawn_ = DrawState{};
        // One after another on the same images (two sprites can write the two halves of a pixel; the next reads what
        // this one wrote): what the one before wrote, first.
        if ((t.layout == VK_IMAGE_LAYOUT_GENERAL || src.layout == VK_IMAGE_LAYOUT_GENERAL) && !WhatIfSync()) {
            ++g_barriers;
            ++g_barrier_by[kBarShuffle16];
            VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                 1, &b, 0, nullptr, 0, nullptr);
        }
        if (from_depth) {
            // The depth sampled; local memory (a Z24 word's top byte) as the transfers and compute shaders left it.
            Transition(cmd, src, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            BuffersWrittenBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        } else if (&src != &t) {
            Transition(cmd, src, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
        Transition(cmd, t, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        Transition(cmd, shuffle_table_, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        const VkDescriptorSet sets[4] = {StorageSet(t), from_depth ? DepthSampledSet(src) : StorageSet(src),
                                         StorageSet(shuffle_table_), swizzle_set_};
        if (!sets[0] || !sets[1]) return;   // (WhatIfNoStorage)
        const VkPipelineLayout layout16 = from_depth ? shuffle16_depth_layout_ : shuffle16_layout_;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, from_depth ? shuffle16_depth_pipeline_ : shuffle16_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout16, 0, from_depth ? 4 : 3, sets, 0, nullptr);
        // The table between shuffles and between its two dispatches: compute to compute, its reads and writes.
        auto table_barrier = [&] {
            if (WhatIfSync()) return;
            ++g_barriers;
            ++g_barrier_by[kBarTable];
            VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                 1, &b, 0, nullptr, 0, nullptr);
        };
        if (move) {
            const std::uint32_t mx1 = move_params.rx0 + move_params.cols, my1 = move_params.ry0 + move_params.rows;
            vkCmdPushConstants(cmd, layout16, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof move_params, &move_params);
            ++g_dispatches;
            vkCmdDispatch(cmd, (t.EdgeX(mx1) - t.EdgeX(move_params.rx0) + 7) / 8,
                          (t.EdgeY(my1) - t.EdgeY(move_params.ry0) + 7) / 8, 1);
            g_.Mark(cmd, kProfShuffle);
            ++g_compute[1];
            g_compute_px[1] += std::uint64_t(t.EdgeX(mx1) - t.EdgeX(move_params.rx0)) *
                               (t.EdgeY(my1) - t.EdgeY(move_params.ry0));
            return;
        }
        if (use_table) {
            table_barrier();
            vkCmdPushConstants(cmd, layout16, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof table_params, &table_params);
            ++g_dispatches;
            vkCmdDispatch(cmd, (rx1 - rx0 + 7) / 8, (ry1 - ry0 + 7) / 8, 1);
            table_barrier();
        }
        vkCmdPushConstants(cmd, layout16, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof params, &params);
        ++g_dispatches;
        vkCmdDispatch(cmd, (t.EdgeX(rx1) - t.EdgeX(rx0) + 7) / 8, (t.EdgeY(ry1) - t.EdgeY(ry0) + 7) / 8, 1);
        g_.Mark(cmd, kProfShuffle);
        ++g_compute[1];
        g_compute_px[1] += std::uint64_t(t.EdgeX(rx1) - t.EdgeX(rx0)) * (t.EdgeY(ry1) - t.EdgeY(ry0));
    });
}

void VulkanGsRenderer::TargetRowsFromMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm,
                                            std::uint32_t width, std::uint32_t height, std::uint32_t first_row,
                                            std::uint32_t rows, std::uint32_t first_col, std::uint32_t end_col) {
    // An image not made yet holds nothing: all of it, then.
    if (!targets_.count(Key{fbp, fbw, psm})) return TargetFromMemory(fbp, fbw, psm, width, height);
    Flush();
    GsDrawState state;
    state.fbp = fbp;
    state.fbw = fbw;
    state.psm = psm;
    state.width = width;
    state.height = height;
    Image* t = TargetFor(state);
    if (first_row >= t->height) return;
    rows = std::min(rows, t->height - first_row);
    SwizzleParams params = Swizzle(fbp * 32, fbw, psm, std::min(end_col, t->width), rows, t->pw(), 0, 0, first_row,
                                   t->scale);
    params.col0 = first_col;
    if (params.col0 >= params.cols) return;
    params.keep_colour = keep_colour_ && t->scale.Upscaled();
    g_.Record([&](VkCommandBuffer cmd) {
        MemoryBarrier(cmd);
        SwizzleImage(cmd, params, *t);
        MemoryBarrier(cmd);
    });
}

/* A view conversion's tag for PS2HOST_GPU_PROFILE (GpuProfileReport): which way (0 target -> target, 1 depth ->
   target, 2 target -> depth), the source's and the result's PSM and width, the rows in 16s (up to 63). */
std::uint32_t ConvertTag(std::uint32_t way, std::uint32_t from_psm, std::uint32_t to_psm, std::uint32_t from_fbw,
                         std::uint32_t to_fbw, std::uint32_t rows) {
    return way << 30 | (from_psm & 0x3Fu) << 24 | (to_psm & 0x3Fu) << 18 | (from_fbw & 0x3Fu) << 12 |
           (to_fbw & 0x3Fu) << 6 | std::min(rows / 16u, 63u);
}

void VulkanGsRenderer::ConvertTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t width,
                                     std::uint32_t height, std::uint32_t first_row, std::uint32_t rows,
                                     std::uint32_t src_psm, std::uint32_t src_fbw) {
    // Both images made already (as 4242048: one not made yet comes from memory, whole).
    auto source = targets_.find(Key{fbp, src_fbw, src_psm});
    auto made = targets_.find(Key{fbp, fbw, psm});
    if (!convert_pipeline_ || source == targets_.end() || made == targets_.end() || (src_fbw == fbw && src_psm == psm) ||
        !(source->second.scale == made->second.scale))
        return TargetRowsFromMemory(fbp, fbw, psm, width, height, first_row, rows, 0, ~0u);
    Flush();
    Image& t = made->second;
    Image& s = source->second;
    if (first_row >= t.height) return;
    rows = std::min(rows, t.height - first_row);
    const std::uint32_t y0 = t.EdgeY(first_row), y1 = t.EdgeY(first_row + rows);
    if (y1 <= y0) return;
    const std::uint32_t params[14] = {fbp * 32, fbw, psm, fbp * 32, src_fbw, src_psm, 0, y0, t.pw(), y1 - y0,
                                      s.width, s.height, t.scale.x, t.scale.y};
    g_.Record([&](VkCommandBuffer cmd) {
        drawn_ = DrawState{};
        MemoryBarrier(cmd);
        Transition(cmd, s, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        Transition(cmd, t, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        const VkDescriptorSet sets[2] = {StorageSet(t), StorageSet(s)};
        if (!sets[0] || !sets[1]) return;   // (WhatIfNoStorage)
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, convert_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, convert_layout_, 0, 2, sets, 0, nullptr);
        vkCmdPushConstants(cmd, convert_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof params, params);
        ++g_dispatches;
        vkCmdDispatch(cmd, (t.pw() + 7) / 8, (y1 - y0 + 7) / 8, 1);
        g_.MarkTagged(cmd, kProfConvert, ConvertTag(0, src_psm, psm, src_fbw, fbw, rows));
        ++g_compute[2];
        g_compute_px[2] += std::uint64_t(t.pw()) * (y1 - y0);
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::ConvertDepthToTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t width,
                                            std::uint32_t height, std::uint32_t first_row, std::uint32_t rows,
                                            std::uint32_t zpsm, std::uint32_t z_width, std::uint32_t z_height,
                                            std::uint32_t z_fbw) {
    if (WhatIfPasses() == 2) return;
    // Both images made already, at one scale (one not made yet comes from memory, whole).
    auto made = targets_.find(Key{fbp, fbw, psm});
    auto z = depths_.find(Key{fbp, z_width, z_height});
    if (!zconvert_pipeline_ || made == targets_.end() || z == depths_.end() || !(made->second.scale == z->second.scale))
        return TargetRowsFromMemory(fbp, fbw, psm, width, height, first_row, rows, 0, ~0u);
    Flush();
    Image& t = made->second;
    Image& d = z->second;
    if (first_row >= t.height) return;
    rows = std::min(rows, t.height - first_row);
    const std::uint32_t y0 = t.EdgeY(first_row), y1 = t.EdgeY(first_row + rows);
    if (y1 <= y0) return;
    const std::uint32_t params[11] = {fbp * 32, fbw, psm, zpsm, y0, y1 - y0, d.width, d.height, t.scale.x, t.scale.y,
                                      z_fbw};
    g_.Record([&](VkCommandBuffer cmd) {
        drawn_ = DrawState{};
        MemoryBarrier(cmd);
        Transition(cmd, d, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        Transition(cmd, t, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        const VkDescriptorSet sets[2] = {StorageSet(t), DepthSampledSet(d)};
        if (!sets[0]) return;           // (WhatIfNoStorage)
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, zconvert_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, zconvert_layout_, 0, 2, sets, 0, nullptr);
        vkCmdPushConstants(cmd, zconvert_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof params, params);
        ++g_dispatches;
        vkCmdDispatch(cmd, (t.pw() + 7) / 8, (y1 - y0 + 7) / 8, 1);
        g_.MarkTagged(cmd, kProfConvert, ConvertTag(1, zpsm, psm, z_fbw, fbw, rows));
        ++g_compute[3];
        g_compute_px[3] += std::uint64_t(t.pw()) * (y1 - y0);
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::ConvertTargetToDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height,
                                            std::uint32_t fbw, std::uint32_t zpsm, std::uint32_t first_row,
                                            std::uint32_t rows, std::uint32_t src_psm, std::uint32_t src_fbw) {
    if (WhatIfPasses() == 2) return;
    auto source = targets_.find(Key{zbp, src_fbw, src_psm});
    auto z = depths_.find(Key{zbp, width, height});
    if (!zload_pipeline_ || source == targets_.end() || z == depths_.end() || !(source->second.scale == z->second.scale))
        return DepthRowsFromMemory(zbp, width, height, fbw, zpsm, first_row, rows);
    Flush();
    Image& d = z->second;
    Image& s = source->second;
    if (first_row >= d.height) return;
    rows = std::min(rows, d.height - first_row);
    const VkDescriptorSet set = SampledSet(s);
    if (!set) return DepthRowsFromMemory(zbp, width, height, fbw, zpsm, first_row, rows);
    const std::uint32_t params[11] = {zbp * 32, src_fbw, src_psm, zpsm, first_row, rows, s.width, s.height,
                                      d.scale.x, d.scale.y, fbw};
    g_.Record([&](VkCommandBuffer cmd) {
        drawn_ = DrawState{};
        MemoryBarrier(cmd);
        Transition(cmd, s, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT,
                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        Transition(cmd, d, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                   VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                   VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
        VkRenderingAttachmentInfo za{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        za.imageView = d.view;
        za.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        za.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        za.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {d.pw(), d.ph()}};
        ri.layerCount = 1;
        ri.pDepthAttachment = &za;
        ri.pStencilAttachment = WhatIfD32() ? nullptr : &za;
        vkCmdBeginRendering(cmd, &ri);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, zload_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, zload_layout_, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cmd, zload_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof params, params);
        const VkViewport vp{0, 0, float(d.pw()), float(d.ph()), 0, 1};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        const std::uint32_t y0 = d.EdgeY(first_row), y1 = d.EdgeY(std::min(first_row + rows, d.height));
        const VkRect2D sc{{0, std::int32_t(y0)}, {d.pw(), y1 - std::min(y0, y1)}};
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRendering(cmd);
        g_.MarkTagged(cmd, kProfConvert, ConvertTag(2, src_psm, zpsm, src_fbw, fbw, rows));
        ++g_compute[4];
        g_compute_px[4] += std::uint64_t(d.pw()) * (y1 - std::min(y0, y1));
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::DepthRowsFromMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height,
                                           std::uint32_t fbw, std::uint32_t zpsm, std::uint32_t first_row,
                                           std::uint32_t rows) {
    // The depth images are kept by size as well: one not made yet for this
    // size holds nothing, and comes whole.
    if (!depths_.count(Key{zbp, width, height})) return DepthFromMemory(zbp, width, height, fbw, zpsm);
    Flush();
    Image* d = DepthFor(zbp, width, height);
    if (first_row >= d->height) return;
    rows = std::min(rows, d->height - first_row);
    g_.Record([&](VkCommandBuffer cmd) {
        MemoryBarrier(cmd);
        DepthIn(cmd, Swizzle(zbp * 32, fbw, zpsm, d->width, rows, d->pw(), 0, 1, first_row, d->scale), *d);
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::DepthFromMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height,
                                       std::uint32_t fbw, std::uint32_t zpsm) {
    Flush();
    Image* d = DepthFor(zbp, width, height);
    g_.Record([&](VkCommandBuffer cmd) {
        MemoryBarrier(cmd);
        DepthIn(cmd, Swizzle(zbp * 32, fbw, zpsm, d->width, d->height, d->pw(), 0, 1, 0, d->scale), *d);
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::SetScale(GsScale scale) {
    scale.x = std::min(std::max(kScaleOne, scale.x), kMaxScale);
    scale.y = std::min(std::max(kScaleOne, scale.y), kMaxScaleY);
    if (scale == scale_) return;
    // Every target, depth buffer and feedback copy goes (the caller has had
    // what the GPU drew written to its local memory first); they come back
    // at the new size, from memory, as they are next asked for. The linear
    // buffer holds an image's own pixels: it grows with the scale.
    Flush();
    g_.Submit();
    {
        std::lock_guard<std::mutex> hold(g_queue_lock);
        vkDeviceWaitIdle(g_.device);
    }
    drawn_ = DrawState{};
    open_target_ = open_depth_ = nullptr;
    feedback_ = nullptr;
    auto drop = [&](Image& image) {
        if (image.sampled) vkFreeDescriptorSets(g_.device, pool_, 1, &image.sampled);
        if (image.storage) vkFreeDescriptorSets(g_.device, storage_pool_, 1, &image.storage);
        if (image.depth_sampled) vkFreeDescriptorSets(g_.device, pool_, 1, &image.depth_sampled);
        DestroyImage(image);
    };
    for (auto& [key, t] : targets_) drop(t);
    for (auto& [key, d] : depths_) drop(d);
    for (auto& [size, copy] : feedbacks_) drop(copy);
    for (auto& [size, counts] : soft_counts_) drop(counts);
    targets_.clear();
    depths_.clear();
    feedbacks_.clear();
    soft_counts_.clear();
    scale_ = scale;
}

namespace {
std::string g_pipeline_cache_dir;       // SetPipelineCacheDir
std::vector<std::uint32_t> g_pipeline_hints;    // SetPipelineHints
std::string CacheFile(const char* name) { return g_pipeline_cache_dir + "/" + name; }
}  // namespace

void VulkanGsRenderer::OpenPipelineCache() {
    // What a last run left (the driver checks it is its own, and ignores it
    // if not - another GPU, another driver).
    std::vector<char> data;
    if (!g_pipeline_cache_dir.empty()) {
        std::ifstream in(CacheFile("gpu_pipeline_cache.bin"), std::ios::binary);
        if (in) data.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    ci.initialDataSize = data.size();
    ci.pInitialData = data.empty() ? nullptr : data.data();
    if (vkCreatePipelineCache(g_.device, &ci, nullptr, &cache_) != VK_SUCCESS) {
        ci.initialDataSize = 0;
        ci.pInitialData = nullptr;
        if (vkCreatePipelineCache(g_.device, &ci, nullptr, &cache_) != VK_SUCCESS) cache_ = VK_NULL_HANDLE;
    }
    cache_saved_ = std::chrono::steady_clock::now();
}

/* The pipelines the game drew with before, made by the worker from the
   start (from the cache: a fraction of a millisecond each; after a new
   driver or shader, tens of milliseconds - seconds in all, which the start
   does not wait for) rather than when a race first needs one. */
void VulkanGsRenderer::WarmPipelines() {
    if (g_pipeline_cache_dir.empty()) return;
    async_pipelines_ = true;            // (a run that keeps a cache is a player's)
    std::ifstream in(CacheFile("gpu_pipelines.txt"));
    std::string word;
    std::vector<std::uint32_t> keys;
    while (in && in >> word) {
        const std::uint32_t key = Pipeline(std::uint32_t(std::strtoul(word.c_str(), nullptr, 16)));
        if (pipelines_.count(key) || !pipelines_asked_.insert(key).second) continue;
        known_keys_.insert(key);
        keys.push_back(key);
    }
    // The game's own list after (SetPipelineHints): kept in the file only
    // once drawn with.
    for (std::uint32_t hint : g_pipeline_hints) {
        const std::uint32_t key = Pipeline(hint);
        if (!pipelines_.count(key) && pipelines_asked_.insert(key).second) keys.push_back(key);
    }
    if (keys.empty()) return;
    // The whole shader's (a blend's, no features) first: every draw of a
    // kind not made yet stands in with one of them, and the GS thread makes
    // a missing one itself, at once - the frame waits for that.
    std::stable_partition(keys.begin(), keys.end(), [](std::uint32_t key) { return (key >> kFeatureShift) == 0; });
    warm_began_ = std::chrono::steady_clock::now();
    warm_left_ = keys.size();
    for (std::uint32_t key : keys) AskWorker(key, false);
}

void VulkanGsRenderer::StartPipelineWorkers() {
    if (!pipeline_workers_.empty()) return;
    const unsigned threads = std::thread::hardware_concurrency();
    const unsigned count = std::clamp(threads / 2, 1u, 4u);
    for (unsigned i = 0; i < count; ++i)
        pipeline_workers_.emplace_back([this] {
            std::unique_lock<std::mutex> hold(pipeline_lock_);
            for (;;) {
                pipeline_wake_.wait(hold, [this] { return pipeline_stop_ || !pipeline_queue_.empty(); });
                if (pipeline_stop_) return;
                const std::uint32_t next = pipeline_queue_.front();
                pipeline_queue_.pop_front();
                pipelines_in_flight_.insert(next);
                hold.unlock();
                const VkPipeline made = MakePipeline(next);
                hold.lock();
                pipelines_in_flight_.erase(next);
                pipelines_made_.emplace_back(next, made);
                pipelines_ready_.store(true, std::memory_order_release);
                pipeline_done_.notify_all();
            }
        });
}

/* A pipeline for a worker to make: a player's draw first (`soon`), the
   start's list after. */
void VulkanGsRenderer::AskWorker(std::uint32_t key, bool soon) {
    StartPipelineWorkers();
    {
        std::lock_guard<std::mutex> hold(pipeline_lock_);
        if (soon) pipeline_queue_.push_front(key);
        else pipeline_queue_.push_back(key);
    }
    pipeline_wake_.notify_one();
}

/* A whole shader's pipeline the GS thread needs now that the workers were
   asked for (WarmPipelines): still queued - taken back, the caller makes it
   (VK_NULL_HANDLE back); being made - waited for rather than made a second
   time beside it (two cold compiles of the whole shader at once). */
VkPipeline VulkanGsRenderer::TakeFromWorkers(std::uint32_t key) {
    {
        std::unique_lock<std::mutex> hold(pipeline_lock_);
        const auto queued = std::find(pipeline_queue_.begin(), pipeline_queue_.end(), key);
        if (queued != pipeline_queue_.end()) {
            pipeline_queue_.erase(queued);
            hold.unlock();
            pipelines_asked_.erase(key);
            WarmOneDone();
            return VK_NULL_HANDLE;
        }
        if (!pipelines_in_flight_.count(key)) return VK_NULL_HANDLE;
        pipeline_done_.wait(hold, [&] { return !pipelines_in_flight_.count(key); });
    }
    TakeMadePipelines();
    const auto found = pipelines_.find(key);
    return found != pipelines_.end() ? found->second : VK_NULL_HANDLE;
}

void VulkanGsRenderer::WarmOneDone() {
    if (warm_left_ && --warm_left_ == 0)
        std::fprintf(stderr, "[gpu] the pipelines known from the start (the last runs', the game's) made ready in %.0f ms\n",
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - warm_began_).count());
}

/* The cache and the keys, written when new pipelines came, at most every
   five seconds, by a thread of their own; a run ends by being ended
   (TerminateProcess), not by a destructor, so this is where they are kept. */
void VulkanGsRenderer::SavePipelineCache() {
    if (!cache_dirty_ || !cache_ || g_pipeline_cache_dir.empty() || cache_saving_.load()) return;
    const auto now = std::chrono::steady_clock::now();
    if (now - cache_saved_ < std::chrono::seconds(5)) return;
    cache_saved_ = now;
    cache_dirty_ = false;
    std::string keys;
    for (std::uint32_t key : known_keys_) {
        char text[12];
        std::snprintf(text, sizeof text, "%08X\n", unsigned(key));
        keys += text;
    }
    cache_saving_ = true;
    std::thread([this, device = g_.device, cache = cache_, keys = std::move(keys)] {
        std::size_t size = 0;
        std::vector<char> data;
        if (vkGetPipelineCacheData(device, cache, &size, nullptr) == VK_SUCCESS && size) {
            data.resize(size);
            if (vkGetPipelineCacheData(device, cache, &size, data.data()) != VK_SUCCESS) data.clear();
            data.resize(size);
        }
        // Each written beside, then put in place: a run ended halfway leaves
        // the last whole one.
        auto write = [](const std::string& path, const char* bytes, std::size_t count) {
            {
                std::ofstream out(path + ".new", std::ios::binary | std::ios::trunc);
                if (!out) return;
                out.write(bytes, std::streamsize(count));
                if (!out) return;
            }
            std::remove(path.c_str());
            std::rename((path + ".new").c_str(), path.c_str());
        };
        if (!data.empty()) write(CacheFile("gpu_pipeline_cache.bin"), data.data(), data.size());
        write(CacheFile("gpu_pipelines.txt"), keys.data(), keys.size());
        cache_saving_ = false;
    }).detach();
}

VkPipeline VulkanGsRenderer::PipelineFor(std::uint32_t key) {
    key = Pipeline(key);
    // Batch after batch asks for the same one.
    if (key == last_pipeline_key_ && last_pipeline_) return last_pipeline_;
    // SHADER COMPILE's wish (SetShaderCompileMode) taken.
    if (const int wish = g_shader_mode.load(std::memory_order_relaxed); wish != shader_mode_) {
        static const char* const kNames[] = {"off", "skip", "wait", "hybrid"};
        std::fprintf(stderr, "[gpu] shader compile: %s -> %s\n", kNames[shader_mode_ & 3], kNames[wish & 3]);
        shader_mode_ = wish;
    }
    if (pipelines_ready_.load(std::memory_order_acquire)) TakeMadePipelines();
    auto found = pipelines_.find(key);
    if (found != pipelines_.end()) {
        last_pipeline_key_ = key;
        last_pipeline_ = found->second;
        return found->second;
    }
    // WAIT's 2.5 ms a recording (a command buffer: about a picture's drawing).
    if (g_.recording_id() != wait_recording_) {
        wait_recording_ = g_.recording_id();
        wait_left_us_ = 2500.0;
    }
    const int mode = async_pipelines_ ? shader_mode_ : kShaderOff;     // (a scripted run: every one at once)
    // SKIP / WAIT: asked of the workers (first in their queue); WAIT waits for it out of the picture's 2.5 ms;
    // not made by then: the batch is not drawn (VK_NULL_HANDLE, the caller draws nothing and says nothing).
    if (mode == kShaderSkip || mode == kShaderWait) {
        if (pipelines_asked_.insert(key).second) AskWorker(key, true);     // (asked: queued, being made or made)
        if (mode == kShaderWait && wait_left_us_ > 0) {
            const auto began = std::chrono::steady_clock::now();
            {
                std::unique_lock<std::mutex> hold(pipeline_lock_);
                pipeline_done_.wait_for(hold, std::chrono::microseconds(std::int64_t(wait_left_us_)), [&] {
                    for (const auto& made : pipelines_made_)
                        if (made.first == key) return true;
                    return false;
                });
            }
            wait_left_us_ -= std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - began).count();
            TakeMadePipelines();
            found = pipelines_.find(key);
            if (found != pipelines_.end()) {
                MarkBuilding();
                last_pipeline_key_ = key;
                last_pipeline_ = found->second;
                return found->second;
            }
        }
        MarkBuilding();
        if (g_shader_skips++ == 0)
            std::fprintf(stderr, "[gpu] shader compile %s: a draw left out until its pipeline is made\n",
                         mode == kShaderSkip ? "skip" : "wait");
        return VK_NULL_HANDLE;
    }
    // HYBRID - a kind of draw's own, while playing: asked of the worker, the
    // whole shader's meanwhile (made now if it is not yet: one for many kinds
    // - a kind's own made here instead, the first time a player meets each,
    // took up to 0.7 s on an integrated GPU's cold driver).
    // (Only where the stand-in is another key: kAlphaByPass lies above kFeatureShift, and a key with it and no other
    // feature stood in for itself - PipelineFor without end, the render thread's stack gone: God of War II's play
    // sessions crashed at its boot screens, alpha test FAST, before the pipeline was made - 2026-12-06.)
    const std::uint32_t stand_key = key & (((1u << kFeatureShift) - 1) | kAlphaByPass);
    if (mode == kShaderHybrid && stand_key != key) {
        const VkPipeline stand_in = PipelineFor(stand_key);
        if (stand_in) {
            if (pipelines_asked_.insert(key).second) AskWorker(key, true);
            MarkBuilding();
            return stand_in;
        }
    }
    // Asked of the workers already (a whole shader's from the start's list):
    // waited for if one is making it, else taken back and made here.
    if (async_pipelines_ && pipelines_asked_.count(key))
        if (const VkPipeline waited = TakeFromWorkers(key)) {
            last_pipeline_key_ = key;
            last_pipeline_ = waited;
            return waited;
        }
    const auto began = std::chrono::steady_clock::now();
    const VkPipeline pipeline = MakePipeline(key);
    if (!pipeline) return VK_NULL_HANDLE;
    KeepPipeline(key, pipeline, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count());
    return pipeline;
}

/* The worker's pipelines into the renderer's (the GS thread's) own. */
void VulkanGsRenderer::TakeMadePipelines() {
    std::vector<std::pair<std::uint32_t, VkPipeline>> made;
    {
        std::lock_guard<std::mutex> hold(pipeline_lock_);
        made.swap(pipelines_made_);
        pipelines_ready_.store(false, std::memory_order_relaxed);
    }
    for (const auto& [key, pipeline] : made) {
        pipelines_asked_.erase(key);
        WarmOneDone();
        if (!pipeline) continue;
        if (pipelines_.count(key)) vkDestroyPipeline(g_.device, pipeline, nullptr);
        else KeepPipeline(key, pipeline, -1.0);
    }
    last_pipeline_key_ = ~0u;           // (it may have been the whole shader's, standing in)
}

void VulkanGsRenderer::KeepPipeline(std::uint32_t key, VkPipeline pipeline, double ms) {
    pipelines_[key] = pipeline;
    // PS2HOST_PIPELINE_LOG=1: each pipeline made, and how long it took.
    static const bool log = std::getenv("PS2HOST_PIPELINE_LOG") != nullptr;
    if (log) {
        if (ms >= 0.0)
            std::fprintf(stderr, "[gpu] pipeline %08X made in %.2f ms (%zu)\n", unsigned(key), ms, pipelines_.size());
        else
            std::fprintf(stderr, "[gpu] pipeline %08X made by the worker (%zu)\n", unsigned(key), pipelines_.size());
    }
    if (known_keys_.insert(key).second) cache_dirty_ = true;
}

/* PS2HOST_PIPELINE_STATS=1 (g_pipeline_stats): a pipeline's statistics as its driver gives them, one line a stage -
   "[gpu] pipeline stats KEY features F <stage>: name=value; ..." (the fragment stage's what the textured pipelines
   are about). */
static void LogPipelineStats(VkDevice device, VkPipeline pipeline, std::uint32_t key, std::uint32_t features) {
    VkPipelineInfoKHR info{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
    info.pipeline = pipeline;
    std::uint32_t count = 0;
    if (vkGetPipelineExecutablePropertiesKHR(device, &info, &count, nullptr) != VK_SUCCESS || !count) return;
    std::vector<VkPipelineExecutablePropertiesKHR> executables(count, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
    if (vkGetPipelineExecutablePropertiesKHR(device, &info, &count, executables.data()) != VK_SUCCESS) return;
    for (std::uint32_t i = 0; i < count; ++i) {
        VkPipelineExecutableInfoKHR which{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
        which.pipeline = pipeline;
        which.executableIndex = i;
        std::uint32_t n = 0;
        if (vkGetPipelineExecutableStatisticsKHR(device, &which, &n, nullptr) != VK_SUCCESS) continue;
        std::vector<VkPipelineExecutableStatisticKHR> values(n, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        if (vkGetPipelineExecutableStatisticsKHR(device, &which, &n, values.data()) != VK_SUCCESS) continue;
        std::string line;
        for (const VkPipelineExecutableStatisticKHR& v : values) {
            char text[160];
            switch (v.format) {
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
                    std::snprintf(text, sizeof text, "%s=%u; ", v.name, unsigned(v.value.b32)); break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
                    std::snprintf(text, sizeof text, "%s=%lld; ", v.name, (long long)v.value.i64); break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
                    std::snprintf(text, sizeof text, "%s=%llu; ", v.name, (unsigned long long)v.value.u64); break;
                default:
                    std::snprintf(text, sizeof text, "%s=%g; ", v.name, v.value.f64); break;
            }
            line += text;
        }
        std::fprintf(stderr, "[gpu] pipeline stats %08X features %X %s: %s\n", unsigned(key), unsigned(features),
                     executables[i].name, line.c_str());
    }
}

/* A pipeline for a key: blending and the write mask (PipelineKey), the
   shader's features (Features) as its specialisation. Any thread. */
VkPipeline VulkanGsRenderer::MakePipeline(std::uint32_t key) {
    VkPipelineShaderStageCreateInfo stages[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                                 {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vert_;
    stages[0].pName = "main";
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = key & kShaderBlend ? frag_blend_ : frag_;
    stages[1].pName = "main";
    const std::uint32_t features = ~(key >> kFeatureShift);     // all of them for a key without
    const VkSpecializationMapEntry feature_entry{0, 0, sizeof features};
    VkSpecializationInfo specialisation{1, &feature_entry, sizeof features, &features};
    stages[1].pSpecializationInfo = &specialisation;
    // Binding 0 the vertices, binding 1 their ranges (Flush: beside them in the ring, or - a batch that never reads
    // them - the vertices' own buffer again, unread). F and the CLUT word share fog_clut (F its low byte).
    const VkVertexInputBindingDescription bindings[2] = {{0, sizeof(PackedVertex), VK_VERTEX_INPUT_RATE_VERTEX},
                                                         {1, sizeof(VertexRange), VK_VERTEX_INPUT_RATE_VERTEX}};
    VkVertexInputAttributeDescription attributes[7] = {
        {0, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(PackedVertex, x)},
        {1, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(PackedVertex, r)},
        {2, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(PackedVertex, s)},
        {3, 0, VK_FORMAT_R32_UINT, offsetof(PackedVertex, z)},
        {4, 0, VK_FORMAT_R8_UNORM, offsetof(PackedVertex, fog_clut)},
        {5, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
        {6, 0, VK_FORMAT_R32_UINT, offsetof(PackedVertex, fog_clut)}};
    VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    input.vertexBindingDescriptionCount = 2;
    input.pVertexBindingDescriptions = bindings;
    input.vertexAttributeDescriptionCount = 7;
    input.pVertexAttributeDescriptions = attributes;
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    const VkPipelineColorBlendAttachmentState blend = Blending(key, g_.dual_source);
    VkPipelineColorBlendStateCreateInfo blending{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    if ((key >> 13) & 3) {                          // bits 13-14: the logic op of a partly masked draw
        blending.logicOpEnable = VK_TRUE;
        blending.logicOp = ((key >> 13) & 3) == 1 ? VK_LOGIC_OP_AND : VK_LOGIC_OP_OR;
    }
    blending.attachmentCount = 1;
    blending.pAttachments = &blend;
    // Depth's test, write and comparison are set per batch (Vulkan 1.3).
    // The destination alpha test: drawn only where the setup pass set stencil 1.
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.front = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 1, 0, 1};
    depth.back = depth.front;
    VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                       VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE, VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
                                       VK_DYNAMIC_STATE_DEPTH_COMPARE_OP, VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
                                       VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT, VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT,
                                       VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = dynamic_blend_ ? 9 : 6;
    dynamic.pDynamicStates = dynamic_states;
    const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachmentFormats = &format;
    rendering.depthAttachmentFormat = DepthFormat();
    rendering.stencilAttachmentFormat = StencilFormat();
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pci.pNext = &rendering;
    pci.stageCount = 2;
    pci.pStages = stages;
    pci.pVertexInputState = &input;
    pci.pInputAssemblyState = &assembly;
    pci.pViewportState = &viewport;
    pci.pRasterizationState = &raster;
    pci.pMultisampleState = &multisample;
    pci.pColorBlendState = &blending;
    pci.pDepthStencilState = &depth;
    pci.pDynamicState = &dynamic;
    pci.layout = layout_;
    const bool stats = g_pipeline_stats.load(std::memory_order_relaxed);
    if (stats) pci.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(g_.device, cache_, 1, &pci, nullptr, &pipeline) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    if (stats) LogPipelineStats(g_.device, pipeline, key, features);
    return pipeline;
}

bool VulkanGsRenderer::MakeDatePipeline() {
    auto module = [&](const std::uint32_t* code, std::size_t bytes) {
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = bytes;
        ci.pCode = code;
        VkShaderModule m = VK_NULL_HANDLE;
        vkCreateShaderModule(g_.device, &ci, nullptr, &m);
        return m;
    };
    VkShaderModule vert = module(spirv_date_vert, sizeof spirv_date_vert);
    VkShaderModule frag = module(spirv_date_frag, sizeof spirv_date_frag);
    VkPipelineShaderStageCreateInfo stages[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                                 {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vert;
    stages[0].pName = "main";
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = frag;
    stages[1].pName = "main";
    VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.stencilTestEnable = VK_TRUE;
    depth.front = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 1, 1, 1};
    depth.back = depth.front;
    VkPipelineColorBlendStateCreateInfo blending{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = dynamic_states;
    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.depthAttachmentFormat = DepthFormat();
    rendering.stencilAttachmentFormat = StencilFormat();
    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pci.pNext = &rendering;
    pci.stageCount = 2;
    pci.pStages = stages;
    pci.pVertexInputState = &input;
    pci.pInputAssemblyState = &assembly;
    pci.pViewportState = &viewport;
    pci.pRasterizationState = &raster;
    pci.pMultisampleState = &multisample;
    pci.pDepthStencilState = &depth;
    pci.pColorBlendState = &blending;
    pci.pDynamicState = &dynamic;
    pci.layout = layout_;
    const VkResult r = vkCreateGraphicsPipelines(g_.device, cache_, 1, &pci, nullptr, &date_pipeline_);
    vkDestroyShaderModule(g_.device, vert, nullptr);
    vkDestroyShaderModule(g_.device, frag, nullptr);
    return r == VK_SUCCESS;
}

VkDescriptorSet VulkanGsRenderer::SampledSet(Image& image) {
    if (image.sampled) return image.sampled;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool_;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &set_layout_;
    if (vkAllocateDescriptorSets(g_.device, &ai, &image.sampled) != VK_SUCCESS) return VK_NULL_HANDLE;
    WriteTextureSet(image.sampled, samplers_[3], image);
    return image.sampled;
}

/* A set of set_layout_: the image with its sampler, and its words (the
   blank texture's for an image without: a texture pack's compressed one). */
void VulkanGsRenderer::WriteTextureSet(VkDescriptorSet set, VkSampler sampler, const Image& image) {
    const VkImageView words = image.words ? image.words : blank_.image.words;
    VkDescriptorImageInfo info[2] = {{sampler, image.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                     {samplers_[3], words, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
    VkWriteDescriptorSet writes[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
    for (int i = 0; i < 2; ++i) {
        writes[i].dstSet = set;
        writes[i].dstBinding = std::uint32_t(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[i].pImageInfo = &info[i];
    }
    vkUpdateDescriptorSets(g_.device, words ? 2 : 1, writes, 0, nullptr);
}

void VulkanGsRenderer::DateSetup(VkCommandBuffer cmd, Image& target, Image& depth, std::uint32_t datm) {
    if (!SampledSet(target)) return;
    Transition(cmd, target, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT,
               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    Transition(cmd, depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
               VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
               VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
    VkRenderingAttachmentInfo z{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    z.imageView = depth.view;
    z.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    z.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    z.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingAttachmentInfo stencil = z;
    stencil.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;   // 0 everywhere first
    stencil.clearValue.depthStencil = {0.0f, 0};
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {target.pw(), target.ph()}};
    ri.layerCount = 1;
    ri.pDepthAttachment = &z;
    ri.pStencilAttachment = &stencil;
    vkCmdBeginRendering(cmd, &ri);
    drawn_ = DrawState{};           // its own pipeline, sets, viewport and scissor
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, date_pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &target.sampled, 0, nullptr);
    VkViewport vp{0, 0, float(target.pw()), float(target.ph()), 0, 1};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    VkRect2D all{{0, 0}, {target.pw(), target.ph()}};
    vkCmdSetScissor(cmd, 0, 1, &all);
    FragmentParams params{};
    params.textured = datm;                         // the setup shader's first word is DATM
    vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_FRAGMENT_BIT, kFragmentOffset, sizeof params, &params);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    g_.Mark(cmd, kProfDate);
    vkCmdEndRendering(cmd);
}

VkDescriptorSet VulkanGsRenderer::SetFor(Texture& texture, int sampler) {
    VkDescriptorSet& set = texture.sets[sampler];
    if (set) return set;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool_;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &set_layout_;
    if (vkAllocateDescriptorSets(g_.device, &ai, &set) != VK_SUCCESS) return VK_NULL_HANDLE;
    WriteTextureSet(set, sampler >= kHwSampler ? hw_samplers_[sampler - kHwSampler] : samplers_[sampler], texture.image);
    return set;
}

void VulkanGsRenderer::Fill(Texture& texture, const std::uint32_t* pixels) {
    Image& t = texture.image;
    const VkDeviceSize bytes = VkDeviceSize(t.width) * t.height * 4;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    void* mapped = Staging(bytes, &buffer, &offset);
    if (!mapped) return;
    std::memcpy(mapped, pixels, bytes);
    g_.Record([&](VkCommandBuffer cmd) {
        Transition(cmd, t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy copy{};
        copy.bufferOffset = offset;
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {t.width, t.height, 1};
        vkCmdCopyBufferToImage(cmd, buffer, t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        g_.Mark(cmd, kProfUpload);
        Transition(cmd, t, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT,
                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    });
}

void VulkanGsRenderer::UploadTexture(std::uint64_t key, const std::uint32_t* pixels, std::uint32_t width,
                                     std::uint32_t height) {
    Flush();                        // what is pending may sample the old contents
    Texture* texture = TextureImage(key, width, height);
    if (!texture) return;
    texture->replacement = 0;
    Fill(*texture, pixels);
}

bool VulkanGsRenderer::UploadReplacement(std::uint64_t id, std::uint32_t format, std::uint32_t width,
                                         std::uint32_t height, std::uint32_t levels, const std::uint8_t* data,
                                         std::size_t bytes) {
    static const VkFormat kFormats[] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
                                        VK_FORMAT_BC2_UNORM_BLOCK, VK_FORMAT_BC3_UNORM_BLOCK,
                                        VK_FORMAT_BC7_UNORM_BLOCK};
    if (format > 4 || (format != 0 && !g_.bc) || width == 0 || height == 0) return false;
    levels = std::min(8u, std::max(1u, levels));
    // Each level's place in `data`.
    std::vector<VkBufferImageCopy> copies;
    VkDeviceSize at = 0;
    for (std::uint32_t n = 0; n < levels; ++n) {
        const std::uint32_t w = std::max(1u, width >> n), h = std::max(1u, height >> n);
        const VkDeviceSize size = format == 0 ? VkDeviceSize(w) * h * 4
                                              : VkDeviceSize((w + 3) / 4) * ((h + 3) / 4) * (format == 1 ? 8 : 16);
        if (at + size > bytes) break;
        VkBufferImageCopy copy{};
        copy.bufferOffset = at;
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, n, 0, 1};
        copy.imageExtent = {w, h, 1};
        copies.push_back(copy);
        at += size;
    }
    if (copies.empty()) return false;
    Flush();
    auto old = replacements_.find(id);
    if (old != replacements_.end()) {
        replacement_bytes_ -= old->second.bytes;
        DestroyTexture(old->second);
        replacements_.erase(old);
    }
    Texture texture;
    if (!MakeImage(texture.image, width, height, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   kFormats[format], GsScale{}, std::uint32_t(copies.size()))) {
        DestroyTexture(texture);
        return false;
    }
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    void* mapped = Staging(at, &buffer, &offset);
    if (!mapped) {
        DestroyTexture(texture);
        return false;
    }
    std::memcpy(mapped, data, std::size_t(at));
    for (VkBufferImageCopy& copy : copies) copy.bufferOffset += offset;
    Image& t = texture.image;
    g_.Record([&](VkCommandBuffer cmd) {
        Transition(cmd, t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT);
        vkCmdCopyBufferToImage(cmd, buffer, t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               std::uint32_t(copies.size()), copies.data());
        g_.Mark(cmd, kProfUpload);
        Transition(cmd, t, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT,
                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    });
    texture.replaced = 0x100u | (std::uint32_t(copies.size()) - 1) << 9;
    texture.last_used = frame_;
    texture.bytes = at;
    replacement_bytes_ += at;
    replacements_[id] = texture;
    return true;
}

void VulkanGsRenderer::EvictReplacements() {
    if (replacement_bytes_ <= kReplacementBudget) return;
    // The longest undrawn first, down to three quarters of the budget; none
    // drawn this frame or the one before.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> by_age;     // last_used, id
    for (const auto& [id, texture] : replacements_) by_age.emplace_back(texture.last_used, id);
    std::sort(by_age.begin(), by_age.end());
    for (const auto& [used, id] : by_age) {
        if (replacement_bytes_ <= kReplacementBudget / 4 * 3 || used + 2 > frame_) break;
        auto found = replacements_.find(id);
        replacement_bytes_ -= found->second.bytes;
        DestroyTexture(found->second);
        replacements_.erase(found);
    }
}

void VulkanGsRenderer::DestroyTexture(Texture texture) {
    // Recorded draws may still sample it: it goes after they have run.
    VkDevice device = g_.device;
    VkDescriptorPool pool = pool_;
    g_.AfterSubmit([this, device, pool, texture]() mutable {
        for (VkDescriptorSet& set : texture.sets)
            if (set) vkFreeDescriptorSets(device, pool, 1, &set);
        if (texture.image.storage) vkFreeDescriptorSets(device, texture_storage_pool_, 1, &texture.image.storage);
        if (texture.image.view) vkDestroyImageView(device, texture.image.view, nullptr);
        if (texture.image.image) vkDestroyImage(device, texture.image.image, nullptr);
        if (texture.image.memory)
            FreeImageMemory(texture.image.memory, texture.image.offset, texture.image.piece_class,
                            texture.image.memory_type);
    });
}

Texture* VulkanGsRenderer::TextureImage(std::uint64_t key, std::uint32_t width, std::uint32_t height) {
    Texture& texture = textures_[key];
    if (texture.image.width != width || texture.image.height != height) {
        if (texture.image.image) g_.Submit("a texture resized");   // recorded draws may still sample it
        for (VkDescriptorSet& set : texture.sets)
            if (set) {
                vkFreeDescriptorSets(g_.device, pool_, 1, &set);
                set = VK_NULL_HANDLE;
            }
        if (texture.image.storage) vkFreeDescriptorSets(g_.device, texture_storage_pool_, 1, &texture.image.storage);
        texture.image.storage = VK_NULL_HANDLE;
        DestroyImage(texture.image);
        auto pooled = texture_pool_.find(std::uint64_t(width) << 32 | height);
        if (pooled != texture_pool_.end() && !pooled->second.empty()) {
            texture = pooled->second.back();
            pooled->second.pop_back();
            --pooled_textures_;
            return &texture;
        }
        if (!MakeImage(texture.image, width, height,
                       VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                           (decode_image_pipeline_ ? VK_IMAGE_USAGE_STORAGE_BIT : 0)))
            return nullptr;
    }
    return &texture;
}

void VulkanGsRenderer::TextureFromMemory(std::uint64_t key, const GsTextureDecode& d) {
    // PS2HOST_GPU_WHATIF_NO_REDECODE=1 (diagnosis only - WRONG pictures): a texture that has an image already is
    // not decoded again - no flush, pass end, barriers or dispatch for it: what the re-decodes mid-frame cost at most
    // (God of War II's lightning: ~180 a frame, 166 of its 279 passes ended by them, P 2026-12-10).
    static const bool what_if_no_redecode = std::getenv("PS2HOST_GPU_WHATIF_NO_REDECODE") != nullptr;
    if (what_if_no_redecode) {
        const auto found = textures_.find(key);
        if (found != textures_.end() && found->second.image.image) return;
    }
    Flush();                        // what is pending may sample the old contents
    // Mipmap levels below level 0, each at the left edge (gs.frag's Texel).
    const std::uint32_t levels = std::min(7u, std::max(1u, d.levels));
    std::uint32_t height = 0;
    for (std::uint32_t n = 0; n < levels; ++n) height += std::max(1u, d.th >> n);
    // Sampled by draws since it was last decoded: the key takes another image (the pool's, or a new one),
    // the old one going once those draws have run - the decode then waits for none of them (a driver's
    // buffer renaming). PS2HOST_GPU_NO_RENAME=1: decoded over the same image (waiting for the draws).
#if PS2HOST_NO_TIER_E
    static const bool no_rename = false;
#else
    static const bool no_rename = std::getenv("PS2HOST_GPU_NO_RENAME") != nullptr;
#endif
    bool after_draws = false;       // the image's last users include draws not waited for
    // A partial re-decode (GsTextureDecode::part_*): into the image the key holds, at its size, with a
    // storage view - else all of [0, decode_w/h) as below.
    bool part_kept = false;
    if (d.part_x1 && levels == 1 && decode_image_pipeline_ && d.part_x0 < d.part_x1 && d.part_y0 < d.part_y1) {
        if (auto found = textures_.find(key); found != textures_.end() && found->second.image.image &&
                                              found->second.image.width == d.tw && found->second.image.height == height &&
                                              (found->second.image.usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
                                              !found->second.replacement) {
            part_kept = true;
            after_draws = found->second.sampled;    // draws recorded before may still sample the texels replaced
        }
    }
    if (!part_kept)
    if (auto found = textures_.find(key); found != textures_.end() && found->second.image.image &&
                                          found->second.sampled) {
        // Only a decode of all of it: a part decoded (decode_w x decode_h) into a fresh image leaves the rest of
        // it another texture's - God of War II's HUD (PSMT8H at D1C, decoded again every picture as the GPU draws
        // over its blocks) sampled texels there: a flat brown box, magenta soldiers. P1's R10 (NO_RENAME) clean,
        // R11 / R12 not (2026-11-26). Decoded over its own image instead, as NO_RENAME does.
        const bool whole = !(d.decode_w && d.decode_h && levels == 1 && (d.decode_w < d.tw || d.decode_h < height));
        if (!no_rename && whole && decode_image_pipeline_ && found->second.image.width == d.tw &&
            found->second.image.height == height) {
            Texture old = found->second;
            found->second = Texture{};
            RetireTexture(old);
        } else {
            after_draws = true;
        }
    }
    Texture* texture = TextureImage(key, d.tw, height);
    if (!texture) return;
    texture->replacement = 0;
    texture->sampled = false;
    Image& t = texture->image;
    // Straight into the image where it can be (see decode_image_pipeline_):
    // one barrier for what wrote local memory and the CLUT before, the
    // image's layout changes around the levels' dispatches - not a staging
    // buffer, a copy and two full barriers a level, which on an integrated
    // GPU were more than half its frame.
    const VkDescriptorSet direct =
        decode_image_pipeline_ && (t.usage & VK_IMAGE_USAGE_STORAGE_BIT) ? TextureStorageSet(t) : VK_NULL_HANDLE;
    if (d.clut) clut_pending_rows_ = 0;     // the whole CLUT written below: rows set before it are behind it
    if (direct) {
        g_.Record([&](VkCommandBuffer cmd) {
            UploadPendingClut(cmd);
            // Local memory and the CLUT as transfers and compute wrote them (drawing writes neither).
            BuffersWrittenBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            if (d.clut) {
                if (clut_read_ || FullBarriers()) MemoryBarrier(cmd);       // draws read the old CLUT
                else BuffersWrittenBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);   // decodes did
                clut_read_ = false;
                vkCmdUpdateBuffer(cmd, clut_, 0, 1024, d.clut);
                BuffersWrittenBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                      VK_ACCESS_SHADER_READ_BIT);
            }
            drawn_ = DrawState{};
            // PS2HOST_GPU_RENAME_FULL_BARRIER=1 (diagnosis): a renamed image's decode waits as a decode over the
            // same image does.
            static const bool full_barrier = std::getenv("PS2HOST_GPU_RENAME_FULL_BARRIER") != nullptr;
            if (full_barrier) MemoryBarrier(cmd);
            if (after_draws || full_barrier)
                Transition(cmd, t, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            else
                TransitionAfterCompute(cmd, t, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT,
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            // PS2HOST_GPU_RENAME_CLEAR=1 (diagnosis): a renamed image magenta before its decode - texels a draw
            // samples that no decode wrote show.
            static const bool rename_clear = std::getenv("PS2HOST_GPU_RENAME_CLEAR") != nullptr;
            if (rename_clear && !after_draws) {
                MemoryBarrier(cmd);
                const VkClearColorValue magenta{{1.0f, 0.0f, 1.0f, 1.0f}};
                const VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdClearColorImage(cmd, t.image, VK_IMAGE_LAYOUT_GENERAL, &magenta, 1, &all);
                MemoryBarrier(cmd);
            }
            const VkDescriptorSet sets[2] = {swizzle_set_, direct};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, decode_image_pipeline_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, swizzle_image_layout_, 0, 2, sets, 0, nullptr);
            std::uint32_t y = 0;
            for (std::uint32_t n = 0; n < levels; ++n) {
                const std::uint32_t w = std::max(1u, d.tw >> n), h = std::max(1u, d.th >> n);
                DecodeParams params{n ? d.level_tbp[n] : d.tbp, n ? std::max(1u, d.level_tbw[n]) : d.tbw, d.psm,
                                    w, h, d.wms, d.wmt, d.minu >> n, d.maxu >> n, d.minv >> n, d.maxv >> n,
                                    d.texa_lo, d.ta1, d.csa};
                params.row0 = y;
                params.mode = d.indices ? 3u : 0u;      // 3: a palettized texture's indices (gs.frag's CLUT)
                vkCmdPushConstants(cmd, swizzle_image_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof params, &params);
                ++g_dispatches;
                // Only the part the draws sample (decode_w x decode_h, level 0 of a single level): ZOE's 512x512
                // upload slots, decoded ~170 times a picture, were 58 % of the GPU's time in a fight.
                const bool part = levels == 1 && d.decode_w && d.decode_h;
                const std::uint32_t dw = part ? std::min(w, d.decode_w) : w, dh = part ? std::min(h, d.decode_h) : h;
                if (part_kept) {
                    // Only the rectangle drawn over (its texels kept elsewhere: the image was not renamed).
                    params.x0 = std::min(d.part_x0, w);
                    params.y0 = std::min(d.part_y0, h);
                    const std::uint32_t x1 = std::min(d.part_x1, w), y1 = std::min(d.part_y1, h);
                    vkCmdPushConstants(cmd, swizzle_image_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof params,
                                       &params);
                    ++g_partial_decodes;
                    g_partial_texels += std::uint64_t(x1 - params.x0) * (y1 - params.y0);
                    vkCmdDispatch(cmd, (x1 - params.x0 + 7) / 8, (y1 - params.y0 + 7) / 8, 1);
                } else {
                    vkCmdDispatch(cmd, (dw + 7) / 8, (dh + 7) / 8, 1);
                }
                g_.Mark(cmd, kProfDecode);
                y += h;
            }
            // Only the decode wrote it: the draws after wait for that alone.
            TransitionAfterCompute(cmd, t, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT,
                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        });
        return;
    }
    g_.Record([&](VkCommandBuffer cmd) {
        UploadPendingClut(cmd);
        MemoryBarrier(cmd);
        if (d.clut) vkCmdUpdateBuffer(cmd, clut_, 0, 1024, d.clut);
        MemoryBarrier(cmd);
        drawn_ = DrawState{};
        std::uint32_t y = 0;
        for (std::uint32_t n = 0; n < levels; ++n) {
            const std::uint32_t w = std::max(1u, d.tw >> n), h = std::max(1u, d.th >> n);
            DecodeParams params{n ? d.level_tbp[n] : d.tbp, n ? std::max(1u, d.level_tbw[n]) : d.tbw, d.psm,
                                w, h, d.wms, d.wmt, d.minu >> n, d.maxu >> n, d.minv >> n, d.maxv >> n,
                                d.texa_lo, d.ta1, d.csa};
            params.mode = d.indices ? 3u : 0u;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, decode_pipeline_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, swizzle_layout_, 0, 1, &swizzle_set_, 0,
                                    nullptr);
            vkCmdPushConstants(cmd, swizzle_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof params, &params);
            ++g_dispatches;
            const bool part = levels == 1 && d.decode_w && d.decode_h;     // as the direct path above
            const std::uint32_t dw = part ? std::min(w, d.decode_w) : w, dh = part ? std::min(h, d.decode_h) : h;
            vkCmdDispatch(cmd, (dw + 7) / 8, (dh + 7) / 8, 1);
            g_.Mark(cmd, kProfDecode);
            MemoryBarrier(cmd);
            Transition(cmd, t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT);
            VkBufferImageCopy copy{};
            copy.bufferRowLength = w;
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageOffset = {0, std::int32_t(y), 0};
            copy.imageExtent = {std::min(dw, t.width), std::min(dh, t.height - y), 1};
            vkCmdCopyBufferToImage(cmd, linear_, t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
            g_.Mark(cmd, kProfDecode);
            y += h;
            // The next level's decode writes where this copy reads.
            if (n + 1 < levels) MemoryBarrier(cmd);
        }
        Transition(cmd, t, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT,
                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::ClutFromMemory(const GsClutLoad& load) {
    Flush();                        // what is pending may draw the CLUT, or sample through the old one
    DecodeParams params{load.cbp, 1, load.cpsm, load.eight ? 256u : 16u, 1, 0, 0, 0, 0, 0, 0,
                        load.texa_lo, load.ta1, load.csa};
    params.mode = 1;
    g_.Record([&](VkCommandBuffer cmd) {
        UploadPendingClut(cmd);     // rows set before this load, in order (it may write over some)
        MemoryBarrier(cmd);
        drawn_ = DrawState{};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, decode_pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, swizzle_layout_, 0, 1, &swizzle_set_, 0,
                                nullptr);
        vkCmdPushConstants(cmd, swizzle_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof params, &params);
        vkCmdDispatch(cmd, (params.tw + 7) / 8, 1, 1);
        g_.Mark(cmd, kProfDecode);
        MemoryBarrier(cmd);
    });
}

/* CLUT rows from the CPU wait here until something on the GPU reads the CLUT: a texture's decode, a CLUT load
   (ClutFromMemory, which writes after them), a target drawn through it as PSMT8H. Written at once, each update
   ended the render pass (a transfer): in ZOE US's explosions 65 % of all passes (4,705 of 7,286 in 9
   pictures), most of them for a CLUT nothing decoded with - the texture was found decoded already. */
void VulkanGsRenderer::ClutRows(const std::uint32_t* clut, std::uint32_t rows) {
    rows &= 0xFFFF;
    if (!rows) return;
    Flush();                        // what is pending samples through the old rows
    for (std::uint32_t r = 0; r < 16; ++r)
        if (rows >> r & 1) std::memcpy(clut_pending_ + r * 16, clut + r * 16, 64);
    clut_pending_rows_ |= rows;
}

void VulkanGsRenderer::ClutVersion(std::uint64_t version, const std::uint32_t* entries) {
    if (version == clut_version_) return;
    static const bool what_if = std::getenv("PS2HOST_GPU_WHATIF_MERGE") != nullptr;    // (SameBatch's)
    if (!g_clut_per_primitive) {    // (each primitive's own otherwise: PackedVertex::clut)
        if (!pending_.empty() && !what_if) ++g_clut_flushes;
        if (!what_if) Flush();      // what is pending draws with the CLUT before
    }
    clut_version_ = version;
    std::memcpy(clut_version_entries_, entries, sizeof clut_version_entries_);
}

/* The current CLUT (ClutVersion) in the ring's part for the recording under way, placed there if it is
   not yet: its first entry. Called while recording (the recording's id is the one its draws go into). */
std::uint32_t VulkanGsRenderer::ClutRingEntry() {
    // Diagnosis (P 2026-12-11, God of War II's dark hand at 5 slots with prompt icons, right with baked CLUTs):
    // PS2HOST_GPU_CLUT_RING_WAIT=1 - all the GPU's work waited for before a part is filled again (no part
    // written while any draw may read it); PS2HOST_GPU_CLUT_RING_FRESH=1 - every primitive's CLUT placed anew
    // (no lookup of one placed before).
    static const bool ring_wait = std::getenv("PS2HOST_GPU_CLUT_RING_WAIT") != nullptr;
    static const bool ring_fresh = std::getenv("PS2HOST_GPU_CLUT_RING_FRESH") != nullptr;
    if (ring_wait && g_.filling_id() != clut_ring_recording_) g_.Submit("CLUT ring wait (diagnosis)");
    if (ring_fresh) clut_last_generation_ = 0;
    if (g_.filling_id() != clut_ring_recording_) {
        clut_ring_recording_ = g_.filling_id();
        clut_ring_used_ = 0;
        if (++clut_ring_generation_ == 0) {         // (wrapped: every slot's stamp cleared once)
            for (ClutPlaced& p : clut_ring_placed_) p.generation = 0;
            clut_ring_generation_ = 1;
        }
    }
    if (clut_last_generation_ == clut_ring_generation_ && clut_last_version_ == clut_version_) return clut_last_entry_;
    const std::uint32_t part = std::uint32_t(g_.slot()) * kClutRingVersions * 256;
    std::uint32_t slot = std::uint32_t((clut_version_ * 0x9E3779B97F4A7C15ull) >> 40) & (kClutPlacedSlots - 1);
    while (!ring_fresh && clut_ring_placed_[slot].generation == clut_ring_generation_) {
        if (clut_ring_placed_[slot].version == clut_version_) {
            clut_last_version_ = clut_version_;
            clut_last_entry_ = clut_ring_placed_[slot].entry;
            clut_last_generation_ = clut_ring_generation_;
            return clut_last_entry_;
        }
        slot = (slot + 1) & (kClutPlacedSlots - 1);
    }
    if (clut_ring_used_ == kClutRingVersions) {
        // The part full within one recording (thousands of CLUTs): its first CLUTs written over - the draws
        // that read them recorded already, and this recording's CLUTs placed again from the start would
        // change what they read. Never seen; the last CLUT is shared instead (a picture wrong, not a crash).
        static int complaints = 0;
        if (complaints++ < 3) std::fprintf(stderr, "[ps2gpu] the CLUT ring's part is full (%u CLUTs)\n", kClutRingVersions);
        return part + (kClutRingVersions - 1) * 256;
    }
    const std::uint32_t entry = part + clut_ring_used_++ * 256;
    std::memcpy(clut_ring_mapped_ + entry, clut_version_entries_, 1024);
    clut_ring_placed_[slot] = ClutPlaced{clut_version_, entry, clut_ring_generation_};
    clut_last_version_ = clut_version_;
    clut_last_entry_ = entry;
    clut_last_generation_ = clut_ring_generation_;
    return entry;
}

void VulkanGsRenderer::UploadPendingClut(VkCommandBuffer cmd) {
    if (!clut_pending_rows_) return;
    // Draws that read the old CLUT (PSMT8H, clut_read_) before the write: all of it, as ever; else only the
    // decodes (compute) and transfers before.
    if (clut_read_ || FullBarriers()) MemoryBarrier(cmd);
    else BuffersWrittenBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    clut_read_ = false;
    for (std::uint32_t r = 0; r < 16;) {
        if (!(clut_pending_rows_ >> r & 1)) {
            ++r;
            continue;
        }
        std::uint32_t e = r;
        while (e < 16 && (clut_pending_rows_ >> e & 1)) ++e;
        vkCmdUpdateBuffer(cmd, clut_, VkDeviceSize(r) * 64, VkDeviceSize(e - r) * 64, clut_pending_ + r * 16);
        r = e;
    }
    clut_pending_rows_ = 0;
    // For its readers: decodes and CLUT loads (compute), PSMT8H draws (fragment).
    BuffersWrittenBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

void VulkanGsRenderer::UploadTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm,
                                    const std::uint32_t* pixels, std::uint32_t width, std::uint32_t height) {
    Flush();                        // what is pending draws into the old contents first
    GsDrawState state;
    state.fbp = fbp;
    state.fbw = fbw;
    state.psm = psm;
    state.width = width;
    state.height = height;
    Image* t = TargetFor(state);
    const std::uint32_t w = std::min(width, t->width), h = std::min(height, t->height);
    const VkDeviceSize bytes = VkDeviceSize(w) * h * 4;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    void* mapped = Staging(bytes, &buffer, &offset);
    if (!mapped) return;
    for (std::uint32_t y = 0; y < h; ++y)
        std::memcpy(static_cast<std::uint8_t*>(mapped) + std::size_t(y) * w * 4, pixels + std::size_t(y) * width,
                    std::size_t(w) * 4);
    g_.Record([&](VkCommandBuffer cmd) {
        Transition(cmd, *t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy copy{};
        copy.bufferOffset = offset;
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {w, h, 1};
        vkCmdCopyBufferToImage(cmd, buffer, t->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        g_.Mark(cmd, kProfUpload);
    });
}

void VulkanGsRenderer::ReleaseTexture(std::uint64_t key) {
    auto found = textures_.find(key);
    if (found == textures_.end()) return;
    Flush();
    Texture texture = found->second;
    textures_.erase(found);
    RetireTexture(texture);
}

/* A texture's image no longer named by its key: once the draws recorded so far have run, into the pool
   (by size) or away. */
void VulkanGsRenderer::RetireTexture(Texture texture) {
    texture.replacement = 0;
    texture.sampled = false;
    // Recorded draws may still sample it: it goes after they have run - into
    // the pool, or away.
    if (texture.image.image && pooled_textures_ < kPooledTextures) {
        ++pooled_textures_;
        g_.AfterSubmit([this, texture] {
            texture_pool_[std::uint64_t(texture.image.width) << 32 | texture.image.height].push_back(texture);
        });
        return;
    }
    VkDevice device = g_.device;
    VkDescriptorPool pool = pool_;
    g_.AfterSubmit([this, device, pool, texture]() mutable {
        for (VkDescriptorSet& set : texture.sets)
            if (set) vkFreeDescriptorSets(device, pool, 1, &set);
        if (texture.image.storage) vkFreeDescriptorSets(device, texture_storage_pool_, 1, &texture.image.storage);
        if (texture.image.view) vkDestroyImageView(device, texture.image.view, nullptr);
        if (texture.image.image) vkDestroyImage(device, texture.image.image, nullptr);
        if (texture.image.memory)
            FreeImageMemory(texture.image.memory, texture.image.offset, texture.image.piece_class,
                            texture.image.memory_type);
    });
}

Image* VulkanGsRenderer::TargetFor(const GsDrawState& state) {
    Image& t = targets_[Key{state.fbp, state.fbw, state.psm}];
    if (t.image) return &t;
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                    (WhatIfNoStorage() ? 0u : VK_IMAGE_USAGE_STORAGE_BIT);
    const GsScale scale = NativeListed(state.fbp) ? GsScale{} : ScaleOf(state.width);
    if (!MakeImage(t, state.width, state.height, usage, VK_FORMAT_R8G8B8A8_UNORM, scale) && scale.Upscaled()) {
        // Out of device memory at the internal resolution: at the PS2's own for now; the bridge goes back
        // to the last scale that ran (TakeScaleFailure) and every image comes again at it.
        DestroyImage(t);
        scale_failed_ = true;
        MakeImage(t, state.width, state.height, usage, VK_FORMAT_R8G8B8A8_UNORM, GsScale{});
    }
    // Local memory starts as zeros.
    g_.Record([&](VkCommandBuffer cmd) {
        Transition(cmd, t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT);
        const VkClearColorValue zero{};
        const VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &all);
        g_.Mark(cmd, kProfClear);
    });
    return &t;
}

Image* VulkanGsRenderer::DepthFor(std::uint32_t key, std::uint32_t width, std::uint32_t height) {
    Image& d = depths_[Key{key, width, height}];
    if (d.image) return &d;
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    const GsScale scale = key >= kNativeDepth ? GsScale{} : ScaleOf(width);
    if (!MakeImage(d, width, height, usage, DepthFormat(), scale) && scale.Upscaled()) {
        DestroyImage(d);            // (as TargetFor)
        scale_failed_ = true;
        MakeImage(d, width, height, usage, DepthFormat(), GsScale{});
    }
    // Local memory starts as zeros: the farthest Z.
    g_.Record([&](VkCommandBuffer cmd) {
        Transition(cmd, d, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT);
        const VkClearDepthStencilValue zero{0.0f, 0};
        const VkImageSubresourceRange all{d.aspect, 0, 1, 0, 1};
        vkCmdClearDepthStencilImage(cmd, d.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &all);
        g_.Mark(cmd, kProfClear);
    });
    return &d;
}

void VulkanGsRenderer::UploadDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height,
                                   const std::uint32_t* z) {
    Flush();
    Image* d = DepthFor(zbp, width, height);
    const VkDeviceSize bytes = VkDeviceSize(width) * height * 4;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    void* mapped = Staging(bytes, &buffer, &offset);
    if (!mapped) return;
    float* out = static_cast<float*>(mapped);
    for (std::size_t i = 0; i < std::size_t(width) * height; ++i) out[i] = float(double(z[i]) / 4294967296.0);
    g_.Record([&](VkCommandBuffer cmd) {
        Transition(cmd, *d, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy copy{};
        copy.bufferOffset = offset;
        copy.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
        copy.imageExtent = {width, height, 1};
        vkCmdCopyBufferToImage(cmd, buffer, d->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        g_.Mark(cmd, kProfUpload);
    });
}

void VulkanGsRenderer::DrawTop(const GsDrawState& state, const GsVertex* v, std::size_t count, bool same_input) {
    // An alpha test the vertices decide (no texel alpha: untextured, or TCC 0 - the alpha is the vertex's, the
    // pixels' between theirs): all pass - no test (one pass, no two-pass batch break); all fail with AFAIL
    // FB_ONLY - the colour without the test, depth not written. The same pixels (ZOE's boss fight, 2026-11-22:
    // ~58 % of its ~720 two-pass breaks a frame were TCC 0 at vertex alpha 0x80 against GEQUAL 0x40).
    // (PS2HOST_GPU_NO_TEXEL_ALPHA_FOLD=1: only the vertices' - no texel alpha.)
    // With texel alpha whose range the bridge knows (a palette's CLUT rows): the pixel's alpha's range from the
    // texels' and the vertices' by TFX - MODULATE At * Af / 128, DECAL and HIGHLIGHT2 At, HIGHLIGHT At + Af -
    // widened by one each way (the shader's rounding).
    const bool texel_alpha = state.textured && state.tcc;
    if (state.alpha_test && state.atst != 1 && count >= 3 &&
        (!texel_alpha || (!env_.no_texel_fold && state.tex_alpha_lo <= state.tex_alpha_hi))) {
        int amin = 255, amax = 0;
        for (std::size_t i = 0; i < count; ++i) amin = std::min<int>(amin, v[i].a), amax = std::max<int>(amax, v[i].a);
        if (texel_alpha) {
            const int tlo = state.tex_alpha_lo, thi = state.tex_alpha_hi;
            switch (state.tfx) {
                case TextureFunction::Modulate: amin = tlo * amin / 128, amax = thi * amax / 128; break;
                case TextureFunction::Highlight: amin = tlo + amin, amax = thi + amax; break;
                default: amin = tlo, amax = thi; break;
            }
            amin = std::clamp(amin - 1, 0, 255);
            amax = std::clamp(amax + 1, 0, 255);
        }
        // Every alpha in [amin, amax] passing, or failing: from the range's ends (each test is monotone in the
        // alpha, or an equality) - the same answers as asking every alpha in turn, which was ~15 % of God of War
        // II's renderer thread at 120 Hz, up to 256 a primitive (P1's --sample-render, 2026-11-27). An empty range
        // (amin > amax) passes and fails at once, as the loop over none did.
        const int ref = int(state.aref & 0xFF);
        bool all_pass = true, all_fail = true;
        if (amin <= amax) {
            switch (state.atst) {
                case 0: all_pass = false; all_fail = true; break;                          // NEVER
                case 2: all_pass = amax < ref; all_fail = amin >= ref; break;              // LESS
                case 3: all_pass = amax <= ref; all_fail = amin > ref; break;              // LEQUAL
                case 4: all_pass = amin == ref && amax == ref; all_fail = ref < amin || ref > amax; break;  // EQUAL
                case 5: all_pass = amin >= ref; all_fail = amax < ref; break;              // GEQUAL
                case 6: all_pass = amin > ref; all_fail = amax <= ref; break;              // GREATER
                case 7: all_pass = ref < amin || ref > amax; all_fail = amin == ref && amax == ref; break;  // NOTEQUAL
                default: all_pass = true; all_fail = false; break;                         // ALWAYS
            }
        }
        if (!env_.no_atest_fold && (all_pass || (all_fail && state.afail == 1))) {
            if (env_.count) ++g_prim_paths[0];         // (each counted again by the way its folded state takes)
            // The folded state kept (folded_): the last call's, of the same state and fold, as it is - no copy, and
            // DrawCore told its bytes are its last state's.
            const int fold = all_pass ? 1 : 2;
            const bool reuse = same_input && last_fold_ == fold;
            if (!reuse) [&]() GS_OUT_OF_LINE {          // (out of line: the copy not in this frame)
                folded_ = state;
                folded_.alpha_test = false;
                folded_.atst = 1;
                folded_.aref = 0;
                folded_.afail = 0;
                if (!all_pass) folded_.depth_write = false;
            }();
            last_fold_ = fold;
            DrawCore(folded_, v, count, reuse);
            return;
        }
    }
    const bool core_same = same_input && last_fold_ == 0;
    last_fold_ = 0;
    DrawCore(state, v, count, core_same);
}

#if defined(__SSE2__) || defined(_M_X64)
/* DrawCore's snap test (below) four triangles at a time, one a lane, and without a division (P 2026-12-11: the
   test a triangle at a time, its six divisions, 18 % of God of War II's renderer thread in the fight, P1's
   --sample-render with TEXTURE FILTERING fast - the renderer thread and the GPU the chain there). Whether any of
   the `tris` triangles from `v` (a list, three vertices each) may need the snap: q of no one sign, or each of its
   four texel steps' ranges within 1/8 of a copy's. The same bound as the test a triangle at a time, the
   divisions by det and q^2 (both of a known sign) multiplied to the other side instead: the same answer but at a
   bound's last bit - 1/8 against the shader's 1/64 (PS2HOST_GPU_SNAP_CHECK=1 runs both and says where they
   differ). A last group of fewer than four repeats its last triangle.
   Run over a whole batch's vertices when it is flushed (FlushOne, snap_runs_), not a draw at a time: God of War II
   draws a triangle a draw - four lanes of one triangle cost more than the test a triangle at a time (P1's bench
   and sample on 4b9a148: no gain, SnapAnyFour 19 %). A vertex: GsVertex or PackedVertex, x, y and s, t, q at
   the start of two quads of its own. */
static_assert(sizeof(GsVertex) == 32 && offsetof(GsVertex, s) == 16, "SnapAnyFour loads a vertex as two quads");
static_assert(offsetof(PackedVertex, s) + 16 <= sizeof(PackedVertex), "SnapAnyFour loads a vertex as two quads");
template <class V>
GS_OUT_OF_LINE static bool SnapAnyFour(const V* v, std::size_t tris, float tw, float th) {
    const __m128 sign = _mm_set1_ps(-0.0f), tiny = _mm_set1_ps(1e-6f), zero = _mm_setzero_ps();
    const __m128 vtw = _mm_set1_ps(tw), vth = _mm_set1_ps(th);
    const __m128 e = _mm_set1_ps(0.125f), one = _mm_set1_ps(1.0f);
    const __m128 one_lo = _mm_sub_ps(one, e), one_hi = _mm_add_ps(one, e), zero_lo = _mm_sub_ps(zero, e);
    for (std::size_t t = 0; t < tris; t += 4) {
        const V* tri[4];
        for (std::size_t i = 0; i < 4; ++i) tri[i] = v + 3 * std::min(t + i, tris - 1);
        __m128 X[3], Y[3], S[3], T[3], Q[3];
        for (int c = 0; c < 3; ++c) {
            __m128 a0 = _mm_loadu_ps(&tri[0][c].x), a1 = _mm_loadu_ps(&tri[1][c].x);
            __m128 a2 = _mm_loadu_ps(&tri[2][c].x), a3 = _mm_loadu_ps(&tri[3][c].x);
            _MM_TRANSPOSE4_PS(a0, a1, a2, a3);
            X[c] = a0, Y[c] = a1;
            __m128 b0 = _mm_loadu_ps(&tri[0][c].s), b1 = _mm_loadu_ps(&tri[1][c].s);
            __m128 b2 = _mm_loadu_ps(&tri[2][c].s), b3 = _mm_loadu_ps(&tri[3][c].s);
            _MM_TRANSPOSE4_PS(b0, b1, b2, b3);
            S[c] = b0, T[c] = b1, Q[c] = b2;
        }
        const __m128 ax = _mm_sub_ps(X[1], X[0]), ay = _mm_sub_ps(Y[1], Y[0]);
        const __m128 bx = _mm_sub_ps(X[2], X[0]), by = _mm_sub_ps(Y[2], Y[0]);
        const __m128 det = _mm_sub_ps(_mm_mul_ps(ax, by), _mm_mul_ps(bx, ay));
        const __m128 det_sign = _mm_and_ps(det, sign), det_abs = _mm_andnot_ps(sign, det);
        const __m128 valid = _mm_cmpnlt_ps(det_abs, tiny);     // (|det| < 1e-6: no area, no pixels)
        // The gradients times det: (a * by - b * ay, ax * b - bx * a) of s, t and q.
        auto grad = [&](const __m128* f, __m128& gx, __m128& gy) {
            const __m128 a = _mm_sub_ps(f[1], f[0]), b = _mm_sub_ps(f[2], f[0]);
            gx = _mm_sub_ps(_mm_mul_ps(a, by), _mm_mul_ps(b, ay));
            gy = _mm_sub_ps(_mm_mul_ps(ax, b), _mm_mul_ps(bx, a));
        };
        __m128 sx, sy, tx, ty, qx, qy;
        grad(S, sx, sy);
        grad(T, tx, ty);
        grad(Q, qx, qy);
        const __m128 qlo = _mm_min_ps(_mm_min_ps(Q[0], Q[1]), Q[2]), qhi = _mm_max_ps(_mm_max_ps(Q[0], Q[1]), Q[2]);
        const __m128 q_bad = _mm_andnot_ps(_mm_or_ps(_mm_cmpgt_ps(qlo, zero), _mm_cmplt_ps(qhi, zero)),
                                           _mm_castsi128_ps(_mm_set1_epi32(-1)));
        const __m128 alo = _mm_andnot_ps(sign, qlo), ahi = _mm_andnot_ps(sign, qhi);
        const __m128 aq_lo = _mm_min_ps(alo, ahi), aq_hi = _mm_max_ps(alo, ahi);
        // q^2's ends times |det|: the step (fd q - f qd) / (det q^2) * scale within [lo, hi] somewhere over the
        // triangle as (fd q - f qd) * scale * sign(det) reaches lo |det| q^2 / hi |det| q^2 at some end of q^2.
        const __m128 d_lo = _mm_mul_ps(det_abs, _mm_mul_ps(aq_lo, aq_lo)), d_hi = _mm_mul_ps(det_abs, _mm_mul_ps(aq_hi, aq_hi));
        auto steps_near = [&](const __m128* f, __m128 fd, __m128 qd, __m128 scale, __m128 lo, __m128 hi) {
            __m128 n[3];
            for (int k = 0; k < 3; ++k)
                n[k] = _mm_xor_ps(_mm_mul_ps(_mm_sub_ps(_mm_mul_ps(fd, Q[k]), _mm_mul_ps(f[k], qd)), scale), det_sign);
            const __m128 nlo = _mm_min_ps(_mm_min_ps(n[0], n[1]), n[2]), nhi = _mm_max_ps(_mm_max_ps(n[0], n[1]), n[2]);
            const __m128 up = _mm_or_ps(_mm_cmpge_ps(nhi, _mm_mul_ps(lo, d_lo)), _mm_cmpge_ps(nhi, _mm_mul_ps(lo, d_hi)));
            const __m128 down = _mm_or_ps(_mm_cmple_ps(nlo, _mm_mul_ps(hi, d_lo)), _mm_cmple_ps(nlo, _mm_mul_ps(hi, d_hi)));
            return _mm_and_ps(up, down);
        };
        __m128 copy = steps_near(S, sx, qx, vtw, one_lo, one_hi);
        copy = _mm_and_ps(copy, steps_near(S, sy, qy, vtw, zero_lo, e));
        copy = _mm_and_ps(copy, steps_near(T, tx, qx, vth, zero_lo, e));
        copy = _mm_and_ps(copy, steps_near(T, ty, qy, vth, one_lo, one_hi));
        if (_mm_movemask_ps(_mm_and_ps(valid, _mm_or_ps(q_bad, copy)))) return true;
    }
    return false;
}
#endif

void VulkanGsRenderer::DrawCore(const GsDrawState& state, const GsVertex* v, std::size_t count, bool same_input) {
    if (shuffle_pending_ || !shuffle_queue_.empty()) RecordShuffle();     // (the call itself 1-3 % a primitive)
    // What it covers, and the open batch it goes to (ChooseBatch: the one being filled after it).
    float box[4] = {1e30f, 1e30f, -1e30f, -1e30f};
    for (std::size_t i = 0; i < count; ++i) {
        box[0] = std::min(box[0], v[i].x), box[1] = std::min(box[1], v[i].y);
        box[2] = std::max(box[2], v[i].x), box[3] = std::max(box[3], v[i].y);
    }
    // Whether the state's bytes are the batch's: compared once a primitive here - ChooseBatch, the check below and
    // the store at the end each compared the whole state, ~16 % of God of War II's renderer thread (P1's
    // --sample-render, 2026-12-02). state_ stays as it is from here to the store (Flush swaps each batch back).
    // (DrawTrianglesSame: the state's bytes the last DrawCore's, and state_'s too unless a batch was swapped in since
    //  - SwapBatch clears state_is_last_core_: then the same, without the compare.)
    const bool known_same = same_input && state_is_last_core_;
    bool same;
    if (open_batches_ > 1 && count >= 3) ChooseBatch(state, box, same, known_same);
    else same = known_same || SameStateBytes(state, state_);
    if (!same && !SameBatch(state, state_, true)) {
        if (!pending_.empty()) {
            const BatchBreak why = BreakWhy(state, state_);
            ++g_batch_breaks[why];
            static const bool count_breaks = std::getenv("PS2HOST_GPU_COUNT") != nullptr;
            // (PS2HOST_GPU_COUNT's statistics out of line - a state's copy and their locals in DrawTriangles' own
            // frame made every primitive's prologue and epilogue dearer: ~6 % of God of War II's renderer thread.)
            if (count_breaks) [&]() GS_OUT_OF_LINE {
                static std::uint32_t fbp_before = ~0u;
                static std::uint64_t tex_before = ~0ull;
                if (why == kBreakTarget) {
                    ++g_target_why[state.fbp != state_.fbp ? 0 : state.fbmsk != state_.fbmsk ? 2 : 1];
                    if (state.fbp == state_.fbp && state.fbmsk != state_.fbmsk)
                        ++g_fbmsk_pairs[(std::uint64_t(state_.fbmsk) << 32) | state.fbmsk];
                    if (state.fbp != state_.fbp && state.fbp == fbp_before) ++g_target_why[3];
                } else if (why == kBreakTexture) {
                    GsDrawState same = state;
                    same.texture = state_.texture;
                    if (state.texture_target || state_.texture_target) ++g_texture_why[1];
                    else ++g_texture_why[SameBatch(same, state_) ? 0 : 2];
                    const GsDrawState& p = state_;
                    const GsDrawState& s = state;
                    std::uint32_t bits = 0;
                    bits |= (s.tfx != p.tfx || s.tcc != p.tcc) << 0;
                    bits |= (s.bilinear != p.bilinear || s.mip != p.mip) << 1;
                    bits |= (s.wms != p.wms || s.wmt != p.wmt || s.minu != p.minu || s.maxu != p.maxu ||
                             s.minv != p.minv || s.maxv != p.maxv) << 2;
                    bits |= (s.tw != p.tw || s.th != p.th) << 3;
                    bits |= (s.tex_format != p.tex_format || s.ta0 != p.ta0 || s.ta1 != p.ta1 || s.aem != p.aem) << 4;
                    bits |= (s.alpha_test != p.alpha_test || s.atst != p.atst || s.aref != p.aref ||
                             s.afail != p.afail) << 5;
                    bits |= (s.blend != p.blend || s.a != p.a || s.b != p.b || s.c != p.c || s.d != p.d ||
                             s.fix != p.fix || s.pabe != p.pabe) << 6;
                    bits |= (s.depth != p.depth || s.zbp != p.zbp || s.ztst != p.ztst ||
                             s.depth_write != p.depth_write) << 7;
                    bits |= (s.fog != p.fog || s.fogcol != p.fogcol || s.sprite != p.sprite ||
                             s.sprite_prim != p.sprite_prim || s.date != p.date) << 8;
                    ++g_texture_more[bits];
                    if (state.texture == tex_before) ++g_texture_why[3];
                }
                if (state.fbp != state_.fbp) fbp_before = state_.fbp;
                if (state.texture != state_.texture) tex_before = state_.texture;
            }();
        }
        FlushOne();     // (ChooseBatch parked the others; with one batch open, the same as Flush)
    }
    // A primitive sampling the target it draws into, where the batch has
    // drawn already: the batch so far first (the next takes a new copy).
    // (Of the state alone - the last DrawCore's answers where its state's bytes are these; not under DATE, where
    //  ShaderBlend asks SOFT DATE's setting too.)
    if (!same_input || state.date) {
        last_feedback_ = state.textured && state.texture_target && state.tex_fbp == state.fbp &&
                         state.tex_fbw == state.fbw;
        last_shader_blend_ = ShaderBlend(state);
        last_two_pass_ = state.alpha_test && state.atst != 1 &&
                         (((state.afail == 1 || state.afail == 2) && state.depth && state.depth_write) ||
                          (state.afail == 3 && !RgbOnlyOnePass(state, g_.dual_source, g_.logic_op)));
    }
    const bool feedback = last_feedback_ && count >= 3;
    const bool shader_blend = last_shader_blend_ && count >= 3;
    // An alpha test whose failing pixels still write (AFAIL FB_ONLY or
    // ZB_ONLY with depth written, RGB_ONLY) is drawn in two passes over the
    // batch - the passing pixels of all its primitives, then the failing
    // ones: a primitive over one drawn before it in the batch begins a batch
    // of its own, or the earlier one's failing pixels land on top of it
    // (Burnout 3's crash titles: the black outline drawn four times, the
    // letters' fill over them - the outline's soft edges came out on top, as
    // dark streaks through the letters).
    // (last_two_pass_, above: AFAIL FB_ONLY / ZB_ONLY with depth written, or RGB_ONLY not in one pass.)
    const bool two_pass = last_two_pass_ && count >= 3;
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    if (feedback || shader_blend || two_pass) {
        float fx0 = 1e30f, fy0 = 1e30f, fx1 = -1e30f, fy1 = -1e30f;
        float u0 = 1e30f, v0 = 1e30f, u1 = -1e30f, v1 = -1e30f;
        const float tw = float(state.tw ? state.tw : 2048), th = float(state.th ? state.th : 2048);
        for (std::size_t i = 0; i < count; ++i) {
            fx0 = std::min(fx0, v[i].x);
            fy0 = std::min(fy0, v[i].y);
            fx1 = std::max(fx1, v[i].x);
            fy1 = std::max(fy1, v[i].y);
            const float q = v[i].q != 0.0f ? v[i].q : 1.0f;
            const float u = v[i].s / q * tw, w = v[i].t / q * th;
            u0 = std::min(u0, u);
            v0 = std::min(v0, w);
            u1 = std::max(u1, u);
            v1 = std::max(v1, w);
        }
        // The pixels it covers, and the texels it reads (two by two around
        // the coordinate when bilinear).
        x0 = int(std::floor(fx0));
        y0 = int(std::floor(fy0));
        x1 = int(std::ceil(fx1)) - 1;
        y1 = int(std::ceil(fy1)) - 1;
        const float b = state.bilinear ? 0.5f : 0.0f;
        const int tu0 = int(std::floor(u0 - b)), tv0 = int(std::floor(v0 - b));
        const int tu1 = int(std::ceil(u1 + b)) - 1, tv1 = int(std::ceil(v1 + b)) - 1;
        const auto overlaps = [&](int l, int t, int r, int bottom) {
            return drawn_any_ && r >= drawn_x0_ && l <= drawn_x1_ && bottom >= drawn_y0_ && t <= drawn_y1_;
        };
        // FEEDBACK FAST (SetFeedbackFast, as PCSX2 draws them: one draw, one copy of its target as it began): a
        // primitive reading its own target where the batch drew already does not end the batch - it reads the target
        // as the batch began (God of War II's lightning: heat-haze fans reading their picture a few pixels off,
        // ~2800 in a row of one state, each a batch, copy and pass end: GPU 60 ms a picture at 1080p, ~25 without).
        const bool feedback_fast = g_feedback_fast.load(std::memory_order_relaxed);
        const bool reads_drawn = feedback && !feedback_fast && overlaps(tu0, tv0, tu1, tv1);
        // A two-pass primitive over the batch's: by the triangles themselves, the box only as the quick reject
        // (PS2HOST_GPU_TWO_PASS_BOX=1: the box alone, as before 2026-11-13).
        const bool box_only = env_.two_pass_box;
        // ALPHA TEST FAST (SetAlphaTestFast, PCSX2's default; the maintainer's "A now" 2026-12-03): no two-pass
        // batch break at all - pictures may differ where a batch's primitives overlap (God of War II's fight
        // ~1,450 breaks a frame, AFAIL RGB_ONLY under ZTST GEQUAL, mostly single triangles).
        const bool no_break = g_alpha_test_fast.load(std::memory_order_relaxed);
        const bool two_pass_over = two_pass && !no_break && overlaps(x0, y0, x1, y1);
        const bool two_pass_real = two_pass_over && (box_only || OverlapsBatch(v, count));
        if (two_pass_over && !two_pass_real && !pending_.empty()) ++g_two_pass_kept;
        if (reads_drawn || (shader_blend && overlaps(x0, y0, x1, y1)) || two_pass_real) {
            if (!pending_.empty()) {
                ++g_batch_breaks[reads_drawn ? kBreakOverlapFeedback : shader_blend ? kBreakOverlap : kBreakOverlapTwoPass];
                if (!reads_drawn && !shader_blend) {
                    ++g_two_pass_breaks[state.afail & 3u][state.depth ? (state.ztst & 3u) : 0u];
                    static const bool count_kinds = std::getenv("PS2HOST_GPU_COUNT") != nullptr;
                    if (count_kinds) [&]() GS_OUT_OF_LINE {        // (out of line: DrawTriangles' frame)
                        int amin = 255, amax = 0;
                        std::uint32_t zmin = ~0u, zmax = 0;
                        for (std::size_t i = 0; i < count; ++i) {
                            amin = std::min<int>(amin, v[i].a), amax = std::max<int>(amax, v[i].a);
                            zmin = std::min(zmin, v[i].z), zmax = std::max(zmax, v[i].z);
                        }
                        char k[200];
                        std::snprintf(k, sizeof k, "%s%s tfx%u tcc%d atst%u aref%02X va%02X-%02X blend%d %s %s tris%zu",
                                      !state.textured ? "untex" : state.texture_target ? "target" : state.palette
                                          ? (state.palette_eight ? "pal8" : "pal4") : "fmt",
                                      state.textured && !state.palette && !state.texture_target
                                          ? std::to_string(state.tex_format).c_str() : "",
                                      unsigned(state.tfx), int(state.tcc), state.atst, state.aref, amin, amax,
                                      int(state.blend), zmin == zmax ? "zconst" : "zvar",
                                      state.sprite_prim ? "sprite" : "tri", count / 3);
                        ++g_two_pass_kinds[k];
                    }();
                }
            }
            Flush();
        }
        // What the copy must hold: the texels as CLAMP leaves them.
        if (feedback) {
            const int w = int(tw), h = int(th);
            auto axis = [&](int lo, int hi, std::uint32_t mode, std::uint32_t min, std::uint32_t max, int size,
                            int* a, int* b) {
                if (mode == 1) lo = std::clamp(lo, 0, size - 1), hi = std::clamp(hi, 0, size - 1);
                else if (mode == 2) lo = std::clamp(lo, int(min), int(max)), hi = std::clamp(hi, int(min), int(max));
                else if (mode == 3 || lo < 0 || hi >= size) return false;
                *a = lo;
                *b = hi;
                return true;
            };
            int ra = 0, rb = 0, rc = 0, rd = 0;
            if (axis(tu0, tu1, state.wms, state.minu, state.maxu, w, &ra, &rb) &&
                axis(tv0, tv1, state.wmt, state.minv, state.maxv, h, &rc, &rd))
                Reads(ra, rc, rb, rd);
            else
                read_all_ = true;
        }
        if (shader_blend) Reads(x0, y0, x1, y1);
    }
    // Copied only where it differs: most primitives bring the batch's state as it is, and the copy (216 bytes,
    // out of line) was 2.6 % of God of War II's renderer thread at 120 Hz (P1's --sample-render, 2026-11-27).
    if (!same) state_ = state;
    state_is_last_core_ = true;         // (till a batch is swapped in: SwapBatch)
    if (feedback || shader_blend || two_pass) {
        if (!drawn_any_) {
            drawn_x0_ = x0;
            drawn_y0_ = y0;
            drawn_x1_ = x1;
            drawn_y1_ = y1;
        } else {
            drawn_x0_ = std::min(drawn_x0_, x0);
            drawn_y0_ = std::min(drawn_y0_, y0);
            drawn_x1_ = std::max(drawn_x1_, x1);
            drawn_y1_ = std::max(drawn_y1_, y1);
        }
        drawn_any_ = true;
        // (Under ALPHA TEST FAST no overlap test reads them - not pushed, the set marked partial: 1.8 % of God of
        // War II's renderer thread, P1's --sample-render on b08057c. PS2HOST_GPU_TRIS_ALWAYS=1: pushed, as before.)
        if (two_pass && g_alpha_test_fast.load(std::memory_order_relaxed) && !env_.tris_always)
            batch_tris_.partial = true;
        else if (two_pass)
            for (std::size_t i = 0; i + 2 < count; i += 3) batch_tris_.push(MakeTri(v + i));
    }
    // gs.frag's snap (kSnap) where it can change a pixel: a sprite's range clamp, or a copy - a primitive whose
    // texture steps one texel a GS pixel along the axes (its `copy` test, within 1/64). A triangle that is
    // nowhere near one (its texel steps, at its corners and middle, more than 1/4 off) has none of it: every
    // textured triangle on a target drawn larger ran the snap's derivatives per pixel, ~1.0 ms a picture of God of
    // War II at 5x (P1's nosnap, 12-04: 212-299 pixels a frame changed without it - the copies). PS2HOST_GPU_SNAP_ALL=1:
    // every textured draw, as before.
    // Tested over the batch when it is flushed (snap_runs_, SnapAnyFour); PS2HOST_GPU_SNAP_ONE=1 here, a triangle at a
    // time, as before; PS2HOST_GPU_SNAP_CHECK=1 here, both, where they differ said.
    bool snap_later = false;
    if (state.textured && !batch_snap_ && scale_.Upscaled()) {
        if (env_.snap_all || state.sprite || !state.tw || !state.th || count < 3) {
            batch_snap_ = true;
#if defined(__SSE2__) || defined(_M_X64)
        } else if (!env_.snap_one && !env_.snap_scalar && !env_.snap_check) {
            snap_later = true;
#endif
        } else [&]() GS_OUT_OF_LINE {
            // (Out of line: its SSE registers - callee-saved on Windows x64 - not saved and restored by every
            // primitive's prologue and epilogue, ~7 % of God of War II's renderer thread, P's replay sample on f109.)
            const float tw = float(state.tw), th = float(state.th);
#if defined(__SSE2__) || defined(_M_X64)
            const int four = env_.snap_check ? int(SnapAnyFour(v, count / 3, tw, th)) : -1;
#endif
            for (std::size_t i = 0; i + 2 < count && !batch_snap_; i += 3) {
                const GsVertex* p = v + i;
                const float ax = p[1].x - p[0].x, ay = p[1].y - p[0].y, bx = p[2].x - p[0].x, by = p[2].y - p[0].y;
                const float det = ax * by - bx * ay;
                if (std::fabs(det) < 1e-6f) continue;       // (no area: no pixels)
#if defined(__SSE2__) || defined(_M_X64)
                // The same test four lanes at a time (P 2026-12-06: this loop, its 22 divisions a triangle, ~10 %
                // of God of War II's render thread at 1080/120, P1's --sample-render on 32c8a67) - the same
                // operations in the same order a lane (no contraction: -ffp-contract=off), std::min(x, y) as
                // _mm_min_ps(y, x), std::max(x, y) as _mm_max_ps(y, x): the same picks, NaN and zeros alike.
                // PS2HOST_GPU_SNAP_SCALAR=1: the scalar loop below, as before.
                if (!env_.snap_scalar) {
                    const __m128 vdet = _mm_set1_ps(det);
                    // Lanes s, t, q (, 0): (a * by - b * ay) / det and (ax * b - bx * a) / det.
                    const __m128 va = _mm_setr_ps(p[1].s - p[0].s, p[1].t - p[0].t, p[1].q - p[0].q, 0.0f);
                    const __m128 vb = _mm_setr_ps(p[2].s - p[0].s, p[2].t - p[0].t, p[2].q - p[0].q, 0.0f);
                    const __m128 gx = _mm_div_ps(_mm_sub_ps(_mm_mul_ps(va, _mm_set1_ps(by)), _mm_mul_ps(vb, _mm_set1_ps(ay))), vdet);
                    const __m128 gy = _mm_div_ps(_mm_sub_ps(_mm_mul_ps(_mm_set1_ps(ax), vb), _mm_mul_ps(_mm_set1_ps(bx), va)), vdet);
                    alignas(16) float fx[4], fy[4];
                    _mm_store_ps(fx, gx);
                    _mm_store_ps(fy, gy);
                    const float q0 = p[0].q, q1 = p[1].q, q2 = p[2].q;
                    const float qlo = std::min(std::min(q0, q1), q2), qhi = std::max(std::max(q0, q1), q2);
                    if (!(qlo > 0.0f || qhi < 0.0f)) {
                        batch_snap_ = true;
                        break;
                    }
                    const float aq_lo = std::min(std::fabs(qlo), std::fabs(qhi)), aq_hi = std::max(std::fabs(qlo), std::fabs(qhi));
                    const __m128 q2lo = _mm_set1_ps(aq_lo * aq_lo), q2hi = _mm_set1_ps(aq_hi * aq_hi);
                    // Lanes: (s, sx, qx, tw, 1), (s, sy, qy, tw, 0), (t, tx, qx, th, 0), (t, ty, qy, th, 1).
                    const __m128 f0 = _mm_setr_ps(p[0].s, p[0].s, p[0].t, p[0].t);
                    const __m128 f1 = _mm_setr_ps(p[1].s, p[1].s, p[1].t, p[1].t);
                    const __m128 f2 = _mm_setr_ps(p[2].s, p[2].s, p[2].t, p[2].t);
                    const __m128 fd = _mm_setr_ps(fx[0], fy[0], fx[1], fy[1]);
                    const __m128 qd = _mm_setr_ps(fx[2], fy[2], fx[2], fy[2]);
                    const __m128 sc = _mm_setr_ps(tw, tw, th, th);
                    const __m128 tg = _mm_setr_ps(1.0f, 0.0f, 0.0f, 1.0f);
                    const auto num = [&](float qk, __m128 fk) {
                        return _mm_mul_ps(_mm_sub_ps(_mm_mul_ps(fd, _mm_set1_ps(qk)), _mm_mul_ps(fk, qd)), sc);
                    };
                    const __m128 a = num(q0, f0), b = num(q1, f1), c = num(q2, f2);
                    const __m128 nlo = _mm_min_ps(c, _mm_min_ps(b, a)), nhi = _mm_max_ps(c, _mm_max_ps(b, a));
                    const __m128 lo = _mm_min_ps(_mm_div_ps(nlo, q2hi), _mm_div_ps(nlo, q2lo));
                    const __m128 hi = _mm_max_ps(_mm_div_ps(nhi, q2hi), _mm_div_ps(nhi, q2lo));
                    const __m128 eighth = _mm_set1_ps(0.125f);
                    const __m128 ok = _mm_and_ps(_mm_cmpge_ps(hi, _mm_sub_ps(tg, eighth)), _mm_cmple_ps(lo, _mm_add_ps(tg, eighth)));
                    if (_mm_movemask_ps(ok) == 15) batch_snap_ = true;
                    continue;
                }
#endif
                // Affine gradients over the screen of s, t and q (interpolated linearly, divided per pixel).
                auto grad = [&](float f0, float f1, float f2, float& dx, float& dy) {
                    const float a = f1 - f0, b = f2 - f0;
                    dx = (a * by - b * ay) / det;
                    dy = (ax * b - bx * a) / det;
                };
                float sx, sy, tx, ty, qx, qy;
                grad(p[0].s, p[1].s, p[2].s, sx, sy);
                grad(p[0].t, p[1].t, p[2].t, tx, ty);
                grad(p[0].q, p[1].q, p[2].q, qx, qy);
                /* u = s / q * tw: du/dx = (sx q - s qx) / q^2 * tw - the numerator affine over the screen (s and q
                   are), so its range over the triangle is its corners'; q^2's from q's corners (q of one sign). The
                   step's range over the WHOLE triangle, an interval around every pixel's (corner and middle samples
                   missed God of War II's few perspective pixels where the step passes 1 - P1 12-04, 4048 pixels at
                   5x, the top rows): a triangle snaps unless one of the four steps cannot come within 1/8 (the
                   shader's test is 1/64, on finite differences) of a copy's. */
                const float q0 = p[0].q, q1 = p[1].q, q2 = p[2].q;
                // (Nested std::min / max - the same picks as the initializer-list form, which went out of line to the
                //  STL's vectorised min/max_element: 11.6 % of God of War II's render thread, P1's --sample-render on
                //  68dc0e3.)
                const float qlo = std::min(std::min(q0, q1), q2), qhi = std::max(std::max(q0, q1), q2);
                if (!(qlo > 0.0f || qhi < 0.0f)) {
                    batch_snap_ = true;     // (q changes sign or is 0: no bound)
                    break;
                }
                const float aq_lo = std::min(std::fabs(qlo), std::fabs(qhi)), aq_hi = std::max(std::fabs(qlo), std::fabs(qhi));
                const float q2_lo = aq_lo * aq_lo, q2_hi = aq_hi * aq_hi;
                // The range of (fd q - f qd) / q^2 * scale over the triangle: the numerator at the corners, over
                // q^2's least and greatest (q^2 > 0); whether it may come within 1/8 of `target`.
                auto range_ok = [&](float f0, float f1, float f2, float fd, float qd, float scale, float target) {
                    const float a = (fd * q0 - f0 * qd) * scale, b = (fd * q1 - f1 * qd) * scale,
                                c = (fd * q2 - f2 * qd) * scale;
                    const float nlo = std::min(std::min(a, b), c), nhi = std::max(std::max(a, b), c);
                    // nlo / q^2 .. nhi / q^2 with q^2 in [q2_lo, q2_hi]: the interval's ends.
                    const float lo = std::min(nlo / q2_lo, nlo / q2_hi), hi = std::max(nhi / q2_lo, nhi / q2_hi);
                    return hi >= target - 0.125f && lo <= target + 0.125f;
                };
                if (range_ok(p[0].s, p[1].s, p[2].s, sx, qx, tw, 1.0f) &&
                    range_ok(p[0].s, p[1].s, p[2].s, sy, qy, tw, 0.0f) &&
                    range_ok(p[0].t, p[1].t, p[2].t, tx, qx, th, 0.0f) &&
                    range_ok(p[0].t, p[1].t, p[2].t, ty, qy, th, 1.0f))
                    batch_snap_ = true;
            }
#if defined(__SSE2__) || defined(_M_X64)
            if (four >= 0) {
                static std::uint64_t draws = 0, differ = 0;
                ++draws;
                if (bool(four) != batch_snap_ && differ++ < 20)
                    std::fprintf(stderr, "[ps2gpu] snap check: four at a time %d, one at a time %d (%zu triangles)\n",
                                 four, int(batch_snap_), count / 3);
                if ((draws & 0xFFFFF) == 0)
                    std::fprintf(stderr, "[ps2gpu] snap check: %llu draws, %llu differ\n", (unsigned long long)draws,
                                 (unsigned long long)differ);
            }
#endif
        }();
    }
    // A sprite's S and T at its first and last pixels (the GS samples a
    // pixel at its whole coordinates: x from ceil(x0) to ceil(x1) - 1): no
    // further than the GS reads - a glyph of a font's page stays off its
    // neighbour's texels (a dark line between letters). Where a sprite meets
    // another of the batch edge to edge, on the screen and in the texture
    // (strips of a movie, a picture), both reach the outer edge of their
    // pixels there, half a pixel on, and meet as one: no seam either.
    // (Not kept: a range no coordinate reaches.)
    float range[4] = {-1e9f, -1e9f, 1e9f, 1e9f};
    if (state.sprite && count >= 3) [&]() GS_OUT_OF_LINE {     // (out of line: DrawTriangles' frame, as the snap's)
        SpriteSpan sp{};
        sp.x0 = sp.x1 = v[0].x;
        sp.y0 = sp.y1 = v[0].y;
        for (std::size_t i = 0; i < count; ++i) {
            const float q = v[i].q != 0.0f ? v[i].q : 1.0f;
            if (v[i].x <= sp.x0) sp.x0 = v[i].x, sp.s0 = v[i].s / q;
            if (v[i].x >= sp.x1) sp.x1 = v[i].x, sp.s1 = v[i].s / q;
            if (v[i].y <= sp.y0) sp.y0 = v[i].y, sp.t0 = v[i].t / q;
            if (v[i].y >= sp.y1) sp.y1 = v[i].y, sp.t1 = v[i].t / q;
        }
        // The coordinate at a's position along an axis: its first or last
        // pixel's, `out` pixels further out.
        auto at = [](float a0, float a1, float c0, float c1, bool last_end, float out) {
            const float first = std::ceil(a0), last = std::max(first, std::ceil(a1) - 1.0f);
            const float per = a1 > a0 ? (c1 - c0) / (a1 - a0) : 0.0f;
            return last_end ? c0 + (last + out - a0) * per : c0 + (first - out - a0) * per;
        };
        range[0] = at(sp.x0, sp.x1, sp.s0, sp.s1, false, 0.0f);
        range[2] = at(sp.x0, sp.x1, sp.s0, sp.s1, true, 0.0f);
        range[1] = at(sp.y0, sp.y1, sp.t0, sp.t1, false, 0.0f);
        range[3] = at(sp.y0, sp.y1, sp.t0, sp.t1, true, 0.0f);
        {
            // (A target's strips too: the frame's copy to the display buffer in
            // 32-pixel strips - a faint line through text at each. The race's
            // glow, over strips of a buffer cut up in memory, comes a strip a
            // batch: those keep to the GS's reach.)
            auto same = [](float a, float b) { return std::fabs(a - b) <= 1e-4f * std::max(1.0f, std::fabs(a)); };
            const std::size_t first_vertex = pending_.size();
            for (std::size_t n = sprites_.size(); n-- > 0 && sprites_.size() - n <= 256;) {
                SpriteSpan& o = sprites_[n];
                auto widen = [&](int mine, int theirs, float value_mine, float value_theirs) {
                    range[mine] = value_mine;
                    for (int k = 0; k < 6 && o.vertex + k < pending_.size(); ++k)
                        pending_.Range(o.vertex + k)[theirs] = value_theirs;
                };
                if (same(o.y0, sp.y0) && same(o.y1, sp.y1) && same(o.t0, sp.t0) && same(o.t1, sp.t1)) {
                    if (same(o.x1, sp.x0) && same(o.s1, sp.s0))         // it, then this one to its right
                        widen(0, 2, at(sp.x0, sp.x1, sp.s0, sp.s1, false, 0.5f),
                              at(o.x0, o.x1, o.s0, o.s1, true, 0.5f));
                    else if (same(o.x0, sp.x1) && same(o.s0, sp.s1))    // this one to its left
                        widen(2, 0, at(sp.x0, sp.x1, sp.s0, sp.s1, true, 0.5f),
                              at(o.x0, o.x1, o.s0, o.s1, false, 0.5f));
                }
                if (same(o.x0, sp.x0) && same(o.x1, sp.x1) && same(o.s0, sp.s0) && same(o.s1, sp.s1)) {
                    if (same(o.y1, sp.y0) && same(o.t1, sp.t0))         // it, then this one below
                        widen(1, 3, at(sp.y0, sp.y1, sp.t0, sp.t1, false, 0.5f),
                              at(o.y0, o.y1, o.t0, o.t1, true, 0.5f));
                    else if (same(o.y0, sp.y1) && same(o.t0, sp.t1))    // this one above
                        widen(3, 1, at(sp.y0, sp.y1, sp.t0, sp.t1, true, 0.5f),
                              at(o.y0, o.y1, o.t0, o.t1, false, 0.5f));
                }
            }
            sp.vertex = first_vertex;
            sprites_.push_back(sp);
        }
    }();
    const bool flat = scale_.Upscaled() && state.textured && !state.sprite && !state.texture_target && count == 3 &&
                      v[0].z == v[1].z && v[1].z == v[2].z && v[0].q == v[1].q && v[1].q == v[2].q;
    if (!flat) last_flat_valid_ = false;
    if (flat) [&]() GS_OUT_OF_LINE {    // (out of line: DrawTriangles' frame, as the snap's)
        auto same = [](const GsVertex& a, const GsVertex& b) {
            return a.x == b.x && a.y == b.y && a.s == b.s && a.t == b.t;
        };
        int shared = 0, lone = -1;
        if (last_flat_valid_) {
            for (int i = 0; i < 3; ++i) {
                bool found = false;
                for (int j = 0; j < 3; ++j) found = found || same(v[i], last_flat_.v[j]);
                if (found) ++shared;
                else lone = i;
            }
        }
        if (shared == 2 && lone >= 0) {
            // The second of a quad: the two kept to the quad's texels.
            FlatQuad q{};
            q.v[0] = last_flat_.v[0];
            q.v[1] = last_flat_.v[1];
            q.v[2] = last_flat_.v[2];
            q.v[3] = v[lone];
            q.vertex[0] = last_flat_.vertex;
            q.vertex[1] = pending_.size();
            FlatQuadRange(q, state);
            for (int n = 0; n < 4; ++n) range[n] = q.range[n];
            for (int k = 0; k < 3; ++k)
                for (int n = 0; n < 4; ++n) pending_.Range(q.vertex[0] + k)[n] = q.range[n];
            quads_.push_back(q);
            // (A quad's range, as a sprite's: gs.frag clamps to it under kSnap only - P1 12-04, b2d115f: 4402
            // pixels at 5x in the first frames' top rows without it.)
            batch_snap_ = true;
            last_flat_valid_ = false;
        } else {
            last_flat_.v[0] = v[0];
            last_flat_.v[1] = v[1];
            last_flat_.v[2] = v[2];
            last_flat_.vertex = pending_.size();
            last_flat_valid_ = true;
        }
    }();
    // The primitive's CLUT in the ring, placed for this recording now (Flush checks the batch is recorded in it).
    std::uint32_t clut = 0;
    if (state.textured && state.palette && clut_ring_mapped_) {
        clut = ClutWord(ClutRingEntry(), state.csa, state.palette_eight);
        pending_clut_recording_ = g_.filling_id();
    }
    for (int i = 0; i < 2; ++i) box_[i] = std::min(box_[i], box[i]), box_[i + 2] = std::max(box_[i + 2], box[i + 2]);
    const std::size_t first_out = pending_.size();
    PackedVertex* out = pending_.Grow(count / 3 * 3);
    float* out_range = pending_.Range(first_out);
    for (std::size_t i = 0; i + 2 < count; i += 3) {
        for (int k = 0; k < 3; ++k, ++out, out_range += 4) {
            // Flat shading takes the colour of the triangle's last vertex.
            const GsVertex& c = state.gouraud ? v[i + k] : v[i + 2];
            const GsVertex& p = v[i + k];
            out->x = p.x;
            out->y = p.y;
            out->r = c.r;
            out->g = c.g;
            out->b = c.b;
            out->a = c.a;
            out->s = p.s;
            out->t = p.t;
            out->q = p.q;
            out->z = p.z;
            out->fog_clut = (std::uint32_t(p.fog) & 0xFFu) | clut;     // (clut's low byte 0: PackedVertex)
            for (int n = 0; n < 4; ++n) out_range[n] = range[n];
        }
    }
    // The snap test of these triangles, when the batch is flushed (a run after the last of the same texture size
    // grows it).
    if (snap_later && !batch_snap_ && count >= 3) {
        const std::uint32_t first = std::uint32_t(first_out), end = std::uint32_t(first_out + count / 3 * 3);
        const float tw = float(state.tw), th = float(state.th);
        if (!snap_runs_.empty() && snap_runs_.back().end == first && snap_runs_.back().tw == tw &&
            snap_runs_.back().th == th)
            snap_runs_.back().end = end;
        else
            snap_runs_.push_back({first, end, tw, th});
    }
    if (env_.count) {
        ++g_prim_paths[feedback || shader_blend || two_pass ? 1 : state.sprite ? 2 : flat ? 3 : 4];
        if (same) ++g_prim_paths[5];
    }
}

void VulkanGsRenderer::FlatQuadRange(FlatQuad& q, const GsDrawState& state) {
    const float tw = float(state.tw ? state.tw : 2048), th = float(state.th ? state.th : 2048);
    for (int a = 0; a < 2; ++a) {
        q.lo[a] = 1e30f;
        q.hi[a] = -1e30f;
    }
    for (const GsVertex& p : q.v) {
        const float w = p.q != 0.0f ? p.q : 1.0f;
        q.lo[0] = std::min(q.lo[0], p.s / w);
        q.hi[0] = std::max(q.hi[0], p.s / w);
        q.lo[1] = std::min(q.lo[1], p.t / w);
        q.hi[1] = std::max(q.hi[1], p.t / w);
    }
    // Half a texel in (bilinear reads a texel either side of the coordinate).
    const float in[2] = {(state.bilinear ? 0.5f : 0.01f) / tw, (state.bilinear ? 0.5f : 0.01f) / th};
    bool open_lo[2] = {false, false}, open_hi[2] = {false, false};
    // An edge shared with another quad of the batch (both its corners, in
    // place and texture): that side not kept, on either.
    auto corner_on = [](const FlatQuad& f, const GsVertex& p, int axis, bool high) {
        const float w = p.q != 0.0f ? p.q : 1.0f;
        const float c = axis == 0 ? p.s / w : p.t / w;
        return std::fabs(c - (high ? f.hi[axis] : f.lo[axis])) <= 1e-6f;
    };
    for (std::size_t n = quads_.size(); n-- > 0 && quads_.size() - n <= 256;) {
        FlatQuad& o = quads_[n];
        int shared[2], found = 0;
        for (int i = 0; i < 4 && found < 2; ++i)
            for (int j = 0; j < 4; ++j)
                if (q.v[i].x == o.v[j].x && q.v[i].y == o.v[j].y && q.v[i].s == o.v[j].s && q.v[i].t == o.v[j].t) {
                    shared[found++] = i;
                    break;
                }
        if (found < 2) continue;
        bool changed = false;
        for (int axis = 0; axis < 2; ++axis)
            for (int high = 0; high < 2; ++high) {
                if (!corner_on(q, q.v[shared[0]], axis, high) || !corner_on(q, q.v[shared[1]], axis, high)) continue;
                (high ? open_hi : open_lo)[axis] = true;
                // ...and the other quad's side through the same corners.
                for (int other = 0; other < 2; ++other)
                    if (corner_on(o, q.v[shared[0]], axis, other) && corner_on(o, q.v[shared[1]], axis, other)) {
                        o.range[axis + (other ? 2 : 0)] = other ? o.hi[axis] : o.lo[axis];
                        changed = true;
                    }
            }
        if (changed)
            for (int t = 0; t < 2; ++t)
                for (int k = 0; k < 3; ++k)
                    for (int c = 0; c < 4; ++c) pending_.Range(o.vertex[t] + k)[c] = o.range[c];
    }
    for (int axis = 0; axis < 2; ++axis) {
        q.range[axis] = open_lo[axis] ? q.lo[axis] : std::min(q.lo[axis] + in[axis], 0.5f * (q.lo[axis] + q.hi[axis]));
        q.range[axis + 2] = open_hi[axis] ? q.hi[axis] : std::max(q.hi[axis] - in[axis], 0.5f * (q.lo[axis] + q.hi[axis]));
    }
}

void VulkanGsRenderer::SwapBatch(OpenBatch& b) {
    std::swap(state_, b.state);
    state_is_last_core_ = false;        // (DrawCore's known_same)
    std::swap(pending_, b.pending);
    std::swap(drawn_any_, b.drawn_any);
    std::swap(batch_snap_, b.snap);
    std::swap(snap_runs_, b.snap_runs);
    std::swap(drawn_x0_, b.drawn_x0), std::swap(drawn_y0_, b.drawn_y0);
    std::swap(drawn_x1_, b.drawn_x1), std::swap(drawn_y1_, b.drawn_y1);
    std::swap(batch_tris_, b.tris);
    std::swap(sprites_, b.sprites);
    std::swap(last_flat_, b.last_flat);
    std::swap(last_flat_valid_, b.last_flat_valid);
    std::swap(quads_, b.quads);
    std::swap(read_any_, b.read_any), std::swap(read_all_, b.read_all);
    std::swap(read_x0_, b.read_x0), std::swap(read_y0_, b.read_y0);
    std::swap(read_x1_, b.read_x1), std::swap(read_y1_, b.read_y1);
    std::swap(pending_clut_recording_, b.clut_recording);
    for (int i = 0; i < 4; ++i) std::swap(box_[i], b.box[i]);
    std::swap(order_, b.order);
}

void VulkanGsRenderer::Flush() {
    // The parked batches and the one being filled, oldest first.
    while (!parked_.empty()) {
        auto oldest = std::min_element(parked_.begin(), parked_.end(),
                                       [](const OpenBatch& a, const OpenBatch& b) { return a.order < b.order; });
        if (!pending_.empty() && order_ < oldest->order) FlushOne();
        SwapBatch(*oldest);
        FlushOne();
        SwapBatch(*oldest);
        DropParked(std::size_t(oldest - parked_.begin()));
    }
    FlushOne();
}

/* Where a primitive of `state` covering `box` goes (DrawTriangles, before its own checks): the newest open batch of its
   state that no batch opened after it covers, made the one being filled - or a new batch, the newest; past
   open_batches_, the oldest recorded. */
void VulkanGsRenderer::ChooseBatch(const GsDrawState& state, const float* box, bool& same, bool known_same) {
    // `same`: whether the state's bytes are those of the batch being filled when it returns - compared once, again
    // only where another batch becomes the one being filled (SwapBatch).
    same = known_same || SameStateBytes(state, state_);
    auto unsafe = [&](const GsDrawState& st) { return ShaderBlend(st) || (st.textured && st.texture_target) || st.date; };
    if (unsafe(state) || (!pending_.empty() && unsafe(state_))) {
        if (!parked_.empty()) Flush();          // one batch for it, as before - the others recorded first
        return;
    }
    auto covers = [&](const float* o) { return box[0] < o[2] && o[0] < box[2] && box[1] < o[3] && o[1] < box[3]; };
    // Most primitives belong in the batch being filled: of its state, and no batch opened after it covering the
    // primitive - the search below would stop at it first. Without the sort (each primitive sorted the open batches:
    // God of War II's renderer thread at 120 Hz, 2026-11-27). The same answer.
    // (A newer batch of the same state would be the one, a newer one covering it would end the search: either
    //  goes the long way.)
    if (!pending_.empty() && (same || SameBatch(state, state_, true))) {
        bool newer_matters = false;
        for (const auto& p : parked_)
            if (p.order > order_ && (covers(p.box) || SameBatch(state, p.state))) {
                newer_matters = true;
                break;
            }
        if (!newer_matters) return;
    }
    // The open batches, newest first (-1: the one being filled): the first of its state is the one; the first that
    // the primitive overlaps ends the search (it cannot be drawn before that one).
    int open[16], n = 0;
    if (!pending_.empty()) open[n++] = -1;
    for (int i = 0; i < int(parked_.size()) && n < 16; ++i) open[n++] = i;
    auto order = [&](int i) { return i < 0 ? order_ : parked_[std::size_t(i)].order; };
    std::sort(open, open + n, [&](int a, int b) { return order(a) > order(b); });
    for (int k = 0; k < n; ++k) {
        const int i = open[k];
        const GsDrawState& st = i < 0 ? state_ : parked_[std::size_t(i)].state;
        if (i < 0 ? (same || SameBatch(state, st, true)) : SameBatch(state, st)) {
            if (i < 0) return;                  // the one being filled
            // It becomes the one being filled, that one parked in its place (an empty one dropped).
            SwapBatch(parked_[std::size_t(i)]);
            if (parked_[std::size_t(i)].pending.empty()) DropParked(std::size_t(i));
            same = SameStateBytes(state, state_);
            return;
        }
        if (covers(i < 0 ? box_ : parked_[std::size_t(i)].box)) break;
    }
    // A new batch, the newest; past open_batches_ open, the oldest recorded.
    if (!pending_.empty()) {
        ParkNew();
        SwapBatch(parked_.back());
        if (int(parked_.size()) >= open_batches_) {
            auto oldest = std::min_element(parked_.begin(), parked_.end(),
                                           [](const OpenBatch& a, const OpenBatch& b) { return a.order < b.order; });
            SwapBatch(*oldest);
            FlushOne();
            SwapBatch(*oldest);
            DropParked(std::size_t(oldest - parked_.begin()));
        }
        same = SameStateBytes(state, state_);
    }
    order_ = next_order_++;
}

void VulkanGsRenderer::FlushOne() {
    RecordShuffle();
    const float cover[4] = {box_[0], box_[1], box_[2], box_[3]};      // (PS2HOST_GPU_FEEDBACK_LOG)
    for (int i = 0; i < 2; ++i) box_[i] = 1e30f, box_[i + 2] = -1e30f;
    if (pending_clut_recording_ != ~0ull) {
        // The batch's CLUTs were placed in the ring part of the recording they were drawn in: recorded in another,
        // a later recording could write over them while it reads them. Never seen (a submit flushes first); said.
        if (!pending_.empty() && pending_clut_recording_ != g_.filling_id()) {
            static int told = 0;
            if (told++ < 5) std::fprintf(stderr, "[ps2gpu] a batch's CLUTs were placed for an earlier recording\n");
        }
        pending_clut_recording_ = ~0ull;
    }
    const bool drawn_any = drawn_any_;  // (SOFT DATE's copy, below)
    drawn_any_ = false;
    bool snap = batch_snap_;            // (the params' kSnap, below)
#if defined(__SSE2__) || defined(_M_X64)
    for (std::size_t i = 0; i < snap_runs_.size() && !snap; ++i) {
        const SnapRun& r = snap_runs_[i];
        snap = SnapAnyFour(pending_.data() + r.first, (r.end - r.first) / 3, r.tw, r.th);
    }
#endif
    snap_runs_.clear();
    batch_snap_ = false;
    batch_tris_.clear();
    sprites_.clear();
    quads_.clear();
    last_flat_valid_ = false;
    // What the batch reads of its own target (DrawTriangles), for its copy - all of it for SOFT DATE (each pixel
    // looks around itself).
    const std::uint32_t soft_date = SoftDateOf(state_);
    // SOFT DATE reads the target around each pixel it draws, as far as its radius (GS pixels, bits 0-7): the copy
    // only that far around what the batch drew, not the whole target each DATE batch (God of War II's BETTER
    // SHADOWS: +1.07 ms a picture at 5x, P1 12-04). PS2HOST_GPU_SOFT_DATE_WHOLE=1: the whole target, as before.
    static const bool soft_whole = [] {
        const char* e = std::getenv("PS2HOST_GPU_SOFT_DATE_WHOLE");
        return e && *e == '1';
    }();
    const bool soft_box = soft_date && drawn_any && !soft_whole && !read_all_;
    if (soft_box) {
        const int r = int(soft_date & 0xFFu) + 1;       // (SoftDateOf: the radius in bits 0-7)
        const int bx0 = drawn_x0_ - r, by0 = drawn_y0_ - r, bx1 = drawn_x1_ + r, by1 = drawn_y1_ + r;
        if (read_any_) {
            read_x0_ = std::min(read_x0_, bx0), read_y0_ = std::min(read_y0_, by0);
            read_x1_ = std::max(read_x1_, bx1), read_y1_ = std::max(read_y1_, by1);
        } else {
            read_x0_ = bx0, read_y0_ = by0, read_x1_ = bx1, read_y1_ = by1;
        }
    }
    const bool read_all = read_all_ || (!read_any_ && !soft_box) || (soft_date && !soft_box);
    // PS2HOST_GPU_SOFT_DATE_LOG=1: each DATE batch - whether SOFT DATE takes it (diagnosis; 100 lines).
    static const bool soft_log = std::getenv("PS2HOST_GPU_SOFT_DATE_LOG") != nullptr;
    static int soft_lines = 0;
    if (soft_log && state_.date && soft_lines < 100) {
        ++soft_lines;
        std::fprintf(stderr, "[softdate] DATE batch into %X/%u/%02X, blend %d, DATM %u: %s\n", unsigned(state_.fbp),
                     unsigned(state_.fbw), unsigned(state_.psm), state_.blend ? 1 : 0, unsigned(state_.datm),
                     soft_date ? "soft" : "the GS's test");
    }
    const int read_x0 = read_x0_, read_y0 = read_y0_, read_x1 = read_x1_, read_y1 = read_y1_;
    read_any_ = read_all_ = false;
    if (pending_.empty()) return;
    ++g_batches;
    const VkDeviceSize bytes = pending_.size() * sizeof(PackedVertex);
    // The ranges (gs.vert's): only a textured batch on a target drawn larger reads them (gs.frag's snap - a superset
    // here: the renderer's scale, not the target's), handed over after the vertices in the same run; any other
    // batch's binding 1 the vertices' own buffer, never read (PackedVertex).
    const bool with_ranges = state_.textured && scale_.Upscaled();
    const VkDeviceSize range_bytes = with_ranges ? pending_.size() * sizeof(VertexRange) : 0;
    VkBuffer vertex_buffer = VK_NULL_HANDLE;
    VkDeviceSize vertex_offset = 0;
    void* vertex_data = Vertices(bytes + range_bytes, &vertex_buffer, &vertex_offset);
    if (!vertex_data) {
        pending_.clear();
        return;
    }
    std::memcpy(vertex_data, pending_.data(), bytes);
    if (with_ranges) std::memcpy(static_cast<std::uint8_t*>(vertex_data) + bytes, pending_.ranges(), range_bytes);
    // Binding 1's offset: element `first` (the vertices' first, by their offset) at the ranges' start.
    const VkDeviceSize range_binding_offset =
        with_ranges ? vertex_offset + bytes - vertex_offset / sizeof(PackedVertex) * sizeof(VertexRange) : 0;
    Image* t = TargetFor(state_);
    // A target's own depth buffer is keyed past any ZBP (which has 9 bits).
    // A depth buffer is kDepthRows tall whatever draws with it (a 16-bit
    // target is twice as tall: the same memory), so it is one image.
    // (WHATIF_NATIVE: a native target's depth buffer its own, native - not the shared one at the other scale.)
    const std::uint32_t depth_key = (state_.depth ? state_.zbp : 0x10000u + state_.fbp) +
                                    (!t->scale.Upscaled() && ScaleOf(t->width).Upscaled() ? kNativeDepth : 0u);
    Image* depth = DepthFor(depth_key, t->width, state_.depth ? std::min(t->height, kDepthRows) : t->height);
    Texture* texture = &blank_;
    if (state_.textured) {
        auto found = textures_.find(state_.texture);
        if (found != textures_.end()) {
            texture = &found->second;
            texture->sampled = true;
        }
        if (state_.tex_format == 4) clut_read_ = true;
        // Drawn as a texture pack's replacement.
        if (texture->replacement) {
            auto replacement = replacements_.find(texture->replacement);
            if (replacement != replacements_.end()) {
                texture = &replacement->second;
                texture->last_used = frame_;
            }
        }
    }
    // PS2HOST_GPU_WHATIF=blanktex (diagnosis only - WRONG pictures): every texture from memory read from the blank
    // image (one texel, always in the cache) - the shader's work the same, the texture's memory traffic gone: what
    // the textures' fetches cost against the shading around them (P1's split at 5x, 12-04: ~3.2 ms textured).
    static const bool whatif_blanktex = [] {
        const char* w = std::getenv("PS2HOST_GPU_WHATIF");
        return w && std::strcmp(w, "blanktex") == 0;
    }();
    const bool blank_texture = whatif_blanktex && state_.textured && !state_.texture_target && texture != &blank_;
    if (blank_texture) texture = &blank_;
    // The shader addresses and filters texels itself (texelFetch), as the GS does.
    const int sampler = 3;
    VkDescriptorSet set = SetFor(*texture, sampler);
    // Render to texture: the target itself, or a copy when it is also drawn into.
    Image* source = nullptr;
    const Image* bound = &texture->image;   // what the shader reads (its size, gs.frag's ImageSize)
    bool copy_first = false;
    const bool shader_blend = ShaderBlend(state_);
    if (state_.textured && state_.texture_target) {
        auto found = targets_.find(Key{state_.tex_fbp, state_.tex_fbw, state_.tex_target_psm});
        if (found != targets_.end()) {
            source = &found->second;
            if (source == t) {
                Image& copy = feedbacks_[{t->width, t->height}];
                if (!copy.image)
                    MakeImage(copy, t->width, t->height, kFeedbackUsage, VK_FORMAT_R8G8B8A8_UNORM, t->scale);
                feedback_ = &copy;
                copy_first = true;
                set = SampledSet(copy);
                bound = &copy;
            } else {
                set = SampledSet(*source);
                bound = source;
            }
        }
    }
    // Blending in the shader reads the target as the batch began: the copy.
    VkDescriptorSet destination_set = VK_NULL_HANDLE;
    Image* soft_counts = nullptr;
    if (shader_blend) {
        if (!copy_first) {
            Image& copy = feedbacks_[{t->width, t->height}];
            if (!copy.image) MakeImage(copy, t->width, t->height, kFeedbackUsage, VK_FORMAT_R8G8B8A8_UNORM, t->scale);
            feedback_ = &copy;
            copy_first = true;
        }
        // SOFT DATE with taps: after the copy, each pixel's count of passing taps over it (softdate.comp) - the draw
        // reads its count, not 16 taps (God of War II's BETTER SHADOWS, one full-picture batch: +1.0 ms a picture at
        // 5x, P1 12-04: the draw's taps ~0.5 ms of it). PS2HOST_GPU_SOFT_DATE_MASK=1 (trial; the first, a23738d, writing
        // the copy too, was slower than the taps): the counts; else the taps in the draw.
        static const bool soft_mask_on = [] {
            const char* e = std::getenv("PS2HOST_GPU_SOFT_DATE_MASK");
            return e && *e == '1';
        }();
        if (soft_mask_on && soft_date && (soft_date & 0xFFu) && softdate_pipeline_ && StorageSet(*feedback_)) {
            Image& counts = soft_counts_[{t->width, t->height}];
            if (!counts.image)
                MakeImage(counts, t->width, t->height, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                          VK_FORMAT_R8_UINT, t->scale);
            if (counts.image && counts.pw() == feedback_->pw() && counts.ph() == feedback_->ph() &&
                feedback_->pw() == t->pw() && feedback_->ph() == t->ph() && StorageSet(counts)) {
                destination_set = SoftDateSet(*feedback_, counts);
                if (destination_set) soft_counts = &counts;
            }
        }
        if (!soft_counts) destination_set = SampledSet(*feedback_);
    }
    // PS2HOST_GPU_WHATIF_FEEDBACK=0 (diagnosis only - WRONG pictures): no copy of the target for a draw that reads it
    // (its texture or the shader's blending) - the copy as an earlier one left it, the pass not ended for it: what the
    // own copies and their pass ends cost (P1's barrier attribution, 12-04). (The first copy is still made.)
    static const bool whatif_no_feedback = [] {
        const char* e = std::getenv("PS2HOST_GPU_WHATIF_FEEDBACK");
        return e && *e == '0';
    }();
    const bool skip_copy = copy_first && whatif_no_feedback &&
                           feedback_->layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    if (skip_copy) copy_first = false;
    // PS2HOST_GPU_WHATIF_FEEDBACK=1 (diagnosis only - WRONG pictures): a draw reading its own target (as its
    // texture) without the copy but with the pass ended and one full barrier - what reading the target in place
    // (a feedback-loop layout: one wait, no copy) would cost against the copy's two waits (God of War II's lightning).
    static const bool whatif_one_wait = [] {
        const char* e = std::getenv("PS2HOST_GPU_WHATIF_FEEDBACK");
        return e && *e == '1';
    }();
    const bool one_wait = copy_first && whatif_one_wait && source == t && !shader_blend &&
                          feedback_->layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    if (one_wait) copy_first = false;
    // PS2HOST_GPU_FEEDBACK_LOG=<file>: each batch - its target, whether it copies its target first, what it reads
    // (GS pixels; all) and covers, and Record's count (other work between) - the first 200000; for what copies a
    // later batch could have spared (P 2026-12-10: God of War II's lightning, ~5600 copies a picture of ~1000 image
    // pixels each, the GPU's time halved without them).
    static FILE* const feedback_log = [] {
        const char* e = std::getenv("PS2HOST_GPU_FEEDBACK_LOG");
        return e && *e ? std::fopen(e, "w") : nullptr;
    }();
    static int feedback_lines = 0;
    if (feedback_log && feedback_lines < 200000) {
        ++feedback_lines;
        std::fprintf(feedback_log, "%llu %X/%u/%02X copy %d all %d read %d %d %d %d cover %.0f %.0f %.0f %.0f rec %llu "
                     "tex %d target %d texfbp %X sblend %d date %d soft %u blend %u%u%u%u fix %02X sprite %d tfx %u\n",
                     (unsigned long long)g_batches, unsigned(state_.fbp), unsigned(state_.fbw), unsigned(state_.psm),
                     copy_first ? 1 : 0, read_all ? 1 : 0, read_x0, read_y0, read_x1, read_y1, cover[0], cover[1],
                     cover[2], cover[3], (unsigned long long)g_.records(), state_.textured ? 1 : 0,
                     state_.texture_target ? 1 : 0, unsigned(state_.tex_fbp), shader_blend ? 1 : 0, state_.date ? 1 : 0,
                     unsigned(soft_date), state_.blend ? unsigned(state_.a) : 9u, unsigned(state_.b), unsigned(state_.c),
                     unsigned(state_.d), unsigned(state_.fix), state_.sprite_prim ? 1 : 0, unsigned(state_.tfx));
    }
    // The profile's tag (MarkDraw): the target, and its texture's kind -
    // none, a target (its FBP), memory - with the shader's own blending.
    const std::uint32_t tag = (state_.fbp & 0x1FFu) << 20 | (state_.psm & 0x3Fu) << 14 |
                              (shader_blend ? 1u << 13 : 0u) |
                              (!state_.textured ? 0u : state_.texture_target ? (1u << 12) | (state_.tex_fbp & 0x1FFu) : 0x800u);
    FragmentParams params{};
    // PS2HOST_GPU_WHATIF=notex / noblend (diagnosis only - WRONG pictures): no texture read in the shader / no blending
    // (the shader's nor the blender's) - what sampling and blending each cost of the draws' time at most.
    static const int whatif_draw = [] {
        const char* w = std::getenv("PS2HOST_GPU_WHATIF");
        return !w ? 0 : std::string(w) == "notex" ? 1 : std::string(w) == "noblend" ? 2 : 0;
    }();
    params.textured = state_.textured && (texture != &blank_ || source || blank_texture) && whatif_draw != 1;
    params.tfx = std::uint32_t(state_.tfx);
    params.tcc = state_.tcc;
    // PS2HOST_GPU_WHATIF=noatest (diagnosis only - WRONG pictures): no alpha test in the shader (no discard).
    static const bool no_atest = [] {
        const char* w = std::getenv("PS2HOST_GPU_WHATIF");
        return w && std::string(w) == "noatest";
    }();
    params.atst = state_.alpha_test && !no_atest ? state_.atst : 1;
    params.aref = state_.aref;
    // AFAIL: what a pixel failing the alpha test still writes. Drawn as up to
    // two passes - the passing pixels with everything, then the failing ones
    // with what AFAIL keeps (the shader's mode 0 drops failing pixels, 1
    // passing ones, 2 none).
    struct Pass { std::uint32_t mode; bool depth_write; std::uint32_t write_mask; };
    const bool depth_write = state_.depth && state_.depth_write;
    const std::uint32_t kept = KeptBits(state_.fbmsk, state_.psm);
    const std::uint32_t mask = WriteMask(kept);
    // A channel FBMSK masks only in part is drawn exactly with two logic ops -
    // which replace blending, so only where the blend leaves the source as it
    // is (Burnout 3's race writes two bits of each half of its frame's pixels
    // through a 16-bit view). Otherwise the channel is written whole.
    const bool source_only = !state_.blend || (state_.a == state_.b && state_.d == BlendColour::Source) ||
                             (state_.a == BlendColour::Source && state_.b == BlendColour::Zero &&
                              state_.c == BlendAlpha::Fix && state_.fix == 0x80 && state_.d == BlendColour::Zero);
    const bool logic = g_.logic_op && PartlyMasked(kept) && source_only;
    // At most two, in place: a std::vector made from a list here was a heap allocation a batch - with the
    // batch's other copies, 11 % of the renderer's thread in ZOE's fight (sampler, 2026-11-13).
    struct Passes {
        Pass pass[2];
        std::size_t count = 0;
        void operator=(std::initializer_list<Pass> list) {
            count = 0;
            for (const Pass& p : list) pass[count++] = p;
        }
        void push_back(const Pass& p) { pass[count++] = p; }
        const Pass* begin() const { return pass; }
        const Pass* end() const { return pass + count; }
    } passes;
    if (!state_.alpha_test || state_.atst == 1) {
        passes = {{2, depth_write, mask}};
    } else {
        switch (state_.afail) {
            case 0: passes = {{0, depth_write, mask}}; break;                                   // KEEP
            case 1:                                                                              // FB_ONLY
                // The passing pixels' colour and depth, then the failing pixels' colour. Tried 2026-11-15
                // (PS2HOST_GPU_FB_ONLY_COLOUR_FIRST=1, the same pictures by construction): every pixel's colour
                // first (no discard: early depth tests), then the passing pixels' depth alone - ZOE's explosion
                // picture 29.7 -> 34.1 ms at 1x, 44.2 -> 42.0 ms at 1.75x: the depth pass still discards
                // while it writes depth. Kept off.
                static const bool colour_first = std::getenv("PS2HOST_GPU_FB_ONLY_COLOUR_FIRST") != nullptr;
                // PS2HOST_GPU_WHATIF=onepass (diagnosis only - WRONG pictures: the failing pixels write depth too):
                // one pass of every pixel, for what a one-pass AFAIL could save at most (P, 2026-12-02: God of War
                // II's two-pass batches ~23 % of the GPU at 1080p, P1's profile).
                static const bool one_pass = [] {
                    const char* w = std::getenv("PS2HOST_GPU_WHATIF");
                    return w && std::string(w) == "onepass";
                }();
                if (depth_write && one_pass) passes = {{2, true, mask}};
                else if (depth_write && colour_first) passes = {{2, false, mask}, {0, true, 0}};
                else if (depth_write) passes = {{0, true, mask}, {1, false, mask}};
                else passes = {{2, false, mask}};
                break;
            case 2:                                                                              // ZB_ONLY
                passes = {{0, depth_write, mask}};
                if (depth_write) passes.push_back({1, true, 0});
                break;
            default:                                                                             // RGB_ONLY
                switch (RgbOnlyOnePass(state_, g_.dual_source, g_.logic_op)) {
                    case 1: passes = {{2, false, mask}}; break;         // the alpha not written anyway
                    case 2: passes = {{4, false, mask}}; break;         // the alpha by the pass (kAlphaByPass)
                    default: passes = {{0, depth_write, mask}, {1, false, mask & 0x7u}}; break;
                }
                break;
        }
    }
    params.fge = state_.fog;
    params.fogcol = state_.fogcol;
    params.fix_factor = state_.c == BlendAlpha::Fix;
    params.fix = state_.fix;
    params.bilinear = std::uint32_t(state_.bilinear) | (source ? 0u : state_.mip);   // gs.frag's Mip
    // ANISOTROPIC FILTER (SetAnisotropy): the most taps a bilinear sample takes, gs.frag's AnisoSample.
    if (state_.bilinear) params.bilinear |= std::uint32_t(g_anisotropy.load(std::memory_order_relaxed) & 15) << 28;
    params.wms = state_.wms;
    params.wmt = state_.wmt;
    params.minu = state_.minu;
    params.maxu = state_.maxu;
    params.minv = state_.minv;
    params.maxv = state_.maxv;
    params.tw = state_.tw;
    params.th = state_.th;
    params.tex_format = source ? state_.tex_format : texture->replaced;     // gs.frag's Replaced
    // A palettized texture's indices through the draw's CLUT (its place in the ring set while recording).
    const bool palette = state_.textured && state_.palette && !source && !texture->replaced && clut_ring_mapped_;
    if (palette) params.tex_format = 5;
    params.texa = (state_.ta0 & 0xFFu) | (state_.ta1 & 0xFFu) << 8 | (state_.aem ? 1u : 0u) << 16;
    params.image_size = (bound->pw() & 0xFFFFu) | bound->ph() << 16;
    params.scale = source ? source->scale.Packed() : GsScale{}.Packed();
    params.blend_ops = std::uint32_t(state_.a) | std::uint32_t(state_.b) << 2 | std::uint32_t(state_.c) << 4 |
                       std::uint32_t(state_.d) << 6;
    // PS2HOST_GPU_WHATIF=nosnap (diagnosis only - WRONG pictures where a copy sprite is shifted): no kSnap - gs.frag's
    // per-pixel snap block (derivatives, ScaleBack's divisions) and the sprite clamp left out, for their cost.
    static const bool whatif_nosnap = [] {
        const char* w = std::getenv("PS2HOST_GPU_WHATIF");
        return w && std::string(w) == "nosnap";
    }();
    if (state_.textured && t->scale.Upscaled() && !whatif_nosnap && snap) params.blend_ops |= 2u << 8;
    // PS2HOST_GPU_WHATIF=flat (diagnosis only - WRONG pictures): gs.frag returns the vertex colour at once (blend_ops
    // bit 22) - against PCSX2's same frame (P1 12-04: the draws alone 12 ms a frame at 5x, PCSX2's whole frame 7.3).
    static const bool whatif_flat = [] {
        const char* w = std::getenv("PS2HOST_GPU_WHATIF");
        return w && std::string(w) == "flat";
    }();
    if (whatif_flat) params.blend_ops |= 1u << 22;
    // PS2HOST_GPU_WHATIF_TEXSTEPS=1 / 2 / 3 (diagnosis only - WRONG pictures): gs.frag's textured shading stopped
    // after the sample / the texture function / fog (blend_ops bits 26-27).
    static const std::uint32_t whatif_texsteps = [] {
        const char* e = std::getenv("PS2HOST_GPU_WHATIF_TEXSTEPS");
        return e && *e >= '1' && *e <= '3' ? std::uint32_t(*e - '0') : 0u;
    }();
    params.blend_ops |= whatif_texsteps << 26;
    // PS2HOST_GPU_NO_COPY_SNAP=1 (diagnosis): a 1x texture copied texel for texel onto a target drawn larger sampled
    // at each image pixel again, as before 8e7bbed (gs.frag, blend_ops bit 20).
    static const bool no_copy_snap = std::getenv("PS2HOST_GPU_NO_COPY_SNAP") != nullptr;
    if (no_copy_snap) params.blend_ops |= 1u << 20;
    if (Is16Bit(state_.psm)) params.blend_ops |= 1u << 16;    // gs.frag: colour cut to five bits a channel
    // SOFT DATE (gs.frag's SoftDate): bit 18 on, bit 19 DATM, bits 24-31 the radius in the target's image pixels (0:
    // the pixel's own alpha bit alone, the GS's test); bit 21 its multiply - the darkening the draw would do taken as
    // the target times (128 - FIX) / 128 - with FIX the multiply (the draw's blend reads no FIX: its factor is As).
    std::uint32_t soft_radius = 0;
    if (soft_date) {
        const std::uint32_t radius = soft_date & 0xFFu, multiply = soft_date >> 8;
        // (255: the count softdate.comp made - its radius, up to 254, pushed to it.)
        soft_radius = radius ? std::clamp((radius * t->scale.x + kScaleOne / 2) / kScaleOne, 1u, 254u) : 0u;
        params.blend_ops |= 1u << 18 | (state_.datm ? 1u << 19 : 0u) | (soft_counts ? 255u : soft_radius) << 24;
        if (multiply && state_.c != BlendAlpha::Fix) {
            params.blend_ops |= 1u << 21;
            params.fix = multiply;
        }
    }
    // TEXTURE FILTERING FAST: what the GPU's sampler can filter as the GS does - a texture from memory, its texels
    // RGBA as decoded (no palette indices, no pack replacement), bilinear at one level (no mipmapping: the GS's LOD
    // is its own), REPEAT or CLAMP (no region), the image TW x TH (its edges the texture's) - by the sampler, and
    // ANISOTROPIC FILTER by the sampler's own (gs.frag's HardwareSample, blend_ops bit 17). The rest as before.
    if (g_texture_filtering.load(std::memory_order_relaxed) == 1 && params.textured && !source &&
        params.tex_format == 0 && (params.bilinear & 3u) == 1u && state_.wms < 2 && state_.wmt < 2 &&
        ((bound->pw() == state_.tw && bound->ph() == state_.th) || blank_texture)) {
        const int level = g_anisotropy.load(std::memory_order_relaxed);        // 0 off, 1 2x .. 4 16x
        if (VkDescriptorSet hw = SetFor(*texture, kHwSampler + std::clamp(level, 0, kHwLevels - 1) * 4 +
                                                      (state_.wms == 1 ? 2 : 0) + (state_.wmt == 1 ? 1 : 0))) {
            set = hw;
            params.blend_ops |= 1u << 17;
            // Bit 23: no anisotropic filter - one level (maxLod 0), the same filter minified and magnified - so the
            // footprint decides nothing: gs.frag samples level 0 (textureLod) in place of textureGrad.
            // PS2HOST_GPU_TEXGRAD=1: textureGrad as before (to compare).
            static const bool texgrad = [] {
                const char* e = std::getenv("PS2HOST_GPU_TEXGRAD");
                return e && *e == '1';
            }();
            if (level <= 0 && !texgrad) params.blend_ops |= 1u << 23;
            params.bilinear &= 0x0FFFFFFFu;     // no taps of the shader's own anisotropic filter
            ++g_hw_filtered;
        }
    }
    // PS2HOST_GPU_PROFILE_BY=sampling: the draws' time by how the texture is read - the GPU's sampler (FAST), or
    // why not (the first that holds): 1 untextured, 2 a target, 3 a pack replacement, 4 palette indices (the CLUT
    // in the shader), 5 PSMT8H, 6 24-bit, 7 16-bit (TEXA in the shader), 8 nearest, 9 mipmapped, 10 a region clamp,
    // 11 the image not TW x TH, 12 ACCURATE (or the sampler's set missing); 0 the sampler.
    std::uint32_t sampling = 0;
    if ((params.blend_ops >> 17) & 1u) sampling = 0;
    else if (!params.textured) sampling = 1;
    else if (source) sampling = 2;
    else if (params.tex_format == 5) sampling = 4;
    else if (params.tex_format == 4) sampling = 5;
    else if (params.tex_format == 1) sampling = 6;
    else if (params.tex_format == 2) sampling = 7;
    else if (params.tex_format != 0) sampling = 3;
    else if ((params.bilinear & 1u) == 0u && (params.bilinear & 2u) == 0u) sampling = 8;
    else if ((params.bilinear & 3u) != 1u) sampling = 9;
    else if (state_.wms >= 2 || state_.wmt >= 2) sampling = 10;
    else if (bound->pw() != state_.tw || bound->ph() != state_.th) sampling = 11;
    else sampling = 12;
    const std::uint32_t count = std::uint32_t(pending_.size());
    // PS2HOST_GPU_COUNT=1: the pixels the batch's triangles cover (their areas, unclipped - GS pixels times the
    // target's scale), and how many of them textured, for RendererCounters - against the picture's own size, the
    // overdraw the fill rate pays.
    static const bool count_pixels = std::getenv("PS2HOST_GPU_COUNT") != nullptr;
    if (count_pixels && count >= 3) {
        // Each triangle clipped to the scissor (and the target) first - as the GPU draws it.
        const double cx0 = std::max(0, state_.scissor_x0), cy0 = std::max(0, state_.scissor_y0);
        const double cx1 = std::min<double>(t->width, state_.scissor_x1 + 1.0);
        const double cy1 = std::min<double>(t->height, state_.scissor_y1 + 1.0);
        double area = 0, raw = 0;
        for (std::uint32_t i = 0; cx1 > cx0 && cy1 > cy0 && i + 2 < count; i += 3) {
            double px[12], py[12];
            int n = 3;
            for (int k = 0; k < 3; ++k) px[k] = pending_[i + k].x, py[k] = pending_[i + k].y;
            // Sutherland-Hodgman against x >= cx0, x <= cx1, y >= cy0, y <= cy1.
            for (int edge = 0; edge < 4 && n; ++edge) {
                double qx[12], qy[12];
                int m = 0;
                const auto inside = [&](double x, double y) {
                    return edge == 0 ? x >= cx0 : edge == 1 ? x <= cx1 : edge == 2 ? y >= cy0 : y <= cy1;
                };
                for (int k = 0; k < n; ++k) {
                    const double ax = px[k], ay = py[k], bx = px[(k + 1) % n], by = py[(k + 1) % n];
                    const bool ain = inside(ax, ay), bin = inside(bx, by);
                    if (ain && m < 12) qx[m] = ax, qy[m] = ay, ++m;
                    if (ain != bin && m < 12) {
                        const double bound = edge == 0 ? cx0 : edge == 1 ? cx1 : edge == 2 ? cy0 : cy1;
                        const double f = edge < 2 ? (bound - ax) / (bx - ax) : (bound - ay) / (by - ay);
                        qx[m] = ax + (bx - ax) * f, qy[m] = ay + (by - ay) * f, ++m;
                    }
                }
                n = m;
                for (int k = 0; k < n; ++k) px[k] = qx[k], py[k] = qy[k];
            }
            double twice = 0;
            for (int k = 0; k < n; ++k) twice += px[k] * py[(k + 1) % n] - px[(k + 1) % n] * py[k];
            area += std::fabs(twice) * 0.5;
            raw += std::fabs(twice) * 0.5;
        }
        // The batch's triangles' mean size in GS pixels, as a power of four (0: under 4 .. 9: 262144 and over).
        std::uint32_t size = 0;
        for (double mean = raw / double(count / 3); size < 9 && mean >= 4.0; mean /= 4.0) ++size;
        area *= double(t->scale.x) * t->scale.y / (double(kScaleOne) * kScaleOne);
        g_pixels[0] += std::uint64_t(area);
        if (params.textured) g_pixels[1] += std::uint64_t(area);
        if (sampling >= 4 && sampling != 8 && params.textured && !source) g_pixels[2] += std::uint64_t(area);
        std::lock_guard<std::mutex> hold(g_pixels_lock);
        g_pixels_by[(state_.fbp & 0x1FFu) << 12 | (state_.psm & 0x3Fu) << 6 | (state_.sprite_prim ? 1u << 5 : 0u) |
                    (state_.blend ? 1u << 4 : 0u) | size] += std::uint64_t(area);
    }
    static int complaints = 0;
    if (!set && complaints < 5) {
        ++complaints;
        std::fprintf(stderr, "[ps2gpu] a batch was dropped: no descriptor set\n");
    }
    // A target read as PSMT8H looks its texels up in the CLUT (gs.frag): the rows still held go first.
    if (set && source && (params.tex_format & 0xFFu) == 4u && clut_pending_rows_)
        g_.Record([&](VkCommandBuffer cmd) { UploadPendingClut(cmd); });
    if (set) {
        g_.RecordInPass([&](VkCommandBuffer cmd) {
            // Barriers and copies cannot go inside a rendering pass: a batch
            // needing one, or drawing elsewhere, ends the open pass first.
            const bool outside = state_.date || copy_first || one_wait ||
                                 (source && !(skip_copy && source == t) &&
                                  source->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            if (outside || open_target_ != t || open_depth_ != depth)
                EndPass(cmd, state_.date ? kEndDate : copy_first ? kEndFeedback : outside ? kEndSource
                             : open_target_ != t ? kEndTarget : kEndDepth);
            if (state_.date && !soft_date && !WhatIfD32()) DateSetup(cmd, *t, *depth, state_.datm);
            if (one_wait) {
                ++g_feedback;
                MemoryBarrier(cmd);
            }
            if (copy_first) {
                ++g_feedback;
                Transition(cmd, *t, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT);
                Transition(cmd, *feedback_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT);
                VkImageCopy region{};
                region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                region.dstSubresource = region.srcSubresource;
                region.extent = {t->pw(), t->ph(), 1};
                if (!read_all) {
                    // The texels it reads and one around (rounding), in the image's pixels.
                    const int x0 = int(t->EdgeX(std::uint32_t(std::clamp(read_x0 - 1, 0, int(t->width) - 1))));
                    const int y0 = int(t->EdgeY(std::uint32_t(std::clamp(read_y0 - 1, 0, int(t->height) - 1))));
                    const int x1 = int(t->EdgeX(std::uint32_t(std::clamp(read_x1 + 1, 0, int(t->width) - 1) + 1)));
                    const int y1 = int(t->EdgeY(std::uint32_t(std::clamp(read_y1 + 1, 0, int(t->height) - 1) + 1)));
                    region.srcOffset = {x0, y0, 0};
                    region.dstOffset = region.srcOffset;
                    region.extent = {std::uint32_t(x1 - x0), std::uint32_t(y1 - y0), 1};
                }
                vkCmdCopyImage(cmd, t->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, feedback_->image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
                g_feedback_px += std::uint64_t(region.extent.width) * region.extent.height;
                if (soft_date) {
                    ++g_soft_copies;
                    g_soft_copy_px += std::uint64_t(region.extent.width) * region.extent.height;
                    if ((state_.fbmsk >> 24) != 0xFFu) ++g_soft_alpha_written;
                }
                g_.Mark(cmd, kProfFeedback);
                if (soft_counts) {
                    // SOFT DATE: each pixel's count of passing taps over the copy (softdate.comp; the profile's DATE).
                    Transition(cmd, *feedback_, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_READ_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    Transition(cmd, *soft_counts, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    const VkDescriptorSet sets[2] = {feedback_->storage, soft_counts->storage};
                    const std::uint32_t push[2] = {soft_radius, state_.datm ? 1u : 0u};
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, softdate_pipeline_);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, softdate_layout_, 0, 2, sets, 0,
                                            nullptr);
                    vkCmdPushConstants(cmd, softdate_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, push);
                    vkCmdDispatch(cmd, (feedback_->pw() + 31) / 32, (feedback_->ph() + 31) / 32, 1);
                    ++g_dispatches;
                    g_.Mark(cmd, kProfDate);
                    Transition(cmd, *soft_counts, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT,
                               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
                }
                Transition(cmd, *feedback_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT,
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
            } else if (source && !(skip_copy && source == t)) {
                Transition(cmd, *source, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT,
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
            }
            if (!open_target_) {
            const VkImageLayout drawn_in =
                GeneralTargets() ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            Transition(cmd, *t, drawn_in,
                       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT,
                       VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
            VkRenderingAttachmentInfo colour{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            colour.imageView = t->view;
            colour.imageLayout = drawn_in;
            colour.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            colour.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            Transition(cmd, *depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                       VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                       VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
            VkRenderingAttachmentInfo z{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            z.imageView = depth->view;
            z.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            z.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            z.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, {t->pw(), std::min(t->ph(), depth->ph())}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &colour;
            ri.pDepthAttachment = &z;
            ri.pStencilAttachment = WhatIfD32() ? nullptr : &z;
            ++g_passes;
            vkCmdBeginRendering(cmd, &ri);
            open_target_ = t;
            open_depth_ = depth;
            }
            // ZTST: NEVER, ALWAYS, GEQUAL, GREATER - the larger Z is nearer.
            static const VkCompareOp kCompare[4] = {VK_COMPARE_OP_NEVER, VK_COMPARE_OP_ALWAYS,
                                                    VK_COMPARE_OP_GREATER_OR_EQUAL, VK_COMPARE_OP_GREATER};
            if (drawn_.recording != g_.recording_id()) drawn_ = DrawState{g_.recording_id()};
            DrawState& d = drawn_;
            // PS2HOST_GPU_WHATIF=nodepth (diagnosis only - WRONG pictures): no depth test, for its cost.
            static const bool no_depth = [] {
                const char* w = std::getenv("PS2HOST_GPU_WHATIF");
                return w && std::string(w) == "nodepth";
            }();
            const int depth_test = state_.depth && !no_depth ? 1 : 0, stencil_test = state_.date && !soft_date && !WhatIfD32() ? 1 : 0;
            const int compare = int(state_.ztst & 3);
            g_state_calls += (d.depth_test != depth_test) + (d.stencil_test != stencil_test) + (d.compare != compare);
            if (d.depth_test != depth_test) vkCmdSetDepthTestEnable(cmd, VkBool32(d.depth_test = depth_test));
            if (d.stencil_test != stencil_test) vkCmdSetStencilTestEnable(cmd, VkBool32(d.stencil_test = stencil_test));
            if (d.compare != compare) vkCmdSetDepthCompareOp(cmd, kCompare[d.compare = compare]);
            if (d.sets[0] != set || d.sets[1] != clut_set_) {
                d.sets[0] = set;
                d.sets[1] = clut_set_;
                ++g_set_binds;
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 2, d.sets, 0, nullptr);
            }
            if (destination_set) {
                ++g_set_binds;
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 2, 1, &destination_set, 0,
                                        nullptr);
            }
            // The GS's pixels at exactly the scale (a fractional one: the image ends within a GS pixel).
            const VkViewport vp{0, 0, float(double(t->width) * t->scale.x / kScaleOne),
                                float(double(t->height) * t->scale.y / kScaleOne), 0, 1};
            if (std::memcmp(&vp, &d.viewport, sizeof vp) != 0) {
                d.viewport = vp;
                ++g_state_calls;
                vkCmdSetViewport(cmd, 0, 1, &vp);
            }
            const std::int32_t x0 = std::max(0, state_.scissor_x0), y0 = std::max(0, state_.scissor_y0);
            const std::int32_t x1 = std::min(std::int32_t(t->width) - 1, state_.scissor_x1);
            const std::int32_t y1 = std::min(std::int32_t(std::min(t->height, depth->height)) - 1, state_.scissor_y1);
            const std::uint32_t ex0 = t->EdgeX(std::uint32_t(x0)), ey0 = t->EdgeY(std::uint32_t(y0));
            const std::uint32_t ex1 = x1 >= x0 ? t->EdgeX(std::uint32_t(x1 + 1)) : ex0;
            const std::uint32_t ey1 = y1 >= y0 ? t->EdgeY(std::uint32_t(y1 + 1)) : ey0;
            // PS2HOST_GPU_WHATIF=scissor1 (diagnosis only - WRONG pictures): each draw's scissor one image pixel - the
            // vertices, the state and the passes as they are, next to no fill: what the draws cost before the pixels
            // (God of War II at 1x: ~2 ms of draws neither the shader, the barriers nor the fill explain, P1 12-04).
            static const bool scissor1 = [] {
                const char* w = std::getenv("PS2HOST_GPU_WHATIF");
                return w && std::string(w) == "scissor1";
            }();
            const VkRect2D sc{{std::int32_t(ex0), std::int32_t(ey0)},
                              {scissor1 ? std::min(ex1 - ex0, 1u) : ex1 - ex0, scissor1 ? std::min(ey1 - ey0, 1u) : ey1 - ey0}};
            if (std::memcmp(&sc, &d.scissor, sizeof sc) != 0) {
                d.scissor = sc;
                ++g_state_calls;
                vkCmdSetScissor(cmd, 0, 1, &sc);
            }
            const float size[2] = {float(t->width), float(t->height)};
            if (size[0] != d.size[0] || size[1] != d.size[1]) {
                d.size[0] = size[0];
                d.size[1] = size[1];
                vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, 8, size);
            }
            // The ring's chunk bound once, at its start; the batch by its first vertex.
            if (d.vertices != vertex_buffer) {
                d.vertices = vertex_buffer;
                const VkDeviceSize zero = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer, &zero);
            }
            // The ranges: this batch's own, or (never read) the vertices' buffer from its start.
            if (d.ranges != vertex_buffer || d.range_offset != range_binding_offset) {
                d.ranges = vertex_buffer;
                d.range_offset = range_binding_offset;
                vkCmdBindVertexBuffers(cmd, 1, 1, &vertex_buffer, &range_binding_offset);
            }
            const std::uint32_t first = std::uint32_t(vertex_offset / sizeof(PackedVertex));
            if (palette)
                params.clut = ClutWord(ClutRingEntry(), state_.csa, state_.palette_eight);
            // PABE splits each pass again: blended where As >= 0x80 (the shader's
            // pabe 1), not blended below (pabe 2, the pipeline without blending).
            const bool split = state_.blend && state_.pabe;
            for (const Pass& pass : passes) {
                for (std::uint32_t half = split ? 1 : 0; half <= (split ? 2u : 0u); ++half) {
                    std::uint32_t key = (PipelineKey(state_) & ~(0xFu << 9)) | ((~pass.write_mask & 0xFu) << 9);
                    if (half == 2 || whatif_draw == 2) key &= 0xFu << 9;    // blending off
                    if (pass.mode == 4) key |= kAlphaByPass;                 // (RgbOnlyOnePass)
                    // Partly masked: AND with the kept bits, then OR the rest
                    // in (a channel this pass leaves alone keeps every bit).
                    std::uint32_t keep = kept;
                    for (int channel = 0; channel < 4; ++channel)
                        if (!(pass.write_mask >> channel & 1)) keep |= 0xFFu << (8 * channel);
                    for (std::uint32_t op = logic ? 1 : 0; op <= (logic ? 2u : 0u); ++op) {
                        const std::uint32_t op_key = op ? ((key & (0xFu << 9)) | op << 13) : key;
                        params.afail = pass.mode;
                        params.pabe = half;
                        params.logic = op;
                        // PS2HOST_GPU_UBERSHADER=1: every draw with the whole shader.
                        static const bool whole = std::getenv("PS2HOST_GPU_UBERSHADER") != nullptr;
                        const std::uint32_t full_key =
                            whole ? op_key : op_key | ((~Features(params) & kFeatureBits) << kFeatureShift);
                        const VkPipeline chosen = PipelineFor(full_key);
                        if (!chosen) {
                            // (SKIP / WAIT leave a draw out while its pipeline is made: no complaint.)
                            const bool skipping = async_pipelines_ && (shader_mode_ == kShaderSkip ||
                                                                       shader_mode_ == kShaderWait);
                            if (!skipping && complaints < 5) {
                                ++complaints;
                                std::fprintf(stderr, "[ps2gpu] a batch was dropped: no pipeline\n");
                            }
                            continue;
                        }
                        if (d.pipeline != chosen) {
                            d.pipeline = chosen;
                            ++g_pipeline_binds;
                            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, chosen);
                        }
                        if (dynamic_blend_ && d.blend_key != (full_key & (0xFFFFu | kAlphaByPass))) {
                            // The blending this key's pipeline would have had, set: what changed of it.
                            const VkPipelineColorBlendAttachmentState was =
                                Blending(d.blend_key == ~0u ? ~0u : d.blend_key, g_.dual_source);
                            const VkPipelineColorBlendAttachmentState b = Blending(full_key, g_.dual_source);
                            const bool fresh = d.blend_key == ~0u;
                            ++g_state_calls;        // (one to three of them: counted as one)
                            if (fresh || was.blendEnable != b.blendEnable) set_blend_enable_(cmd, 0, 1, &b.blendEnable);
                            const VkColorBlendEquationEXT eq{b.srcColorBlendFactor, b.dstColorBlendFactor, b.colorBlendOp,
                                                             b.srcAlphaBlendFactor, b.dstAlphaBlendFactor, b.alphaBlendOp};
                            const VkColorBlendEquationEXT eq_was{was.srcColorBlendFactor, was.dstColorBlendFactor,
                                                                 was.colorBlendOp, was.srcAlphaBlendFactor,
                                                                 was.dstAlphaBlendFactor, was.alphaBlendOp};
                            if (fresh || (b.blendEnable && std::memcmp(&eq, &eq_was, sizeof eq) != 0))
                                set_blend_equation_(cmd, 0, 1, &eq);
                            if (fresh || was.colorWriteMask != b.colorWriteMask)
                                set_write_mask_(cmd, 0, 1, &b.colorWriteMask);
                            d.blend_key = full_key & (0xFFFFu | kAlphaByPass);
                        }
                        const int depth_write = pass.depth_write && op != 1 ? 1 : 0;
                        if (d.depth_write != depth_write) {
                            ++g_state_calls;
                            vkCmdSetDepthWriteEnable(cmd, VkBool32(d.depth_write = depth_write));
                        }
                        params.keep = keep;
                        vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_FRAGMENT_BIT, kFragmentOffset,
                                           sizeof params, &params);
                        ++g_draws;
                        // PS2HOST_GPU_WHATIF=nodraw (diagnosis only - WRONG pictures): the passes begun and ended,
                        // their state set, no draw recorded - what the passes cost by themselves.
                        static const bool nodraw = [] {
                            const char* w = std::getenv("PS2HOST_GPU_WHATIF");
                            return w && std::string(w) == "nodraw";
                        }();
                        // PS2HOST_GPU_WHATIF=onetri (diagnosis only - WRONG pictures): each draw only its first
                        // three vertices - the draw's state as it is, next to no vertex work.
                        static const bool onetri = [] {
                            const char* w = std::getenv("PS2HOST_GPU_WHATIF");
                            return w && std::string(w) == "onetri";
                        }();
                        const std::uint32_t drawn_count = onetri ? std::min(count, 3u) : count;
                        g_vertices += drawn_count;
                        if (!nodraw) vkCmdDraw(cmd, drawn_count, 1, first, 0);
                        // PS2HOST_GPU_PROFILE_BY=features: the draws' time by what the shader does (Features'
                        // bits), the alpha test's pass (AFAIL), blending, and the vertex count's power of two.
                        static const bool by_features = [] {
                            const char* by = std::getenv("PS2HOST_GPU_PROFILE_BY");
                            return by && std::string(by) == "features";
                        }();
                        static const bool by_sampling = [] {
                            const char* by = std::getenv("PS2HOST_GPU_PROFILE_BY");
                            return by && std::string(by) == "sampling";
                        }();
                        std::uint32_t bucket = 0;
                        while (bucket < 15 && (2u << bucket) <= count) ++bucket;
                        g_.MarkDraw(cmd, by_features ? 0x80000000u | (Features(params) & kFeatureBits) << 16 |
                                                           (pass.mode & 3u) << 12 | (state_.blend ? 1u << 11 : 0u) |
                                                           (pass.depth_write ? 1u << 10 : 0u) | bucket
                                         : by_sampling ? 0x40000000u | sampling << 8 | (state_.fbp & 0xFFu)
                                                       : tag);
                    }
                }
            }
        });
    }
    pending_.clear();
}

bool VulkanGsRenderer::ReadDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height,
                                 std::vector<std::uint32_t>* z) {
    Flush();
    auto found = depths_.find(Key{zbp, width, height});
    if (found == depths_.end()) return false;
    Image& d = found->second;
    const VkDeviceSize bytes = VkDeviceSize(d.pw()) * d.ph() * 4;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    if (!Buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &buffer, &memory, &mapped)) return false;
    g_.Run([&](VkCommandBuffer cmd) {
        Transition(cmd, d, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
        copy.imageExtent = {d.pw(), d.ph(), 1};
        vkCmdCopyImageToBuffer(cmd, d.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &copy);
        g_.Mark(cmd, kProfReadback);
    }, "a depth read-back");
    // Z / 2^32 back to the GS's Z, a GS pixel each (the middle of each square).
    const float* in = static_cast<const float*>(mapped);
    z->resize(std::size_t(width) * height);
    for (std::uint32_t y = 0; y < height; ++y)
        for (std::uint32_t x = 0; x < width; ++x) {
            const double v = double(in[std::size_t(ScaleMid(y, d.scale.y)) * d.pw() + ScaleMid(x, d.scale.x)]) * 4294967296.0 + 0.5;
            (*z)[std::size_t(y) * width + x] = v <= 0.0 ? 0u : v >= 4294967295.0 ? 0xFFFFFFFFu : std::uint32_t(v);
        }
    vkUnmapMemory(g_.device, memory);
    vkDestroyBuffer(g_.device, buffer, nullptr);
    vkFreeMemory(g_.device, memory, nullptr);
    return true;
}

bool VulkanGsRenderer::ReadImage(Image& t, std::vector<std::uint32_t>* pixels) {
    Flush();
    const VkDeviceSize bytes = VkDeviceSize(t.width) * t.height * 4;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    if (!Buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &buffer, &memory, &mapped)) return false;
    g_.Run([&](VkCommandBuffer cmd) {
        Transition(cmd, t, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {t.width, t.height, 1};
        vkCmdCopyImageToBuffer(cmd, t.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &copy);
        g_.Mark(cmd, kProfReadback);
    }, "a texture read-back");
    pixels->assign(std::size_t(t.width) * t.height, 0);
    std::memcpy(pixels->data(), mapped, bytes);
    vkUnmapMemory(g_.device, memory);
    vkDestroyBuffer(g_.device, buffer, nullptr);
    vkFreeMemory(g_.device, memory, nullptr);
    return true;
}

bool VulkanGsRenderer::ReadTexture(std::uint64_t key, std::vector<std::uint32_t>* pixels, std::uint32_t* width,
                                   std::uint32_t* height) {
    auto found = textures_.find(key);
    if (found == textures_.end() || !found->second.image.image) return false;
    *width = found->second.image.width;
    *height = found->second.image.height;
    return ReadImage(found->second.image, pixels);
}

bool VulkanGsRenderer::ReadTargetFull(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm,
                                      std::vector<std::uint32_t>* pixels, std::uint32_t* width,
                                      std::uint32_t* height) {
    Flush();
    auto found = targets_.find(Key{fbp, fbw, psm});
    if (found == targets_.end()) return false;
    Image& t = found->second;
    const VkDeviceSize bytes = VkDeviceSize(t.pw()) * t.ph() * 4;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    if (!Buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &buffer, &memory, &mapped)) return false;
    g_.Run([&](VkCommandBuffer cmd) {
        Transition(cmd, t, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {t.pw(), t.ph(), 1};
        vkCmdCopyImageToBuffer(cmd, t.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &copy);
        g_.Mark(cmd, kProfReadback);
    }, "a target read-back");
    const std::uint32_t* from = static_cast<const std::uint32_t*>(mapped);
    pixels->assign(from, from + std::size_t(t.pw()) * t.ph());
    *width = t.pw();
    *height = t.ph();
    vkUnmapMemory(g_.device, memory);
    vkDestroyBuffer(g_.device, buffer, nullptr);
    vkFreeMemory(g_.device, memory, nullptr);
    return true;
}

bool VulkanGsRenderer::ReadTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm,
                                  std::vector<std::uint32_t>* pixels, std::uint32_t* width, std::uint32_t* height) {
    Flush();
    auto found = targets_.find(Key{fbp, fbw, psm});
    if (found == targets_.end()) return false;
    Image& t = found->second;
    const VkDeviceSize bytes = VkDeviceSize(t.pw()) * t.ph() * 4;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    if (!Buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &buffer, &memory, &mapped)) return false;
    g_.Run([&](VkCommandBuffer cmd) {
        Transition(cmd, t, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {t.pw(), t.ph(), 1};
        vkCmdCopyImageToBuffer(cmd, t.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &copy);
        g_.Mark(cmd, kProfReadback);
    }, "a target read-back");
    pixels->assign(std::size_t(t.width) * t.height, 0);
    {
        const std::uint32_t* from = static_cast<const std::uint32_t*>(mapped);
        for (std::uint32_t y = 0; y < t.height; ++y)
            for (std::uint32_t x = 0; x < t.width; ++x)
                (*pixels)[std::size_t(y) * t.width + x] = from[std::size_t(ScaleMid(y, t.scale.y)) * t.pw() + ScaleMid(x, t.scale.x)];
    }
    *width = t.width;
    *height = t.height;
    vkUnmapMemory(g_.device, memory);
    vkDestroyBuffer(g_.device, buffer, nullptr);
    vkFreeMemory(g_.device, memory, nullptr);
    return true;
}

VulkanGsRenderer::~VulkanGsRenderer() {
    if (!pipeline_workers_.empty()) {
        {
            std::lock_guard<std::mutex> hold(pipeline_lock_);
            pipeline_stop_ = true;
        }
        pipeline_wake_.notify_all();
        for (std::thread& worker : pipeline_workers_) worker.join();
    }
    for (const auto& [key, pipeline] : pipelines_made_)
        if (pipeline) pipelines_.emplace(key, pipeline);
    while (cache_saving_.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    g_.Submit();
    {
        std::lock_guard<std::mutex> hold(g_queue_lock);
        vkDeviceWaitIdle(g_.device);
    }
    for (auto& [key, t] : targets_) DestroyImage(t);
    DestroyImage(shuffle_table_);
    for (auto& [key, c] : zop_copies_) DestroyImage(c);
    for (auto& [key, c] : zop_tables_) DestroyImage(c);
    for (auto& [key, d] : depths_) DestroyImage(d);
    for (auto& [key, texture] : textures_) DestroyImage(texture.image);
    for (auto& [size, list] : texture_pool_)
        for (Texture& texture : list) DestroyImage(texture.image);
    DestroyImage(blank_.image);
    for (auto& [size, copy] : feedbacks_) DestroyImage(copy);
    for (auto& [size, counts] : soft_counts_) DestroyImage(counts);
    for (VkDeviceMemory block : image_blocks_) vkFreeMemory(g_.device, block, nullptr);     // (ImageMemory's)
    image_blocks_.clear();
    image_pieces_.clear();
    for (const Staged& staged : staging_free_) {
        vkUnmapMemory(g_.device, staged.memory);
        vkDestroyBuffer(g_.device, staged.buffer, nullptr);
        vkFreeMemory(g_.device, staged.memory, nullptr);
    }
    for (VertexRing* rings : {vertex_rings_, staging_rings_})
        for (int slot = 0; slot < VulkanGpu::kSlots; ++slot)
        for (VertexChunk& chunk : rings[slot].chunks) {
            vkDestroyBuffer(g_.device, chunk.buffer, nullptr);
            vkFreeMemory(g_.device, chunk.memory, nullptr);
        }
    for (auto& [key, pipeline] : pipelines_) vkDestroyPipeline(g_.device, pipeline, nullptr);
    if (date_pipeline_) vkDestroyPipeline(g_.device, date_pipeline_, nullptr);
    for (VkSampler s : samplers_)
        if (s) vkDestroySampler(g_.device, s, nullptr);
    for (VkSampler s : hw_samplers_)
        if (s) vkDestroySampler(g_.device, s, nullptr);
    if (pool_) vkDestroyDescriptorPool(g_.device, pool_, nullptr);
    if (set_layout_) vkDestroyDescriptorSetLayout(g_.device, set_layout_, nullptr);
    if (clut_set_layout_) vkDestroyDescriptorSetLayout(g_.device, clut_set_layout_, nullptr);
    if (clut_ring_memory_) vkUnmapMemory(g_.device, clut_ring_memory_);
    if (clut_ring_) vkDestroyBuffer(g_.device, clut_ring_, nullptr);
    if (clut_ring_memory_) vkFreeMemory(g_.device, clut_ring_memory_, nullptr);
    if (layout_) vkDestroyPipelineLayout(g_.device, layout_, nullptr);
    if (vert_) vkDestroyShaderModule(g_.device, vert_, nullptr);
    if (frag_) vkDestroyShaderModule(g_.device, frag_, nullptr);
    if (frag_blend_) vkDestroyShaderModule(g_.device, frag_blend_, nullptr);
    if (swizzle_pipeline_) vkDestroyPipeline(g_.device, swizzle_pipeline_, nullptr);
    if (shuffle_pipeline_) vkDestroyPipeline(g_.device, shuffle_pipeline_, nullptr);
    if (shuffle_layout_) vkDestroyPipelineLayout(g_.device, shuffle_layout_, nullptr);
    if (shuffle_) vkDestroyShaderModule(g_.device, shuffle_, nullptr);
    if (shuffle16_pipeline_) vkDestroyPipeline(g_.device, shuffle16_pipeline_, nullptr);
    if (shuffle16_layout_) vkDestroyPipelineLayout(g_.device, shuffle16_layout_, nullptr);
    if (shuffle16_) vkDestroyShaderModule(g_.device, shuffle16_, nullptr);
    if (shuffle16_depth_pipeline_) vkDestroyPipeline(g_.device, shuffle16_depth_pipeline_, nullptr);
    if (shuffle16_depth_layout_) vkDestroyPipelineLayout(g_.device, shuffle16_depth_layout_, nullptr);
    if (shuffle16_depth_) vkDestroyShaderModule(g_.device, shuffle16_depth_, nullptr);
    if (convert_pipeline_) vkDestroyPipeline(g_.device, convert_pipeline_, nullptr);
    if (convert_layout_) vkDestroyPipelineLayout(g_.device, convert_layout_, nullptr);
    if (convert_) vkDestroyShaderModule(g_.device, convert_, nullptr);
    if (zconvert_pipeline_) vkDestroyPipeline(g_.device, zconvert_pipeline_, nullptr);
    if (zload_pipeline_) vkDestroyPipeline(g_.device, zload_pipeline_, nullptr);
    if (zop_pipeline_) vkDestroyPipeline(g_.device, zop_pipeline_, nullptr);
    if (zop_layout_) vkDestroyPipelineLayout(g_.device, zop_layout_, nullptr);
    if (zop_frag_) vkDestroyShaderModule(g_.device, zop_frag_, nullptr);
    if (zop_table_pipeline_) vkDestroyPipeline(g_.device, zop_table_pipeline_, nullptr);
    if (zop_table_layout_) vkDestroyPipelineLayout(g_.device, zop_table_layout_, nullptr);
    if (zop_frag_table_) vkDestroyShaderModule(g_.device, zop_frag_table_, nullptr);
    if (zop_table_comp_pipeline_) vkDestroyPipeline(g_.device, zop_table_comp_pipeline_, nullptr);
    if (zop_table_comp_layout_) vkDestroyPipelineLayout(g_.device, zop_table_comp_layout_, nullptr);
    if (zop_table_comp_) vkDestroyShaderModule(g_.device, zop_table_comp_, nullptr);
    if (softdate_pipeline_) vkDestroyPipeline(g_.device, softdate_pipeline_, nullptr);
    if (softdate_layout_) vkDestroyPipelineLayout(g_.device, softdate_layout_, nullptr);
    if (softdate_comp_) vkDestroyShaderModule(g_.device, softdate_comp_, nullptr);
    if (zconvert_layout_) vkDestroyPipelineLayout(g_.device, zconvert_layout_, nullptr);
    if (zload_layout_) vkDestroyPipelineLayout(g_.device, zload_layout_, nullptr);
    if (zconvert_) vkDestroyShaderModule(g_.device, zconvert_, nullptr);
    if (zload_frag_) vkDestroyShaderModule(g_.device, zload_frag_, nullptr);
    for (auto& format : swizzle_image_specialised_)
        for (auto& direction : format)
            for (VkPipeline pipeline : direction)
                if (pipeline) vkDestroyPipeline(g_.device, pipeline, nullptr);
    if (swizzle_layout_) vkDestroyPipelineLayout(g_.device, swizzle_layout_, nullptr);
    if (swizzle_pool_) vkDestroyDescriptorPool(g_.device, swizzle_pool_, nullptr);
    if (texture_storage_pool_) vkDestroyDescriptorPool(g_.device, texture_storage_pool_, nullptr);
    if (cache_) vkDestroyPipelineCache(g_.device, cache_, nullptr);
    if (swizzle_set_layout_) vkDestroyDescriptorSetLayout(g_.device, swizzle_set_layout_, nullptr);
    if (swizzle_) vkDestroyShaderModule(g_.device, swizzle_, nullptr);
    if (decode_pipeline_) vkDestroyPipeline(g_.device, decode_pipeline_, nullptr);
    if (decode_) vkDestroyShaderModule(g_.device, decode_, nullptr);
    for (auto [buffer, memory] : {std::pair{gsmem_, gsmem_memory_}, std::pair{linear_, linear_memory_},
                                  std::pair{clut_, clut_memory_}, std::pair{tables_, tables_memory_}}) {
        if (buffer) vkDestroyBuffer(g_.device, buffer, nullptr);
        if (memory) vkFreeMemory(g_.device, memory, nullptr);
    }
}

}  // namespace

std::uint64_t GpuBusyNanoseconds() { return g_gpu_ns.load(); }

std::string GpuProfileReport() {
    static const char* const kNames[kProfKinds] = {"other", "draws", "colour to memory", "image<->linear",
                                                   "memory copies", "feedback copies", "decodes", "uploads", "clears",
                                                   "DATE", "read-backs", "colour from memory", "depth to memory",
                                                   "depth from memory", "view conversions", "channel shuffles"};
    std::uint64_t total = 0, ns[kProfKinds];
    for (int i = 0; i < kProfKinds; ++i) total += ns[i] = g_profile_ns[i].exchange(0);
    if (!total) return "";
    std::string out = "GPU " + std::to_string(total / 1000000) + " ms:";
    {
        // The display's, apart (not in the total): its presents and its paced copies.
        const std::uint64_t present = g_display_present_ns.exchange(0), copy = g_display_copy_ns.exchange(0);
        const std::uint64_t presents = g_display_presents.exchange(0);
        char text[160];
        std::snprintf(text, sizeof text, " [display: presents %.1f ms (%llu, %.3f ms each), paced copies %.1f ms]",
                      double(present) / 1e6, (unsigned long long)presents,
                      presents ? double(present) / 1e6 / double(presents) : 0.0, double(copy) / 1e6);
        out += text;
        // Its steps, each a present's (g_display_post_ns).
        static const char* const kSteps[kPostSteps] = {"aa", "bloom", "label", "scale+sharpen", "blit+overlay"};
        std::uint64_t steps[kPostSteps], any = 0;
        for (int i = 0; i < kPostSteps; ++i) any |= steps[i] = g_display_post_ns[i].exchange(0);
        if (any && presents) {
            out.pop_back();         // the ']'
            out += "; a present's steps:";
            for (int i = 0; i < kPostSteps; ++i) {
                std::snprintf(text, sizeof text, " %s %.3f", kSteps[i], double(steps[i]) / 1e6 / double(presents));
                out += text;
            }
            out += " ms]";
        }
    }
    for (int i = 0; i < kProfKinds; ++i) {
        if (!ns[i]) continue;
        char text[64];
        std::snprintf(text, sizeof text, " %s %.1f%%", kNames[i], 100.0 * double(ns[i]) / double(total));
        out += text;
    }
    // The dearest kinds of draw: target (FBP, PSM), texture (none, a target
    // by its FBP, memory), the shader's blending.
    std::vector<std::pair<std::uint64_t, std::uint32_t>> draws, converts;
    {
        std::lock_guard<std::mutex> hold(g_draw_ns_lock);
        for (const auto& [tag, t] : g_draw_ns) draws.emplace_back(t, tag);
        g_draw_ns.clear();
        for (const auto& [tag, t] : g_convert_ns) converts.emplace_back(t, tag);
        g_convert_ns.clear();
    }
    // The dearest view conversions (ConvertTag): way, PSMs, widths, rows.
    std::sort(converts.rbegin(), converts.rend());
    for (std::size_t i = 0; i < converts.size() && i < 6; ++i) {
        static const char* const kWays[4] = {"target->target", "depth->target", "target->depth", "?"};
        const std::uint32_t tag = converts[i].second;
        char text[160];
        std::snprintf(text, sizeof text, "\n[gpu]     conversion %s PSM %02X->%02X FBW %u->%u, rows ~%u: %.1f%%",
                      kWays[tag >> 30], unsigned((tag >> 24) & 0x3Fu), unsigned((tag >> 18) & 0x3Fu),
                      unsigned((tag >> 12) & 0x3Fu), unsigned((tag >> 6) & 0x3Fu), unsigned(tag & 0x3Fu) * 16,
                      100.0 * double(converts[i].first) / double(total));
        out += text;
    }
    std::sort(draws.rbegin(), draws.rend());
    for (std::size_t i = 0; i < draws.size() && i < 12; ++i) {
        const std::uint32_t tag = draws[i].second;
        if ((tag >> 30) == 1u) {                // PS2HOST_GPU_PROFILE_BY=sampling
            static const char* const kHow[13] = {"the GPU's sampler", "untextured", "a target", "a pack replacement",
                                                 "palette indices", "PSMT8H", "24-bit (TEXA)", "16-bit (TEXA)",
                                                 "nearest", "mipmapped", "a region clamp", "image not TW x TH",
                                                 "ACCURATE / no sampler set"};
            char text[160];
            std::snprintf(text, sizeof text, "\n[gpu]     draws into FBP %X (low 8 bits), texture read by %s: %.1f%%",
                          unsigned(tag & 0xFFu), kHow[std::min(12u, (tag >> 8) & 15u)],
                          100.0 * double(draws[i].first) / double(total));
            out += text;
            continue;
        }
        if (tag & 0x80000000u) {                // PS2HOST_GPU_PROFILE_BY=features
            char text[160];
            std::snprintf(text, sizeof text,
                          "\n[gpu]     draws with features %03X, AFAIL pass %u, %s, %s, vertices < %u: %.1f%%",
                          unsigned((tag >> 16) & kFeatureBits), unsigned((tag >> 12) & 3u),
                          (tag >> 11) & 1u ? "blended" : "opaque", (tag >> 10) & 1u ? "depth written" : "no depth write",
                          2u << (tag & 15u), 100.0 * double(draws[i].first) / double(total));
            out += text;
            continue;
        }
        const std::uint32_t texture = tag & 0x1FFFu;
        char what[48];
        if (!texture) std::snprintf(what, sizeof what, "untextured");
        else if (texture & (1u << 12)) std::snprintf(what, sizeof what, "from target %X", unsigned(texture & 0x1FFu));
        else std::snprintf(what, sizeof what, "textured");
        char text[128];
        std::snprintf(text, sizeof text, "\n[gpu]     draws into %X/%02X, %s%s: %.1f%%", unsigned(tag >> 20),
                      unsigned((tag >> 14) & 0x3Fu), what, (tag >> 13) & 1u ? ", shader blend" : "",
                      100.0 * double(draws[i].first) / double(total));
        out += text;
    }
    return out;
}

std::string RendererCounters() {
    static std::uint64_t last[6] = {};
    const std::uint64_t now[6] = {g_barriers, g_transitions, g_dispatches, g_draws, g_passes, g_feedback};
    char text[4096];
    std::snprintf(text, sizeof text, "%llu barriers, %llu transitions, %llu dispatches, %llu draws, %llu passes, %llu feedback copies",
                  (unsigned long long)(now[0] - last[0]), (unsigned long long)(now[1] - last[1]),
                  (unsigned long long)(now[2] - last[2]), (unsigned long long)(now[3] - last[3]),
                  (unsigned long long)(now[4] - last[4]), (unsigned long long)(now[5] - last[5]));
    for (int i = 0; i < 6; ++i) last[i] = now[i];
    {
        static std::uint64_t last_more[5] = {};
        const std::uint64_t more[5] = {g_vertices, g_state_calls, g_pipeline_binds, g_set_binds, g_shuffles_fused};
        char line[200];
        std::snprintf(line, sizeof line, " (%llu vertices, %llu state calls, %llu pipeline binds, %llu set binds, "
                      "%llu shuffle triplets fused)",
                      (unsigned long long)(more[0] - last_more[0]), (unsigned long long)(more[1] - last_more[1]),
                      (unsigned long long)(more[2] - last_more[2]), (unsigned long long)(more[3] - last_more[3]),
                      (unsigned long long)(more[4] - last_more[4]));
        for (int i = 0; i < 5; ++i) last_more[i] = more[i];
        std::strncat(text, line, sizeof text - std::strlen(text) - 1);
    }
    {
        static std::uint64_t last_fb[4] = {};
        const std::uint64_t fb[4] = {g_feedback_px, g_soft_copies, g_soft_copy_px, g_soft_alpha_written};
        char line[200];
        std::snprintf(line, sizeof line, " (feedback copied %llu k image pixels; SOFT DATE %llu copies, %llu k pixels, "
                      "%llu of them by a batch writing alpha)",
                      (unsigned long long)((fb[0] - last_fb[0]) / 1000), (unsigned long long)(fb[1] - last_fb[1]),
                      (unsigned long long)((fb[2] - last_fb[2]) / 1000), (unsigned long long)(fb[3] - last_fb[3]));
        for (int i = 0; i < 4; ++i) last_fb[i] = fb[i];
        std::strncat(text, line, sizeof text - std::strlen(text) - 1);
    }
    {
        static std::uint64_t last_full = 0, last_double = 0;
        char full[120];
        std::snprintf(full, sizeof full, " (full barriers %llu, of them right after another %llu)",
                      (unsigned long long)(g_full_barriers - last_full),
                      (unsigned long long)(g_double_barriers - last_double));
        last_full = g_full_barriers, last_double = g_double_barriers;
        std::strncat(text, full, sizeof text - std::strlen(text) - 1);
        static std::uint64_t last_by[kBarWhys] = {}, last_same = 0;
        char by[260];
        std::snprintf(by, sizeof by, " (barriers by: full %llu, transfers/compute written %llu, after compute %llu, "
                      "Z16 shuffles %llu, 16-bit shuffles %llu, shuffle table %llu; transitions on the same layout %llu)",
                      (unsigned long long)(g_barrier_by[0] - last_by[0]), (unsigned long long)(g_barrier_by[1] - last_by[1]),
                      (unsigned long long)(g_barrier_by[2] - last_by[2]), (unsigned long long)(g_barrier_by[3] - last_by[3]),
                      (unsigned long long)(g_barrier_by[4] - last_by[4]), (unsigned long long)(g_barrier_by[5] - last_by[5]),
                      (unsigned long long)(g_transitions_same - last_same));
        for (int i = 0; i < kBarWhys; ++i) last_by[i] = g_barrier_by[i];
        last_same = g_transitions_same;
        std::strncat(text, by, sizeof text - std::strlen(text) - 1);
    }
    {
        static std::uint64_t last_pixels[3] = {};
        char pixels[160];
        std::snprintf(pixels, sizeof pixels, ", %.1f M image pixels drawn (%.1f M textured, %.1f M from memory in "
                      "the shader's filter; per pass, clipped to the scissor)",
                      double(g_pixels[0] - last_pixels[0]) / 1e6, double(g_pixels[1] - last_pixels[1]) / 1e6,
                      double(g_pixels[2] - last_pixels[2]) / 1e6);
        for (int i = 0; i < 3; ++i) last_pixels[i] = g_pixels[i];
        std::strncat(text, pixels, sizeof text - std::strlen(text) - 1);
        // The dearest targets by pixels (since the last line).
        std::vector<std::pair<std::uint64_t, std::uint32_t>> by;
        {
            std::lock_guard<std::mutex> hold(g_pixels_lock);
            for (const auto& [k, n] : g_pixels_by) by.emplace_back(n, k);
            g_pixels_by.clear();
        }
        std::sort(by.rbegin(), by.rend());
        std::strncat(text, " [", sizeof text - std::strlen(text) - 1);
        for (std::size_t i = 0; i < by.size() && i < 12; ++i) {
            char one[96];
            const std::uint32_t k = by[i].second, size = k & 15u;
            std::snprintf(one, sizeof one, "%s%X/%02X %s%s %s%u GS px %.0f M", i ? ", " : "", unsigned(k >> 12),
                          unsigned((k >> 6) & 0x3Fu), k & 32u ? "sprites" : "triangles", k & 16u ? " blended" : "",
                          size >= 9 ? ">=" : "~", 1u << (2 * size), double(by[i].first) / 1e6);
            std::strncat(text, one, sizeof text - std::strlen(text) - 1);
        }
        std::strncat(text, "]", sizeof text - std::strlen(text) - 1);
        static std::uint64_t last_n[5] = {}, last_px[5] = {};
        static const char* const kPasses[5] = {"Z16 shuffles", "16-bit shuffles", "view conversions",
                                               "depth->colour", "colour->depth"};
        std::strncat(text, "; whole-image passes:", sizeof text - std::strlen(text) - 1);
        for (int i = 0; i < 5; ++i) {
            char one[96];
            std::snprintf(one, sizeof one, "%s %s %llu (%.0f M px)", i ? "," : "", kPasses[i],
                          (unsigned long long)(g_compute[i] - last_n[i]), double(g_compute_px[i] - last_px[i]) / 1e6);
            last_n[i] = g_compute[i];
            last_px[i] = g_compute_px[i];
            std::strncat(text, one, sizeof text - std::strlen(text) - 1);
        }
    }
    {
        static std::uint64_t last_partial[2] = {};
        char partial[96];
        std::snprintf(partial, sizeof partial, ", %llu partial re-decodes (%.2f M texels)",
                      (unsigned long long)(g_partial_decodes - last_partial[0]),
                      double(g_partial_texels - last_partial[1]) / 1e6);
        last_partial[0] = g_partial_decodes;
        last_partial[1] = g_partial_texels;
        std::strncat(text, partial, sizeof text - std::strlen(text) - 1);
    }
    static std::uint64_t last_ends[kEndWhys] = {};
    char ends[480];
    std::snprintf(ends, sizeof ends, "; passes ended by: alpha test %llu, own copy %llu, a source %llu, target %llu, "
                  "depth %llu, other work %llu",
                  (unsigned long long)(g_pass_ends[0] - last_ends[0]), (unsigned long long)(g_pass_ends[1] - last_ends[1]),
                  (unsigned long long)(g_pass_ends[2] - last_ends[2]), (unsigned long long)(g_pass_ends[3] - last_ends[3]),
                  (unsigned long long)(g_pass_ends[4] - last_ends[4]), (unsigned long long)(g_pass_ends[5] - last_ends[5]));
    for (int i = 0; i < kEndWhys; ++i) last_ends[i] = g_pass_ends[i];
    {
        // Which Record calls ended them (gs_renderer.cpp lines), most first.
        static std::uint64_t last_lines[kOtherEndLines] = {};
        std::vector<std::pair<std::uint64_t, unsigned>> by_line;
        for (unsigned l = 0; l < kOtherEndLines; ++l) {
            const std::uint64_t n = g_other_end_lines[l] - last_lines[l];
            last_lines[l] = g_other_end_lines[l];
            if (n) by_line.emplace_back(n, l);
        }
        std::sort(by_line.rbegin(), by_line.rend());
        std::string lines_text = " (by Record line:";
        for (std::size_t i = 0; i < by_line.size() && i < 8; ++i)
            lines_text += " " + std::to_string(by_line[i].second) + "=" + std::to_string(by_line[i].first);
        lines_text += ")";
        const std::size_t used = std::strlen(ends);
        std::snprintf(ends + used, sizeof ends - used, "%s", lines_text.c_str());
    }
    static std::uint64_t last_breaks[kBreakWhys] = {};
    std::uint64_t b[kBreakWhys];
    for (int i = 0; i < kBreakWhys; ++i) b[i] = g_batch_breaks[i] - last_breaks[i], last_breaks[i] = g_batch_breaks[i];
    static std::uint64_t last_clut = 0, last_batches = 0, last_hw = 0;
    char batches[144];
    std::snprintf(batches, sizeof batches, "; %llu batches, %llu ended by a new CLUT, %llu filtered by the sampler",
                  (unsigned long long)(g_batches - last_batches), (unsigned long long)(g_clut_flushes - last_clut),
                  (unsigned long long)(g_hw_filtered - last_hw));
    last_clut = g_clut_flushes;
    last_batches = g_batches;
    last_hw = g_hw_filtered;
    char breaks[448];
    std::snprintf(breaks, sizeof breaks, "; batches ended by: target %llu, scissor %llu, texture %llu, texture mode %llu, "
                  "alpha test %llu, blend %llu, depth %llu, fog %llu, DATE %llu, sprite kind %llu, overlap: shader blend "
                  "%llu, feedback %llu, two-pass %llu",
                  (unsigned long long)b[0], (unsigned long long)b[1], (unsigned long long)b[2], (unsigned long long)b[3],
                  (unsigned long long)b[4], (unsigned long long)b[5], (unsigned long long)b[6], (unsigned long long)b[7],
                  (unsigned long long)b[8], (unsigned long long)b[9], (unsigned long long)b[10],
                  (unsigned long long)b[11], (unsigned long long)b[12]);
    std::string out = std::string(text) + batches + ends + breaks;
    static std::uint64_t last_two[4][4] = {};
    out += "; two-pass breaks by AFAIL/ZTST:";
    for (int a = 0; a < 4; ++a)
        for (int z = 0; z < 4; ++z) {
            const std::uint64_t n = g_two_pass_breaks[a][z] - last_two[a][z];
            last_two[a][z] = g_two_pass_breaks[a][z];
            if (n) out += " " + std::to_string(a) + "/" + std::to_string(z) + "=" + std::to_string(n);
        }
    {
        std::vector<std::pair<std::uint64_t, std::string>> kinds;
        for (const auto& [k, n] : g_two_pass_kinds) kinds.emplace_back(n, k);
        std::sort(kinds.rbegin(), kinds.rend());
        out += "; two-pass breakers:";
        for (std::size_t i = 0; i < kinds.size() && i < 10; ++i)
            out += " [" + kinds[i].second + "]=" + std::to_string(kinds[i].first);
        g_two_pass_kinds.clear();
    }
    static std::uint64_t last_kept = 0;
    out += "; two-pass kept in their batch (boxes only touched): " + std::to_string(g_two_pass_kept - last_kept);
    last_kept = g_two_pass_kept;
    {
        static std::uint64_t last_paths[6] = {};
        static const char* const kPathNames[6] = {"folded", "feedback/blend/two-pass", "sprite", "flat", "plain",
                                                   "same state bytes"};
        out += "; primitives:";
        for (int i = 0; i < 6; ++i) {
            out += std::string(" ") + kPathNames[i] + " " + std::to_string(g_prim_paths[i] - last_paths[i]);
            last_paths[i] = g_prim_paths[i];
        }
    }
    static std::uint64_t last_target[4] = {}, last_texture[4] = {};
    std::uint64_t t[4], x[4];
    for (int i = 0; i < 4; ++i) {
        t[i] = g_target_why[i] - last_target[i], last_target[i] = g_target_why[i];
        x[i] = g_texture_why[i] - last_texture[i], last_texture[i] = g_texture_why[i];
    }
    char split[256];
    std::snprintf(split, sizeof split, "; target breaks: FBP %llu (back to the one before %llu), FBW/PSM %llu, FBMSK "
                  "%llu; texture breaks: texture only %llu, a target sampled %llu, texture + more %llu (the one two "
                  "batches back %llu)",
                  (unsigned long long)t[0], (unsigned long long)t[3], (unsigned long long)t[1], (unsigned long long)t[2],
                  (unsigned long long)x[0], (unsigned long long)x[1], (unsigned long long)x[2], (unsigned long long)x[3]);
    out += split;
    static std::uint64_t last_more[512] = {};
    std::vector<std::pair<std::uint64_t, int>> more;
    for (int i = 0; i < 512; ++i) {
        const std::uint64_t n = g_texture_more[i] - last_more[i];
        last_more[i] = g_texture_more[i];
        if (n) more.emplace_back(n, i);
    }
    std::sort(more.rbegin(), more.rend());
    out += "; texture breaks by groups changed with it (bits TFX,filter,wrap,size,format,atest,blend,depth,other):";
    for (std::size_t i = 0; i < more.size() && i < 8; ++i) {
        char one[48];
        std::snprintf(one, sizeof one, " 0x%03X=%llu", more[i].second, (unsigned long long)more[i].first);
        out += one;
    }
    static std::map<std::uint64_t, std::uint64_t> last_pairs;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> pairs;
    for (const auto& [key, n] : g_fbmsk_pairs) {
        const std::uint64_t d = n - last_pairs[key];
        last_pairs[key] = n;
        if (d) pairs.emplace_back(d, key);
    }
    std::sort(pairs.rbegin(), pairs.rend());
    out += "; FBMSK changes (from->to):";
    for (std::size_t i = 0; i < pairs.size() && i < 6; ++i) {
        char one[64];
        std::snprintf(one, sizeof one, " %08X->%08X=%llu", unsigned(pairs[i].second >> 32), unsigned(pairs[i].second),
                      (unsigned long long)pairs[i].first);
        out += one;
    }
    return out;
}

std::string SubmitStats() {
    char text[160];
    std::snprintf(text, sizeof text, "%llu submissions, the GPU busy %.1f s, %.1f s waiting for them",
                  static_cast<unsigned long long>(g_submits), double(g_gpu_ns.load()) / 1e9, g_wait_seconds);
    std::string out = text;
    for (const WaitReason& w : g_waits) {
        if (!w.why || !w.count) continue;
        std::snprintf(text, sizeof text, "; %s %llu, %.1f s", w.why, static_cast<unsigned long long>(w.count),
                      w.seconds);
        out += text;
    }
    return out;
}

void SetPipelineCacheDir(const std::string& dir) { g_pipeline_cache_dir = dir; }
std::uint64_t QueueWaitNanoseconds() { return g_queue_wait_ns.load(std::memory_order_relaxed); }
std::uint64_t GpuWaitNanoseconds() { return g_gpu_wait_ns.load(std::memory_order_relaxed); }
std::uint64_t ShaderStandIns() { return g_marked_building.load(std::memory_order_relaxed); }
void SetPipelineHints(const std::uint32_t* keys, std::size_t count) { g_pipeline_hints.assign(keys, keys + count); }
void SetShaderCompileMode(int mode) {
    g_shader_mode.store(std::clamp(mode, int(kShaderOff), int(kShaderHybrid)), std::memory_order_relaxed);
}
int ShaderCompileMode() { return g_shader_mode.load(std::memory_order_relaxed); }
void SetAnisotropy(int taps) {
    int log2 = 0;
    while (log2 < 4 && (2 << log2) <= taps) ++log2;
    g_anisotropy.store(taps >= 2 ? log2 : 0, std::memory_order_relaxed);
}
void SetTextureFiltering(int mode) { g_texture_filtering.store(mode == 1 ? 1 : 0, std::memory_order_relaxed); }
void SetSoftDate(std::uint32_t fbp, std::uint32_t radius, std::uint32_t multiply) {
    g_soft_date.store(PackSoftDate(fbp, radius, multiply), std::memory_order_relaxed);
}
void SetAlphaTestFast(bool fast) { g_alpha_test_fast.store(fast, std::memory_order_relaxed); }
void SetFeedbackFast(bool fast) { g_feedback_fast.store(fast, std::memory_order_relaxed); }
bool TextureFilteringFast() { return g_texture_filtering.load(std::memory_order_relaxed) == 1; }
bool BuildingShaders() {
    const long long at = g_building_at.load(std::memory_order_relaxed);
    return at != 0 && SteadyMs() - at < 500;
}

std::unique_ptr<GsRenderer> CreateGsRenderer(Gpu& gpu, std::string* error) {
    auto renderer = std::make_unique<VulkanGsRenderer>(static_cast<VulkanGpu&>(gpu));
    if (!renderer->Init(error)) return nullptr;
    return renderer;
}

}  // namespace ps2gpu
