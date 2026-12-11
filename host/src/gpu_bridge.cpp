/*
 * The GPU GS renderer (engine/gpu, engine/docs/GPU.md) driven by the host's GS
 * model, in one of two modes.
 *
 * --gpu-shadow: beside the software GS, and checked against it. Every
 * primitive the software GS draws is also handed to ps2gpu with the state it was
 * drawn with. Textures are decoded from the software GS's local memory (with
 * --gpu-shadow-rtt, a texture that is a GPU target is sampled from the target
 * instead); depth buffers start each frame as local memory has them. At the end
 * of each frame every target drawn into is read back and compared with local
 * memory, and the agreement is reported.
 *
 * --gpu: instead of the software GS. The GS model still takes every GIF packet,
 * register and image transfer, but draws nothing (Gs::rasterize false); the GPU
 * draws, and its images stand for regions of local memory.
 *
 * Local memory is kept twice: the GS model's, which the CPU reads and writes,
 * and a copy on the GPU (GsRenderer::Memory*), which images are swizzled into
 * and out of by a compute shader; per 256-byte block the bridge knows which
 * copy is current. Each GPU image (a target or depth buffer, with the blocks
 * it covers) knows whether the GPU has drawn what memory lacks (gpu_newer) or
 * memory has changed under it (stale). Before the CPU reads or writes local
 * memory - a transfer, a local copy, a CLUT load, a texture decoded, the
 * picture shown - the GPU images over it are swizzled into the GPU's copy and
 * the blocks the CPU lacks come back to it; after it is written, the images
 * there are stale and reload, from the GPU's copy once the CPU's writes have
 * gone over. A target drawn under another width or format than one it
 * overlaps (Burnout 3's reflection buffers, the race's blur passes in its
 * depth buffer's memory), or a depth buffer drawn into as colour, is
 * reconciled the same way - all of it on the GPU, waiting for nothing. An image stands for the
 * rows drawn into so far, not all the scissor allows: Burnout 3's depth buffer
 * starts where its frame buffer's 448 rows end, and a 512-row reach would have
 * each depth write make the frame stale. A texture that is a target is sampled
 * from the target itself. Other textures are decoded into a cache keyed by
 * their registers, TEXA and their CLUT, dropped when memory under them is
 * written or the GPU draws over them.
 *
 * Known difference: the GPU's blender rounds where the GS truncates, so a
 * blended pixel can be 1 brighter (invisible; in shadow runs, Burnout 3's frame
 * copy doubles it into the 16-bit display buffer).
 *
 * Without PS2HOST_VULKAN the options report that they are unavailable.
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>
#include <utility>
#include <bitset>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#define XXH_INLINE_ALL
#include "xxhash.h"

#include "ps2host/gs.h"
#include "ps2host/gs_aa1.h"
#include "game_text.h"
#include "ps2host/profile.h"
#include "ps2host/prompts.h"
#include "ps2host/run.h"
#include "ps2host/timeline.h"
#include "ps2host/settings.h"
#include "ps2host/texture_pack.h"
#include "ps2rt/fp_mode.h"          // (ps2rt::Ticks: PS2HOST_GS_STATS)

#if PS2HOST_VULKAN
#include "ps2gpu/display.h"
#include "ps2gpu/gs_renderer.h"
#endif

namespace ps2host {

namespace {
std::vector<u32> g_pipeline_hints;      // SetGpuPipelineHints
}  // namespace

void SetGpuPipelineHints(const u32* keys, std::size_t count) { g_pipeline_hints.assign(keys, keys + count); }

#if PS2HOST_VULKAN

ps2gpu::Gpu* WindowGpu();       // window.cpp: the window's device, when there is one

namespace {

using gs::u32;
using gs::u64;

u32 Bits(u64 value, int low, int count) { return u32((value >> low) & ((1ull << count) - 1)); }

/* Bits a pixel of a format takes in local memory (the 8H/4HL/4HH formats live
   in 32-bit pixels). */
u32 PixelBits(u32 psm) {
    switch (psm) {
        case gs::PSMCT16: case gs::PSMCT16S: case gs::PSMZ16: case gs::PSMZ16S: return 16;
        case gs::PSMT8: return 8;
        case gs::PSMT4: return 4;
        default: return 32;
    }
}

bool Is16(u32 psm) { return psm == gs::PSMCT16 || psm == gs::PSMCT16S || psm == gs::PSMZ16 || psm == gs::PSMZ16S; }

/* The blocks a buffer's first `rows` rows take: whole rows of pages (32 blocks
   each), FBW pages wide. */
std::pair<u32, u32> Blocks(u32 fbp, u32 fbw, u32 psm, u32 rows) {
    const u32 page_rows = Is16(psm) ? 64 : 32;
    const u32 begin = fbp * 32;
    return {begin, begin + std::max(1u, (rows + page_rows - 1) / page_rows) * std::max(1u, fbw) * 32};
}

u32 From16(u32 c) {
    return ((c & 31) << 3) | (((c >> 5) & 31) << 11) | (((c >> 10) & 31) << 19) | ((c & 0x8000) ? 0x80000000u : 0);
}

struct Extent {
    u32 x1 = 0, y1 = 0;             // the furthest pixel drawn, exclusive
};

/* Local memory's 512 pages (8 KB, 32 blocks each), as a set. */
using Pages = std::bitset<512>;

/* A GPU image standing for a region of local memory (--gpu). */
struct Owned {
    u32 fbp = 0, fbw = 1, psm = 0;  // FBP (ZBP) in 2048-word units, FBW, PSM
    bool depth = false;
    u32 width = 0, height = 0;      // the image
    // The blocks it stands for: the rows used so far (drawn into, or sampled),
    // of all it could hold; of those, the ones the GPU has drawn into.
    u32 begin = 0, end = 0, full_end = 0;
    u32 drawn_end = 0;
    // The blocks drawn into since it last went to GPU memory: what another
    // image over them must wait for (not all it was ever drawn over - the
    // race's depth buffer is cleared to 512 rows once a frame, over the glow
    // buffers after its 448, and drawn into below 448 ten thousand times).
    u32 dirty_begin = ~0u, dirty_end = 0;
    u32 x1 = 0, y1 = 0;             // how much of it the GPU has drawn
    bool gpu_newer = false;         // drawn on the GPU, not yet in local memory
    bool stale = true;              // local memory changed since the image was loaded
    bool stale_beyond = false;      // ...in rows past `end`: stale when it grows into them
    int why = 0;                    // what made it stale: 0 new, 1 memory written, 2 a draw over it, 3 another's write-back
    bool by16 = false;              // ...only ever a 16-bit view's drawing (Burnout 3's depth into the frame's alpha)
    // ...only ever one other image's drawing (stale_from: its key in Bridge::owned), or not (stale_mixed: memory
    // written, more than one image, or not known): from that image alone it can come at the internal resolution
    // (ConvertTarget), not through memory.
    bool stale_mixed = true;
    std::tuple<u32, u32, u32, bool> stale_from{};
    // Stale from several images' drawing and nothing else (no memory write, not new), and of those the one that drew
    // last (its key, its drawn_serial then): that one is up to date over all its rows (its own Use merged every
    // drawing before its last), so it can stand for memory as one source would (God of War II's glow views, each
    // stale from two or more: P1's count on cd9f248).
    bool stale_views_only = false;
    std::tuple<u32, u32, u32, bool> stale_newest{};
    u64 stale_newest_serial = 0;
    // The rows a reload brings back (stale ones), [stale_row0, stale_row1):
    // a reload was the whole image, and the race's blur passes, drawn into
    // the first rows of its depth buffer's memory, had its 640x448 reloaded
    // a thousand times a second for a few rows each.
    u32 stale_row0 = 0, stale_row1 = ~0u;
    // The same by page, as finely as known: what changed under the image
    // since it was loaded, and what it drew since its last write-back. A
    // texture sampled from it needs neither unless the pages it reads are
    // in them (the race's road reads 16 texels of a 1024x256 view over its
    // depth buffer, while drawing Z into other pages of it - 200 reloads,
    // each with the depth buffer's write-back, a picture).
    Pages stale_pages, dirty_pages;
    // The page rectangle last drawn (x0, x1, y0, y1, inclusive), all of it
    // in dirty_pages while `rect_dirty`: most primitives land inside it.
    u32 rect[4] = {};
    bool rect_dirty = false;
    u64 reloads[4] = {};            // reloads, by why
    u64 drawn_serial = 0;           // when the GPU last drew into it (Bridge::serial)
    // ...into each of local memory's first pages (kLowPages): where a texture past the end of memory wraps
    // to (CachedTexture). ZOE's upload slots at 0x3E90 / 0x3F81 / 0x3EDC wrap into the frame buffer's first
    // page; any draw into the frame made them decode again - ~230 decodes a picture, half the GPU's time.
    static constexpr u32 kLowPages = 16;
    u64 low_page_serial[kLowPages] = {};
    u64 checked = 0;                // Bridge::newer_epoch when Use last looked at the others
};

/* A texture decoded into the renderer (--gpu). */
struct Cached {
    u64 renderer_key = 0;
    // A texture pack's replacement (texture_pack.h): drawn instead, or its
    // file still being read (looked for again each time it is drawn); as of
    // the pack's generation (Tab turns it on and off).
    bool replaced = false, pack_pending = false;
    texture_pack::Name pack_name;
    std::int32_t tint = -1;         // texture_pack::TintFor's, as named (-1 none): its draws' vertex colour
    u32 tint_reference = 0x80;
    u64 replacement = 0;           // the renderer's image for it (texture_pack::Image::id)
    u64 pack_generation = 0;
    u32 begin = 0, end = 0;
    // Blocks [0, wrap_end) it reads past the end of local memory, where the GS's
    // addresses wrap (0: none) - ZOE's title logo and copyright line, PSMT4 512
    // wide at TBW 6 from 0x3FA9 / 0x3FB6, read the frame buffer's first blocks
    // there; with the range stopping at 16384 they were never sent to the GPU.
    // Only what a draw has sampled there so far (WrapSampled): textures are
    // declared bigger than the picture in them (ZOE's background 3E10 is TH 512
    // for 448 rows), and their whole size reaching past the end had the frame
    // buffer at block 0 read back and decoded again every frame (gameplay CPU
    // 83 -> 144 %, 2026-11-12). `wrap_full` is all it could read there.
    u32 wrap_end = 0;
    u32 wrap_full = 0;
    // The texels [0, dec_w) x [0, dec_h) its image holds as decoded (the part the draws sampled, tier N;
    // all of TW x TH where that is not known, and with PS2HOST_GPU_WHOLE_DECODE=1, tier E). A draw sampling
    // past them decodes it again with the union, its memory unchanged (valid) or the CPU's hash the same.
    u32 dec_w = 0, dec_h = 0;
    u32 dec_wrap_end = 0;           // of [0, wrap_end), the blocks those texels lie in (TextureBlocks)
    bool valid = false;
    bool indexed = false;           // in its pages' lists (Bridge::IndexTexture)
    u64 decoded_serial = 0;         // Bridge::serial when decoded
    u64 content = 0;                // a hash of its blocks when decoded
    bool decoded = false;
    // Other contents decoded under this key (CachedTexture, PS2HOST_GPU_TEXTURE_KEEP=0 off): a game that sends
    // several textures through the same memory in a picture had each decoded again at every turn - God of War II's
    // fight, 97 % of its decodes texels decoded before under the same key, a render pass broken by each (P 12-10).
    // Their images kept (kKept at most, the oldest let go), taken back when the memory holds that content again.
    struct Kept {
        u64 content = 0, renderer_key = 0;
        u32 dec_w = 0, dec_h = 0, dec_wrap_end = 0, wrap_end = 0;
    };
    static constexpr std::size_t kKept = 4;
    std::vector<Kept> kept;
    // The images whose blocks it can share (all they could ever cover), as of
    // `owned_seen` images: images are only ever added, and live as long as
    // the bridge.
    std::vector<const Owned*> over;
    std::size_t owned_seen = 0;
    std::list<u64>::iterator lru;
};

struct Bridge {
    std::unique_ptr<ps2gpu::Gpu> gpu;
    std::unique_ptr<ps2gpu::GsRenderer> renderer;
    bool primary = false;
    // --gpu-shadow-rtt: a texture that is a GPU target is sampled from it, as
    // the GPU will have to on its own.
    bool targets_as_textures = false;

    // Shadow: the texture last decoded, by what decides its contents, and the
    // memory drawn into since.
    std::tuple<u64, u64, u64, u64> texture_state{~0ull, 0, 0, 0};
    u64 texture_key = 0;
    std::map<u32, u32> since_decode;  // start -> blocks
    bool drawn_into(u32 bp, u32 blocks) const {
        for (const auto& [start, count] : since_decode)
            if (start < bp + blocks && bp < start + count) return true;
        return false;
    }
    std::map<std::tuple<u32, u32, u32>, Extent> drawn;  // this frame's targets
    u64 frames = 0;
    double agreement_sum = 0;
    std::string dump_dir;           // a dump asked for, made at the next frame with drawing
    std::set<u32> depth_seeded;     // depth buffers loaded from local memory this frame

    // Primary.
    std::map<std::tuple<u32, u32, u32, bool>, Owned> owned;
    std::unordered_map<u64, Cached> textures;
    std::list<u64> texture_lru;     // most recent first
    // The textures over each page (32 blocks) of local memory, for what a
    // write there invalidates: scanning all 2,048 on every write was 3% of a
    // race. Elements of `textures` stay put until erased. Each with its
    // blocks (set before it is indexed, and never after): a write looks
    // through the list without going to each texture - a cache miss each,
    // 4% of the GS thread in splitscreen.
    struct PageTexture {
        u32 begin, end;
        Cached* t;
        bool operator==(const Cached* other) const { return t == other; }
    };
    std::vector<std::vector<PageTexture>> texture_pages = std::vector<std::vector<PageTexture>>(512);
    // Only textures that may be valid are listed (every valid one is): one a
    // write invalidates leaves its pages' lists, and comes back to them when
    // it is decoded again (Validated). Kept listed, the textures the game's
    // upload slots had ever held were each marked invalid again on every
    // write there - 245 of them a write in splitscreen, 0.2 still valid: 4%
    // of the GS thread.
    void InvalidateTextures(u32 begin, u32 end) {
        static std::vector<Cached*> going;
        going.clear();
        for (u32 page = begin >> 5; page <= ((end - 1) >> 5) && page < 512; ++page)
            for (const PageTexture& t : texture_pages[page])
                if (t.begin < end && begin < t.end) {
                    t.t->valid = false;
                    going.push_back(t.t);
                }
        for (Cached* t : going) IndexTexture(t, false);
    }
    void Validated(Cached* t) {
        t->valid = true;
        IndexTexture(t, true);
    }
    void IndexTexture(Cached* t, bool add) {
        if (t->indexed == add) return;
        t->indexed = add;
        auto pages = [&](u32 begin, u32 end) {
            for (u32 page = begin >> 5; page <= ((std::max(end, begin + 1) - 1) >> 5) && page < 512; ++page) {
                std::vector<PageTexture>& list = texture_pages[page];
                if (add) {
                    list.push_back(PageTexture{begin, end, t});
                } else {
                    auto found = std::find(list.begin(), list.end(), t);
                    if (found != list.end()) {
                        *found = list.back();
                        list.pop_back();
                    }
                }
            }
        };
        pages(t->begin, t->end);
        if (t->wrap_end) pages(0, t->wrap_end);
    }
    u64 next_texture = 1;
    u64 serial = 0;                 // counts GPU draws, so a texture knows if one went over it
    // Bumped when an image starts holding drawing memory lacks, or reaches
    // further: until then, an image Use has checked against the others needs
    // no second look (tens of thousands of draws a frame go to one target).
    u64 newer_epoch = 1;
    // Local memory is kept twice: the GS model's (the CPU's) and the
    // renderer's (the GPU's), which images are swizzled into and out of. Per
    // 256-byte block, which copy is current.
    enum : u8 { kSame = 0, kCpuNewer = 1, kGpuNewer = 2 };
    std::vector<u8> blocks = std::vector<u8>(16384, kSame);
    u64 downloads = 0, uploads = 0;  // blocks copied GPU -> CPU, CPU -> GPU
    // Why blocks came back to the CPU (PS2HOST_GPU_LOG): 0 a texture decoded,
    // 1 the GS model reading, 2 the GS model writing.
    int cause = 1;
    u64 downloads_by[3] = {};
    // A transfer's blocks it writes in part where the GPU holds them newer:
    // its pixels there patched into the GPU's memory once it is done
    // (ApplyPatch), not the blocks brought back first (the CPU would wait for
    // every draw before them).
    struct Patch {
        gs::Gs::TouchSeen transfer{};
        std::vector<u32> blocks;            // sorted
    } patch;
    u64 patched_words = 0, patches = 0;
    std::map<u32, u64> texture_downloads;   // by the texture's TEX0 PSM << 16 | TBW
    u64 write_backs = 0, reloads = 0, decodes = 0;
    u64 converts = 0;                   // reloads made from another view at the internal resolution (ConvertTarget)
    // GPU decodes (tier N's partial ones among them): count, texels decoded, texels a whole decode would take.
    u64 partial_texels[3] = {};
    u64 unchanged = 0;              // textures invalidated whose texels proved the same
    u64 taken_back = 0;             // of those, other texels than its image's, an image kept under its key (Cached::kept)
    u64 kept_let_go = 0;            // kept images let go at Cached::kKept
    u64 gpu_decodes = 0;            // textures decoded on the GPU from its copy of local memory
    u64 replacements = 0;           // a texture pack's in their place (texture_pack.h)
    // The CLUT, in rows of 16 entries (bit r for row r): which the GS model
    // holds as loaded (a load from blocks the CPU has), which the GPU's copy
    // holds (loaded from GPU memory, where the GPU drew them, or sent over).
    // Every row is at least one of the two. A GPU load bumps its rows'
    // generations, which key the textures read through them.
    u32 clut_cpu = 0xFFFF, clut_gpu = 0;
    u64 clut_generation[16] = {};
    u64 gpu_clut_loads = 0;
    // PS2HOST_GPU_DUMP_FRAME=N (and PS2HOST_GPU_DUMP_DIR): during frame N, each
    // target as it stood when drawing moved on to another, as a BMP, with a
    // line per pass on stderr - to see which pass of a frame goes wrong.
    u64 frame = 0;
    long long dump_frame = -1, dump_last = -1;    // the frames whose passes are dumped
    bool Dumping() const { return (long long)frame >= dump_frame && (long long)frame <= std::max(dump_frame, dump_last); }
    std::string dump_passes = ".";
    std::tuple<u32, u32, u32> last_target{~0u, 0, 0};
    u32 pass = 0;
};

Bridge* g_bridge = nullptr;

// Bumped by whatever could change what OnDraw works out for a primitive from
// its registers alone - an image's staleness, memory synced, a write-back, a
// CLUT load, a texture decoded or released, an image made or reloaded, a
// draw outside the blocks its target had dirty: while it stands still, a
// primitive with the registers of the one before draws as that one did
// (OnDraw's fast path).
u64 g_mutations = 0;
std::atomic<u64> g_game_pictures{0};      // GamePictures
// The game's pictures' times (steady ns), the last 256, and the longest wait between two per reader (0 the overlay,
// 1 the log) - GamePicturesInLast / TakeLongestGamePictureGap.
std::mutex g_picture_times_lock;
u64 g_picture_times[256] = {};
u64 g_picture_longest[2] = {};
double g_game_picture_rate = 1e9 / 16683333.0;   // SetGamePictureRate (59.94)
// Of those, the CLUT loads' (LoadClut); and why primitives missed the fast path (the summary's "fast path" line):
// 0 none to repeat, 1 only CLUT loads since and the same registers, 2 only CLUT loads and TEX0 differing only in
// its CLUT fields (CBP, CPSM, CSM, CSA, CLD), 3 other mutations, 4 other registers, 5 the rest.
u64 g_clut_mutations = 0;
u64 g_palette_epoch = 0;        // bumped by ResetEachFrame (PS2HOST_GPU_RESET_EACH_FRAME): the palette caches cleared
u64 g_fast_hits = 0, g_fast_misses[6] = {};
u64 g_run_able = 0;     // fast-path primitives a run could take (OnDrawOne)
u64 g_run_not[4] = {};  // ...and those it could not: sampling a target, DATE, two passes, blended in the shader
// Diagnosis 2: per register index of OnDraw's regs[12] (prim, frame, scissor, tex0, tex1, clamp, alpha, test, zbuf,
// texa, fogcol|pabe, miptbp) how often it differed in an "other registers" miss; misses with one register only;
// misses a ring of the last eight cacheable states would have hit; "the rest" by cause (context, more rows,
// dumping, stale source, partial texture).
u64 g_miss_reg[12] = {}, g_miss_single = 0, g_miss_ring_hit = 0, g_miss_rest[6] = {};
// Slow-path draws that left a fast state (7), or not, by why: 0 Z as colour, 1 an x offset, 2 dumping, 3 sampling
// its own target, 4 the texture over the colour rows drawn, 5 over the depth buffer's, 6 wrapping into either.
u64 g_slow_cache[8] = {};
// Reloads through memory not converted from another view, by why (Use's reload: why_not).
u64 g_convert_not[8] = {};
struct FastRingEntry { u64 mutations = ~0ull; const void* context = nullptr; u64 regs[12] = {}; };
FastRingEntry g_fast_ring[8];
unsigned g_fast_ring_next = 0;
// Diagnosis 3: which site made the mutation an "other changes" miss saw last (the summary's "mutation sites" line).
enum MutationSite {
    kMutMarkStale, kMutWriteBack, kMutSync, kMutSyncWrite, kMutUseCheck, kMutDrewOutside, kMutLoadClut,
    kMutReplacement, kMutNewTexture, kMutTextureInvalid, kMutClutRows, kMutEvict, kMutNewerEpoch, kMutSites
};
u64 g_mutation_site_count[kMutSites] = {}, g_miss_site[kMutSites] = {};
int g_last_mutation_site = 0;
inline void Mutate(int site) {
    ++g_mutations;
    ++g_mutation_site_count[site];
    g_last_mutation_site = site;
}

/* Whether the CLUT has rows the GPU's copy lacks. */
bool b_clut_rows_cpu_only(const Bridge& b) { return (b.clut_cpu & ~b.clut_gpu) != 0; }
std::map<std::string, u64> g_decode_kinds;      // PS2HOST_GPU_COUNT

// ------------------------------------------------------------------ --gpu

}  // namespace

u64 GpuBusyMicroseconds() { return ps2gpu::GpuBusyNanoseconds() / 1000; }
std::string GpuProfileText() { return ps2gpu::GpuProfileReport(); }

/* SetPresentAtBlankEnd's (the GS thread's): a frame's picture waits, from
   its end in the stream, for the stream to move past the displayed buffer -
   the first draw elsewhere, or the next frame's end. */
bool g_present_at_blank_end = false;
bool g_present_waits = false;
u64 g_present_frame = 0;
void PresentWaiting();

namespace {

/* PS2HOST_GPU_BLOCK_TRACE=<first>-<last>[@<frame>-<frame>] (blocks hex, frames
   decimal): every step of the bridge's over those blocks - the CPU's writes and
   reads (with the transfer), write-backs, blocks sent either way, image reloads
   - one line each on stderr, 4,000 at most. Off by default (M3 2026-11-12: ZOE's
   title logo, whose texture wraps past the end of memory into the frame buffer's
   first blocks, drawn wrong under --gpu).
   PS2HOST_GPU_BLOCK_TRACE_MAX=<n>: n lines at most instead. PS2HOST_GPU_BLOCK_TRACE_SKIP=<text>[|<text>...]: lines
   holding one of the texts are left out, not counted - God of War II's Z buffer, read as a 1024x1024 Z16 texture
   every frame ("tbp 100 tbw 8 psm 32"), filled the 4,000 lines by frame 779 over its HUD texture's blocks. */
struct BlockTrace {
    bool on = false;
    u32 lo = 0, hi = 0;
    unsigned long long f0 = 0, f1 = ~0ull;
    long long lines = 0, max = 4000;
    std::vector<std::string> skip;
};
BlockTrace& Trace() {
    static BlockTrace t = [] {
        BlockTrace made;
        if (const char* e = std::getenv("PS2HOST_GPU_BLOCK_TRACE")) {
            unsigned lo = 0, hi = 0;
            if (std::sscanf(e, "%x-%x@%llu-%llu", &lo, &hi, &made.f0, &made.f1) >= 2) {
                made.on = true;
                made.lo = lo;
                made.hi = hi;
            }
        }
        if (const char* m = std::getenv("PS2HOST_GPU_BLOCK_TRACE_MAX")) made.max = std::atoll(m);
        if (const char* s = std::getenv("PS2HOST_GPU_BLOCK_TRACE_SKIP")) {
            for (std::string all = s; !all.empty();) {
                const std::size_t bar = all.find('|');
                if (bar) made.skip.push_back(all.substr(0, bar));
                all = bar == std::string::npos ? std::string() : all.substr(bar + 1);
            }
        }
        return made;
    }();
    return t;
}
void TraceBlocks(const Bridge& b, u32 begin, u32 end, const char* format, ...) {
    BlockTrace& t = Trace();
    if (!t.on || b.frame < t.f0 || b.frame > t.f1 || end <= t.lo || begin > t.hi || t.lines >= t.max) return;
    char text[512];
    va_list args;
    va_start(args, format);
    std::vsnprintf(text, sizeof text, format, args);
    va_end(args);
    for (const std::string& s : t.skip)
        if (std::strstr(text, s.c_str())) return;
    ++t.lines;
    std::fprintf(stderr, "[blocks] f%llu p%llu %s\n", (unsigned long long)b.frame,
                 (unsigned long long)gs::TheGs().primitives(), text);
}

/* Blocks [begin, end) whose copy on one side is behind the other's brought up
   to date, in runs: `to_gpu` the GPU's from the CPU's, else the CPU's from the
   GPU's (which waits for the GPU). */
void Coherent(Bridge& b, u32 begin, u32 end, bool to_gpu) {
    end = std::min(end, 16384u);
    const u8 behind = to_gpu ? Bridge::kCpuNewer : Bridge::kGpuNewer;
    u8* bytes = gs::TheGs().memory.data();
    const u8* blocks = b.blocks.data();
    for (u32 i = begin; i < end;) {
        // To the next block behind (memchr, sixteen at a time and more: a
        // reload looks over all of an image's blocks, ~300 times a picture,
        // and finds none behind, or few).
        const void* found = std::memchr(blocks + i, behind, end - i);
        if (!found) break;
        i = u32(static_cast<const u8*>(found) - blocks);
        u32 j = i;
        while (j < end && b.blocks[j] == behind) b.blocks[j++] = Bridge::kSame;
        TraceBlocks(b, i, j, "blocks %X-%X %s", unsigned(i), unsigned(j), to_gpu ? "sent to the GPU" : "back to the CPU");
        if (to_gpu) {
            b.renderer->MemoryWrite(i, j, bytes + std::size_t(i) * 256);
            b.uploads += j - i;
        } else {
            // The CPU waits for the GPU here: on the profiler's timeline, by why.
            static const char* const kWhy[3] = {"GPU to CPU: a texture", "GPU to CPU: a read", "GPU to CPU: a write"};
            const u64 from = timeline::On() ? timeline::Now() : 0;
            b.renderer->MemoryRead(i, j, bytes + std::size_t(i) * 256);
            if (from) timeline::Span(kWhy[b.cause], from, timeline::Now());
            static const bool log_writes = std::getenv("PS2HOST_GPU_WRITE_LOG") != nullptr;
            if (log_writes && b.cause == 2) {
                const auto& t = gs::TheGs().last_transfer;
                std::fprintf(stderr, "[gpu] blocks %X-%X back to the CPU for a write: bp %X bw %u psm %02X at %u,%u %ux%u\n",
                             unsigned(i), unsigned(j), unsigned(t.bp), unsigned(t.bw), unsigned(t.psm), unsigned(t.x),
                             unsigned(t.y), unsigned(t.w), unsigned(t.h));
                for (const auto& [key, o] : b.owned)
                    if (o.begin <= i && i < o.full_end)
                        std::fprintf(stderr, "[gpu]   over image %s %X/%u/%02X %ux%u blocks %X-%X (to %X), dirty %X-%X\n",
                                     o.depth ? "Z" : "C", unsigned(o.fbp), unsigned(o.fbw), unsigned(o.psm),
                                     unsigned(o.width), unsigned(o.height), unsigned(o.begin), unsigned(o.end),
                                     unsigned(o.full_end), unsigned(o.dirty_begin), unsigned(o.dirty_end));
            }
            b.downloads += j - i;
            b.downloads_by[b.cause] += j - i;
        }
        i = j;
    }
}

/* `o` stale for `why`, in the rows over blocks [b0, b1) (all of it, past its
   blocks or by default). */
void MarkStale(Owned& o, int why, u32 b0 = 0, u32 b1 = ~0u, const Pages* pages = nullptr, bool by16 = false,
               const Owned* from = nullptr) {
    Mutate(kMutMarkStale);
    // Where from: one image's drawing alone, or not (Owned::stale_mixed).
    const auto from_key = from ? std::make_tuple(from->fbp, from->fbw, from->psm, from->depth)
                               : std::tuple<u32, u32, u32, bool>{};
    if (!o.stale) {
        o.stale_mixed = !from;
        o.stale_from = from_key;
        o.stale_views_only = from != nullptr;
        o.stale_newest = from_key;
        o.stale_newest_serial = from ? from->drawn_serial : 0;
    } else {
        if (!from || o.stale_from != from_key) o.stale_mixed = true;
        if (!from) o.stale_views_only = false;
        else if (from->drawn_serial >= o.stale_newest_serial) {
            o.stale_newest = from_key;
            o.stale_newest_serial = from->drawn_serial;
        }
    }
    if (pages) {
        o.stale_pages |= *pages;
    } else if (b1 != ~0u && b0 < b1) {
        for (u32 p = b0 / 32; p <= (b1 - 1) / 32 && p < 512; ++p) o.stale_pages.set(p);
    } else {
        o.stale_pages.set();
    }
    u32 r0 = 0, r1 = ~0u;
    if (b1 != ~0u && b0 < b1 && b1 > o.begin) {
        const u32 page_rows = Is16(o.psm) ? 64 : 32, row_blocks = std::max(1u, o.fbw) * 32;
        r0 = (std::max(b0, o.begin) - o.begin) / row_blocks * page_rows;
        r1 = (b1 - o.begin + row_blocks - 1) / row_blocks * page_rows;
    }
    o.by16 = (o.stale ? o.by16 : true) && by16;
    if (!o.stale) {
        o.stale = true;
        o.why = why;
        o.stale_row0 = r0;
        o.stale_row1 = r1;
    } else {
        o.stale_row0 = std::min(o.stale_row0, r0);
        o.stale_row1 = std::max(o.stale_row1, r1);
    }
}

/* A step of the bridge's on the profiler's timeline (PS2HOST_PROFILE), by name. */
struct TimelineStep {
    const char* name;
    u64 from;
    explicit TimelineStep(const char* what) : name(what), from(timeline::On() ? timeline::Now() : 0) {}
    ~TimelineStep() {
        if (from) timeline::Span(name, from, timeline::Now());
    }
};

/* The columns [first, end) of image `o` that `pages` reach (a page is 64
   pixels wide in every format), within [0, limit), as PagesOf numbers
   them; all of them where not known (none; an image reaching past the end
   of local memory, whose pages there PagesOf leaves out; a page before it). */
void ColumnsOf(const Owned& o, const Pages& pages, u32 limit, u32* first, u32* end) {
    *first = 0;
    *end = limit;
    const u32 fbw = std::max(1u, o.fbw), base = o.begin / 32;
    u32 lo = ~0u, hi = 0;
    if (pages.none() || o.full_end > 16384) return;
    for (u32 p = 0; p < 512; ++p) {
        if (!pages.test(p)) continue;
        if (p < base) return;
        const u32 col = (p - base) % fbw;
        lo = std::min(lo, col);
        hi = std::max(hi, col);
    }
    *first = std::min(lo * 64, limit);
    *end = std::min((hi + 1) * 64, limit);
}

/* What the GPU drew into an image, swizzled into the GPU's local memory - on
   the GPU, nothing waiting. */
void WriteBack(Bridge& b, Owned& o) {
    Mutate(kMutWriteBack);
    Timed timed(Section::GpuSync);
    const TimelineStep step("sync: a write-back");
    o.gpu_newer = false;
    // Only the columns of the pages drawn since (a page is 64 pixels wide in
    // every format): the fog's triangles in splitscreen's lower view, a few
    // columns each, wrote back the depth buffer's whole width ~110 times a
    // frame.
    u32 first_col = 0, end_col = o.x1;
    ColumnsOf(o, o.dirty_pages, o.x1, &first_col, &end_col);
    o.dirty_pages.reset();
    o.rect_dirty = false;
    if (o.dirty_end <= o.dirty_begin) return;
    // Only the rows drawn into since the last write-back: the image's other
    // rows may be stale - another image drew over them since, and memory has
    // that, not this.
    const u32 page_rows = Is16(o.psm) ? 64 : 32, row_blocks = std::max(1u, o.fbw) * 32;
    const u32 first = (o.dirty_begin - o.begin) / row_blocks * page_rows;
    const u32 last = std::min(o.y1, (o.dirty_end - o.begin) / row_blocks * page_rows);
    TraceBlocks(b, o.dirty_begin, o.dirty_end, "write-back %s %X/%u/%02X dirty %X-%X rows %u-%u cols %u-%u",
                o.depth ? "Z" : "C", unsigned(o.fbp), unsigned(o.fbw), unsigned(o.psm), unsigned(o.dirty_begin),
                unsigned(o.dirty_end), unsigned(first), unsigned(last), unsigned(first_col), unsigned(end_col));
    // Blocks the CPU wrote go over first: the image covers them only in part.
    Coherent(b, o.dirty_begin, o.dirty_end, true);
    if (gs::TheGs().trace)   // in a capture's trace: an image written back to memory, which rows
        std::fprintf(gs::TheGs().trace_out, "[gpu] write-back %s %X/%u/%02X rows %u-%u cols %u\n", o.depth ? "Z" : "C",
                     unsigned(o.fbp), unsigned(o.fbw), unsigned(o.psm), unsigned(first), unsigned(last),
                     unsigned(o.x1));
    const bool done = o.depth ? b.renderer->DepthToMemory(o.fbp, o.width, o.height, o.fbw, o.psm, end_col, last, first,
                                                          first_col)
                              : b.renderer->TargetToMemory(o.fbp, o.fbw, o.psm, end_col, last, first, first_col);
    if (!done && gs::TheGs().trace) std::fprintf(gs::TheGs().trace_out, "[gpu]   (nothing to write back)\n");
    if (done) {
        ++b.write_backs;
        std::fill(b.blocks.begin() + std::min(o.dirty_begin, 16384u),
                  b.blocks.begin() + std::min(o.dirty_end, 16384u), Bridge::kGpuNewer);
    }
    o.dirty_begin = ~0u;
    o.dirty_end = 0;
}

/* Before the CPU reads or writes local memory [begin, end): what the GPU drew
   there comes back to it; written, the GPU images there must reload. */
void ApplyPatch(Bridge& b);

void Sync(Bridge& b, u32 begin, u32 end, bool write, const Owned* except = nullptr) {
    // A mutation only where something changes: a write, a patch applied, blocks brought back from the GPU
    // (WriteBack counts its own). A read that finds nothing to do - a CLUT load's, most of them - leaves the
    // fast path standing (ZOE's boss fight, 2026-11-22: ~5 M of 7 M fast-path misses came right after one).
    if (write || !b.patch.blocks.empty()) Mutate(kMutSync);
    {
        const auto& t = gs::TheGs().last_transfer;
        TraceBlocks(b, begin, end, "CPU %s %X-%X (last transfer: bp %X bw %u psm %02X at %u,%u %ux%u)",
                    write ? "writes" : "reads", unsigned(begin), unsigned(end), unsigned(t.bp), unsigned(t.bw),
                    unsigned(t.psm), unsigned(t.x), unsigned(t.y), unsigned(t.w), unsigned(t.h));
    }
    ApplyPatch(b);
    for (auto& [key, o] : b.owned)
        if (&o != except && o.gpu_newer && o.dirty_begin < end && begin < o.dirty_end) WriteBack(b, o);
    // Timed only with a block to bring back (2026-11-19: most syncs - a CLUT load's 8 blocks - have none, and the
    // two clock reads were ~1 % of the GS thread in the hangar).
    if (const u32 e = std::min(end, 16384u);
        begin < e && std::memchr(b.blocks.data() + begin, Bridge::kGpuNewer, e - begin)) {
        if (!write) Mutate(kMutSync);
        Timed timed(Section::GpuSync);
        const TimelineStep step("sync: memory for the CPU");
        Coherent(b, begin, end, false);
    }
    if (write) std::fill(b.blocks.begin() + begin, b.blocks.begin() + std::min(end, 16384u), Bridge::kCpuNewer);
    for (auto& [key, o] : b.owned) {
        if (!write) break;                  // (a read - a CLUT load's - stales nothing: not every image looked at)
        if (&o == except) continue;
        if (end <= o.begin || o.full_end <= begin) continue;
        if (begin < o.end) {
            MarkStale(o, 1, begin, end);
        } else {
            o.stale_beyond = true;
        }
    }
    if (write && begin < end) b.InvalidateTextures(begin, end);
}

/* An image transfer about to write blocks [begin, end) (Gs::on_write): the
   blocks it writes in part come back from the GPU first, those it writes
   whole need nothing of what was there - a read-back waits for all the GPU
   has queued, and a race's texture uploads into blocks the GPU drew over
   cost a wait each (1,400 of ~6 ms in a minute of racing, 4 KB each). */
void SyncWrite(Bridge& b, u32 begin, u32 end, const u8* cover) {
    Mutate(kMutSyncWrite);
    {
        const auto& t = gs::TheGs().last_transfer;
        TraceBlocks(b, begin, std::min(end, 16384u), "CPU writes (exact) %X-%X (transfer: bp %X bw %u psm %02X at %u,%u %ux%u)",
                    unsigned(begin), unsigned(end), unsigned(t.bp), unsigned(t.bw), unsigned(t.psm), unsigned(t.x),
                    unsigned(t.y), unsigned(t.w), unsigned(t.h));
    }
    ApplyPatch(b);                          // one before it, if it never finished - once for the whole transfer
    b.patch.transfer = gs::TheGs().last_transfer;
    // A transfer past the end of local memory goes on from block 0 (Gs::Touch: `end` past 16384, the cover of
    // block i - begin either way): its two parts, each as one range. ZOE's font and HUD uploads at 0x3F9D-0x3FF7
    // wrap into the frame buffer's first blocks; as a coarse Sync each brought those back from the GPU, a wait
    // for all it had queued (~22 % of the GS thread in a fight, 2026-11-13).
    const auto part = [&](u32 from, u32 to, const u8* c) {
        u32 first = to, last = from;        // the blocks written
        for (u32 i = from; i < to; ++i)
            if (c[i - from]) {
                first = std::min(first, i);
                last = i + 1;
            }
        if (first >= last) return;
        // What the GPU images drew over them into the GPU's memory first (on the
        // GPU, nothing waiting): written back later, it would land over these.
        for (auto& [key, o] : b.owned)
            if (o.gpu_newer && o.dirty_begin < last && first < o.dirty_end) WriteBack(b, o);
        // Blocks written in part where the GPU's are newer: the transfer's pixels
        // patched into the GPU's when it is done, the blocks still the GPU's.
        for (u32 i = first; i < last; ++i)
            if (c[i - from] == 1 && b.blocks[i] == Bridge::kGpuNewer) b.patch.blocks.push_back(i);
        for (u32 i = first; i < last; ++i)
            if (c[i - from] && !(c[i - from] == 1 && b.blocks[i] == Bridge::kGpuNewer)) b.blocks[i] = Bridge::kCpuNewer;
        for (auto& [key, o] : b.owned) {
            if (last <= o.begin || o.full_end <= first) continue;
            if (first < o.end) MarkStale(o, 1, first, last);
            else o.stale_beyond = true;
        }
        b.InvalidateTextures(first, last);
    };
    part(begin, std::min(end, 16384u), cover);
    if (end > 16384) part(0, end - 16384, cover + (16384 - begin));
}

/* The pending patch (Bridge::Patch): each pixel of the transfer's rectangle
   that lies in a block it waits for, its bytes in its word (the CPU's copy
   has them, the transfer written) under the pixel's mask - 32, 24 or 16
   bits, a byte, a nibble - into the GPU's memory. */
void ApplyPatch(Bridge& b) {
    if (b.patch.blocks.empty()) return;
    const gs::Gs::TouchSeen t = b.patch.transfer;
    std::vector<u32> blocks;
    blocks.swap(b.patch.blocks);
    std::sort(blocks.begin(), blocks.end());
    blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
    u32 bytes = 0, base_mask = 0, fixed = 0;
    switch (t.psm) {
        case 0x00: case 0x30: bytes = 4; base_mask = 0xFFFFFFFFu; break;          // CT32, Z32
        case 0x01: case 0x31: bytes = 3; base_mask = 0x00FFFFFFu; break;          // CT24, Z24
        case 0x02: case 0x0A: case 0x32: case 0x3A: bytes = 2; base_mask = 0xFFFFu; break;
        case 0x13: bytes = 1; base_mask = 0xFFu; break;                           // T8
        case 0x14: bytes = 0; base_mask = 0xFu; break;                            // T4
        // The top byte / nibble of a CT32 word (Memory::Address gives the word): God of War II uploads its HUD's
        // PSMT8H indices under a CT24 target and a Z24 buffer the GPU draws (fbp / zbp 8) - every block written in
        // part, so patched, and dropped here before: the HUD a flat brown box, the soldiers magenta, whenever the
        // upload met those blocks the GPU's (P1's R6-R8, 2026-11-26).
        case 0x1B: bytes = 4; fixed = 0xFF000000u; break;                         // T8H
        case 0x24: bytes = 4; fixed = 0x0F000000u; break;                         // T4HL
        case 0x2C: bytes = 4; fixed = 0xF0000000u; break;                         // T4HH
        default: {
            static int told = 0;
            if (told++ < 5) std::fprintf(stderr, "[gpu] a transfer's patch in format %02X dropped\n", unsigned(t.psm));
            return;
        }
    }
    const u8* memory = gs::TheGs().memory.data();
    std::map<u32, u32> masks;               // word -> its mask
    for (u32 y = t.y; y < t.y + t.h; ++y)
        for (u32 x = t.x; x < t.x + t.w; ++x) {
            u32 nibble = 0;
            const u32 address = gs::Memory::Address(t.bp, t.bw, x % 2048, y % 2048, t.psm, &nibble);
            if (!std::binary_search(blocks.begin(), blocks.end(), address / 256)) continue;
            const u32 shift = bytes ? (address % 4) * 8 : (address % 4) * 8 + 4 * nibble;
            masks[address / 4] |= fixed ? fixed : base_mask << shift;
        }
    std::vector<u32> words;
    words.reserve(masks.size() * 3);
    for (const auto& [word, mask] : masks) {
        u32 value;
        std::memcpy(&value, memory + std::size_t(word) * 4, 4);
        words.insert(words.end(), {word, value, mask});
    }
    b.renderer->MemoryPatch(words.data(), masks.size());
    b.patched_words += masks.size();
    ++b.patches;
}

/* The pixels a draw about to be made writes whole, every bit the image keeps (Use's `cover`): a sprite's corners
   (OverwriteOf). Stale rows inside them need not come back first - the draw replaces them. */
struct Cover {
    float x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    int no = 0;                 // why it writes nothing whole (g_cover_no's index), 0: it does
};
u64 g_overwrites = 0;           // reloads not made: the draw that asked covered them (summary)
u64 g_overwrite_rows = 0;       // reloads made of fewer rows: the draw that asked covered the rest (summary)
// Reloads made though a draw asked, by why its cover did not do (summary): 0 not a draw (a texture read, a
// shuffle's), 1 not a sprite, 2 blending, 3 alpha test, 4 DATE, 5 depth test, 6 FBMSK / ZMSK, 7 it samples the
// image's own memory, 8 not the whole width, 9 not every stale row.
u64 g_cover_no[10] = {};
// Depth <-> colour conversions at the internal resolution (summary): [0] depth into a colour view, [1] a colour view
// into the depth buffer; by what asked - [.][0] a texture read (no cover), [.][1] a draw. With their rows, and how
// many of the image's rows that was: whether reading the depth buffer in place (as PCSX2 samples it, P1 12-04) or
// converting fewer rows is the lever for the ~12 % of God of War II's GPU at 5x. [.][2]: neither (a shuffle's or a
// depth view's own Use) - g_sampling tells a texture read (Sample) from those.
u64 g_zconv[2][3] = {};
u64 g_depth_pointwise = 0;      // batches into a CT24 view made on the depth buffer itself (PointwiseDepth)
u64 g_shuffles_from_depth = 0;  // Z16 shuffles read from the depth buffer itself (Shuffle: src_kind 3)
bool g_sampling = false;
u64 g_zconv_rows[2] = {}, g_zconv_all_rows[2] = {};

/* A target or depth buffer about to be drawn into or sampled: up to date with
   memory and whatever else the GPU drew over its blocks. */
Owned& Use(Bridge& b, u32 fbp, u32 fbw, u32 psm, bool depth, u32 width, u32 height, u32 rows,
           const Cover* cover = nullptr) {
    // Tens of thousands of draws a frame go to the same target as the one
    // before: that one, without the map (its elements stay put).
    static Owned* last = nullptr;
    static std::tuple<u32, u32, u32, bool> last_key;
    // A depth buffer's Z32 and Z24 over the same pages are one (agent L, 2026-11-21): the same 32-bit layout, the
    // renderer's one depth image for both (depths_ by ZBP and size). Kept apart, each switch of the format wrote one
    // back and reloaded the other - ZOE's hangar takes turns between the two ~7 times a frame (11 write-backs and 19
    // render passes a frame: on a tiling GPU, the Odin 2's Adreno, a third of its frame). Written back in the format
    // last drawn with (Z24's leaves the top byte as it is).
    const bool z_alias = depth && (psm == gs::PSMZ24 || psm == gs::PSMZ32);
    const auto key = std::make_tuple(fbp, fbw, z_alias ? u32(gs::PSMZ32) : psm, depth);
    if (!last || key != last_key) {
        last = &b.owned[key];
        last_key = key;
    }
    Owned& o = *last;
    if (z_alias && o.width) o.psm = psm;
    if (!o.width) {
        o.fbp = fbp;
        o.fbw = fbw;
        o.psm = psm;
        o.depth = depth;
        o.width = width;
        o.height = height;
        std::tie(o.begin, o.end) = Blocks(fbp, fbw, psm, rows);
        o.full_end = Blocks(fbp, fbw, psm, height).second;
        o.drawn_end = o.begin;
        o.stale_pages.set();
    } else {
        const u32 end = Blocks(fbp, fbw, psm, rows).second;
        if (end > o.end) {
            o.end = end;
            o.checked = 0;
            if (o.stale_beyond) MarkStale(o, 1);     // rows drawn over before it reached them (stale or not)
        }
    }
    if (!o.stale && o.checked == b.newer_epoch) return o;
    Mutate(kMutUseCheck);
    // Another image's drawing over these blocks reaches this one through memory.
    for (auto& [key, other] : b.owned)
        if (&other != &o && other.gpu_newer && other.dirty_begin < o.end && o.begin < other.dirty_end) {
            const u32 b0 = other.dirty_begin, b1 = other.dirty_end;
            WriteBack(b, other);
            MarkStale(o, 3, b0, b1, nullptr, Is16(other.psm), &other);
        }
    o.checked = b.newer_epoch;
    if (o.stale) {
        // Loaded from the GPU's local memory, the CPU's writes there first -
        // and its own drawing not yet there: an image goes stale for rows
        // another drew over while newer than memory in rows of its own.
        // The draw asking covers every stale row, all its width, writing every bit kept: nothing to bring back
        // (PCSX2 likewise skips a target's preload where the draw overwrites it). Its own newer drawing elsewhere
        // stays; the rows covered are the draw's next. PS2HOST_GPU_OVERWRITE=0: reloaded as before.
        static const bool overwrite_skip = [] {
            const char* e = std::getenv("PS2HOST_GPU_OVERWRITE");
            return !(e && *e == '0');
        }();
        const u32 s0 = std::min(o.stale_row0, o.height), s1 = std::min(o.stale_row1, o.height);
        const bool wide = cover && cover->x0 <= 0.0f && cover->x1 >= float(o.width);
        const bool tall = cover && cover->y0 <= float(s0) && cover->y1 >= float(s1);
        const int cover_no = !cover ? 0 : cover->no ? cover->no : !wide ? 8 : !tall ? 9 : -1;
        if (cover_no >= 0) ++g_cover_no[cover_no];
        // All its width but not every stale row: only the rows it leaves need come back, where it covers the first
        // or the last of them (God of War II's strips write the top half of its depth buffer's colour view; the
        // bottom half alone is the depth buffer's). Rows written whole only: from ceil(y0) to floor(y1).
        // PS2HOST_GPU_OVERWRITE=0: every stale row, as before.
        if (cover_no == 9 && overwrite_skip && s1 > s0) {
            const u32 c0 = u32(std::max(0.0f, std::ceil(cover->y0))), c1 = u32(std::max(0.0f, std::floor(cover->y1)));
            if (c0 <= s0 && c1 > s0 && c1 < s1) o.stale_row0 = c1, ++g_overwrite_rows;
            else if (c1 >= s1 && c0 > s0 && c0 < s1) o.stale_row1 = c0, ++g_overwrite_rows;
        }
        if (cover_no < 0 && overwrite_skip) {
            {
                ++g_overwrites;
                o.stale_row0 = 0;
                o.stale_row1 = ~0u;
                o.stale_pages.reset();
                o.stale = o.stale_beyond = false;
                return o;
            }
        }
        if (o.gpu_newer) WriteBack(b, o);
        Timed timed(Section::GpuSync);
        const TimelineStep step("sync: an image reloaded");
        ++b.reloads;
        Coherent(b, o.begin, o.full_end, true);
        const u32 r0 = std::min(o.stale_row0, o.height), r1 = std::min(o.stale_row1, o.height);
        TraceBlocks(b, o.begin, o.full_end, "reload %s %X/%u/%02X why %d rows %u-%u", depth ? "Z" : "C",
                    unsigned(o.fbp), unsigned(o.fbw), unsigned(o.psm), o.why, unsigned(r0), unsigned(r1));
        if (gs::TheGs().trace)   // in a capture's trace: an image brought back from memory, and why (Owned::why)
            std::fprintf(gs::TheGs().trace_out, "[gpu] reload %s %X/%u/%02X why %d rows %u-%u\n", depth ? "Z" : "C",
                         unsigned(o.fbp), unsigned(o.fbw), unsigned(o.psm), o.why, unsigned(r0), unsigned(r1));
        // A 32-bit image stale only from a 16-bit view's drawing over it (the
        // race's depth into the frame's alpha): its own colour kept where only
        // alpha changed (ReloadKeepsColour) - not a picture as memory holds it.
        b.renderer->ReloadKeepsColour(o.by16 && !Is16(o.psm));
        // Stale from one other view of the same memory alone (a 16-bit view of a 32-bit target, or the target from
        // its view: the same FBP and FBW), that view up to date: from it at the internal resolution
        // (ConvertTarget), not through memory's GS pixels - God of War II's picture came back in PS2 pixels every
        // frame, from its RG-into-BA comb through a 16-bit view (the maintainer's 1920x1080 capture, 2026-11-27).
        // Memory holds what that view does there (written back above, nothing newer: else not one view alone).
        // PS2HOST_GPU_NO_CONVERT: through memory, as before.
        // Or the same format at another width (God of War II's scratch buffer, drawn at FBW 1, read at TBW 8).
        // Stale from several views and nothing else: from the one that drew last (Owned::stale_views_only), where its
        // used rows (not only what it could hold) reach every page needed. PS2HOST_GPU_MULTI_CONVERT=0: one view only.
        static const bool multi_convert = [] {
            const char* e = std::getenv("PS2HOST_GPU_MULTI_CONVERT");
            return !(e && *e == '0');
        }();
        const bool views = !o.stale_mixed || (multi_convert && o.stale_views_only);
        const auto key = o.stale_mixed ? o.stale_newest : o.stale_from;
        // (Its place in Bridge::owned: a depth buffer's Z24 and Z32 are one image there, under Z32 - Use's z_alias.
        // Looked up by its own PSM, a Z24 depth buffer was never found: P1's GPU_LOG on 74ee534, "view gone" for
        // God of War II's Z24-as-colour view from its Z24 buffer, ~2 a frame.)
        auto lookup = key;
        if (std::get<3>(lookup) && (std::get<2>(lookup) == gs::PSMZ24 || std::get<2>(lookup) == gs::PSMZ32))
            std::get<2>(lookup) = gs::PSMZ32;
        const auto covered = [&](const Owned& src) {
            if (!o.stale_mixed) return true;
            const u32 rows_end = r0 < r1 ? r1 : o.height;
            return !src.stale_beyond && Blocks(o.fbp, o.fbw, o.psm, rows_end).second <= src.end;
        };
        const Owned* from = nullptr;
        if (!depth && views && !std::get<3>(key) && std::get<0>(key) == o.fbp && b.renderer->CanConvert()) {
            const u32 from_psm = std::get<2>(key), from_fbw = std::get<1>(key);
            const bool c16 = o.psm == gs::PSMCT16 || o.psm == gs::PSMCT16S;
            const bool from16 = from_psm == gs::PSMCT16 || from_psm == gs::PSMCT16S;
            // (The same format at another width as well, 7c46b87: taken out again with the GPU hang in the
            // maintainer's session on ed144fe, 2026-11-27 - not proven its cause, but new behaviour since the last
            // good session.)
            bool pair = from_fbw == o.fbw && ((c16 && from_psm == gs::PSMCT32) || (o.psm == gs::PSMCT32 && from16));
            // The same format at another width, where the source image holds every page the rows asked for (all its
            // FBW's columns, and blocks up to the last of those rows): each pixel's address in the other layout
            // (convert.comp) - God of War II draws its glow chain as views of one memory at FBW 1, 2, 4 and 8 (the
            // depth buffer's blocks), ~11 whole-image reloads through memory a frame, 15 % of the GPU at 5x (P1's
            // PS2HOST_GPU_LOG on 281f153, 2026-12-03). PS2HOST_GPU_WIDTH_CONVERT=0: through memory.
            static const bool width_convert = [] {
                const char* e = std::getenv("PS2HOST_GPU_WIDTH_CONVERT");
                return !(e && *e == '0');
            }();
            // And 32-bit words between the colour formats' block order and a Z format's taken as colour (CT24 views
            // over a Z24-as-colour one, at any widths: convert.comp through zviews.glsl). Not a 32-bit image from a
            // 24-bit one: its top byte is memory's, which the 24-bit image need not hold.
            const Owned* other = nullptr;
            if (auto it = b.owned.find(lookup); it != b.owned.end()) other = &it->second;
            const auto words = [](u32 psm) { return psm == gs::PSMCT32 || psm == gs::PSMCT24 || psm == gs::PSMZ32 ||
                                                    psm == gs::PSMZ24; };
            const auto is24 = [](u32 psm) { return psm == gs::PSMCT24 || psm == gs::PSMZ24; };
            const bool same = from_psm == o.psm;
            const bool cross32 = words(from_psm) && words(o.psm) && (is24(o.psm) || !is24(from_psm));
            if (!pair && width_convert && other && (from_fbw != o.fbw || from_psm != o.psm) && (same || cross32) &&
                other->width >= 64 * other->fbw) {
                const u32 rows_end = r0 < r1 ? r1 : o.height;
                pair = Blocks(o.fbp, o.fbw, o.psm, rows_end).second <=
                       Blocks(other->fbp, other->fbw, other->psm, other->height).second;
            }
            if (pair && other && other->width && !other->stale && other != &o && covered(*other)) from = other;
        }
        // A depth buffer read as a colour target, or that target's drawing back in the depth buffer (the same base
        // and FBW, 32-bit formats), stale from the other alone: from it at the internal resolution as well - God of
        // War II takes its Z buffer through a CT24 (or Z24-as-colour) target and back several times a frame, and
        // through memory each trip left the depth in PS2 pixels and cost two full-size passes (P, 2026-12-01).
        // PS2HOST_GPU_NO_ZCONVERT: through memory, as before.
        const Owned* zfrom = nullptr;
        static const bool no_zconvert = std::getenv("PS2HOST_GPU_NO_ZCONVERT") != nullptr;
        // At another FBW as well (each one's own layout, zconvert.comp / zload.frag), where the other holds every page
        // the rows need, as the colour views above (God of War II's CT24 glow views at FBW 1-8 over its Z24 buffer at
        // FBW 8: P1's PS2HOST_GPU_LOG on 69bd495). PS2HOST_GPU_WIDTH_CONVERT=0: the same FBW only.
        if (!from && !no_zconvert && views && std::get<3>(key) != depth && std::get<0>(key) == o.fbp &&
            b.renderer->CanConvertDepth()) {
            const u32 from_psm = std::get<2>(key), from_fbw = std::get<1>(key);
            const u32 colour_psm = depth ? from_psm : o.psm, z_psm = depth ? o.psm : from_psm;
            const bool z_ok = z_psm == gs::PSMZ32 || z_psm == gs::PSMZ24;
            const bool colour_ok = colour_psm == gs::PSMCT32 || colour_psm == gs::PSMCT24 || colour_psm == gs::PSMZ32 ||
                                   colour_psm == gs::PSMZ24;
            static const bool width_convert = [] {
                const char* e = std::getenv("PS2HOST_GPU_WIDTH_CONVERT");
                return !(e && *e == '0');
            }();
            if (auto it = b.owned.find(lookup); z_ok && colour_ok && it != b.owned.end() && it->second.width &&
                                             !it->second.stale && &it->second != &o && covered(it->second)) {
                const Owned& other = it->second;
                bool ok = from_fbw == o.fbw;
                if (!ok && width_convert && other.width >= 64 * other.fbw) {
                    const u32 rows_end = r0 < r1 ? r1 : o.height;
                    ok = Blocks(o.fbp, o.fbw, o.psm, rows_end).second <=
                         Blocks(other.fbp, other.fbw, other.psm, other.height).second;
                }
                if (ok) zfrom = &other;
            }
        }
        if (!from && !zfrom) {
            // Why not from another view (summary line; PS2HOST_GPU_LOG: the first 60 with both images): 0 stale from
            // several, 1 from another base, 2 that view gone, 3 that view stale / empty / itself, 4 not its whole
            // FBW's columns, 5 not the pages the rows need, 6 the formats (no rule), 7 new (nothing to convert from).
            int why_not = 7;
            const Owned* src = nullptr;
            if (auto it = b.owned.find(lookup); it != b.owned.end()) src = &it->second;
            const u32 rows_end = r0 < r1 ? r1 : o.height;
            if (o.why == 0) why_not = 7;
            else if (!views) why_not = 0;
            else if (std::get<0>(key) != o.fbp) why_not = 1;
            else if (!src) why_not = 2;
            else if (!src->width || src->stale || src == &o) why_not = 3;
            else if (src->width < 64 * src->fbw) why_not = 4;
            else if (Blocks(o.fbp, o.fbw, o.psm, rows_end).second > Blocks(src->fbp, src->fbw, src->psm, src->height).second ||
                     !covered(*src))
                why_not = 5;
            else why_not = 6;
            ++g_convert_not[why_not];
            static const bool gpu_log = std::getenv("PS2HOST_GPU_LOG") != nullptr;
            static int lines = 0;
            if (gpu_log && lines < 60 && why_not != 7) {
                ++lines;
                std::fprintf(stderr, "[gpu] reload %s %X/%u/%02X %ux%u rows %u-%u (why %d) not converted (%d) from %s "
                             "%X/%u/%02X%s\n", depth ? "Z" : "C", unsigned(o.fbp), unsigned(o.fbw), unsigned(o.psm),
                             unsigned(o.width), unsigned(o.height), unsigned(r0 < r1 ? r0 : 0), unsigned(rows_end),
                             o.why, why_not, std::get<3>(key) ? "Z" : "C", unsigned(std::get<0>(key)),
                             unsigned(std::get<1>(key)), unsigned(std::get<2>(key)),
                             src ? (" " + std::to_string(src->width) + "x" + std::to_string(src->height)).c_str() : "");
            }
        }
        if (from) {
            if (gs::TheGs().trace)
                std::fprintf(gs::TheGs().trace_out, "[gpu]   (converted from %X/%u/%02X at the internal resolution)\n",
                             unsigned(from->fbp), unsigned(from->fbw), unsigned(from->psm));
            ++b.converts;
            b.renderer->ConvertTarget(o.fbp, o.fbw, o.psm, o.width, o.height, r0 < r1 ? r0 : 0,
                                      r0 < r1 ? r1 - r0 : o.height, from->psm, from->fbw);
        } else if (zfrom) {
            if (gs::TheGs().trace)
                std::fprintf(gs::TheGs().trace_out, "[gpu]   (converted from %s %X/%u/%02X at the internal resolution)\n",
                             zfrom->depth ? "Z" : "C", unsigned(zfrom->fbp), unsigned(zfrom->fbw), unsigned(zfrom->psm));
            ++b.converts;
            const u32 row0 = r0 < r1 ? r0 : 0, nrows = r0 < r1 ? r1 - r0 : o.height;
            ++g_zconv[depth ? 1 : 0][cover ? 1 : g_sampling ? 0 : 2];
            g_zconv_rows[depth ? 1 : 0] += std::min(nrows, o.height);
            g_zconv_all_rows[depth ? 1 : 0] += o.height;
            if (depth)
                b.renderer->ConvertTargetToDepth(o.fbp, o.width, o.height, o.fbw, o.psm, row0, nrows, zfrom->psm,
                                                 zfrom->fbw);
            else
                b.renderer->ConvertDepthToTarget(o.fbp, o.fbw, o.psm, o.width, o.height, row0, nrows, zfrom->psm,
                                                 zfrom->width, zfrom->height, zfrom->fbw);
        } else if ((r0 == 0 && r1 >= o.height) || depth) {
            if (depth) b.renderer->DepthFromMemory(o.fbp, o.width, o.height, o.fbw, o.psm);
            else b.renderer->TargetFromMemory(o.fbp, o.fbw, o.psm, o.width, o.height);
        } else if (r0 < r1) {
            if (depth) b.renderer->DepthRowsFromMemory(o.fbp, o.width, o.height, o.fbw, o.psm, r0, r1 - r0);
            else {
                // The stale pages' columns alone (the image is memory's
                // elsewhere: written back first, above): the fog's own
                // texture view, a 1024-wide one, came back whole for a few
                // columns of drawing ~110 times a splitscreen frame.
                u32 c0 = 0, c1 = o.width;
                ColumnsOf(o, o.stale_pages, o.width, &c0, &c1);
                b.renderer->TargetRowsFromMemory(o.fbp, o.fbw, o.psm, o.width, o.height, r0, r1 - r0, c0, c1);
            }
        }
        b.renderer->ReloadKeepsColour(false);
        o.stale_row0 = 0;
        o.stale_row1 = ~0u;
        o.stale_pages.reset();
        ++o.reloads[o.why];
        o.stale = o.stale_beyond = false;
    }
    return o;
}

/* The pages of `o` under its pixels [x0, x1) x [y0, y1) (64x32 a page, 64x64
   16-bit). */
Pages PagesOf(const Owned& o, u32 x0, u32 x1, u32 y0, u32 y1) {
    Pages pages;
    const u32 shift = Is16(o.psm) ? 6 : 5, fbw = std::max(1u, o.fbw);       // a page's rows: 64 or 32
    x1 = std::min(x1, fbw * 64);
    x0 = std::min(x0, x1 ? x1 - 1 : 0);
    x1 = std::max(x1, x0 + 1);
    y1 = std::max(y1, y0 + 1);
    for (u32 py = y0 >> shift; py <= (y1 - 1) >> shift; ++py)
        for (u32 px = x0 / 64; px <= (x1 - 1) / 64; ++px) {
            const u32 page = o.begin / 32 + py * fbw + px;
            if (page < 512) pages.set(page);
        }
    return pages;
}

/* After the GPU drew into `o`, pixels [x0, x1) x [y0, y1): memory and the
   other images over those blocks are behind. */
void Drew(Bridge& b, Owned& o, u32 x0, u32 x1, u32 y1, u32 y0) {
    const u32 shift = Is16(o.psm) ? 6 : 5, fbw = std::max(1u, o.fbw), row_blocks = fbw * 32;    // a page's rows: 64 or 32
    y1 = std::min(std::max(y1, y0 + 1), o.height);
    y0 = std::min(y0, y1 - 1);
    // Already newer than memory over these pages: the others over them were
    // made stale then (any reloaded since wrote this one back first).
    const u32 cx1 = std::min(x1, fbw * 64);
    const u32 cx0 = std::min(x0, cx1 ? cx1 - 1 : 0);
    const u32 r[4] = {cx0 / 64, (std::max(cx1, cx0 + 1) - 1) / 64, y0 >> shift, (y1 - 1) >> shift};
    const bool in_rect = o.rect_dirty && r[0] >= o.rect[0] && r[1] <= o.rect[1] && r[2] >= o.rect[2] && r[3] <= o.rect[3];
    // Inside the rectangle the last draw outside it marked (most primitives):
    // newer than memory there already, its blocks and pages dirty, the rows
    // it reaches drawn - only the pixels drawn so far and the serial move
    // (as below, the rest unchanged; a write-back clears the rectangle).
    // Memory's first pages it reaches (Owned::low_page_serial), by the page rectangle.
    const auto low_pages = [&](u64 serial) {
        const u32 base = o.begin / 32;
        if (base >= Owned::kLowPages) return;
        for (u32 py = r[2]; py <= r[3]; ++py) {
            const u32 row = base + py * fbw;
            if (row >= Owned::kLowPages) break;
            for (u32 px = r[0]; px <= r[1] && row + px < Owned::kLowPages; ++px) o.low_page_serial[row + px] = serial;
        }
    };
    if (in_rect) {
        o.x1 = std::max(o.x1, std::min(x1, o.width));
        o.y1 = std::max(o.y1, y1);
        o.drawn_serial = ++b.serial;
        low_pages(o.drawn_serial);
        return;
    }
    const u32 db = o.begin + r[2] * row_blocks;
    const u32 de = o.begin + (r[3] + 1) * row_blocks;
    const Pages pages = PagesOf(o, x0, x1, y0, y1);
    const bool inside = o.gpu_newer && db >= o.dirty_begin && de <= o.dirty_end && (pages & ~o.dirty_pages).none();
    o.gpu_newer = true;
    o.x1 = std::max(o.x1, std::min(x1, o.width));
    o.y1 = std::max(o.y1, y1);
    o.drawn_end = std::max(o.drawn_end, Blocks(o.fbp, o.fbw, o.psm, o.y1).second);
    o.end = std::max(o.end, o.drawn_end);
    o.dirty_begin = std::min(o.dirty_begin, db);
    o.dirty_end = std::max(o.dirty_end, de);
    o.dirty_pages |= pages;
    std::memcpy(o.rect, r, sizeof r);
    o.rect_dirty = true;
    o.drawn_serial = ++b.serial;    // textures over it decoded before this are out of date
    low_pages(o.drawn_serial);
    if (inside) return;
    Mutate(kMutDrewOutside);
    ++b.newer_epoch;
    for (auto& [key, other] : b.owned) {
        if (&other == &o || de <= other.begin || other.full_end <= db) continue;
        if (db < other.end) {
            MarkStale(other, 2, db, de, &pages, Is16(o.psm), &o);
        } else {
            other.stale_beyond = true;
        }
    }
}

/* Whether Drew(b, o, x0, x1, y1, y0) would take its quick way: the pages inside the rectangle the last draw outside
   it marked - then it changes only what was drawn so far and the serials, nothing another image or the fast path
   looks at (no stale marks, no mutation), and is the same done later for a union of such rectangles (Run). */
bool DrewInRect(const Owned& o, u32 x0, u32 x1, u32 y1, u32 y0) {
    if (!o.rect_dirty) return false;
    const u32 shift = Is16(o.psm) ? 6 : 5, fbw = std::max(1u, o.fbw);
    y1 = std::min(std::max(y1, y0 + 1), o.height);
    y0 = std::min(y0, y1 - 1);
    const u32 cx1 = std::min(x1, fbw * 64);
    const u32 cx0 = std::min(x0, cx1 ? cx1 - 1 : 0);
    const u32 r[4] = {cx0 / 64, (std::max(cx1, cx0 + 1) - 1) / 64, y0 >> shift, (y1 - 1) >> shift};
    return r[0] >= o.rect[0] && r[1] <= o.rect[1] && r[2] >= o.rect[2] && r[3] <= o.rect[3];
}

/* Whether Drew(b, o, x0, x1, y1, y0) would be quiet: inside the marked rectangle (DrewInRect), or outside it but over
   blocks and pages already dirty - Drew's `inside`, which moves the rectangle and the extents and marks nothing stale,
   no mutation either (P1's counts on f920bfc: 10.8 M of the fast path's primitives fell outside the rectangle, and
   each such ended the run kept back). A union of quiet ones is quiet too (inside the same dirty blocks and pages). */
bool DrewQuiet(const Owned& o, u32 x0, u32 x1, u32 y1, u32 y0) {
    if (DrewInRect(o, x0, x1, y1, y0)) return true;
    if (!o.gpu_newer) return false;
    const u32 shift = Is16(o.psm) ? 6 : 5, fbw = std::max(1u, o.fbw), row_blocks = fbw * 32;
    y1 = std::min(std::max(y1, y0 + 1), o.height);
    y0 = std::min(y0, y1 - 1);
    const u32 db = o.begin + (y0 >> shift) * row_blocks;
    const u32 de = o.begin + (((y1 - 1) >> shift) + 1) * row_blocks;
    return db >= o.dirty_begin && de <= o.dirty_end && (PagesOf(o, x0, x1, y0, y1) & ~o.dirty_pages).none();
}

/* PS2HOST_GPU_RUNS=1 (step 1 of gow2 docs/gs_bulk_vertices_design_2026-12-02.md; the maintainer's OK 2026-12-02):
   the fast path's primitives of one state, each drawn right after the one before and each inside its images'
   marked rectangles (DrewInRect), kept back - their vertices copied - and handed over as one DrawTrianglesRun, the
   images' Drew once for their union. Handed over (FlushRun) before anything else reaches the renderer or the
   images: every other way through OnDrawOne, the GS's hooks into the bridge, and Gs::on_flush (SIGNAL / FINISH /
   LABEL, privileged writes, a frame's end, the GS ring going empty). Only with the GS on its own thread.
   Default ON since 2026-12-03 (God of War II night series: 63/63 exact, no variant loses, 1080p +18 %;
   ZOE 168/168); PS2HOST_GPU_RUNS=0 turns it off. */
struct PendingRun {
    bool active = false;
    const void* key = nullptr;                      // the fast path's state it is of
    bool gouraud = false;                           // ...its gouraud then
    Owned* target = nullptr;
    Owned* depth = nullptr;
    u32 x0 = 0, x1 = 0, y0 = 0, y1 = 0;
    // (Its primitives go straight into the renderer's run - RunBegin / RunAdd / RunEnd: copied once.)
};
PendingRun g_run;
bool RunsOn() {
    static const bool on = [] {
        const char* e = std::getenv("PS2HOST_GPU_RUNS");
        return !(e && *e == '0');
    }();
    return on;
}
// PS2HOST_GPU_RUNS's counts (GpuShadowSummary): primitives kept in runs, runs handed over, and the fast path's
// primitives not kept: 0 a target sampled, 1 outside the marked rectangles, 2 not right after the last draw.
u64 g_run_kept = 0, g_run_flushes = 0, g_run_refused[3] = {};
// Why runs were handed over: 0-3 Gs::on_flush's (SIGNAL/FINISH/LABEL, privileged, frame, the GS ring's end), 4 the
// next primitive of another state or image, 5 OnDrawOne's other ways (a miss, a shuffle, one not kept), 6 the
// bridge's GS hooks (memory, writes, CLUT, transfer patch), 7 the display wait.
enum RunWhy { kRunNewState = 4, kRunOtherWay = 5, kRunHook = 6, kRunPresent = 7, kRunWhys = 8 };
u64 g_run_why[kRunWhys] = {};

void LeanOff();                                     // (the lean fast path ends with its run: Lean)
/* What last left the lean way off (counted per GS batch draw that found it off, PS2HOST_GS_STATS=3): 0-7 FlushRun's
   why (RunWhy, Gs::on_flush's), 8 an AA1 triangle's inside and edge points, 9 a kept draw of generation 0 (or a
   shuffle sprite, a texture dump). And AA1 triangles and their edge points drawn (OnDrawTimed). */
int g_lean_off_cause = 0;
u64 g_aa1_triangles = 0, g_aa1_points = 0;
void FlushRun(Bridge& b, int why) {
    if (!g_run.active) return;
    g_run.active = false;
    LeanOff();
    g_lean_off_cause = why;
    ++g_run_flushes;
    ++g_run_why[why];
    b.renderer->RunEnd();
    if (g_run.target) Drew(b, *g_run.target, g_run.x0, g_run.x1, g_run.y1, g_run.y0);
    if (g_run.depth) Drew(b, *g_run.depth, g_run.x0, g_run.x1, g_run.y1, g_run.y0);
}

/* The pages of target `o` a primitive sampling it as a TW x TH texture can
   read, by its texture coordinates (a texel more each side, for bilinear
   filtering); false where that is not known - the region modes, a texture
   wider than the buffer, a vertex with Q not above 0. Perspective-correct
   coordinates inside a triangle are weighted means of its vertices' S/Q and
   T/Q (weights the barycentrics times Q, all positive), so they lie between
   the vertices' least and greatest. */
bool SampledPages(const Owned& o, u64 clamp, u32 tw, u32 th, const ps2gpu::GsVertex* v, std::size_t n, Pages* out) {
    const u32 wms = u32(clamp & 3), wmt = u32(clamp >> 2 & 3);
    if (wms > 1 || wmt > 1 || tw > std::max(1u, o.fbw) * 64 || !n) return false;
    float s0 = 0, s1 = 0, t0 = 0, t1 = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!(v[i].q > 0)) return false;
        const float s = v[i].s / v[i].q, t = v[i].t / v[i].q;
        if (!std::isfinite(s) || !std::isfinite(t)) return false;
        if (i == 0 || s < s0) s0 = s;
        if (i == 0 || s > s1) s1 = s;
        if (i == 0 || t < t0) t0 = t;
        if (i == 0 || t > t1) t1 = t;
    }
    // Texels [lo, hi) of `size`: the whole span where REPEAT would wrap.
    const auto span = [](float c0, float c1, u32 size, u32 mode, u32* lo, u32* hi) {
        const float a = std::floor(c0 * float(size)) - 1, b = std::ceil(c1 * float(size)) + 1;
        if (mode == 0 && (a < 0 || b > float(size))) {
            *lo = 0;
            *hi = size;
            return;
        }
        *lo = u32(std::clamp(a, 0.0f, float(size - 1)));
        *hi = u32(std::clamp(b, float(*lo + 1), float(size)));
    };
    u32 x0, x1, y0, y1;
    span(s0, s1, tw, wms, &x0, &x1);
    span(t0, t1, th, wmt, &y0, &y1);
    *out = PagesOf(o, x0, x1, y0, y1);
    return true;
}

/* Target `o` about to be sampled as a texture, over `pages`: brought up to
   date (Use) only if what it lacks lies there - changed under it since it
   was loaded, or drawn by another image the GPU has not written back. */
void Sample(Bridge& b, Owned& o, const Pages& pages) {
    bool needed = o.stale && (o.stale_pages & pages).any();
    for (auto it = b.owned.begin(); !needed && it != b.owned.end(); ++it)
        needed = &it->second != &o && it->second.gpu_newer && (it->second.dirty_pages & pages).any();
    if (needed) {
        g_sampling = true;
        Use(b, o.fbp, o.fbw, o.psm, false, o.width, o.height, 1);   // sampling grows nothing
        g_sampling = false;
    }
}

/* A 64-bit hash of `size` bytes (a multiple of 8). Four independent lanes,
   folded at the end: one chain of multiplies waits on each before it, and
   textures are hashed hundreds of thousands of times a run (only compared
   within a run, so the values themselves are free to change). */
u64 Hash(const unsigned char* data, std::size_t size) {
    // XXH3 (as texture_pack.cpp has it): a re-uploaded texture's blocks are
    // hashed each time it is used again (Burnout 3 sends its textures every
    // picture) - several times as fast as the four-lane hash it replaced.
    return XXH3_64bits(data, size);
}

bool GpuHolds(const Bridge& b, u32 begin, u32 end);

bool Palettized(u32 psm) {
    return psm == gs::PSMT8 || psm == gs::PSMT4 || psm == gs::PSMT8H || psm == gs::PSMT4HL || psm == gs::PSMT4HH;
}

/* The CLUT rows a palettized texture reads: all 16 for 8-bit, CSA's for 4-bit. */
u32 ClutRowsOf(u32 psm, u32 csa) {
    if (!Palettized(psm)) return 0;
    return (psm == gs::PSMT8 || psm == gs::PSMT8H) ? 0xFFFFu : 1u << (csa % 16);
}

/* The CLUT rows a palettized texture reads, as a hash: their entries where
   the GS model holds them, their generation where only the GPU does. */
u64 ClutHash(const Bridge& b, u32 psm, u32 csa) {
    const u32 rows = ClutRowsOf(psm, csa);
    if (!rows) return 0;
    // Hashed once a change of the CLUT: hundreds of thousands of palettized draws a frame.
    static u64 changes = ~0ull, row_hash[16];
    if (gs::TheGs().clut_changes() != changes) {
        changes = gs::TheGs().clut_changes();
        const auto& clut = gs::TheGs().Clut();
        for (u32 r = 0; r < 16; ++r) {
            u64 hash = 1469598103934665603ull;
            for (u32 i = 0; i < 16; ++i) hash = (hash ^ clut[r * 16 + i]) * 1099511628211ull;
            row_hash[r] = hash;
        }
    }
    u64 hash = 0x9E3779B97F4A7C15ull;
    for (u32 r = 0; r < 16; ++r) {
        if (!(rows >> r & 1)) continue;
        const u64 row = (b.clut_cpu >> r & 1) ? row_hash[r] : ~(b.clut_generation[r] * 0xC2B2AE3D27D4EB4Full);
        hash = (hash ^ row ^ r) * 0xFF51AFD7ED558CCDull;
    }
    return hash;
}

/* A CLUT load (on_clut_load): from the GPU's copy of local memory when the
   GPU holds its blocks newer - the race's crash and glow scenes load CLUTs
   from images just drawn, and bringing those back waited ~8 ms each - else
   left to the GS model. */
bool LoadClut(Bridge& b, u64 tex0, u64 texa) {
    Mutate(kMutLoadClut);
    ++g_clut_mutations;
    const u32 psm = Bits(tex0, 20, 6), cbp = Bits(tex0, 37, 14), cpsm = Bits(tex0, 51, 4);
    // CSM2 (bit 55) loads from TEXCLUT's row, at entry 0 whatever CSA: the GS
    // model's load does it (the GPU's knows CSM1 only).
    const bool csm2 = Bits(tex0, 55, 1);
    const u32 csa = csm2 ? 0 : Bits(tex0, 56, 5);
    const u32 rows = ClutRowsOf(psm, csa);
    // PS2HOST_GPU_CPU_CLUT=1 (diagnosis): every load by the GS model, the GPU's blocks brought back first (the
    // model's on_memory) - no CLUT only the GPU holds (God of War II's brown HUD / magenta soldiers, 2026-11-26).
    // =8 / =4: only the 8-bit / only the 4-bit loads so (halving what is suspect).
    static const char* const cpu_clut_value = std::getenv("PS2HOST_GPU_CPU_CLUT");
    // (=0 or empty: off, as unset - a port's default can be overridden by the environment.)
    static const int cpu_clut = !cpu_clut_value || !cpu_clut_value[0] || cpu_clut_value[0] == '0' ? 0
                              : cpu_clut_value[0] == '8' ? 8 : cpu_clut_value[0] == '4' ? 4 : 1;
    const bool eight_bit = psm == gs::PSMT8 || psm == gs::PSMT8H;
    const bool forced = cpu_clut == 1 || (cpu_clut == 8 && eight_bit) || (cpu_clut == 4 && !eight_bit);
    // Only the blocks the load reads (Gs::ClutSourceBlocks; PS2HOST_GPU_CLUT_ALL_BLOCKS=1: all 8, as before).
    static const bool all_blocks = std::getenv("PS2HOST_GPU_CLUT_ALL_BLOCKS") != nullptr;
    const u32 source_end = cbp + (all_blocks ? 8u : gs::Gs::ClutSourceBlocks(tex0));
    const bool cpu_way = csm2 || forced || !GpuHolds(b, cbp, source_end);
    // A load whose blocks are the CPU's beside blocks the GPU holds newer (God of War II's glow CLUT at 3100: 0-3
    // the EE's transfer, 4-7 target 188's, every picture): the CPU's, nothing brought back - and the GPU's
    // recording ended here. Without the end the HUD turned brown and the soldiers magenta: some state a recording
    // keeps goes wrong across such a load (P1's R1-R5, 2026-11-26: a full wait or a recording's end makes it
    // right, a drain of the renderer thread or no renderer thread does not; which state is still open). Its cost:
    // a submission a picture, where bringing blocks 4-7 back was a wait for the GPU, 5.6 ms a picture.
    // PS2HOST_GPU_CLUT_NO_KICK=1 (diagnosis, 2026-11-27): the blocks as above, no recording's end - whether the end
    // is still needed now the renamed textures are fixed (3104ec5: the magenta soldiers were those).
    // =flush (diagnosis, 2026-11-27): only the renderer's pending batches recorded there (Flush), the recording not
    // handed over - NO_KICK alone turned the HUD brown again: is it the batches' order, or the submission's end?
    static const char* const no_kick_value = std::getenv("PS2HOST_GPU_CLUT_NO_KICK");
    static const bool no_kick = no_kick_value != nullptr, flush_only = no_kick && std::strcmp(no_kick_value, "flush") == 0;
    if (cpu_way && !csm2 && !all_blocks && GpuHolds(b, cbp, cbp + 8)) {
        if (flush_only) b.renderer->Flush();
        else if (!no_kick) b.renderer->Kick();
    }
    // PS2HOST_GPU_CLUT_DRAIN=1 (diagnosis, 2026-11-26): a load over blocks the GPU holds newer waits for all the GPU
    // has queued first - nothing read into the CPU's copy, nothing else changed. With PS2HOST_GPU_CLUT_SOURCE_ONLY
    // (God of War II's HUD brown without the wait): clean = the wait's timing hides it; brown = the CPU's copy of
    // the blocks the load does not read is what mattered.
    // =2: only the renderer thread's queue played to here (HasTarget: a drain, a map lookup) - no GPU wait. Clean
    // with 2 = the GS thread and the renderer thread race; brown with 2, clean with 1 = the GPU's own timing.
    static const char* const clut_drain = std::getenv("PS2HOST_GPU_CLUT_DRAIN");
    if (clut_drain && clut_drain[0] && GpuHolds(b, cbp, cbp + 8)) {
        if (clut_drain[0] == '2') {
            (void)b.renderer->HasTarget(0, 0, 0);
        } else if (clut_drain[0] == '3') {
            // =3: the recording handed to the GPU here (Kick: a submission's boundary), nothing waited for - R3 and
            // R4 (no renderer thread) brown, deterministic: the extra boundary of =1's wait, or its waiting?
            b.renderer->Kick();
        } else {
            static std::vector<u8> scratch(256);
            b.renderer->MemoryRead(0, 1, scratch.data());   // (a read-back's wait, its block 0 thrown away)
        }
    }
    // PS2HOST_GPU_CLUT_LOG=<from frame> (diagnosis): a load's way and what lies over its blocks, 400 lines
    // (PS2HOST_GPU_CLUT_LOG_MAX: more, for [clutuse] too - the brown HUD's onset varies by run).
    static const char* const clut_log = std::getenv("PS2HOST_GPU_CLUT_LOG");
    static const unsigned long long clut_log_from = clut_log ? std::strtoull(clut_log, nullptr, 10) : 0;
    static const int clut_log_max = std::getenv("PS2HOST_GPU_CLUT_LOG_MAX")
                                    ? std::atoi(std::getenv("PS2HOST_GPU_CLUT_LOG_MAX")) : 400;
    static int clut_log_lines = 0;
    // The GPU-way loads, and model-way loads while rows are the GPU's only (the way back) - GoW II makes ~130
    // model-way loads a picture, 400 lines gone in three (P1, 2026-11-26).
    if (clut_log && b.frame >= clut_log_from && clut_log_lines < clut_log_max &&
        (!cpu_way || (b.clut_gpu & ~b.clut_cpu))) {
        ++clut_log_lines;
        std::string over;
        for (const auto& [key, o] : b.owned)
            if (o.begin < cbp + 8 && cbp < o.full_end) {
                char one[96];
                std::snprintf(one, sizeof one, " [%s %X/%u/%02X %s dirty %X-%X]", o.depth ? "Z" : "C",
                              unsigned(o.fbp), unsigned(o.fbw), unsigned(o.psm), o.gpu_newer ? "gpu-newer" : "",
                              unsigned(o.dirty_begin), unsigned(o.dirty_end));
                over += one;
            }
        std::string states;
        for (u32 i = 0; i < 8; ++i) {
            const u8 st = b.blocks[(cbp + i) & 0x3FFF];
            states += st == Bridge::kCpuNewer ? 'C' : st == Bridge::kGpuNewer ? 'G' : '.';
        }
        std::fprintf(stderr, "[clutload] frame %llu prim %llu: psm %02X cbp %X cpsm %02X csa %u cld %u texa %llX -> "
                     "%s; rows %04X model %04X gpu %04X; blocks %s%s\n",
                     (unsigned long long)b.frame, (unsigned long long)gs::TheGs().primitives(), unsigned(psm),
                     unsigned(cbp), unsigned(cpsm), unsigned(csa), unsigned(Bits(tex0, 61, 3)),
                     (unsigned long long)texa, cpu_way ? "CPU" : "GPU", unsigned(rows), unsigned(b.clut_cpu),
                     unsigned(b.clut_gpu), states.c_str(), over.c_str());
    }
    if (cpu_way) {
        b.clut_cpu |= rows;
        b.clut_gpu &= ~rows;
        return false;
    }
    Timed timed(Section::GpuSync);
    const TimelineStep step("sync: a CLUT load");
    // A transfer's pending patch first (as Sync does): the load reads the GPU's memory copy, which has the
    // transfer's bytes over blocks the GPU drew only once patched. Without it a CLUT loaded the GPU way missed them
    // (God of War II under --gpu: brown HUD box, magenta soldiers; right with every load the GS model's, 2026-11-26).
    if (!b.patch.blocks.empty()) {
        static int told = 0;
        if (told < 20) {
            ++told;
            std::fprintf(stderr, "[gpu] a CLUT load (cbp %X) with a transfer's patch pending (%zu blocks): applied "
                         "first (frame %llu)\n", unsigned(cbp), b.patch.blocks.size(),
                         (unsigned long long)b.frame);
        }
        ApplyPatch(b);
    }
    for (auto& [key, o] : b.owned)
        if (o.gpu_newer && o.dirty_begin < cbp + 8 && cbp < o.dirty_end) WriteBack(b, o);
    Coherent(b, cbp, cbp + 8, true);
    ps2gpu::GsClutLoad load;
    load.cbp = cbp;
    load.cpsm = cpsm;
    load.csa = csa;
    load.eight = psm == gs::PSMT8 || psm == gs::PSMT8H;
    load.texa_lo = u32(texa & 0x80FF);
    load.ta1 = Bits(texa, 32, 8);
    b.renderer->ClutFromMemory(load);
    // PS2HOST_GPU_CLUT_CHECK=1 (diagnosis, 2026-11-26): the CLUT the GPU loaded, read back, against the entries
    // the GS model's load makes of the same blocks of the GPU's memory copy (read back too; nothing else changes).
    // Mismatches logged, 60 at most. God of War II's brown HUD / magenta soldiers go away with no GPU-way loads
    // (PS2HOST_GPU_CPU_CLUT): a wrong load here, or a right one used wrongly after.
    static const bool clut_check = std::getenv("PS2HOST_GPU_CLUT_CHECK") != nullptr;
    if (clut_check && (cpsm == gs::PSMCT32 || cpsm == gs::PSMCT24 || cpsm == gs::PSMCT16 || cpsm == gs::PSMCT16S ||
                       cpsm == 0)) {
        static gs::Memory scratch;
        static u64 checks = 0, bad = 0;
        static int lines = 0;
        ++checks;
        for (u32 i = 0; i < 8; ++i) {
            const u32 block = (cbp + i) & 0x3FFF;
            b.renderer->MemoryRead(block, block + 1, scratch.data() + std::size_t(block) * 256);
        }
        u32 gpu[256];
        if (b.renderer->ReadClut(gpu)) {
            const bool eight = load.eight;
            const u32 count = eight ? 256 : 16;
            const u32 read_psm = cpsm == 0 ? u32(gs::PSMCT32) : cpsm;
            u32 first = ~0u, wrong = 0, want_first = 0, got_first = 0;
            for (u32 i = 0; i < count; ++i) {
                u32 x, y;
                if (eight) {
                    const u32 p = (i & 0xE7) | ((i & 0x08) << 1) | ((i & 0x10) >> 1);
                    x = p % 16, y = p / 16;
                } else {
                    x = i % 8, y = i / 8;
                }
                const u32 raw = scratch.Read(cbp, 1, x, y, read_psm);
                u32 want;
                if (read_psm == gs::PSMCT32) {
                    want = raw;
                } else if (read_psm == gs::PSMCT24) {
                    const u32 rgb = raw & 0xFFFFFF;
                    want = rgb | ((Bits(texa, 15, 1) && !rgb) ? 0 : Bits(texa, 0, 8)) << 24;
                } else {
                    const u32 r = (raw & 31) << 3, g = ((raw >> 5) & 31) << 3, bl = ((raw >> 10) & 31) << 3;
                    const u32 a = (raw & 0x8000) ? Bits(texa, 32, 8)
                                                 : ((Bits(texa, 15, 1) && !(raw & 0x7FFF)) ? 0 : Bits(texa, 0, 8));
                    want = r | g << 8 | bl << 16 | a << 24;
                }
                const u32 slot = eight ? i : (csa * 16 + i) % 256;
                if (gpu[slot] != want) {
                    if (first == ~0u) first = slot, want_first = want, got_first = gpu[slot];
                    ++wrong;
                }
            }
            if (wrong) {
                ++bad;
                if (lines < 60) {
                    ++lines;
                    std::fprintf(stderr, "[clutcheck] frame %llu prim %llu: cbp %X cpsm %02X csa %u %s: %u of %u "
                                 "entries wrong, first [%u] GPU %08X want %08X (check %llu, bad %llu)\n",
                                 (unsigned long long)b.frame, (unsigned long long)gs::TheGs().primitives(),
                                 unsigned(cbp), unsigned(cpsm), unsigned(csa), eight ? "8-bit" : "4-bit",
                                 unsigned(wrong), unsigned(count), unsigned(first), unsigned(got_first),
                                 unsigned(want_first), (unsigned long long)checks, (unsigned long long)bad);
                }
            }
            if ((checks & 0xFFF) == 0)
                std::fprintf(stderr, "[clutcheck] %llu GPU-way loads checked, %llu wrong (frame %llu)\n",
                             (unsigned long long)checks, (unsigned long long)bad, (unsigned long long)b.frame);
        }
    }
    // PS2HOST_GPU_CLUT_BOTH=1 (diagnosis): the GS model loads it too (its way, on_memory first) and the rows count
    // as both's - the bookkeeping of a model-way load, the GPU's CLUT the GPU-way load's (no ClutRows upload over
    // it): brown with it = what the GPU loaded or when; clean = the bookkeeping after a GPU-way load (2026-11-26).
    static const bool clut_both = std::getenv("PS2HOST_GPU_CLUT_BOTH") != nullptr;
    // PS2HOST_GPU_CLUT_SYNC=1 (diagnosis): a GPU-way load as ever, but its blocks then brought back to the CPU as
    // the model's load would (Sync): CLUT_BOTH clean, a GPU-way load brown - the blocks' states and the CPU's copy,
    // or the model's CLUT state (id, changes, made CLUTs)?
    static const bool clut_sync = std::getenv("PS2HOST_GPU_CLUT_SYNC") != nullptr;
    if (clut_sync && !clut_both) Sync(b, cbp, cbp + 8, false);
    if (clut_both) {
        b.clut_gpu |= rows;
        b.clut_cpu |= rows;
        ++b.gpu_clut_loads;
        return false;
    }
    b.clut_gpu |= rows;
    b.clut_cpu &= ~rows;
    for (u32 r = 0; r < 16; ++r)
        if (rows >> r & 1) ++b.clut_generation[r];
    ++b.gpu_clut_loads;
    return true;
}

/* The renderer's key for the texture the current primitive samples, decoded if
   need be (--gpu). */
/* Whether the GPU holds blocks [begin, end) newer than the CPU: an image drawn
   over them and not yet swizzled into GPU memory, or GPU memory newer. */
bool GpuHolds(const Bridge& b, u32 begin, u32 end) {
    for (const auto& [key, o] : b.owned)
        if (o.gpu_newer && o.dirty_begin < end && begin < o.dirty_end) return true;
    end = std::min(end, 16384u);
    for (u32 i = begin; i < end; ++i)
        if (b.blocks[i] == Bridge::kGpuNewer) return true;
    return false;
}

/* The renderer's key for the texture the current primitive samples, decoded if
   need be: by the CPU from its copy of local memory, or - when the GPU holds
   the texture's blocks newer (the race reads its own targets' alpha as
   PSMT8H textures, its depth buffer as PSMZ16) - by the GPU from its own,
   rather than wait for them to come back. */
void WriteBmp(const std::string& path, const std::vector<u32>& rgba, u32 stride, u32 w, u32 h, bool alpha = false);

// A texture pack's replacement for the texture, uploaded in its place if its
// file has been read (texture_pack::Find); false if not (yet).
bool Replace(Bridge& b, Cached& t) {
    bool pending = false;
    const std::shared_ptr<const texture_pack::Image> image = texture_pack::Find(t.pack_name, &pending);
    t.pack_pending = pending;
    if (!image) return false;
    // One image on the GPU for every texture it replaces.
    if (!b.renderer->HasReplacement(image->id) &&
        !b.renderer->UploadReplacement(image->id, image->format, image->width, image->height, image->levels,
                                       image->data.data(), image->data.size()))
        return false;
    Mutate(kMutReplacement);
    b.renderer->UseReplacement(t.renderer_key, image->id);
    t.replaced = true;
    t.replacement = image->id;
    t.decoded_serial = b.serial;
    ++b.replacements;
    return true;
}

/* The blocks a w x h texture at (tbp, tbw, psm) really reads, block by block through the GS's own
   addressing (gs::Memory::Address, which wraps at the end of memory as the GS does): `end` one past
   the highest block at or above tbp, `wrap_end` one past the highest block below it - where its addresses
   ran past the end of local memory and wrapped (0: none). Exact, not whole pages: ZOE's background 3E10
   (PSMT4 512x448, 16 blocks into a page) fills only the top half of its last row of pages - blocks 0-15 of
   each, so it ends at 0x3FFF - while counting whole pages had it wrap into the frame buffer at block 0 and
   be read back and decoded again every frame (gameplay CPU 83 -> 144 %, 2026-11-12). Remembered: a texture
   is made once per key, but keys (they include the CLUT) come and go. */
void TextureBlocks(u32 tbp, u32 tbw, u32 psm, u32 w, u32 h, u32* end, u32* wrap_end) {
    static std::unordered_map<u64, std::pair<u32, u32>> known;
    const u64 key = u64(tbp) | u64(tbw) << 14 | u64(psm) << 20 | u64(w) << 26 | u64(h) << 38;
    auto found = known.find(key);
    if (found == known.end()) {
        u32 bw, bh;     // a block, in pixels
        switch (psm) {
            case gs::PSMT4: bw = 32; bh = 16; break;
            case gs::PSMT8: bw = 16; bh = 16; break;
            case gs::PSMCT16: case gs::PSMCT16S: case gs::PSMZ16: case gs::PSMZ16S: bw = 16; bh = 8; break;
            default: bw = 8; bh = 8; break;
        }
        u32 high = tbp, wrapped = 0;
        for (u32 y = 0; y < h; y += bh)
            for (u32 x = 0; x < w; x += bw) {
                u32 nibble = 0;
                const u32 block = gs::Memory::Address(tbp, tbw, x, y, psm, &nibble) / 256;
                if (block >= tbp) high = std::max(high, block);
                else wrapped = std::max(wrapped, block + 1);
            }
        if (known.size() > 65536) known.clear();
        found = known.emplace(key, std::make_pair(high + 1, wrapped)).first;
    }
    *end = found->second.first;
    *wrap_end = found->second.second;
}

/* How far a primitive samples its texture: texels [0, *x1) x [0, *y1) hold all it reads, from its
   vertices' S/Q, T/Q and the wrap modes (CLAMP), as SampledPages works it out for a target. A texel of
   margin only where it is filtered (`filtered`: TEX1's MMAG or MMIN linear - point sampling reads the texel
   alone); REPEAT past an edge reads the whole axis (both ends). False when it cannot be known
   (REGION_REPEAT, no vertices, a vertex behind the eye). Taking "REPEAT from 0" for unknown - the margin
   reached -1 - had ZOE's 512x512 sprites at 0x3E90 / 0x3F81 decoded ~150 times a frame (2026-11-13). */
bool SampledTexels(u64 clamp, u64 tex1, u32 tw, u32 th, const ps2gpu::GsVertex* v, std::size_t n, u32* x1, u32* y1) {
    // REGION_REPEAT on both axes: every texel read, its filter's neighbours too, is (c & MSK) | FIX - inside
    // [0, (MSK | FIX) + 1) whatever the vertices say (ZOE's explosion sprites at 0x3FDC / 0x3FA6, 512x512 with
    // a 64x8 region, Q 0 in the trace: taken as the whole texture, past the end of memory into the frame
    // buffer, and decoded again ~500 times a picture).
    const u32 wms = u32(clamp & 3), wmt = u32(clamp >> 2 & 3);
    const auto region = [](u32 msk, u32 fix, u32 size) { return std::min(size, (msk | fix) + 1); };
    if (wms == 3 && wmt == 3) {
        *x1 = region(u32(Bits(clamp, 4, 10)), u32(Bits(clamp, 14, 10)), tw);
        *y1 = region(u32(Bits(clamp, 24, 10)), u32(Bits(clamp, 34, 10)), th);
        return true;
    }
    if (!v || !n) return false;
    const u32 mmin = Bits(tex1, 6, 3);
    const bool filtered = Bits(tex1, 5, 1) != 0 || mmin == 1 || mmin == 4 || mmin == 5;
    const float margin = filtered ? 1.0f : 0.0f;
    float s1 = 0, t1 = 0, s0 = 0, t0 = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!(v[i].q > 0)) return false;
        const float s = v[i].s / v[i].q, t = v[i].t / v[i].q;
        if (!std::isfinite(s) || !std::isfinite(t)) return false;
        if (i == 0 || s < s0) s0 = s;
        if (i == 0 || s > s1) s1 = s;
        if (i == 0 || t < t0) t0 = t;
        if (i == 0 || t > t1) t1 = t;
    }
    // One past the furthest texel read along an axis of `size` (a texel of filtering to spare), or false.
    const auto far = [margin](float c0, float c1, u32 size, u32 mode, u32 region_max, u32* hi) {
        // Below: the filter's neighbour only. Above: a texel more either way (a texel exactly on the edge).
        const float a = std::floor(c0 * float(size)) - margin, b = std::ceil(c1 * float(size)) + 1;
        switch (mode) {
            case 0: {   // REPEAT: inside the texture, or it wraps over all of it - the whole axis
                // PS2HOST_GPU_EDGE_NO_WRAP=1 (experiment, inexact): the filter's texel across an edge (the
                // other end of the axis, at a texel's weight) left out - ZOE's explosion sprites at
                // 0x3F80/0x3FDC read their last rows past the end of memory, in the frame buffer, that way.
                static const bool edge_no_wrap = std::getenv("PS2HOST_GPU_EDGE_NO_WRAP") != nullptr;
                if (edge_no_wrap && c0 >= 0 && c1 <= 1.0f) {
                    *hi = u32(std::clamp(b, 1.0f, float(size)));
                    return true;
                }
                *hi = (a < 0 || b > float(size)) ? size : u32(std::clamp(b, 1.0f, float(size)));
                return true;
            }
            case 1:     // CLAMP
                *hi = u32(std::clamp(b, 1.0f, float(size)));
                return true;
            case 2:     // REGION_CLAMP: never past MAXU / MAXV
                *hi = std::min(u32(std::clamp(b, 1.0f, float(size))), std::min(size, region_max + 1));
                return true;
            default:    // REGION_REPEAT
                return false;
        }
    };
    if (wms == 3) *x1 = region(u32(Bits(clamp, 4, 10)), u32(Bits(clamp, 14, 10)), tw);
    if (wmt == 3) *y1 = region(u32(Bits(clamp, 24, 10)), u32(Bits(clamp, 34, 10)), th);
    return (wms == 3 || far(s0, s1, tw, wms, u32(Bits(clamp, 14, 10)), x1)) &&
           (wmt == 3 || far(t0, t1, th, wmt, u32(Bits(clamp, 34, 10)), y1));
}

/* The pages of local memory's first 16 (bit p) that texels [x0, x1) x [y0, y1) of a texture lie in where its
   addresses wrap past the end of memory; bit 31: some lie further (or the rectangle is past the texture).
   Cached by the rectangle in blocks. */
u32 RectWrapPages(u32 tbp, u32 tbw, u32 psm, u32 x0, u32 x1, u32 y0, u32 y1) {
    u32 bw, bh;     // a block, in pixels
    switch (psm) {
        case gs::PSMT4: bw = 32; bh = 16; break;
        case gs::PSMT8: bw = 16; bh = 16; break;
        case gs::PSMCT16: case gs::PSMCT16S: case gs::PSMZ16: case gs::PSMZ16S: bw = 16; bh = 8; break;
        default: bw = 8; bh = 8; break;
    }
    if (x0 >= x1 || y0 >= y1) return 0;
    x0 = x0 / bw * bw;
    y0 = y0 / bh * bh;
    static std::unordered_map<u64, u32> known;
    const u64 key = u64(tbp) | u64(tbw) << 14 | u64(psm) << 20 | u64(x0 / bw) << 26 | u64((x1 + bw - 1) / bw) << 33 |
                    u64(y0 / bh) << 40 | u64((y1 + bh - 1) / bh) << 47;
    auto found = known.find(key);
    if (found != known.end()) return found->second;
    u32 mask = 0;
    for (u32 y = y0; y < y1; y += bh)
        for (u32 x = x0; x < x1; x += bw) {
            u32 nibble = 0;
            const u32 block = gs::Memory::Address(tbp, tbw, x % 2048, y % 2048, psm, &nibble) / 256;
            if (block >= tbp) continue;
            if (block / 32 < 16) mask |= 1u << (block / 32);
            else mask |= 1u << 31;
        }
    if (known.size() > 65536) known.clear();
    known.emplace(key, mask);
    return mask;
}

/* Of texels [0, w) x [0, h) of a texture, the bounding rectangle of those lying past the end of memory in
   pages `mask` names (RectWrapPages' bits 0-15), in whole blocks; false when none do. Cached. */
bool WrapPagesRect(u32 tbp, u32 tbw, u32 psm, u32 w, u32 h, u32 mask, u32* x0, u32* y0, u32* x1, u32* y1) {
    u32 bw, bh;     // a block, in pixels (as RectWrapPages)
    switch (psm) {
        case gs::PSMT4: bw = 32; bh = 16; break;
        case gs::PSMT8: bw = 16; bh = 16; break;
        case gs::PSMCT16: case gs::PSMCT16S: case gs::PSMZ16: case gs::PSMZ16S: bw = 16; bh = 8; break;
        default: bw = 8; bh = 8; break;
    }
    mask &= 0xFFFFu;
    if (!mask || !w || !h) return false;
    struct Rect { u32 x0, y0, x1, y1; };
    static std::unordered_map<u64, Rect> known;
    const u64 key = u64(tbp) | u64(tbw) << 14 | u64(psm) << 20 | u64((w + bw - 1) / bw) << 26 |
                    u64((h + bh - 1) / bh) << 34 | u64(mask) << 42;
    Rect r{~0u, ~0u, 0, 0};
    if (auto found = known.find(key); found != known.end()) {
        r = found->second;
    } else {
        for (u32 y = 0; y < h; y += bh)
            for (u32 x = 0; x < w; x += bw) {
                u32 nibble = 0;
                const u32 block = gs::Memory::Address(tbp, tbw, x % 2048, y % 2048, psm, &nibble) / 256;
                if (block >= tbp || block / 32 >= 16 || !(mask >> (block / 32) & 1)) continue;
                r.x0 = std::min(r.x0, x);
                r.y0 = std::min(r.y0, y);
                r.x1 = std::max(r.x1, std::min(x + bw, w));
                r.y1 = std::max(r.y1, std::min(y + bh, h));
            }
        if (known.size() > 65536) known.clear();
        known.emplace(key, r);
    }
    if (r.x0 >= r.x1 || r.y0 >= r.y1) return false;
    *x0 = r.x0;
    *y0 = r.y0;
    *x1 = r.x1;
    *y1 = r.y1;
    return true;
}

/* The pages past the end of memory a primitive's texels lie in (RectWrapPages), from the texels it reads as
   SampledTexels works them out but not from texel 0: along an axis [lo, hi), and - REPEAT crossing an edge
   by the filter's margin alone - the one texel at the other end. False when not known (as SampledTexels). */
bool SampledWrapPages(const gs::Context& c, u32 tw, u32 th, const ps2gpu::GsVertex* v, std::size_t n, u32* pages) {
    const u64 clamp = c.clamp;
    const u32 wms = u32(clamp & 3), wmt = u32(clamp >> 2 & 3);
    if (wms == 3 || wmt == 3 || !v || !n) return false;
    const u32 mmin = Bits(c.tex1, 6, 3);
    const bool filtered = Bits(c.tex1, 5, 1) != 0 || mmin == 1 || mmin == 4 || mmin == 5;
    const float margin = filtered ? 1.0f : 0.0f;
    float s0 = 0, s1 = 0, t0 = 0, t1 = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!(v[i].q > 0)) return false;
        const float s = v[i].s / v[i].q, t = v[i].t / v[i].q;
        if (!std::isfinite(s) || !std::isfinite(t)) return false;
        if (i == 0 || s < s0) s0 = s;
        if (i == 0 || s > s1) s1 = s;
        if (i == 0 || t < t0) t0 = t;
        if (i == 0 || t > t1) t1 = t;
    }
    struct Axis { u32 lo, hi; bool far_edge, near_edge; };
    const auto axis = [margin](float c0, float c1, u32 size, u32 mode, u32 rmin, u32 rmax, Axis* out) {
        const float a = std::floor(c0 * float(size)) - margin, b = std::ceil(c1 * float(size)) + 1;
        *out = {u32(std::clamp(a, 0.0f, float(size - 1))), u32(std::clamp(b, 1.0f, float(size))), false, false};
        if (mode == 2) {
            // REGION_CLAMP: every coordinate clamped into [MIN, MAX] - the region's edge texel read for
            // coordinates past it, which may lie outside [a, b).
            const float lo = float(std::min(rmin, size - 1)), hi = float(std::min(std::max(rmax, rmin), size - 1));
            *out = {u32(std::clamp(a, lo, hi)), u32(std::clamp(b, lo + 1, hi + 1)), false, false};
        }
        if (mode == 0) {
            if (c0 < 0 || c1 > 1.0f) *out = {0, size, false, false};   // coordinates beyond it: the whole axis
            else {
                out->far_edge = a < 0;          // the filter's texel below 0: texel size - 1
                out->near_edge = b > float(size);   // past the end: texel 0
            }
        }
        if (out->lo >= out->hi) out->lo = out->hi - 1;
    };
    Axis s, t;
    axis(s0, s1, tw, wms, u32(Bits(clamp, 4, 10)), u32(Bits(clamp, 14, 10)), &s);
    axis(t0, t1, th, wmt, u32(Bits(clamp, 24, 10)), u32(Bits(clamp, 34, 10)), &t);
    const u32 tbp = Bits(c.tex0, 0, 14), tbw = Bits(c.tex0, 14, 6), psm = Bits(c.tex0, 20, 6);
    // The rectangle, and the edges' texels: columns and rows as ranges.
    const std::pair<u32, u32> xs[3] = {{s.lo, s.hi}, {tw - 1, tw}, {0, 1}};
    const std::pair<u32, u32> ys[3] = {{t.lo, t.hi}, {th - 1, th}, {0, 1}};
    const bool use_x[3] = {true, s.far_edge, s.near_edge}, use_y[3] = {true, t.far_edge, t.near_edge};
    u32 mask = 0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            if (use_x[i] && use_y[j])
                mask |= RectWrapPages(tbp, tbw, psm, xs[i].first, xs[i].second, ys[j].first, ys[j].second);
    *pages = mask;
    return true;
}

/* Tier N's lazy texture decode: the texels [0, *w) x [0, *h) of a TW x TH texture a primitive reads
   (SampledTexels), rounded up to 32 (a block row of most formats; the next primitives of a batch mostly fall
   inside), for a texture of one level; all of it otherwise - mipmaps, an extent not known - and with
   PS2HOST_GPU_WHOLE_DECODE=1 (tier E: every decode the whole texture, as before). False if all of it. */
/* A switch back to tier E's way (PS2HOST_GPU_...=1); none in a build without tier E (PS2HOST_TIER_E=OFF). */
bool TierESwitch(const char* name) {
#if PS2HOST_NO_TIER_E
    (void)name;
    return false;
#else
    return std::getenv(name) != nullptr;
#endif
}

bool DecodeExtent(const gs::Context& c, u32 tw, u32 th, u32 levels, const ps2gpu::GsVertex* v, std::size_t n,
                  u32* w, u32* h) {
    static const bool whole = TierESwitch("PS2HOST_GPU_WHOLE_DECODE");
    *w = tw;
    *h = th;
    if (whole || levels != 1) return false;
    u32 x1 = tw, y1 = th;
    if (!SampledTexels(c.clamp, c.tex1, tw, th, v, n, &x1, &y1)) return false;
    // PS2HOST_GPU_EXTENT_LOG=<tbp hex>: each primitive's coordinates against that texture (diagnosis).
    static const char* const extent_log = std::getenv("PS2HOST_GPU_EXTENT_LOG");
    static int extent_lines = 0;
    if (extent_log && Bits(c.tex0, 0, 14) == u32(std::strtoul(extent_log, nullptr, 16)) && extent_lines < 3000) {
        ++extent_lines;
        float s0 = 1e9f, s1 = -1e9f, t0 = 1e9f, t1 = -1e9f;
        for (std::size_t i = 0; i < n; ++i) {
            s0 = std::min(s0, v[i].s / v[i].q), s1 = std::max(s1, v[i].s / v[i].q);
            t0 = std::min(t0, v[i].t / v[i].q), t1 = std::max(t1, v[i].t / v[i].q);
        }
        std::fprintf(stderr, "[extent] tbp %X %ux%u s %.6f..%.6f t %.6f..%.6f (texels %.3f..%.3f, %.3f..%.3f) "
                     "tex1 %llX clamp %llX -> %u,%u n %zu\n", unsigned(Bits(c.tex0, 0, 14)), unsigned(tw),
                     unsigned(th), s0, s1, t0, t1, s0 * tw, s1 * tw, t0 * th, t1 * th,
                     (unsigned long long)c.tex1, (unsigned long long)c.clamp, unsigned(x1), unsigned(y1), n);
    }
    *w = std::min(tw, (std::max(1u, x1) + 31) & ~31u);
    *h = std::min(th, (std::max(1u, y1) + 31) & ~31u);
    return *w < tw || *h < th;
}

std::atomic<bool> g_palette_baked_default{false};   // SetPaletteBakedDefault (a port's): CachedTexture's `baked`

/* PS2HOST_GS_DRAW_PROBE=x0,y0,x1,y1[@first[-last]]: every draw overlapping that rectangle of the picture (GS pixels,
   after XYOFFSET) in those frames, one line each per frame and texture: where it drew, TEX0 (TBP TBW PSM TW TH CBP
   CPSM CSA), the texels it read and the texture's pack name - and that texture, decoded WHOLE, once to
   <PS2HOST_GS_DRAW_PROBE_DIR, else PS2HOST_TEXTURE_DUMP, else .>/<name>_full.bmp. To find which texture and cell a
   symbol on screen is (God of War II's QTE buttons, P1 2026-12-09: the dump's first decode of their atlas was a
   part, and the name then never dumped again). The lean paths are off while it is on (every draw seen).
   PS2HOST_GS_DRAW_PROBE_MAX: lines at most (2000). */
struct DrawProbe {
    bool on = false;
    float x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    u64 first = 0, last = ~0ull;
    long max = 2000, lines = 0;
    std::string dir = ".";
    std::set<u64> want;                     // textures (TEX0 without TCC, TFX, CLD) to dump whole
    std::set<std::string> dumped;
    std::set<u64> forced;                   // textures decoded again once, when first probed
    u64 seen_frame = ~0ull;
    std::set<std::tuple<u64, int, int, int, int>> seen;     // this frame's lines: texture, texel rectangle
};
DrawProbe& TheDrawProbe() {
    static DrawProbe p = [] {
        DrawProbe d;
        const char* e = std::getenv("PS2HOST_GS_DRAW_PROBE");
        if (!e) return d;
        unsigned long long a = 0, z = ~0ull;
        const int got = std::sscanf(e, "%f,%f,%f,%f@%llu-%llu", &d.x0, &d.y0, &d.x1, &d.y1, &a, &z);
        if (got < 4) {
            std::fprintf(stderr, "[probe] PS2HOST_GS_DRAW_PROBE=%s: x0,y0,x1,y1[@first[-last]] wanted\n", e);
            return d;
        }
        d.on = true;
        if (got >= 5) d.first = a, d.last = got >= 6 ? u64(z) : u64(a);
        if (const char* m = std::getenv("PS2HOST_GS_DRAW_PROBE_MAX")) d.max = std::atol(m);
        if (const char* o = std::getenv("PS2HOST_GS_DRAW_PROBE_DIR")) d.dir = o;
        else if (const char* t = std::getenv("PS2HOST_TEXTURE_DUMP")) d.dir = t;
        std::fprintf(stderr, "[probe] draws over %.0f,%.0f-%.0f,%.0f, frames %llu-%llu, textures whole to %s\n", d.x0,
                     d.y0, d.x1, d.y1, (unsigned long long)d.first, (unsigned long long)d.last, d.dir.c_str());
        return d;
    }();
    return p;
}
const bool g_draw_probe = TheDrawProbe().on;

/* A game's untextured button symbols (prompts::SetSymbolColours): a 2D draw of a symbol's colour (no texture, no depth
   test) dropped and its place kept - the frame's places to prompts at its end, which draws the template's icon
   there; a near-black one inside where a symbol was the frame before (its edge) dropped too. True: dropped. */
/* And lettered plates (prompts::SetPlateRules): a frame's plate pieces, rims and letters kept; at its end each plate
   (its pieces touching) spelled by the letters on it, left to right; a plate that spelled a label with an icon is a
   place - and the next frame drops what touches it (plate, rim, letters), its icon drawn there. */
struct PlatePiece {
    int kind, rule;                         // 1 plate, 2 rim, 3 letter, 4 a letter's shadow (dropped, not read)
    char letter;
    float x0, y0, x1, y1;
    u8 alpha;
};
struct PlateBox {
    int rule;
    float x0, y0, x1, y1;
    bool letters_only = false;              // a label run's: only the letters (and shadows) on it dropped
};
struct SymbolFrame {
    u64 frame = ~0ull;
    std::vector<prompts::SymbolPlace> now, before;
    std::vector<std::array<float, 4>> bases;        // the frame's base pieces dropped (SetSymbolColours' base_rgb)
    std::vector<PlatePiece> pieces;                 // the frame's plate pieces, rims, letters
    std::vector<PlateBox> plates_before;            // the frame before's plates that spelled a label (dropped now)
    bool ended = false;                             // GpuSymbolsFrameEnd ended this frame already
    bool wanted = false;                            // prompts::SymbolsWanted at the frame's first draw
    /* Whether the frame drew anything but big textured copies. God of War II's Colossus grab ("L1 + R1", his
       session 2026-12-10) and its tutorial scrolls show a frame again by copying it from its buffer (16 strips of
       TBP 2100, nothing else): such a frame ended as one without symbols - the icons gone, the plates spelled
       before forgotten, so the next drawn frame kept them (the game's plate and our icon taking turns, his "die
       alten texturen flickern gleichzeitig mit den neuen"). Not drawn: the frame before's symbols and plates
       stay as they were. */
    bool drew = false;
    int dropped[8] = {}, kept[8] = {};              // the frame's plate pieces by kind (PS2HOST_SYMBOL_LOG=frames)
};
SymbolFrame g_symbols;
// A texture known by its texels (PlateTexture::hash): the pack name's texture hash of a draw's, worked out once a
// frame for each place and shape (its blocks read back first where the GPU has the newest, as the probe does) -
// asked only where a hashed texture of this PSM and size could be it.
struct TexelsAsk {
    const gs::Context* c;
    u64 texa;
    u32 tw, th;
};
std::uint64_t TexelsHash(void* context) {
    const TexelsAsk& a = *static_cast<const TexelsAsk*>(context);
    static std::unordered_map<u64, std::pair<u64, u64>> seen;    // TEX0's place and shape -> (frame, hash)
    if (!g_bridge) return 0;
    Bridge& b = *g_bridge;
    if (seen.size() > 256) seen.clear();
    const u64 key = a.c->tex0 & 0x3FFFFFFFFull;
    auto found = seen.find(key);
    if (found != seen.end() && found->second.first == b.frame) return found->second.second;
    u32 end = 0, wrap_end = 0;
    const u32 tbp = Bits(a.c->tex0, 0, 14);
    TextureBlocks(tbp, Bits(a.c->tex0, 14, 6), Bits(a.c->tex0, 20, 6), a.tw, a.th, &end, &wrap_end);
    Sync(b, tbp, end, false);
    if (wrap_end) Sync(b, 0, wrap_end, false);
    const u64 value =
        texture_pack::NameOf(gs::TheGs().memory, a.c->tex0, a.c->clamp, a.texa, gs::TheGs().Clut().data()).texture;
    seen[key] = {b.frame, value};
    return value;
}
// What a plate rule makes of `call` (its kind, 0 none); its rectangle and letter.
int PlateOf(const gs::Gs::DrawCall& call, bool textured, PlatePiece* out) {
    const gs::Context& c = *call.context;
    const u32 tw = 1u << std::min<u32>(Bits(c.tex0, 26, 4), 10), th = 1u << std::min<u32>(Bits(c.tex0, 30, 4), 10);
    const bool fst = Bits(call.prim, 8, 1) != 0;
    float lu = 1e9f, lv = 1e9f, hu = -1e9f, hv = -1e9f;
    for (u32 i = 0; textured && i < call.count; ++i) {
        const gs::Vertex& v = call.vertices[i];
        const float q = v.q != 0 ? v.q : 1.0f;
        const float u = fst ? v.u / 16.0f : v.s / q * tw, t = fst ? v.v / 16.0f : v.t / q * th;
        lu = std::min(lu, u), lv = std::min(lv, t), hu = std::max(hu, u), hv = std::max(hv, t);
    }
    const gs::Vertex& v0 = call.vertices[0];
    out->letter = 0;
    TexelsAsk ask{&c, call.texa, tw, th};
    out->kind = prompts::PlateKindOf(textured, Bits(c.tex0, 0, 14), Bits(c.tex0, 20, 6), tw, th, v0.r, v0.g, v0.b, lu,
                                     lv, hu, hv, &out->rule, &out->letter, textured ? &TexelsHash : nullptr, &ask);
    out->alpha = v0.a;
    return out->kind;
}
// Whether `call` is a symbol's (its input, -2 a black edge, -3 a base, -4 a plate's piece, rim or letter, -5 a base
// known by its texture - dropped, not taken in; its
// rectangle) - no state changed.
int SymbolOf(const gs::Gs::DrawCall& call, float* lx, float* ly, float* hx, float* hy, PlatePiece* plate = nullptr) {
    if (!call.count) return -1;
    const gs::Context& c = *call.context;
    const bool textured = Bits(call.prim, 4, 1) != 0;
    const gs::Vertex& v0 = call.vertices[0];
    // A colour a port tints (prompts::TintColour - God of War II's 3D Circle sign ring, small flat triangles drawn
    // in the world, depth tested): -6, recoloured by SymbolDrawSlow and drawn on. Small only (the ring's ~9 px).
    // (Any vertex of that colour: a flat triangle's colour is its LAST vertex's - in a strip the first is often the
    // triangle before's, P1 2026-12-11: every other ring segment left orange.)
    bool tint_colour = false;
    for (u32 i = 0; !textured && !tint_colour && i < call.count; ++i) {
        const gs::Vertex& v = call.vertices[i];
        tint_colour = prompts::ColourTintOf(v.r, v.g, v.b) >= 0;
    }
    if (tint_colour) {
        float x0 = v0.x, y0 = v0.y, x1 = v0.x, y1 = v0.y;
        for (u32 i = 1; i < call.count; ++i) {
            const gs::Vertex& v = call.vertices[i];
            x0 = std::min(x0, v.x), y0 = std::min(y0, v.y), x1 = std::max(x1, v.x), y1 = std::max(y1, v.y);
        }
        if (x1 - x0 <= 64 && y1 - y0 <= 64) {
            *lx = x0, *ly = y0, *hx = x1, *hy = y1;
            return -6;
        }
    }
    if (Bits(c.test, 16, 1) && Bits(c.test, 17, 2) != 1) return -1;        // a depth test: the world's, not a symbol
    // (A symbol is never textured; a base may be - SetSymbolBases' textured ones, by their vertex colour.)
    int input = textured ? (prompts::SymbolBaseOf(true, v0.r, v0.g, v0.b) ? -3 : -1)
                         : prompts::SymbolInputOf(v0.r, v0.g, v0.b);
    // A base known by its texture (SetSymbolBaseTextures): -5, dropped where it touches a symbol, never taken in.
    if (textured && input == -1) {
        const u32 tw = 1u << std::min<u32>(Bits(c.tex0, 26, 4), 10), th = 1u << std::min<u32>(Bits(c.tex0, 30, 4), 10);
        TexelsAsk ask{&c, call.texa, tw, th};
        if (prompts::SymbolBaseTextureOf(Bits(c.tex0, 0, 14), Bits(c.tex0, 20, 6), tw, th, &TexelsHash, &ask)) input = -5;
    }
    *lx = 1e9f, *ly = 1e9f, *hx = -1e9f, *hy = -1e9f;
    for (u32 i = 0; i < call.count; ++i) {
        const gs::Vertex& v = call.vertices[i];
        *lx = std::min(*lx, v.x), *ly = std::min(*ly, v.y), *hx = std::max(*hx, v.x), *hy = std::max(*hy, v.y);
    }
    // (Both only round a colour symbol's place, never a lettered plate's - scale set: a plate of a base's colour,
    // God of War II's 161616 next to base 141414, was taken as base round its own place the frame after it
    // spelled, so not spelled again: plate and icon took turns each frame - his tutorial, 2026-12-09.)
    // A size gate (his session 2026-12-09, God of War II underwater: a screen-wide bluish quad in X's colour was
    // taken as a symbol - the water effect gone, a huge icon over the picture): a symbol, its base or edge is a
    // small thing (8-15 GS pixels, discs up to ~45); a draw larger than 40 either way is the game's picture.
    if (input != -1 && (*hx - *lx > 40 || *hy - *ly > 40)) input = -1;
    if (input == -2) {                      // black: only inside (a little around) a symbol of the frame before -
        // its box within 8 of the place, or over it with its centre within 6 (God of War II's POWER-UP INFO: the
        // symbol's shadow, 0C0C0C, reaches 6 lines below it - P1's replay of his capture, 2026-12-09). Dropped
        // only, never taken into the place (the icon stays on the coloured symbol).
        bool inside = false;
        const float cx = (*lx + *hx) / 2, cy = (*ly + *hy) / 2;
        for (const prompts::SymbolPlace& p : g_symbols.before) {
            if (p.scale != 0) continue;
            const bool within = *lx >= p.x0 - 8 && *hx <= p.x1 + 8 && *ly >= p.y0 - 8 && *hy <= p.y1 + 8;
            const bool over = *lx <= p.x1 && *hx >= p.x0 && *ly <= p.y1 && *hy >= p.y0 && cx >= p.x0 - 6 &&
                              cx <= p.x1 + 6 && cy >= p.y0 - 6 && cy <= p.y1 + 6;
            inside = inside || within || over;
        }
        if (inside) return -2;
        input = -1;
    }
    if (input == -3 || input == -5) {       // the base: where it touches a symbol (its place the frame before - the
                                            // base itself taken in since, so it grows over it in a few frames)
        bool touches = false;
        for (const prompts::SymbolPlace& p : g_symbols.before)
            touches = touches || (p.scale == 0 && *lx <= p.x1 + 2 && *hx >= p.x0 - 2 && *ly <= p.y1 + 2 &&
                                  *hy >= p.y0 - 2);
        if (touches) return input;
        input = -1;
    }
    if (input == -1) {                      // not a symbol's: a lettered plate's?
        // (A plate's piece: small too - a fade's quad is not. Asked first: PlateOf's texel bounds and texture hash
        // spared for the world's big draws - P1's spell sample 2026-12-11, SymbolOf 7 % of the GS thread.)
        if (*hx - *lx > 64 || *hy - *ly > 64) return -1;
        PlatePiece piece{};
        if (!PlateOf(call, textured, &piece)) return -1;
        piece.x0 = *lx, piece.y0 = *ly, piece.x1 = *hx, piece.y1 = *hy;
        if (plate) *plate = piece;
        return -4;
    }
    return input;
}
// The frame's base pieces into the places they touch (again while one grows: a disc of points, piece by piece).
void MergeBases(std::vector<prompts::SymbolPlace>* places, const std::vector<std::array<float, 4>>& bases) {
    for (bool grew = true; grew;) {
        grew = false;
        for (prompts::SymbolPlace& p : *places)
            for (const auto& r : bases)
                if (p.scale == 0)           // (a colour symbol's place only: a plate's is its own box)
                if (r[0] <= p.x1 + 3 && r[2] >= p.x0 - 3 && r[1] <= p.y1 + 3 && r[3] >= p.y0 - 3 &&
                    (r[0] < p.x0 || r[1] < p.y0 || r[2] > p.x1 || r[3] > p.y1)) {
                    p.x0 = std::min(p.x0, r[0]), p.y0 = std::min(p.y0, r[1]);
                    p.x1 = std::max(p.x1, r[2]), p.y1 = std::max(p.y1, r[3]);
                    grew = true;
                }
    }
}
// The first of calls [from, count) that is a symbol's (count: none) - where a batch's fast runs must stop.
std::size_t NextSymbol(const gs::Gs::DrawCall* calls, std::size_t from, std::size_t count) {
    float lx, ly, hx, hy;
    for (std::size_t i = from; i < count; ++i)
        if (SymbolOf(calls[i], &lx, &ly, &hx, &hy) != -1) return i;
    return count;
}
// The frame's plates: its plate pieces grouped (touching), rims taken into those they touch, the letters on each
// (their centre inside) read left to right - a plate that spells a label with an icon a place (and dropped next frame).
void SpellPlates(SymbolFrame* f) {
    std::vector<PlateBox> boxes;
    std::vector<u8> alphas;
    for (const PlatePiece& p : f->pieces) {
        if (p.kind != 1) continue;
        bool joined = false;
        for (std::size_t i = 0; i < boxes.size() && !joined; ++i) {
            PlateBox& b = boxes[i];
            if (b.rule == p.rule && p.x0 <= b.x1 + 1 && p.x1 >= b.x0 - 1 && p.y0 <= b.y1 + 1 && p.y1 >= b.y0 - 1) {
                b.x0 = std::min(b.x0, p.x0), b.y0 = std::min(b.y0, p.y0);
                b.x1 = std::max(b.x1, p.x1), b.y1 = std::max(b.y1, p.y1);
                alphas[i] = std::max(alphas[i], p.alpha);
                joined = true;
            }
        }
        if (!joined && boxes.size() < 64) boxes.push_back({p.rule, p.x0, p.y0, p.x1, p.y1}), alphas.push_back(p.alpha);
    }
    // (Pieces in no order: boxes that came to touch joined.)
    for (bool joined = true; joined;) {
        joined = false;
        for (std::size_t i = 0; i < boxes.size() && !joined; ++i)
            for (std::size_t j = i + 1; j < boxes.size() && !joined; ++j) {
                PlateBox &a = boxes[i], &b = boxes[j];
                if (a.rule == b.rule && b.x0 <= a.x1 + 1 && b.x1 >= a.x0 - 1 && b.y0 <= a.y1 + 1 && b.y1 >= a.y0 - 1) {
                    a.x0 = std::min(a.x0, b.x0), a.y0 = std::min(a.y0, b.y0);
                    a.x1 = std::max(a.x1, b.x1), a.y1 = std::max(a.y1, b.y1);
                    alphas[i] = std::max(alphas[i], alphas[j]);
                    boxes.erase(boxes.begin() + std::ptrdiff_t(j)), alphas.erase(alphas.begin() + std::ptrdiff_t(j));
                    joined = true;
                }
            }
    }
    f->plates_before.clear();
    for (std::size_t i = 0; i < boxes.size(); ++i) {
        PlateBox b = boxes[i];
        const PlateBox strip = b;           // (the plate without its rim: the icon's box - his decision below)
        // With its rim first (P1 2026-12-09, his colossus: the untextured part a 10-line strip, the rim over the
        // plate's face, the letters on the rim - not "on" the strip): the letters read, the icon fitted, the pieces
        // dropped within plate and rim together.
        for (const PlatePiece& p : f->pieces)
            if (p.kind == 2 && p.x0 <= b.x1 + 1 && p.x1 >= b.x0 - 1 && p.y0 <= b.y1 + 1 && p.y1 >= b.y0 - 1)
                b.x0 = std::min(b.x0, p.x0), b.y0 = std::min(b.y0, p.y0), b.x1 = std::max(b.x1, p.x1),
                b.y1 = std::max(b.y1, p.y1);
        // Its letters, left to right - one each where the game draws a letter more than once (its passes).
        std::vector<const PlatePiece*> letters;
        for (const PlatePiece& p : f->pieces) {
            const float cx = (p.x0 + p.x1) / 2, cy = (p.y0 + p.y1) / 2;
            if (p.kind == 3 && p.rule == b.rule && cx >= b.x0 && cx <= b.x1 && cy >= b.y0 && cy <= b.y1) {
                bool again = false;
                // (The same letter with its centre within half a letter of another: one letter drawn twice - his
                // colossus draws each glyph again, a little scaled: "LL11", P1's replay 2026-12-09. Two side by
                // side, "11", are a whole letter apart.)
                for (const PlatePiece* l : letters)
                    again = again || (l->letter == p.letter &&
                                      std::abs((l->x0 + l->x1) / 2 - cx) < std::max(2.0f, (l->x1 - l->x0) / 2) &&
                                      std::abs((l->y0 + l->y1) / 2 - cy) < std::max(2.0f, (l->y1 - l->y0) / 2));
                if (!again) letters.push_back(&p);
            }
        }
        std::sort(letters.begin(), letters.end(), [](const PlatePiece* a, const PlatePiece* b) { return a->x0 < b->x0; });
        std::string text;
        for (const PlatePiece* l : letters) text += l->letter;
        const int input = prompts::PlateInputOf(b.rule, text);
        // PS2HOST_SYMBOL_LOG=1: each plate as read (rule, box, its pieces, the letters spelled, the input or why
        // none) - 300 lines, only when one changes (P1 2026-12-09: his HUD "R1 HALTEN" not replaced).
        static const bool log = std::getenv("PS2HOST_SYMBOL_LOG") != nullptr;
        if (log) {
            static int lines = 0;
            static std::string last;
            int plate_n = 0, rim_n = 0, letter_n = 0, shadow_n = 0;
            for (const PlatePiece& p : f->pieces) {
                const bool on = p.x0 <= b.x1 + 1 && p.x1 >= b.x0 - 1 && p.y0 <= b.y1 + 1 && p.y1 >= b.y0 - 1;
                if (!on) continue;
                plate_n += p.kind == 1, rim_n += p.kind == 2, letter_n += p.kind == 3, shadow_n += p.kind == 4;
            }
            char line[320];
            std::snprintf(line, sizeof line,
                          "[plate] rule %d box %.0f,%.0f-%.0f,%.0f pieces %d rims %d letters %d shadows %d spelled \"%s\" "
                          "-> %s",
                          b.rule, b.x0, b.y0, b.x1, b.y1, plate_n, rim_n, letter_n, shadow_n, text.c_str(),
                          input >= 0 ? ("input " + std::to_string(input)).c_str()
                          : text.empty()                    ? "none: no letters on it"
                                                            : "none: no label (or no icon for it now)");
            // (Plates with no letters not logged: a 2-piece speck of the plate's colour filled the 300 lines, P1.)
            // (Each distinct line once - plates alternating each frame used up the lines before the colossus,
            // P1 2026-12-09 - up to 2000.)
            static std::set<std::string> logged;
            if (letter_n + shadow_n > 0 && line != last && lines < 2000 && logged.insert(line).second) {
                ++lines;
                last = line;
                std::fprintf(stderr, "%s (frame %llu)\n", line, (unsigned long long)f->frame);
            }
        }
        if (input < 0) {
            // Label runs (P1 2026-12-09, his colossus "L1 + R1": one long plate, its '+' a letter no label has): the
            // letters cut where a gap between two is over half a letter's height (an unknown letter's place); each
            // run spelling a label an icon of its own on that run's letters - only they and their shadows dropped,
            // the plate and what else is on it kept. Sized from the run's height (PlateScale x 1.3).
            std::size_t from = 0;
            for (std::size_t n = 1; n <= letters.size(); ++n) {
                const bool cut = n == letters.size() ||
                                 letters[n]->x0 - letters[n - 1]->x1 >
                                     0.5f * std::max(letters[n]->y1 - letters[n]->y0,
                                                     letters[n - 1]->y1 - letters[n - 1]->y0);
                if (!cut) continue;
                std::string run;
                PlateBox r{b.rule, 1e9f, 1e9f, -1e9f, -1e9f, true};
                for (std::size_t m = from; m < n; ++m) {
                    run += letters[m]->letter;
                    r.x0 = std::min(r.x0, letters[m]->x0), r.y0 = std::min(r.y0, letters[m]->y0);
                    r.x1 = std::max(r.x1, letters[m]->x1), r.y1 = std::max(r.y1, letters[m]->y1);
                }
                from = n;
                const int run_input = prompts::PlateInputOf(b.rule, run);
                if (log) {
                    static std::set<std::string> runs_seen;     // (each distinct run once, up to 2000)
                    char text[200];
                    std::snprintf(text, sizeof text, "[plate]   run \"%s\" box %.0f,%.0f-%.0f,%.0f -> input %d",
                                  run.c_str(), r.x0, r.y0, r.x1, r.y1, run_input);
                    if (runs_seen.size() < 2000 && runs_seen.insert(text).second)
                        std::fprintf(stderr, "%s (frame %llu)\n", text, (unsigned long long)f->frame);
                }
                if (run_input < 0) continue;
                f->plates_before.push_back(r);
                // (A box with no width: its height alone sizes the icon, whatever the picture's pixel shape.)
                const float cx = (r.x0 + r.x1) / 2;
                prompts::SymbolPlace place{run_input, cx, r.y0, cx, r.y1, alphas[i]};
                place.scale = std::max(prompts::PlateScale(b.rule) * 1.3f, 0.01f);
                if (f->now.size() < 96) f->now.push_back(place);
            }
            continue;
        }
        // The icon's box: the plate WITHOUT its rim - his decision 2026-12-09 ("we keep what we have now": the
        // sizes of 019b7f0, HUD and scrolls) - unless the plate is a strip lower than its letters (the colossus':
        // its face the rim), then plate and rim.
        float letters_h = 0;
        for (const PlatePiece* l : letters) letters_h = std::max(letters_h, l->y1 - l->y0);
        const PlateBox plate = strip.y1 - strip.y0 < letters_h ? b : strip;
        f->plates_before.push_back(b);
        // Centred on the plate, sized as the runs are - from its letters' height (x 1.3 x PlateScale), not the
        // plate's (his HUD "R1 HALTEN", 2026-12-09: the 44 x 34 plate's icon "much bigger" than the game's R1 letters
        // and the static RB icon beside it). A box with no width: its height alone sizes it.
        // (Then from the plate's SMALLER side x 0.95 - the letters' height gave the tutorial scroll's 20 x 16 plate
        // a "tiny" icon, P1's capture 2026-12-09; HUD 33 -> ~31, scroll 16 -> ~15, both as he liked them.)
        // (Then its drawn part fitted into the plate - prompts' SymbolPlace::fit.)
        prompts::SymbolPlace place{input, plate.x0, plate.y0, plate.x1, plate.y1, alphas[i]};
        place.fit = true;
        place.scale = std::max(prompts::PlateScale(b.rule) * 0.95f, 0.01f);  // (set: a plate's place, not a symbol's)
        if (f->now.size() < 96) f->now.push_back(place);
    }
    f->pieces.clear();
}
// The frame's symbols and plates read and published (at the next frame's first draw - or GpuSymbolsFrameEnd).
void EndSymbolFrame(SymbolFrame& f) {
    f.ended = true;
    // PS2HOST_SYMBOL_LOG=frames: a line a frame (P1 2026-12-10, his Colossus "L1 + R1": old and new swapping fast -
    // "es ist das schnelle flickern"): drawn or shown again, its plate pieces dropped / kept by kind (1 plate,
    // 2 rim, 3 letter, 4 shadow), the plates it spelled (input @ x) and the places published. 20000 lines.
    static const bool frames_log = [] {
        const char* v = std::getenv("PS2HOST_SYMBOL_LOG");
        return v && std::strcmp(v, "frames") == 0;
    }();
    static int frame_lines = 0;
    const bool say = frames_log && frame_lines < 20000 && (f.drew || !f.pieces.empty() || !f.now.empty());
    char head[200] = "";
    if (say)
        std::snprintf(head, sizeof head, "[symframe] %llu %s dropped %d/%d/%d/%d kept %d/%d/%d/%d before %zu",
                      (unsigned long long)f.frame, f.drew ? "drawn" : "again", f.dropped[1], f.dropped[2],
                      f.dropped[3], f.dropped[4], f.kept[1], f.kept[2], f.kept[3], f.kept[4], f.plates_before.size());
    for (int k = 0; k < 8; ++k) f.dropped[k] = f.kept[k] = 0;
    if (!f.drew && f.now.empty() && f.pieces.empty()) {         // a frame shown again: everything as it was
        f.bases.clear();
        return;
    }
    MergeBases(&f.now, f.bases);
    f.bases.clear();
    // (A colour symbol's place grown past 48 GS pixels is not a symbol's: no icon for it.)
    f.now.erase(std::remove_if(f.now.begin(), f.now.end(),
                               [](const prompts::SymbolPlace& p) { return p.x1 - p.x0 > 48 || p.y1 - p.y0 > 48; }),
                f.now.end());
    SpellPlates(&f);
    if (say) {
        ++frame_lines;
        std::string places;
        for (const prompts::SymbolPlace& p : f.now) places += " " + std::to_string(p.input) + "@" + std::to_string(int(p.x0));
        std::fprintf(stderr, "%s -> spelled %zu, places%s\n", head, f.plates_before.size(),
                     places.empty() ? " none" : places.c_str());
    }
    f.before = f.now;
    prompts::PublishSymbols(std::move(f.now));
    f.now.clear();
}
// PS2HOST_SYMBOL_LOG=1: a letter kept while plates spelled the frame before (P1 2026-12-09: the game's "R1"
// flickering in while he held R1) - each letter and rounded box once, 1000 lines. (Out of SymbolDraw: cold.)
#if defined(__clang__) || defined(__GNUC__)
__attribute__((noinline))
#endif
void LogKept(const SymbolFrame& f, const PlatePiece& piece, float lx, float ly, float hx, float hy) {
    static int kept_lines = 0;
    static std::set<std::string> kept_seen;
    char kept_key[64];
    std::snprintf(kept_key, sizeof kept_key, "%d%c%.0f,%.0f", piece.kind, piece.letter, lx, ly);
    if (kept_lines >= 1000 || !kept_seen.insert(kept_key).second) return;
    ++kept_lines;
    std::fprintf(stderr, "[plate] kept %s '%c' %.0f,%.0f-%.0f,%.0f (frame %llu; %zu plates before, first "
                 "%.0f,%.0f-%.0f,%.0f)\n", piece.kind == 3 ? "letter" : "shadow", piece.letter, lx, ly, hx, hy,
                 (unsigned long long)f.frame, f.plates_before.size(), f.plates_before[0].x0, f.plates_before[0].y0,
                 f.plates_before[0].x1, f.plates_before[0].y1);
}
bool SymbolDrawSlow(Bridge& b, const gs::Gs::DrawCall& call);
// Every draw asks: within a frame without symbols wanted, the one compare here (the GS thread's profile on his souls
// capture, 2026-12-09: SymbolDraw 6 % of it with no icons wanted, its frame's bookkeeping and the call each draw).
inline bool SymbolDraw(Bridge& b, const gs::Gs::DrawCall& call) {
    if (b.frame == g_symbols.frame && !g_symbols.wanted) return false;
    return SymbolDrawSlow(b, call);
}
// SymbolDraw for a call a batch's look-ahead (NextSymbol) found no symbol's already: only the frame's bookkeeping
// (SymbolFrame::drew), not SymbolOf a second time - each call of a batch was asked twice (P1's spell sample
// 2026-12-11). A new frame's first call goes the whole way (the frame before ended first).
inline bool SymbolDrawKnownNone(Bridge& b, const gs::Gs::DrawCall& call) {
    SymbolFrame& f = g_symbols;
    if (b.frame != f.frame) return SymbolDrawSlow(b, call);
    if (!f.wanted || f.drew) return false;
    // (As SymbolOf leaves its rectangle: none - so "drew" - for no vertices or a depth-tested draw.)
    const gs::Context& c = *call.context;
    if (!call.count || !Bits(call.prim, 4, 1) || (Bits(c.test, 16, 1) && Bits(c.test, 17, 2) != 1)) {
        f.drew = true;
        return false;
    }
    float lx = 1e9f, ly = 1e9f, hx = -1e9f, hy = -1e9f;
    for (u32 i = 0; i < call.count; ++i) {
        const gs::Vertex& v = call.vertices[i];
        lx = std::min(lx, v.x), ly = std::min(ly, v.y), hx = std::max(hx, v.x), hy = std::max(hy, v.y);
    }
    if (!(hx - lx >= 256 || hy - ly >= 256)) f.drew = true;
    return false;
}
bool SymbolDrawSlow(Bridge& b, const gs::Gs::DrawCall& call) {
    SymbolFrame& f = g_symbols;
    if (b.frame != f.frame) {
        if (f.frame != ~0ull && !f.ended) EndSymbolFrame(f);
        f.frame = b.frame;
        f.ended = false;
        f.drew = false;
        f.wanted = prompts::SymbolsWanted();
    }
    if (!f.wanted) return false;
    float lx = 0, ly = 0, hx = 0, hy = 0;
    PlatePiece piece{};
    const int input = SymbolOf(call, &lx, &ly, &hx, &hy, &piece);
    // (Anything but a big textured copy - a frame drawn, not one shown again: see SymbolFrame::drew.)
    if (!f.drew && !(Bits(call.prim, 4, 1) && (hx - lx >= 256 || hy - ly >= 256))) f.drew = true;
    if (input == -1) return false;
    if (input == -6) {                      // a tinted colour (TintColour): its vertices recoloured, then drawn as ever
        // Each vertex of a tinted colour (the GS batch's own copy of the draw's vertices: nothing else reads them
        // after this draw).
        gs::Vertex* v = const_cast<gs::Vertex*>(call.vertices);
        for (u32 i = 0; i < call.count; ++i)
            if (const std::int32_t to = prompts::ColourTintOf(v[i].r, v[i].g, v[i].b); to >= 0)
                v[i].r = u8(to >> 16), v[i].g = u8(to >> 8), v[i].b = u8(to);
        return false;
    }
    if (input == -4) {                      // a plate's: kept for the frame's spelling; dropped where one spelled before
        if (f.pieces.size() < 8192) f.pieces.push_back(piece);
        const float cx = (lx + hx) / 2, cy = (ly + hy) / 2;
        for (const PlateBox& p : f.plates_before) {
            if (p.letters_only) {           // a label run's: its letters and their shadows (1-2 px off) only
                if ((piece.kind == 3 || piece.kind == 4) && cx >= p.x0 - 3 && cx <= p.x1 + 3 && cy >= p.y0 - 3 &&
                    cy <= p.y1 + 3)
                    return true;
                continue;
            }
            if (lx <= p.x1 + 1 && hx >= p.x0 - 1 && ly <= p.y1 + 1 && hy >= p.y0 - 1 &&
                (piece.kind != 1 || piece.rule == p.rule)) {
                ++f.dropped[piece.kind & 7];
                return true;
            }
        }
        ++f.kept[piece.kind & 7];
        static const bool log = std::getenv("PS2HOST_SYMBOL_LOG") != nullptr;
        if (log && piece.kind >= 3 && !f.plates_before.empty()) LogKept(f, piece, lx, ly, hx, hy);
        return false;
    }
    if (input == -2 || input == -5) return true;
    if (input == -3) {
        if (f.bases.size() < 8192) f.bases.push_back({lx, ly, hx, hy});
        return true;
    }
    const gs::Vertex& v0 = call.vertices[0];
    // Into the frame's place of that input it touches (a symbol is many triangles and points), else a new one.
    for (prompts::SymbolPlace& p : f.now)
        if (p.input == input && lx <= p.x1 + 3 && hx >= p.x0 - 3 && ly <= p.y1 + 3 && hy >= p.y0 - 3) {
            p.x0 = std::min(p.x0, lx), p.y0 = std::min(p.y0, ly), p.x1 = std::max(p.x1, hx), p.y1 = std::max(p.y1, hy);
            p.alpha = std::max(p.alpha, v0.a);
            return true;
        }
    if (f.now.size() < 64) f.now.push_back({input, lx, ly, hx, hy, v0.a});
    return true;
}
inline u64 ProbeKey(u64 tex0) { return tex0 & ~((u64(7) << 34) | (u64(7) << 61)); }

void ProbeDraw(Bridge& b, const gs::Gs::DrawCall& call) {
    DrawProbe& p = TheDrawProbe();
    const u64 frame = b.frame;
    if (frame < p.first || frame > p.last || !call.count || p.lines >= p.max) return;
    float lx = 1e9f, ly = 1e9f, hx = -1e9f, hy = -1e9f;
    for (u32 i = 0; i < call.count; ++i) {
        const gs::Vertex& v = call.vertices[i];
        lx = std::min(lx, v.x), ly = std::min(ly, v.y), hx = std::max(hx, v.x), hy = std::max(hy, v.y);
    }
    if (hx < p.x0 || lx > p.x1 || hy < p.y0 || ly > p.y1) return;
    const gs::Context& c = *call.context;
    const bool tme = Bits(call.prim, 4, 1) != 0, fst = Bits(call.prim, 8, 1) != 0;
    const u32 tw = 1u << std::min<u32>(Bits(c.tex0, 26, 4), 10), th = 1u << std::min<u32>(Bits(c.tex0, 30, 4), 10);
    float lu = 1e9f, lv = 1e9f, hu = -1e9f, hv = -1e9f;
    for (u32 i = 0; tme && i < call.count; ++i) {
        const gs::Vertex& v = call.vertices[i];
        const float q = v.q != 0 ? v.q : 1.0f;
        const float u = fst ? v.u / 16.0f : v.s / q * tw, t = fst ? v.v / 16.0f : v.t / q * th;
        lu = std::min(lu, u), lv = std::min(lv, t), hu = std::max(hu, u), hv = std::max(hv, t);
    }
    if (frame != p.seen_frame) p.seen.clear(), p.seen_frame = frame;
    // (An untextured draw - a symbol made of triangles - by where it drew and its colour: each its own line.)
    const gs::Vertex& v0 = call.vertices[0];
    const u64 key = tme ? ProbeKey(c.tex0)
                        : 1ull << 63 | u64(v0.r) << 24 | u64(v0.g) << 16 | u64(v0.b) << 8 | v0.a;
    if (!p.seen.emplace(key, int(tme ? lu : lx), int(tme ? lv : ly), int(tme ? hu : hx), int(tme ? hv : hy)).second)
        return;
    ++p.lines;
    std::string name = "-";
    if (tme) {
        // (Its blocks read back first where the GPU has the newest: the name of what is drawn, not a stale copy.)
        u32 end = 0, wrap_end = 0;
        const u32 tbp = Bits(c.tex0, 0, 14);
        TextureBlocks(tbp, Bits(c.tex0, 14, 6), Bits(c.tex0, 20, 6), tw, th, &end, &wrap_end);
        Sync(b, tbp, end, false);
        if (wrap_end) Sync(b, 0, wrap_end, false);
        name = texture_pack::NameOf(gs::TheGs().memory, c.tex0, c.clamp, call.texa, gs::TheGs().Clut().data()).Text();
        p.want.insert(key);
    }
    std::fprintf(stderr,
                 "[probe] frame %llu prim %llu type %u: xy %.1f,%.1f-%.1f,%.1f (%u verts) %s tbp %X tbw %u psm %02X "
                 "%ux%u cbp %X cpsm %02X csa %u tfx %u uv %.1f,%.1f-%.1f,%.1f rgba %02X%02X%02X%02X name %s\n",
                 (unsigned long long)frame, (unsigned long long)gs::TheGs().primitives(), unsigned(Bits(call.prim, 0, 3)),
                 lx, ly, hx, hy, unsigned(call.count), tme ? "TEX" : "flat", unsigned(Bits(c.tex0, 0, 14)),
                 unsigned(Bits(c.tex0, 14, 6)), unsigned(Bits(c.tex0, 20, 6)), unsigned(tw), unsigned(th),
                 unsigned(Bits(c.tex0, 37, 14)), unsigned(Bits(c.tex0, 51, 4)), unsigned(Bits(c.tex0, 56, 5)),
                 unsigned(Bits(c.tex0, 35, 2)), tme ? lu : 0.f, tme ? lv : 0.f, tme ? hu : 0.f, tme ? hv : 0.f,
                 unsigned(v0.r), unsigned(v0.g), unsigned(v0.b), unsigned(v0.a), name.c_str());
}

u64 CachedTexture(Bridge& b, const gs::Context& c, u64 texa, u32 tw, u32 th,
                  const ps2gpu::GsVertex* vertices = nullptr, std::size_t vertex_count = 0,
                  const Cached** partial = nullptr, bool* palette_out = nullptr, u32* wrap_end_out = nullptr,
                  const Cached** tinted_out = nullptr) {
    const u32 tbp = Bits(c.tex0, 0, 14), tbw = Bits(c.tex0, 14, 6), psm = Bits(c.tex0, 20, 6);
    // What decides the decoded texels: where and how it is stored (TBP0, TBW,
    // PSM, TW, TH), how a region mode wraps it (CLAMP), TEXA, the CLUT's
    // contents (wherever it was loaded from).
    u64 key = c.tex0 & 0x3FFFFFFFFull;
    if (Bits(c.clamp, 0, 2) >= 2 || Bits(c.clamp, 2, 2) >= 2) key ^= c.clamp * 0xC2B2AE3D27D4EB4Full;
    key ^= texa * 0x165667B19E3779F9ull;
    const u32 clut_rows = ClutRowsOf(psm, Bits(c.tex0, 56, 5));
    // Tier N: a palettized texture whose CLUT rows the GS model holds is decoded as its indices, the CLUT
    // looked up in the draw (GsDrawState::palette) - a new CLUT (ZOE's explosions animate theirs, ~800 a
    // picture) is no new decode. Keyed without the CLUT, and without CSA (the indices are the same).
    // PS2HOST_GPU_BAKED_CLUT=1: the CLUT decoded into the texels, as tier E does.
    // (Honoured in every build since 2026-11-22: the CLUT baked into RGBA texels, sampled without a CLUT lookup a
    // texel - the Odin 2's pixel cost.)
    // TEXTURE FILTERING FAST bakes it too: its texels then RGBA, which the GPU's sampler can filter (gs_renderer.cpp).
    // A port's default (SetPaletteBakedDefault: God of War II's, 2026-12-06 - its palettes few, its paletted draws half
    // the GPU at 4x through the shader's lookups; ZOE's ~800 CLUTs a picture keep the indices); PS2HOST_GPU_BAKED_CLUT=0
    // / 1 over either. (The keys differ by mode: a texture decoded one way is never taken for the other.)
    static const int baked_env = [] {
        const char* e = std::getenv("PS2HOST_GPU_BAKED_CLUT");
        return e ? (*e == '0' ? 0 : 1) : -1;
    }();
    const bool baked = baked_env == 1 || (baked_env != 0 && g_palette_baked_default.load(std::memory_order_relaxed)) ||
                       ps2gpu::TextureFilteringFast();
    // PS2HOST_GPU_PALETTE_RANGE=<first>-<last>: the palette path only for primitives in that range (bisecting).
    static const std::pair<u64, u64> palette_range = [] {
        unsigned long long lo = 0, hi = ~0ull;
        if (const char* e = std::getenv("PS2HOST_GPU_PALETTE_RANGE")) std::sscanf(e, "%llu-%llu", &lo, &hi);
        return std::make_pair(u64(lo), u64(hi));
    }();
    const u64 prim = gs::TheGs().primitives();
    const bool palette = !baked && clut_rows && !(clut_rows & ~b.clut_cpu) && b.renderer->CanPaletteInShader() &&
                         !(texture_pack::Active() && texture_pack::Wanted(Bits(c.tex0, 20, 14))) &&
                         prim >= palette_range.first && prim <= palette_range.second;
    if (palette_out) *palette_out = palette;
    if (palette) key = (key & ~(u64(0x1F) << 56)) ^ 0x5A17E77E5A17E77Eull;
    else key ^= ClutHash(b, psm, Bits(c.tex0, 56, 5)) * 0x27D4EB2F165667C5ull;
    gs::MipLevels mips = gs::LevelsOf(c);
    if (!gs::MipMode(c)) mips.count = 1;        // levels never read: not decoded
    for (u32 n = 1; n < mips.count; ++n) key ^= (u64(mips.tbp[n]) << 6 | mips.tbw[n]) * (0x9E3779B97F4A7C15ull + n);
    Cached& t = b.textures[key];
    if (!t.renderer_key) {
        t.renderer_key = b.next_texture++;
        b.texture_lru.push_front(key);
        t.lru = b.texture_lru.begin();
        Mutate(kMutNewTexture);
        // Every level's blocks (they follow level 0, as a rule): the range as
        // it always was (rows of the buffer's width, cut at the end of memory),
        // widened to the blocks it really reads (TextureBlocks: a texture wider
        // than its buffer reads on into the next row's pages), and, past the end
        // of local memory, from block 0 on (wrap_end), as the GS addresses wrap.
        t.begin = 16384;
        t.end = 0;
        t.wrap_end = 0;
        t.wrap_full = 0;
        // Diagnostic: PS2HOST_GPU_NO_WRAP=1 keeps the range as it was before the wrap fix - for measuring.
        static const bool no_wrap = std::getenv("PS2HOST_GPU_NO_WRAP") != nullptr;
        for (u32 n = 0; n < mips.count; ++n) {
            const u32 w = std::max(1u, tw >> n), h = std::max(1u, th >> n);
            const u32 plain = mips.tbp[n] + std::max(1u, std::max(1u, mips.tbw[n]) * 64 * h * PixelBits(psm) / 8 / 256 + 32);
            u32 exact = 0, wrap = 0;
            if (!no_wrap) TextureBlocks(mips.tbp[n], mips.tbw[n], psm, w, h, &exact, &wrap);
            t.begin = std::min(t.begin, mips.tbp[n]);
            // The exact blocks where known, not the old range's page more: God of War II's 128x128 PSMT8H at
            // TBP 0 (blocks 0-FF) reached to 0x120, into its Z buffer at block 0x100, and every Z draw had it
            // decoded again - ~250 times a frame, most of the GPU's decode time (P, 2026-12-01).
            t.end = std::max(t.end, std::min(16384u, no_wrap ? plain : exact));
            t.wrap_full = std::max(t.wrap_full, wrap);
            // PS2HOST_GPU_RANGE_LOG: each new texture whose range the wrap fix widened (once per shape).
            static const bool range_log = std::getenv("PS2HOST_GPU_RANGE_LOG") != nullptr;
            static std::set<u64> logged;
            if (range_log && (wrap || exact > std::min(16384u, plain)) &&
                logged.insert(u64(mips.tbp[n]) | u64(mips.tbw[n]) << 14 | u64(psm) << 20 | u64(w) << 26 | u64(h) << 38).second)
                std::fprintf(stderr, "[range] tbp %X tbw %u psm %02X %ux%u level %u: plain to %X, exact to %X, wraps to %X\n",
                             unsigned(mips.tbp[n]), unsigned(mips.tbw[n]), unsigned(psm), unsigned(w), unsigned(h),
                             unsigned(n), unsigned(plain), unsigned(exact), unsigned(wrap));
        }
        b.IndexTexture(&t, true);
    } else {
        b.texture_lru.splice(b.texture_lru.begin(), b.texture_lru, t.lru);
    }
    // The part past the end of memory this primitive samples (WrapSampled): more than the texture
    // has been decoded with, and it is decoded again with that much, its blocks indexed, synced and
    // hashed from then on. Unknown (REPEAT over the edge, mipmaps, no vertices): all of it.
    if (t.wrap_full > t.wrap_end) {
        u32 needed = t.wrap_full, x1 = 0, y1 = 0;
        if (mips.count == 1 && SampledTexels(c.clamp, c.tex1, tw, th, vertices, vertex_count, &x1, &y1)) {
            u32 sampled_end = 0;
            TextureBlocks(tbp, tbw, psm, x1, y1, &sampled_end, &needed);
            needed = std::min(needed, t.wrap_full);
        }
        if (needed > t.wrap_end) {
            // PS2HOST_GPU_RANGE_LOG: each time a texture's active part past the end of memory grows - why.
            static const bool range_log = std::getenv("PS2HOST_GPU_RANGE_LOG") != nullptr;
            if (range_log)
                std::fprintf(stderr, "[range] tbp %X tbw %u psm %02X %ux%u: wrap part %X -> %X of %X (sampled to %u,%u; "
                             "clamp %llX; %s; %zu vertices)\n", unsigned(tbp), unsigned(tbw), unsigned(psm), unsigned(tw),
                             unsigned(th), unsigned(t.wrap_end), unsigned(needed), unsigned(t.wrap_full), unsigned(x1),
                             unsigned(y1), static_cast<unsigned long long>(c.clamp),
                             mips.count != 1 ? "mipmapped" : x1 ? "from the vertices" : "extent unknown", vertex_count);
            const bool was_indexed = t.indexed;
            if (was_indexed) b.IndexTexture(&t, false);
            t.wrap_end = needed;
            if (was_indexed) b.IndexTexture(&t, true);
            t.owned_seen = ~std::size_t(0);     // the images over it, again with the new part
            t.valid = false;
        }
    }
    // The GPU drawing over its blocks since it was decoded makes it out of date
    // as surely as memory written there.
    if (t.owned_seen != b.owned.size()) {
        t.over.clear();
        for (const auto& [okey, o] : b.owned)
            if ((o.begin < t.end && t.begin < o.full_end) || o.begin < t.wrap_end) t.over.push_back(&o);
        t.owned_seen = b.owned.size();
    }
    // The part past the end of memory: only a draw into the pages it wraps to (Owned::low_page_serial; all
    // of the image's drawing with PS2HOST_GPU_WRAP_ANY_DRAW=1, as before, or where it wraps further).
    static const bool wrap_any = TierESwitch("PS2HOST_GPU_WRAP_ANY_DRAW");
    // ...and of those, the pages this primitive's texels lie in (SampledWrapPages): an atlas's sprites far from
    // its wrapped rows wait for no drawing there (ZOE's explosions: ~750 decodes a picture, each after a
    // write-back of the frame). Texels another primitive reads later are checked then, against when it was
    // decoded.
    u32 need_pages = 0;
    // PS2HOST_GPU_WRAP_PER_PRIMITIVE=0: by the decoded part's reach alone (4d9cae5's rule).
    static const bool per_primitive = [] {
        const char* e = TierESwitch("PS2HOST_GPU_WRAP_PER_PRIMITIVE") ? std::getenv("PS2HOST_GPU_WRAP_PER_PRIMITIVE") : nullptr;
        return !e || std::strcmp(e, "0") != 0;
    }();
    const bool need_known = per_primitive && t.wrap_end && !wrap_any && mips.count == 1 && !t.replaced &&
                            SampledWrapPages(c, tw, th, vertices, vertex_count, &need_pages) && !(need_pages >> 31);
    // PS2HOST_GPU_WHATIF_KEEPWRAP=1: a wrapped part drawn over never decodes again (what-if ceiling, WRONG
    // pictures possible - diagnosis only).
    static const bool keep_wrap = std::getenv("PS2HOST_GPU_WHATIF_KEEPWRAP") != nullptr;
    const auto wrap_drawn = [&](const Owned* o) {
        if (keep_wrap) return false;
        if (!(o->begin < t.wrap_end && 0 < o->drawn_end)) return false;
        if (wrap_any) return true;
        if (need_known) {
            for (u32 p = 0; p < Owned::kLowPages; ++p)
                if ((need_pages >> p & 1) && o->low_page_serial[p] > t.decoded_serial) return true;
            return false;
        }
        // Of it, the blocks the decoded texels lie in (a decode in part reaches less far).
        const u32 reach = t.replaced ? t.wrap_end : t.dec_wrap_end;
        if (!reach || o->begin >= reach) return false;
        if (reach > Owned::kLowPages * 32) return true;
        for (u32 p = 0; p <= (reach - 1) / 32; ++p)
            if (o->low_page_serial[p] > t.decoded_serial) return true;
        return false;
    };
    // Why it is decoded again (PS2HOST_GPU_COUNT's decode kinds): 0 memory written / new, 1 the part grew,
    // 2 drawn over, 3 its wrapped part drawn over, 4 its wrapped part grew.
    int why = t.valid ? -1 : 0;
    if (t.wrap_end && !t.valid && why == 0 && t.decoded_serial) why = 4;
    // PS2HOST_GPU_WRAP_COMPARE=1: where the per-primitive rule keeps a texture the decoded-reach rule would
    // decode again (diagnosis).
    static const bool wrap_compare = std::getenv("PS2HOST_GPU_WRAP_COMPARE") != nullptr;
    if (wrap_compare && need_known && t.valid)
        for (const Owned* o : t.over) {
            if (!(o->drawn_serial > t.decoded_serial && o->begin < t.wrap_end && 0 < o->drawn_end) || wrap_drawn(o)) continue;
            const u32 reach = t.dec_wrap_end;
            u32 drawn = 0;
            for (u32 p = 0; reach && p <= (reach - 1) / 32 && p < Owned::kLowPages; ++p)
                if (o->low_page_serial[p] > t.decoded_serial) drawn |= 1u << p;
            if (drawn)
                std::fprintf(stderr, "[wrapcmp] prim %llu tbp %X psm %02X tex0 %llX clamp %llX tex1 %llX need %X drawn %X dec %ux%u\n",
                             (unsigned long long)prim, unsigned(tbp), unsigned(psm), (unsigned long long)c.tex0,
                             (unsigned long long)c.clamp, (unsigned long long)c.tex1, unsigned(need_pages), unsigned(drawn),
                             unsigned(t.dec_w), unsigned(t.dec_h));
        }
    // A decode out of date only by drawing into its wrapped part: the pages of it drawn since (within what
    // was decoded), for a partial re-decode below - all of them known only where the decoded part wraps into
    // memory's first 16 pages (Owned::low_page_serial).
    const bool was_valid = t.valid;
    bool main_drawn = false, wrap_unknown = false;
    u32 wrap_drawn_pages = 0;
    // A texture of the words' top bytes alone (PSMT8H, PSMT4HL, PSMT4HH) is not drawn over by a CT24 target's
    // drawing: it never writes them, and its write-back keeps them (swizzle.comp). God of War II keeps an 8-bit
    // texture (TBP 0, 128x128 PSMT8H) under a CT24 target it draws (FBP 0, FBW 2) - decoded again after each of
    // its sprites, ~260 times a frame, most of the GPU's decode time (P, 2026-12-01). (Not a depth buffer's:
    // Z24 and Z32 are one image, its format the last drawn.) PS2HOST_GPU_TOP_BYTE_OVER=1: drawn over, as before.
    static const bool top_byte_over = std::getenv("PS2HOST_GPU_TOP_BYTE_OVER") != nullptr;
    const bool top_bytes = !top_byte_over && (psm == gs::PSMT8H || psm == gs::PSMT4HL || psm == gs::PSMT4HH);
    for (const Owned* o : t.over)
        if (top_bytes && !o->depth && o->psm == gs::PSMCT24) {
            continue;
        } else if (o->drawn_serial > t.decoded_serial &&
                   ((o->begin < t.end && t.begin < o->drawn_end) || wrap_drawn(o))) {
            const bool main = o->begin < t.end && t.begin < o->drawn_end;
            // PS2HOST_GPU_OVER_LOG=<tbp, hex>: which image's drawing puts that texture out of date (200 lines).
            static const char* const over_log = std::getenv("PS2HOST_GPU_OVER_LOG");
            static int over_lines = 0;
            if (over_log && t.valid && tbp == u32(std::strtoul(over_log, nullptr, 16)) && over_lines < 200) {
                ++over_lines;
                std::fprintf(stderr, "[over] frame %llu prim %llu: tex psm %02X tbp %X drawn over by %s %X/%u/%02X "
                             "blocks %X-%X (drawn to %X)%s\n", (unsigned long long)b.frame,
                             (unsigned long long)gs::TheGs().primitives(), unsigned(psm), unsigned(tbp),
                             o->depth ? "Z" : "C", unsigned(o->fbp), unsigned(o->fbw), unsigned(o->psm),
                             unsigned(o->begin), unsigned(o->full_end), unsigned(o->drawn_end), main ? "" : " (wrap)");
            }
            if (t.valid) why = main ? 2 : 3;
            t.valid = false;
            if (main) {
                main_drawn = true;
                continue;
            }
            const u32 reach = t.replaced ? t.wrap_end : t.dec_wrap_end;
            if (!reach || reach > Owned::kLowPages * 32) {
                wrap_unknown = true;
                continue;
            }
            for (u32 p = 0; p <= (reach - 1) / 32; ++p)
                if (o->low_page_serial[p] > t.decoded_serial) wrap_drawn_pages |= 1u << p;
        }
    // PS2HOST_GPU_PARTIAL_REDECODE=0: decoded whole again (as before; tier E's reference).
    static const bool partial_redecode = [] {
        const char* e = TierESwitch("PS2HOST_GPU_PARTIAL_REDECODE") ? std::getenv("PS2HOST_GPU_PARTIAL_REDECODE") : nullptr;
        return !e || std::strcmp(e, "0") != 0;
    }();
    // Only what does not depend on the CLUT or TEXA when decoded (a palettized format's indices, CT32): the
    // texels kept were decoded with the same.
    const bool part_format = partial_redecode && mips.count == 1 && !t.replaced && Bits(c.clamp, 0, 2) < 2 &&
                             Bits(c.clamp, 2, 2) < 2 && (palette || psm == gs::PSMCT32) && t.dec_w && t.dec_h;
    // The part this primitive samples (DecodeExtent): past what the image holds, decoded again.
    u32 want_w = tw, want_h = th;
    DecodeExtent(c, tw, th, mips.count, vertices, vertex_count, &want_w, &want_h);
    const bool grows = !t.replaced && (want_w > t.dec_w || want_h > t.dec_h);   // (a replacement is all of it)
    if (t.valid && grows) {
        // Memory unchanged since: the union, decoded again (on the GPU or the CPU path below).
        want_w = std::max(want_w, t.dec_w);
        want_h = std::max(want_h, t.dec_h);
        t.valid = false;
        t.decoded = false;              // no hash shortcut: the image lacks texels this draw reads
        why = 1;
        Mutate(kMutTextureInvalid);
    }
    // A texture pack (texture_pack.h), for textures from memory - not ones the
    // GPU drew, as PCSX2 replaces none of those. Turned on or off (Tab):
    // every texture comes back once, replaced or as the game has it.
    const bool pack = texture_pack::Active() && texture_pack::Wanted(Bits(c.tex0, 20, 14));
    if (t.pack_generation != texture_pack::Generation()) {
        t.pack_generation = texture_pack::Generation();
        if (pack || t.replaced || t.tint >= 0) t.valid = t.decoded = false;
        if (!pack) t.tint = -1;         // (a tint gone: its class no longer wanted)
    }
    // A partial re-decode: of the part decoded before, the texels in the wrapped pages drawn since; and the
    // part this primitive samples past it (memory there as it is now, the rest unchanged since the decode).
    // One rectangle around both; the decoded part then the larger of the two.
    bool redecode_part = false, grow_only = false;
    u32 part_x0 = 0, part_y0 = 0, part_x1 = 0, part_y1 = 0;
    if (part_format && !pack && was_valid && !main_drawn && !wrap_unknown && (wrap_drawn_pages || grows)) {
        const u32 new_w = std::max(want_w, t.dec_w), new_h = std::max(want_h, t.dec_h);
        u32 x0 = ~0u, y0 = ~0u, x1 = 0, y1 = 0;
        if (wrap_drawn_pages)
            WrapPagesRect(tbp, tbw, psm, t.dec_w, t.dec_h, wrap_drawn_pages, &x0, &y0, &x1, &y1);
        if (new_w > t.dec_w) {          // the columns past it, all rows
            x0 = std::min(x0, t.dec_w);
            y0 = 0;
            x1 = new_w;
            y1 = new_h;
        }
        if (new_h > t.dec_h) {          // the rows past it, all columns
            x0 = 0;
            y0 = std::min(y0, t.dec_h);
            x1 = new_w;
            y1 = new_h;
        }
        if (x0 < x1 && y0 < y1) {
            redecode_part = true;
            grow_only = !wrap_drawn_pages;
            part_x0 = x0;
            part_y0 = y0;
            part_x1 = x1;
            part_y1 = y1;
            want_w = new_w;
            want_h = new_h;
        }
    }
    if (t.valid && t.pack_pending && pack) Replace(b, t);       // its file read since
    // Its replacement gone from the GPU (not drawn for a while): again.
    if (t.replaced && !b.renderer->HasReplacement(t.replacement)) t.valid = t.decoded = false;
    // Decoded on the GPU, from its copy of local memory and its CLUT, the
    // CPU's newer blocks and CLUT rows sent over first.
    bool gpu_holds_now = false;
    auto gpu_decode = [&] {
        for (auto& [okey, o] : b.owned)
            if (o.gpu_newer && ((o.dirty_begin < t.end && t.begin < o.dirty_end) || o.dirty_begin < t.wrap_end))
                WriteBack(b, o);
        Coherent(b, t.begin, t.end, true);
        if (t.wrap_end) Coherent(b, 0, t.wrap_end, true);
        ps2gpu::GsTextureDecode d;
        d.tbp = tbp;
        d.tbw = tbw;
        d.psm = psm;
        d.tw = tw;
        d.th = th;
        d.wms = Bits(c.clamp, 0, 2);
        d.wmt = Bits(c.clamp, 2, 2);
        d.minu = Bits(c.clamp, 4, 10);
        d.maxu = Bits(c.clamp, 14, 10);
        d.minv = Bits(c.clamp, 24, 10);
        d.maxv = Bits(c.clamp, 34, 10);
        d.texa_lo = u32(texa & 0x80FF);
        d.ta1 = Bits(texa, 32, 8);
        d.csa = Bits(c.tex0, 56, 5);
        d.levels = mips.count;
        for (u32 n = 0; n < mips.count; ++n) {
            d.level_tbp[n] = mips.tbp[n];
            d.level_tbw[n] = mips.tbw[n];
        }
        if (want_w < tw || want_h < th) {
            d.decode_w = want_w;
            d.decode_h = want_h;
        }
        if (redecode_part) {
            d.part_x0 = part_x0;
            d.part_y0 = part_y0;
            d.part_x1 = part_x1;
            d.part_y1 = part_y1;
        }
        t.dec_w = want_w;
        t.dec_h = want_h;
        if (t.wrap_end && mips.count == 1) {
            u32 dec_end = 0, dec_wrap = 0;
            TextureBlocks(tbp, tbw, psm, want_w, want_h, &dec_end, &dec_wrap);
            t.dec_wrap_end = std::min(t.wrap_end, dec_wrap);
        } else {
            t.dec_wrap_end = t.wrap_end;
        }
        ++b.partial_texels[0];
        b.partial_texels[1] += u64(want_w) * want_h;
        b.partial_texels[2] += u64(tw) * th;
        // Through the GPU's CLUT, its rows the GPU lacks sent over first - or, palette, its indices alone.
        d.clut = nullptr;
        d.indices = palette;
        if (clut_rows && !palette) {
            b.renderer->ClutRows(gs::TheGs().Clut().data(), b.clut_cpu & ~b.clut_gpu);
            b.clut_gpu |= b.clut_cpu;
        }
        Mutate(kMutClutRows);
        // Its own blocks (one wrapping past the end of memory: from 0 on too) - not every decode under the trace.
        TraceBlocks(b, t.wrap_end ? 0 : t.begin, t.end,
                    "texture decoded on the GPU: tbp %X tbw %u psm %02X %ux%u (blocks %X-%X)%s",
                    unsigned(tbp), unsigned(tbw), unsigned(psm), unsigned(tw), unsigned(th), unsigned(t.begin),
                    unsigned(t.end), tbp >= 0x3F00 ? " <- near the end of memory" : "");
        b.renderer->TextureFromMemory(t.renderer_key, d);
        // PS2HOST_GPU_TEXDUMP=TBP (hex): each decode of a texture there, as the
        // GPU has it, to gpu_tex_<n>_<primitive>.bmp (the CPU's beside it as
        // cpu_tex_<n>.bmp) - what a draw sampled, against the GS model.
        // (The switches read once: a decode is dozens of times a frame.)
        // PS2HOST_GPU_TEXDUMP_FROM=<frame>: none before that frame; each with its frame, the CLUT the draw
        // reads (palette: indices decoded, the CLUT looked up in the draw; else baked) and the GS model's first
        // entries there (God of War II's HUD under --gpu, a flat brown box every other picture, 2026-11-25).
        static const char* const texdump = std::getenv("PS2HOST_GPU_TEXDUMP");
        static const unsigned long long texdump_from =
            std::getenv("PS2HOST_GPU_TEXDUMP_FROM") ? std::strtoull(std::getenv("PS2HOST_GPU_TEXDUMP_FROM"), nullptr, 10) : 0;
        static const bool count_decodes = std::getenv("PS2HOST_GPU_COUNT") != nullptr;
        if (const char* want = texdump) {
            static int dumped = 0;
            if (tbp == u32(std::strtoul(want, nullptr, 16)) && dumped < 64 && b.frame >= texdump_from) {
                std::vector<u32> pixels;
                u32 w = 0, h = 0;
                if (b.renderer->ReadTexture(t.renderer_key, &pixels, &w, &h)) {
                    const std::string n = std::to_string(dumped) + "_" + std::to_string(gs::TheGs().primitives());
                    if (std::FILE* raw = std::fopen(("gpu_tex_" + n + ".rgba").c_str(), "wb")) { std::fwrite(pixels.data(), 4, pixels.size(), raw); std::fclose(raw); }
                    std::fprintf(stderr, "[texdump] %s: frame %llu %ux%u psm %02X, %s\n", n.c_str(),
                                 (unsigned long long)b.frame, unsigned(w), unsigned(h), unsigned(psm),
                                 gpu_holds_now ? "from the GPU's memory" : "from the CPU's");
                    const auto& clut = gs::TheGs().Clut();
                    const u32 csa = Bits(c.tex0, 56, 5) % 16;
                    std::fprintf(stderr, "[texdump]   cbp %X csa %u cld %u %s; rows %04X, model's %04X, GPU's %04X; "
                                 "model's entries %08X %08X %08X %08X\n", unsigned(Bits(c.tex0, 37, 14)), unsigned(csa),
                                 unsigned(Bits(c.tex0, 61, 3)), palette ? "palette" : "baked", unsigned(clut_rows),
                                 unsigned(b.clut_cpu), unsigned(b.clut_gpu), unsigned(clut[csa * 16]),
                                 unsigned(clut[csa * 16 + 1]), unsigned(clut[csa * 16 + 2]), unsigned(clut[csa * 16 + 3]));
                    // Where its blocks stand: its range, the state of the first 0x60 blocks (where a
                    // texture past the end of memory wraps to), the GPU images over them.
                    std::string states;
                    for (u32 i = 0; i < 0x60; ++i)
                        states += b.blocks[i] == Bridge::kCpuNewer ? 'C' : b.blocks[i] == Bridge::kGpuNewer ? 'G' : '.';
                    std::fprintf(stderr, "[texdump]   blocks %X-%X; blocks 0-5F: %s\n", unsigned(t.begin),
                                 unsigned(t.end), states.c_str());
                    for (const auto& [okey, o] : b.owned)
                        if (o.begin < 0x60 || o.full_end > 16384)
                            std::fprintf(stderr, "[texdump]   image %s %X/%u/%02X %ux%u blocks %X-%X (to %X), %s dirty %X-%X\n",
                                         o.depth ? "Z" : "C", unsigned(o.fbp), unsigned(o.fbw), unsigned(o.psm),
                                         unsigned(o.width), unsigned(o.height), unsigned(o.begin), unsigned(o.end),
                                         unsigned(o.full_end), o.gpu_newer ? "GPU newer," : "",
                                         unsigned(o.dirty_begin), unsigned(o.dirty_end));
                }
                ++dumped;
            }
        }
        if (count_decodes) {
            char key[96];
            std::snprintf(key, sizeof key, "psm %02X tbp %04X tbw %u %ux%u clutrows %d why %d%s known %d need %X",
                          unsigned(psm), unsigned(tbp), unsigned(tbw), unsigned(tw), unsigned(th),
                          int((clut_rows & ~b.clut_cpu) != 0), why, palette ? " palette" : "", int(need_known),
                          unsigned(need_pages));
            ++g_decode_kinds[key];
        }
        t.decoded_serial = b.serial;
        ++b.gpu_decodes;
    };
    // A texture a port maps its own icon onto (texture_pack::OverrideWanted: prompts' MapCell / MapTexture), or one
    // a probed draw read (PS2HOST_GS_DRAW_PROBE): named from its real texels even where the GPU has the newest -
    // read back (the CPU path's Sync) instead of decoded there unseen. God of War II's QTE buttons (P1 2026-12-09):
    // each symbol sent into the same blocks the GPU way, the CPU's stale copy named all four alike. Rare (a HUD's
    // few textures of a mapped size), so the read-back's wait is too.
    const bool probe_wanted = g_draw_probe && mips.count == 1 && TheDrawProbe().want.count(ProbeKey(c.tex0));
    if (probe_wanted && TheDrawProbe().forced.insert(ProbeKey(c.tex0)).second) t.valid = false;
    const bool read_back = probe_wanted || (pack && texture_pack::ReadBack(Bits(c.tex0, 20, 14), Bits(c.tex0, 0, 14)));
    // The GPU has newer blocks, or the CLUT rows it reads are only there:
    // decoded there without a look at the CPU's copy.
    if (!t.valid && !(read_back && !(!palette && (clut_rows & ~b.clut_cpu))) && (GpuHolds(b, t.begin, t.end) || (t.wrap_end && GpuHolds(b, 0, t.wrap_end)) ||
                     (!palette && (clut_rows & ~b.clut_cpu)))) {
        Timed timed(Section::GpuSync);
        const TimelineStep step("sync: a texture decoded on the GPU");
        gpu_holds_now = true;
        // PS2HOST_GPU_CLUT_LOG: a decode through CLUT rows only the GPU has (a GPU-way load's), 200 lines.
        static const char* const clut_log = std::getenv("PS2HOST_GPU_CLUT_LOG");
        static const unsigned long long clut_log_from = clut_log ? std::strtoull(clut_log, nullptr, 10) : 0;
        static int clut_use_lines = 0;
        static const int clut_use_max = std::getenv("PS2HOST_GPU_CLUT_LOG_MAX")
                                        ? std::atoi(std::getenv("PS2HOST_GPU_CLUT_LOG_MAX")) : 200;
        if (clut_log && b.frame >= clut_log_from && (clut_rows & ~b.clut_cpu) && clut_use_lines < clut_use_max) {
            ++clut_use_lines;
            std::fprintf(stderr, "[clutuse] frame %llu prim %llu: psm %02X blocks %X-%X %ux%u cbp %X csa %u; rows %04X "
                         "model %04X gpu %04X; key %llX\n", (unsigned long long)b.frame,
                         (unsigned long long)gs::TheGs().primitives(), unsigned(psm), unsigned(t.begin),
                         unsigned(t.end), unsigned(tw), unsigned(th), unsigned(Bits(c.tex0, 37, 14)),
                         unsigned(Bits(c.tex0, 56, 5)), unsigned(clut_rows), unsigned(b.clut_cpu),
                         unsigned(b.clut_gpu), (unsigned long long)t.renderer_key);
        }
        // A transfer's pending patch first, as for a CLUT load the GPU way (LoadClut): the decode reads the
        // GPU's memory copy.
        if (!b.patch.blocks.empty()) {
            static int told = 0;
            if (told < 20) {
                ++told;
                std::fprintf(stderr, "[gpu] a texture decoded on the GPU (tbp %X) with a transfer's patch pending "
                             "(%zu blocks): applied first (frame %llu)\n", unsigned(t.begin),
                             b.patch.blocks.size(), (unsigned long long)b.frame);
            }
            ApplyPatch(b);
        }
        gpu_decode();
        t.replaced = t.pack_pending = false;
        t.tint = -1;                    // (not named)
        b.Validated(&t);
        t.decoded = false;              // the CPU's copy was not read: no hash to compare
    }
    if (!t.valid) {
        Timed timed(Section::GpuSync);
        const TimelineStep step("sync: a texture from the CPU");
        // Its content hash stands for all of it: decoded whole (gpu_decode) - unless only the part sampled grew
        // (memory unchanged since the decode: the texels kept are right).
        if (!grow_only) redecode_part = false;
        b.cause = 0;
        const u64 before = b.downloads;
        Sync(b, t.begin, t.end, false);
        if (t.wrap_end) Sync(b, 0, t.wrap_end, false);
        if (b.downloads != before) b.texture_downloads[psm << 16 | tbw] += b.downloads - before;
        // Games send the same texels again and again (Burnout 3 its textures
        // every frame, through PATH3): decoded again only if its blocks hold
        // something else than when it was last decoded.
        u64 content = Hash(gs::TheGs().memory.data() + std::size_t(t.begin) * 256,
                           std::size_t(t.end - t.begin) * 256);
        if (t.wrap_end)
            content ^= Hash(gs::TheGs().memory.data(), std::size_t(t.wrap_end) * 256) * 0x9E3779B97F4A7C15ull;
        // Something else: decoded on the GPU all the same (texel by texel on
        // the CPU, the race's streamed textures were a twelfth of the GS
        // thread), the hash kept to compare the next time.
        // (PS2HOST_GS_DRAW_PROBE: a texture a probed draw read, decoded whole once and dumped below.)
        const bool probe_whole = g_draw_probe && mips.count == 1 && TheDrawProbe().want.count(ProbeKey(c.tex0)) &&
                                 (want_w < tw || want_h < th || t.dec_w < tw || t.dec_h < th || !t.decoded ||
                                  !TheDrawProbe().dumped.count(std::to_string(ProbeKey(c.tex0)) + "/" +
                                                               std::to_string(content)));
        if (probe_whole) want_w = tw, want_h = th;
        // Other texels than its image holds, decoded under this key before (Cached::kept): that image taken back,
        // with the part it holds - no decode. Not with a texture pack (its replacements by name) or a probe.
        static const bool keep_off = [] {
            const char* e = std::getenv("PS2HOST_GPU_TEXTURE_KEEP");
            return e && *e == '0';
        }();
        const bool keeping = !keep_off && !pack && !t.replaced && !probe_whole && !redecode_part;
        bool taken_back = false;
        if (keeping && (!t.decoded || content != t.content)) {
            for (std::size_t i = 0; i < t.kept.size(); ++i) {
                Cached::Kept& k = t.kept[i];
                if (k.content != content || k.wrap_end != t.wrap_end || k.dec_w < want_w || k.dec_h < want_h) continue;
                const Cached::Kept now{t.content, t.renderer_key, t.dec_w, t.dec_h, t.dec_wrap_end, t.wrap_end};
                t.renderer_key = k.renderer_key;
                t.dec_w = k.dec_w;
                t.dec_h = k.dec_h;
                t.dec_wrap_end = k.dec_wrap_end;
                t.content = content;
                if (t.decoded) {
                    k = now;                            // the image it had, kept in its place
                } else {
                    b.renderer->ReleaseTexture(now.renderer_key);   // decoded from the GPU's memory: no hash to keep
                    t.kept.erase(t.kept.begin() + std::ptrdiff_t(i));
                }
                Mutate(kMutNewTexture);
                ++b.taken_back;
                taken_back = true;
                break;
            }
        }
        if (!taken_back &&
            (probe_whole || !t.decoded || content != t.content || want_w > t.dec_w || want_h > t.dec_h)) {
            if (t.decoded && content == t.content) {    // the same texels: the image's part kept, grown
                want_w = std::max(want_w, t.dec_w);
                want_h = std::max(want_h, t.dec_h);
            } else if (keeping && t.decoded) {
                // Other texels: the image it has kept, these into a new one.
                if (t.kept.size() == Cached::kKept) {
                    b.renderer->ReleaseTexture(t.kept.front().renderer_key);
                    t.kept.erase(t.kept.begin());
                    ++b.kept_let_go;
                }
                t.kept.push_back(Cached::Kept{t.content, t.renderer_key, t.dec_w, t.dec_h, t.dec_wrap_end, t.wrap_end});
                t.renderer_key = b.next_texture++;
                Mutate(kMutNewTexture);
            }
            t.replaced = t.pack_pending = false;
            // PS2HOST_TEXTURE_DUMP=<folder>: each texture the first time it
            // is decoded, named as a pack's replacement for it would be
            // (<name>.bmp; a pack wants it as .png or .dds) - to make one.
            static const char* dump_dir = std::getenv("PS2HOST_TEXTURE_DUMP");
            if (pack || dump_dir || probe_whole)
                t.pack_name = texture_pack::NameOf(gs::TheGs().memory, c.tex0, c.clamp, texa,
                                                   gs::TheGs().Clut().data());
            t.tint = pack ? texture_pack::TintFor(t.pack_name, &t.tint_reference) : -1;
            // PS2HOST_TINT_LOG=1: each texture named for a port's overrides, with its tint (200 lines).
            static const bool tint_log = std::getenv("PS2HOST_TINT_LOG") != nullptr;
            static int tint_lines = 0;
            if (tint_log && pack && tint_lines < 200) {
                ++tint_lines;
                std::fprintf(stderr, "[tint] frame %llu: named %s at tbp %X: tint %d\n", (unsigned long long)b.frame,
                             t.pack_name.Text().c_str(), unsigned(tbp), int(t.tint));
            }
            if (!pack || !Replace(b, t)) {
                // Cells painted over (texture_pack::SetCells - keyboard & mouse prompts, the maintainer 2026-12-09):
                // decoded whole, read back, the cells painted, sent again. Only such a texture (a menu's atlas,
                // decoded when its memory changes), so the read-back's wait is rare.
                std::vector<texture_pack::Cell> cells;
                const bool painted = pack && mips.count == 1 && texture_pack::CellsFor(t.pack_name, &cells);
                if (painted) want_w = tw, want_h = th;
                gpu_decode();
                std::vector<u32> texels;
                u32 cw = 0, ch = 0;
                if (painted && b.renderer->ReadTexture(t.renderer_key, &texels, &cw, &ch)) {
                    texture_pack::PaintCells(cells, &texels, cw, ch);
                    b.renderer->UploadTexture(t.renderer_key, texels.data(), cw, ch);
                }
            } else {
                t.dec_w = tw, t.dec_h = th;         // a replacement stands for all of it
            }
            static std::set<std::string> dumped;
            std::vector<u32> pixels;
            u32 w = 0, h = 0;
            if (dump_dir && !t.replaced && dumped.insert(t.pack_name.Text()).second &&
                b.renderer->ReadTexture(t.renderer_key, &pixels, &w, &h))
                WriteBmp(std::string(dump_dir) + "/" + t.pack_name.Text() + ".bmp", pixels, w, w, h, true);
            if (probe_whole) {
                DrawProbe& p = TheDrawProbe();
                std::vector<u32> whole;
                u32 ww = 0, wh = 0;
                p.dumped.insert(std::to_string(ProbeKey(c.tex0)) + "/" + std::to_string(content));
                if (b.renderer->ReadTexture(t.renderer_key, &whole, &ww, &wh)) {
                    const std::string file = p.dir + "/" + t.pack_name.Text() + "_full.bmp";
                    WriteBmp(file, whole, ww, ww, wh, true);
                    std::fprintf(stderr, "[probe] frame %llu: tbp %X %ux%u%s whole -> %s\n",
                                 (unsigned long long)b.frame, unsigned(tbp), unsigned(ww), unsigned(wh),
                                 t.replaced ? " (a pack's replacement)" : "", file.c_str());
                }
            }
            t.content = content;
            ++b.decodes;
        } else {
            ++b.unchanged;
            t.decoded_serial = b.serial;
            static const char* const kept_dump = std::getenv("PS2HOST_GPU_TEXDUMP");
            if (kept_dump && tbp == u32(std::strtoul(kept_dump, nullptr, 16)))
                std::fprintf(stderr, "[texdump] frame %llu prim %llu: memory the same, the decode kept (%s)\n",
                             (unsigned long long)b.frame, (unsigned long long)gs::TheGs().primitives(),
                             palette ? "palette" : "baked");
        }
        b.Validated(&t);
        t.decoded = true;
    }
    const u64 renderer_key = t.renderer_key;
    // PS2HOST_GPU_PRIM_LOG=<first>-<last>: each primitive's texture there (diagnosis).
    static const std::pair<u64, u64> prim_log = [] {
        unsigned long long lo = 1, hi = 0;
        if (const char* e = std::getenv("PS2HOST_GPU_PRIM_LOG")) std::sscanf(e, "%llu-%llu", &lo, &hi);
        return std::make_pair(u64(lo), u64(hi));
    }();
    if (prim >= prim_log.first && prim <= prim_log.second) {
        std::fprintf(stderr, "[prim]   wrap_end %X wrap_full %X dec_wrap_end %X need_known %d need_pages %X tex1 %llX\n",
                     unsigned(t.wrap_end), unsigned(t.wrap_full), unsigned(t.dec_wrap_end), int(need_known),
                     unsigned(need_pages), (unsigned long long)c.tex1);
        for (std::size_t i = 0; i < vertex_count; ++i)
            std::fprintf(stderr, "[prim]   v%zu xy %.2f,%.2f stq %.6f %.6f %.6f -> texel %.3f,%.3f\n", i, vertices[i].x,
                         vertices[i].y, vertices[i].s, vertices[i].t, vertices[i].q,
                         vertices[i].s / vertices[i].q * tw, vertices[i].t / vertices[i].q * th);
        for (const Owned* o : t.over) {
            std::fprintf(stderr, "[prim]   over %X/%u/%02X begin %X drawn_serial %llu low:", unsigned(o->fbp),
                         unsigned(o->fbw), unsigned(o->psm), unsigned(o->begin), (unsigned long long)o->drawn_serial);
            for (u32 p = 0; p < Owned::kLowPages; ++p) std::fprintf(stderr, " %llu", (unsigned long long)o->low_page_serial[p]);
            std::fprintf(stderr, "\n");
        }
    }
    if (prim >= prim_log.first && prim <= prim_log.second)
        std::fprintf(stderr, "[prim] %llu tex0 %llX clamp %llX texa %llX key %llX renderer %llu palette %d why %d "
                     "dec %ux%u valid-before-decode? decoded_serial %llu serial %llu clut_loads %llu gpu_decodes %llu\n",
                     (unsigned long long)prim, (unsigned long long)c.tex0, (unsigned long long)c.clamp,
                     (unsigned long long)texa, (unsigned long long)key, (unsigned long long)t.renderer_key, int(palette),
                     why, unsigned(t.dec_w), unsigned(t.dec_h), (unsigned long long)t.decoded_serial,
                     (unsigned long long)b.serial, (unsigned long long)gs::TheGs().clut_loads(),
                     (unsigned long long)b.gpu_decodes);
    // Decoded in part: OnDraw's fast path checks each primitive against what the image holds.
    if (partial) *partial = !t.replaced && (t.dec_w < tw || t.dec_h < th) ? &t : nullptr;
    if (wrap_end_out) *wrap_end_out = t.wrap_end;
    if (tinted_out) *tinted_out = t.tint >= 0 ? &t : nullptr;
    // Keep the cache bounded: the least recently used go (4,096: a race keeps
    // over 2,048 about, and each one evicted came back decoded again).
    // Diagnostic: PS2HOST_GPU_TEXTURE_CAP=<n> a smaller cap, evictions in a short run (report 191982: glitches
    // only after hours, when the 4,096 are reached - P1, 2026-12-09).
    static const std::size_t cap = [] {
        const char* e = std::getenv("PS2HOST_GPU_TEXTURE_CAP");
        const long long n = e ? std::atoll(e) : 0;
        return n > 0 ? std::size_t(n) : std::size_t(4096);
    }();
    while (b.textures.size() > cap) {
        const u64 old = b.texture_lru.back();
        b.texture_lru.pop_back();
        auto found = b.textures.find(old);
        if (found != b.textures.end()) {
            Mutate(kMutEvict);
            b.renderer->ReleaseTexture(found->second.renderer_key);
            for (const Cached::Kept& k : found->second.kept) b.renderer->ReleaseTexture(k.renderer_key);
            b.IndexTexture(&found->second, false);
            b.textures.erase(found);
        }
    }
    (void)tw;
    return renderer_key;
}

// ------------------------------------------------------------------ both

ps2gpu::GsVertex Convert(const gs::Vertex& v, bool fst, u32 tw, u32 th) {
    ps2gpu::GsVertex out{};
    out.x = v.x;
    out.y = v.y;
    out.z = v.z;                    // clamped to the depth format by the caller
    out.r = v.r;
    out.g = v.g;
    out.b = v.b;
    out.a = v.a;
    out.fog = v.fog;
    if (fst) {
        // TW and TH are powers of two: dividing by 16 and by them is scaling
        // by a power of two, which the reciprocal does exactly.
        out.s = float(v.u) * (1.0f / float(16 * tw));
        out.t = float(v.v) * (1.0f / float(16 * th));
        out.q = 1.0f;
    } else {
        out.s = v.s;
        out.t = v.t;
        out.q = v.q;
    }
    return out;
}

/* A primitive as triangles: sprites as two (the second vertex's colour), lines
   and points as one pixel wide quads. */
std::size_t Triangles(const gs::Gs::DrawCall& call, bool fst, u32 tw, u32 th, ps2gpu::GsVertex* v, bool* gouraud) {
    const u32 type = u32(call.prim & 7);
    auto quad = [&](ps2gpu::GsVertex a, ps2gpu::GsVertex b) {
        ps2gpu::GsVertex ab = b, ba = b;
        ab.x = b.x; ab.y = a.y; ab.t = a.t;
        ba.x = a.x; ba.y = b.y; ba.s = a.s;
        a.r = b.r; a.g = b.g; a.b = b.b; a.a = b.a; a.fog = b.fog; a.z = b.z;   // flat: the second vertex's, Z too
        v[0] = a; v[1] = ab; v[2] = ba; v[3] = ab; v[4] = b; v[5] = ba;
        *gouraud = true;
        return std::size_t(6);
    };
    if (type == 6 && call.count >= 2)
        return quad(Convert(call.vertices[0], fst, tw, th), Convert(call.vertices[1], fst, tw, th));
    // Lines and points as the software GS draws them: a pixel per step along
    // the major axis, at the line's position rounded, both ends included. A
    // pixel n is sampled at n, so the band [p - 0.5, p + 0.5) across the line
    // holds exactly the rounded pixel, and the ends reach half a pixel past.
    if (type == 0 && call.count >= 1) {             // a point: its pixel
        ps2gpu::GsVertex a = Convert(call.vertices[call.count - 1], fst, tw, th), b = a;
        a.x -= 0.5f;
        a.y -= 0.5f;
        b.x += 0.5f;
        b.y += 0.5f;
        return quad(a, b);
    }
    if ((type == 1 || type == 2) && call.count >= 2) {   // a line: a band one pixel across
        ps2gpu::GsVertex a = Convert(call.vertices[0], fst, tw, th), b = Convert(call.vertices[1], fst, tw, th);
        const bool flat = std::fabs(b.x - a.x) >= std::fabs(b.y - a.y);
        float& a_major = flat ? a.x : a.y;
        float& b_major = flat ? b.x : b.y;
        const float reach = b_major >= a_major ? 0.5f : -0.5f;
        a_major -= reach;
        b_major += reach;
        ps2gpu::GsVertex a0 = a, a1 = a, b0 = b, b1 = b;
        if (flat) { a0.y -= 0.5f; b0.y -= 0.5f; a1.y += 0.5f; b1.y += 0.5f; }
        else { a0.x -= 0.5f; b0.x -= 0.5f; a1.x += 0.5f; b1.x += 0.5f; }
        v[0] = a0; v[1] = b0; v[2] = a1; v[3] = b0; v[4] = b1; v[5] = a1;
        return 6;
    }
    if (call.count >= 3) {
        for (int i = 0; i < 3; ++i) v[i] = Convert(call.vertices[i], fst, tw, th);
        return 3;
    }
    return 0;
}

void WriteBmp(const std::string& path, const std::vector<u32>& rgba, u32 stride, u32 w, u32 h, bool alpha);

/* PS2HOST_GPU_DUMP_FRAME: the target drawing just left, as it stands. */
void DumpPass(Bridge& s, const std::tuple<u32, u32, u32>& target) {
    const auto [fbp, fbw, psm] = target;
    std::vector<u32> pixels;
    u32 w = 0, h = 0;
    if (!s.renderer->ReadTarget(fbp, fbw, psm, &pixels, &w, &h)) return;
    char name[96];
    std::snprintf(name, sizeof name, "/pass_%03u_%X_%u_%02X.bmp", unsigned(s.pass), unsigned(fbp), unsigned(fbw),
                  unsigned(psm));
    WriteBmp(s.dump_passes + name, pixels, w, std::min(w, 640u), std::min(h, 512u));
}

/* A buffer starting inside another's drawing, at the same width and format
   and a whole row of pages down: that one's image, `offset` rows lower -
   drawn into and sampled at the internal resolution, not a second image
   reconciled with it through memory (at 1x). Burnout 3's splitscreen draws
   player 2's post effects into a frame based at the picture's row 224. */
/* `across`, when given: a target whole pages across into another too (its
   pixels that many to the right) - Burnout 3's glow draws into the second
   page column of its 128-wide strip buffer (D3 of D2). */
Owned* Containing(Bridge& b, u32 fbp, u32 fbw, u32 psm, u32* offset, u32* across = nullptr) {
    // PS2HOST_GPU_NO_CONTAINING=1: each buffer an image of its own (comparisons).
    static const bool off = std::getenv("PS2HOST_GPU_NO_CONTAINING") != nullptr;
    if (off) return nullptr;
    // Inside what a buffer of that width has drawn (in any format), not
    // only its memory: buffers laid end to end (Burnout 3's glow chain,
    // 128x128 each) stay apart.
    const u32 block = fbp * 32;
    bool inside = false;
    for (const auto& [key, o] : b.owned)
        if (!o.depth && o.fbw == fbw && o.begin <= block && block < o.drawn_end) {
            inside = true;
            break;
        }
    if (!inside) return nullptr;
    Owned* best = nullptr;
    for (auto& [key, o] : b.owned) {
        if (o.depth || o.fbw != fbw || o.psm != psm || o.fbp >= fbp) continue;
        const u32 pages_across = (fbp - o.fbp) % std::max(1u, fbw);
        if (pages_across && !across) continue;
        const u32 rows = (fbp - o.fbp) / std::max(1u, fbw) * (Is16(psm) ? 64 : 32);
        if (rows >= o.height || (best && o.fbp < best->fbp)) continue;
        best = &o;
        *offset = rows;
        if (across) *across = pages_across * 64;
    }
    static std::set<std::tuple<u32, u32, u32>> told;
    if (best && told.insert(std::make_tuple(fbp, fbw, psm)).second)
        std::fprintf(stderr, "[gpu] %X/%u/%02X drawn inside %X, %u rows down\n", unsigned(fbp), unsigned(fbw),
                     unsigned(psm), unsigned(best->fbp), unsigned(*offset));
    return best;
}

/* The pixel of an image a word of local memory is ((x | y << 16) + 1; 0
   none): an image's layout inverted, made once a layout (Shuffle). */
struct WordPixels {
    std::tuple<u32, u32, u32, u32, u32> key{~0u, 0, 0, 0, 0};
    std::vector<u32> pixel;
    const std::vector<u32>& For(u32 bp, u32 bw, u32 psm, u32 width, u32 height) {
        const auto k = std::make_tuple(bp, bw, psm, width, height);
        if (k == key) return pixel;
        key = k;
        pixel.assign(1u << 20, 0);
        for (u32 y = 0; y < height; ++y)
            for (u32 x = 0; x < width; ++x) {
                u32 nibble = 0;
                pixel[(gs::Memory::Address(bp, bw, x, y, psm, &nibble) >> 2) & ((1u << 20) - 1)] = (x | y << 16) + 1;
            }
        return pixel;
    }
};

/* The renderer's DrawTriangles calls (DrawOn), for the fast path's
   DrawTrianglesAgain: its state the last one drawn only if nothing has
   drawn since. */
u64 g_draws = 0;
// Which draw came last (DrawOn's `site`), and for the fast-path primitives whose state was not the renderer's last
// draw, which one came between (the run count's split, 2026-12-02): 0 the fast path, 1/2 COLCLAMP 0 wrapped (up,
// down), 3 a shuffle's depth quad, 4 the slow path, 5 the slow path's depth copy.
int g_last_draw_site = 0;
u64 g_run_broken_by[8] = {};

void DrawOn(Bridge& s, const ps2gpu::GsDrawState& state, const ps2gpu::GsVertex* v, std::size_t n, int site) {
    ++g_draws;
    g_last_draw_site = site;
    s.renderer->DrawTriangles(state, v, n);
}

/* COLCLAMP 0 - the blend's result taken modulo 256 - for an additive blend (Cs * FIX / 128 + Cd, FIX at most
   0x80) the blender cannot do: it clamps. Where every channel written adds 128 or more (k), the GS's sum wraps
   to Cd - (256 - k) whenever Cd >= 256 - k: drawn as that subtraction (Cd - Cs', the blender's REVERSE_SUBTRACT;
   Cs' = 256 - k), the rest as they are - God of War II's shadow volumes count in G, front faces +1, back faces
   +0xFF (= -1); clamped, every back face left its pixel in shadow and the shadows were the volumes' whole
   outlines, coarse blocks (the maintainer's session 2026-12-01; the software GS and PCSX2 right). Exact but where
   a count would go below 0 or past 255 (then the GS wraps, the blender clamps). False where it does not apply
   (other blends, a partly masked channel, not triangles): drawn as before. */
/* Whether DrawWrapped may draw a state's primitives otherwise than DrawOn (COLCLAMP 0): an additive FIX blend of
   the vertex colour. Any other state with COLCLAMP 0 is drawn as with COLCLAMP 1 - so the fast path takes it. */
bool MayWrap(const ps2gpu::GsDrawState& state) {
    using ps2gpu::BlendAlpha;
    using ps2gpu::BlendColour;
    return state.blend && state.a == BlendColour::Source && state.b == BlendColour::Zero &&
           state.c == BlendAlpha::Fix && state.d == BlendColour::Dest && state.fix <= 0x80 && !Is16(state.psm) &&
           !state.textured && !state.fog;                       // (Cs the vertex colour as it is)
}

bool DrawWrapped(Bridge& s, const ps2gpu::GsDrawState& state, const ps2gpu::GsVertex* v, std::size_t n) {
    using ps2gpu::BlendAlpha;
    using ps2gpu::BlendColour;
    if (!MayWrap(state) || n % 3 != 0) return false;
    // The channels written: each byte of FBMSK all kept or all written.
    bool written[3];
    for (int ch = 0; ch < 3; ++ch) {
        const u32 bits = (state.fbmsk >> (8 * ch)) & 0xFFu;
        if (bits != 0 && bits != 0xFFu) return false;
        written[ch] = bits == 0 && !(state.psm == gs::PSMCT24 && ch > 2);
    }
    const auto add = [&](u8 c) { return (u32(c) * state.fix) >> 7; };
    static thread_local std::vector<ps2gpu::GsVertex> up, down;
    up.clear();
    down.clear();
    for (std::size_t t = 0; t < n; t += 3) {
        bool wraps = true, any = false;
        for (std::size_t i = t; i < t + 3 && wraps; ++i)
            for (int ch = 0; ch < 3; ++ch) {
                if (!written[ch]) continue;
                any = true;
                const u8 c = ch == 0 ? v[i].r : ch == 1 ? v[i].g : v[i].b;
                if (add(c) < 128) wraps = false;
            }
        if (!wraps || !any) {
            up.insert(up.end(), v + t, v + t + 3);
            continue;
        }
        for (std::size_t i = t; i < t + 3; ++i) {
            ps2gpu::GsVertex w = v[i];
            if (written[0]) w.r = u8(256u - add(v[i].r));
            if (written[1]) w.g = u8(256u - add(v[i].g));
            if (written[2]) w.b = u8(256u - add(v[i].b));
            down.push_back(w);
        }
    }
    if (down.empty()) return false;
    if (!up.empty()) DrawOn(s, state, up.data(), up.size(), 1);
    ps2gpu::GsDrawState sub = state;            // (0 - Cs') * 0x80 / 128 + Cd
    sub.a = BlendColour::Zero;
    sub.b = BlendColour::Source;
    sub.fix = 0x80;
    DrawOn(s, sub, down.data(), down.size(), 2);
    return true;
}

/* A sprite's Z into its own colour target's memory (OnDraw's z_as_colour),
   drawn into that target itself: a Z format's page is a 32-bit colour
   page with its 32x16 quarters swapped (the block index's bits 3 and 4), so
   each quarter of the sprite is drawn, as the Z's bytes, where its memory is
   in the target - not into an image of its own in the Z format, which the
   target and it then took turns to bring up to date through memory. The
   race's glow lays its threshold down so, 32 columns as colour and the 32
   next to them as Z: twenty such sprites a frame, each a write-back and a
   reload of both (~110 a frame). Only a sprite of one Z, the target's own
   32-bit image, the view and the target over the same pages - checked by
   each quarter's corners. False: drawn as before. */
bool ZIntoColour(Bridge& s, Owned& target, const ps2gpu::GsDrawState& state, u32 zpsm, const ps2gpu::GsVertex* v,
                 std::size_t n, int x_offset, int y_offset) {
    static const bool off = std::getenv("PS2HOST_GPU_Z_VIEWS") != nullptr;
    if (off || !state.sprite_prim || n != 6 || (zpsm != gs::PSMZ24 && zpsm != gs::PSMZ32)) return false;
    if (target.psm != gs::PSMCT32 || target.fbp != state.fbp || target.fbw != state.fbw) return false;
    for (std::size_t i = 1; i < n; ++i)
        if (v[i].z != v[0].z) return false;
    // In the Z's own view: the target's pixels moved back (Containing).
    float lx = v[0].x, hx = v[0].x, ly = v[0].y, hy = v[0].y;
    for (std::size_t i = 1; i < n; ++i) {
        lx = std::min(lx, v[i].x);
        hx = std::max(hx, v[i].x);
        ly = std::min(ly, v[i].y);
        hy = std::max(hy, v[i].y);
    }
    lx -= float(x_offset), hx -= float(x_offset), ly -= float(y_offset), hy -= float(y_offset);
    // The pixels it covers (their centres inside), inside the scissor.
    const int x0 = std::max(int(std::ceil(lx - 0.5f)), state.scissor_x0 - x_offset);
    const int x1 = std::min(int(std::ceil(hx - 0.5f)), state.scissor_x1 + 1 - x_offset);
    const int y0 = std::max(int(std::ceil(ly - 0.5f)), state.scissor_y0 - y_offset);
    const int y1 = std::min(int(std::ceil(hy - 0.5f)), state.scissor_y1 + 1 - y_offset);
    if (x0 < 0 || y0 < 0) return false;
    if (x1 <= x0 || y1 <= y0) return true;
    // Each quarter of a page it reaches: its corners where the target has
    // their memory, the same move for both - found once for each place (the
    // map of the target's words is remade for each target, and splitscreen's
    // two took turns: 15% of the GS thread).
    struct Piece { int x0, y0, x1, y1, dx, dy; };
    struct Found { bool ok; std::vector<Piece> pieces; };
    static std::map<std::tuple<u32, u32, u32, u32, u32, u32, int, int, int, int>, Found> found;
    const auto key = std::make_tuple(target.fbp, target.fbw, target.width | target.height << 16, state.zbp, state.fbw,
                                     zpsm, x0, y0, x1, y1);
    auto known = found.find(key);
    if (known == found.end()) {
        static WordPixels words;
        const std::vector<u32>& pixel =
            words.For(target.fbp * 32, target.fbw, gs::PSMCT32, target.width, target.height);
        auto where = [&](int x, int y, int* cx, int* cy) {
            u32 nibble = 0;
            const u32 p = pixel[(gs::Memory::Address(state.zbp * 32, state.fbw, u32(x), u32(y), zpsm, &nibble) >> 2) &
                                ((1u << 20) - 1)];
            if (!p) return false;
            *cx = int((p - 1) & 0xFFFF);
            *cy = int((p - 1) >> 16);
            return true;
        };
        Found f{true, {}};
        for (int ty = y0 / 16 * 16; ty < y1 && f.ok; ty += 16)
            for (int tx = x0 / 32 * 32; tx < x1 && f.ok; tx += 32) {
                Piece q{std::max(x0, tx), std::max(y0, ty), std::min(x1, tx + 32), std::min(y1, ty + 16), 0, 0};
                int ax, ay, bx, by;
                if (!where(q.x0, q.y0, &ax, &ay) || !where(q.x1 - 1, q.y1 - 1, &bx, &by)) {
                    f.ok = false;
                    break;
                }
                q.dx = ax - q.x0;
                q.dy = ay - q.y0;
                if (bx - (q.x1 - 1) != q.dx || by - (q.y1 - 1) != q.dy) f.ok = false;
                else f.pieces.push_back(q);
            }
        if (found.size() > 4096) found.clear();
        known = found.emplace(key, std::move(f)).first;
    }
    if (!known->second.ok) return false;
    const std::vector<Piece>& pieces = known->second.pieces;
    ps2gpu::GsDrawState zs;
    zs.fbp = target.fbp;
    zs.fbw = target.fbw;
    zs.psm = gs::PSMCT32;
    zs.width = target.width;
    zs.height = target.height;
    zs.scissor_x0 = 0;
    zs.scissor_y0 = 0;
    zs.scissor_x1 = int(target.width) - 1;
    zs.scissor_y1 = int(target.height) - 1;
    zs.gouraud = false;
    if (zpsm == gs::PSMZ24) zs.fbmsk = 0xFF000000u;
    const u32 z = v[0].z;
    for (const Piece& q : pieces) {
        ps2gpu::GsVertex corner{};
        corner.z = 0;
        corner.r = u8(z);
        corner.g = u8(z >> 8);
        corner.b = u8(z >> 16);
        corner.a = u8(z >> 24);
        corner.q = 1;
        const float ax = float(q.x0 + q.dx), ay = float(q.y0 + q.dy);
        const float bx = float(q.x1 + q.dx), by = float(q.y1 + q.dy);
        ps2gpu::GsVertex quad[6] = {corner, corner, corner, corner, corner, corner};
        quad[0].x = ax, quad[0].y = ay;
        quad[1].x = bx, quad[1].y = ay;
        quad[2].x = ax, quad[2].y = by;
        quad[3].x = bx, quad[3].y = ay;
        quad[4].x = bx, quad[4].y = by;
        quad[5].x = ax, quad[5].y = by;
        DrawOn(s, zs, quad, 6, 3);
        Drew(s, target, u32(q.x0 + q.dx), u32(q.x1 + q.dx), u32(q.y1 + q.dy), u32(q.y0 + q.dy));
    }
    return true;
}

/* A sprite's pixels (FST coordinates), as the software GS draws it (gs_draw.cpp DrawSprite): [ceil x0, ceil x1) x
   [ceil y0, ceil y1) inside the scissor, into q*; and whether each one's nearest texel - floor of u and v, stepped
   from the first vertex in float as DrawSprite steps them - is the pixel plus one (du, dv) for all of them. Checked
   along a row and down a column (u depends on x alone, v on y alone); kept for the sprite's place. */
bool SpriteOneToOne(const gs::Vertex& a, const gs::Vertex& b, const gs::Context& c, int* qx0, int* qx1, int* qy0,
                    int* qy1, int* du, int* dv) {
    const float ua = float(a.u) / 16.0f, va = float(a.v) / 16.0f, ub = float(b.u) / 16.0f, vb = float(b.v) / 16.0f;
    const float x0 = std::min(a.x, b.x), x1 = std::max(a.x, b.x), y0 = std::min(a.y, b.y), y1 = std::max(a.y, b.y);
    if (x0 < 0.0f || y0 < 0.0f) return false;
    *qx0 = std::max(int(std::ceil(x0)), int(Bits(c.scissor, 0, 11)));
    *qx1 = std::min(int(std::ceil(x1)), int(Bits(c.scissor, 16, 11)) + 1);
    *qy0 = std::max(int(std::ceil(y0)), int(Bits(c.scissor, 32, 11)));
    *qy1 = std::min(int(std::ceil(y1)), int(Bits(c.scissor, 48, 11)) + 1);
    if (*qx1 <= *qx0 || *qy1 <= *qy0) return true;
    // Stepped as the software GS steps them, by default since the maintainer's play check (2026-12-02, "alles
    // korrekt"; 63 of 63 pictures identical, God of War II at 1080p 47 -> 55 pictures a second: its comb on the
    // 32-bit picture, no 16-bit round trips). PS2HOST_GPU_SHUFFLE_RELAXED=0: whole corners and 16 texel units a
    // pixel only, as before.
    static const bool relaxed = [] {
        const char* e = std::getenv("PS2HOST_GPU_SHUFFLE_RELAXED");
        return !(e && *e == '0');
    }();
    if (!relaxed) {
        const gs::Vertex& lo = a.x <= b.x ? a : b;
        const gs::Vertex& hi = a.x <= b.x ? b : a;
        const gs::Vertex& top = a.y <= b.y ? a : b;
        const gs::Vertex& bottom = a.y <= b.y ? b : a;
        if (lo.x != std::floor(lo.x) || hi.x != std::floor(hi.x) || top.y != std::floor(top.y) ||
            bottom.y != std::floor(bottom.y))
            return false;
        const int ix0 = int(lo.x), ix1 = int(hi.x), iy0 = int(top.y), iy1 = int(bottom.y);
        if ((lo.u & 15) != 8 || (top.v & 15) != 8 || int(hi.u) - int(lo.u) != (ix1 - ix0) * 16 ||
            int(bottom.v) - int(top.v) != (iy1 - iy0) * 16)
            return false;
        *du = int(lo.u >> 4) - ix0;
        *dv = int(top.v >> 4) - iy0;
        return true;
    }
    static std::map<std::tuple<float, float, float, float, u32, u32, u32, u32, u64>, std::pair<bool, std::pair<int, int>>>
        known;
    const auto key = std::make_tuple(a.x, a.y, b.x, b.y, u32(a.u), u32(a.v), u32(b.u), u32(b.v), c.scissor);
    if (auto it = known.find(key); it != known.end()) {
        *du = it->second.second.first;
        *dv = it->second.second.second;
        return it->second.first;
    }
    const float sx = x1 > x0 ? (ub - ua) / (b.x - a.x) : 0.0f, sy = y1 > y0 ? (vb - va) / (b.y - a.y) : 0.0f;
    const int ou = int(std::floor(ua + (float(*qx0) - a.x) * sx)) - *qx0;
    const int ov = int(std::floor(va + (float(*qy0) - a.y) * sy)) - *qy0;
    bool ok = true;
    for (int x = *qx0; x < *qx1 && ok; ++x) ok = int(std::floor(ua + (float(x) - a.x) * sx)) - x == ou;
    for (int y = *qy0; y < *qy1 && ok; ++y) ok = int(std::floor(va + (float(y) - a.y) * sy)) - y == ov;
    if (known.size() > 4096) known.clear();
    known.emplace(key, std::make_pair(ok, std::make_pair(ou, ov)));
    *du = ou;
    *dv = ov;
    return ok;
}

/* The image to shuffle in for a 16-bit view at (FBP, FBW): the 32-bit target there or the view's own 16-bit image,
   whichever the GPU drew into last (the other one comes from it when it is next used: ConvertTarget) - so that a run
   of shuffles, some done here and some drawn as they are, stays on one image and never trips between the two. */
Owned* ShuffleImage(Bridge& s, u32 fbp, u32 fbw, u32 psm16, bool* is16) {
    Owned* wide = nullptr;
    Owned* narrow = nullptr;
    if (auto at = s.owned.find(std::make_tuple(fbp, fbw, u32(gs::PSMCT32), false)); at != s.owned.end() && at->second.width)
        wide = &at->second;
    if (auto at = s.owned.find(std::make_tuple(fbp, fbw, psm16, false)); at != s.owned.end() && at->second.width)
        narrow = &at->second;
    *is16 = narrow && (!wide || narrow->drawn_serial > wide->drawn_serial);
    return *is16 ? narrow : wide;
}

/* Shuffle's other kind (2026-12-02, God of War II's comb: three CT32 -> CT16 -> CT32 round trips of its picture a
   frame, ~12 % of the GPU at 1080p): the texels a 16-bit view of a colour image - a 32-bit target's (CT16 / CT16S
   over it), or a 16-bit image's own - and the sprite's view a 32-bit target's or a 16-bit image's own
   (ShuffleImage: whichever is newer, each side). Done as the GS would through memory (shuffle16.comp), checked
   once for each sprite's place: every pixel and texel inside its image; and where texture and target are one
   image, each texel in its pixel's own word (God of War II's G into A: a word's low half into its high half) -
   else drawn as it is. Q: the pixels drawn [qx0, qx1) x [qy0, qy1); the texel the pixel plus (du, dv).
   PS2HOST_GPU_NO_SHUFFLE16: never. */
bool ShuffleFromColour(Bridge& s, const gs::Gs::DrawCall& call, const gs::Context& c, u32 frame_psm,
                       const std::array<int, 4>& q, int du, int dv, u32 fbp, u32 fbw, u32 tbp, u32 tbw, u32 tex_psm,
                       Owned* colour_over_depth = nullptr, Owned* depth_itself = nullptr) {
    if (!s.renderer->CanShuffle16()) return false;
    if (depth_itself && !s.renderer->CanShuffle16Depth()) return false;
    bool dst16 = false, src16 = false;
    Owned* target = ShuffleImage(s, fbp, fbw, frame_psm, &dst16);
    // (A Z16 texture: the colour image over the depth buffer that holds its memory now - or the depth buffer itself,
    // read as that view would be - Shuffle's choice.)
    Owned* source = depth_itself       ? depth_itself
                    : colour_over_depth ? colour_over_depth
                                        : ShuffleImage(s, tbp / 32, tbw, tex_psm, &src16);
    if (!target || !source) return false;
    Owned& t = *target;
    Owned& o = *source;
    const int qx0 = q[0], qx1 = q[1], qy0 = q[2], qy1 = q[3];
    // Each pixel's and texel's word (or 16-bit pixel) in its image; one image: the texel in the pixel's own word.
    static std::map<std::tuple<u32, u32, u32, u32, u32, u32, int, int, int, int, int, int, u32, u32>, bool> verdicts;
    const auto key = std::make_tuple(fbp | t.fbp << 16 | u32(dst16) << 31, fbw, frame_psm,
                                     tbp | o.fbp << 16 | u32(src16) << 31, tbw, tex_psm, qx0, qy0, qx1, qy1, du, dv,
                                     t.width | t.height << 16, o.width | o.height << 16);
    auto known = verdicts.find(key);
    if (known == verdicts.end()) {
        static WordPixels target_words, source_words;
        const std::vector<u32>* tw32 = dst16 ? nullptr : &target_words.For(t.fbp * 32, t.fbw, gs::PSMCT32, t.width, t.height);
        const std::vector<u32>* sw32 = src16 ? nullptr : &source_words.For(o.fbp * 32, o.fbw, gs::PSMCT32, o.width, o.height);
        const bool one = &t == &o;
        bool ok = true;
        for (int y = qy0; y < qy1 && ok; ++y)
            for (int x = qx0; x < qx1 && ok; ++x) {
                const int tx = x + du, ty = y + dv;
                u32 nibble = 0, dst_word = 0, src_word = 0;
                if (dst16) {
                    ok = u32(x) < t.width && u32(y) < t.height;
                } else {
                    dst_word = (gs::Memory::Address(fbp * 32, fbw, u32(x), u32(y), frame_psm, &nibble) >> 2) & ((1u << 20) - 1);
                    ok = (*tw32)[dst_word] != 0;
                }
                if (!ok) break;
                if (src16) {
                    ok = tx >= 0 && ty >= 0 && u32(tx) < o.width && u32(ty) < o.height;
                } else {
                    const u32 src = gs::Memory::Address(tbp, tbw, u32(tx), u32(ty), tex_psm, &nibble);
                    src_word = (src >> 2) & ((1u << 20) - 1);
                    // (A CT24 image's top byte is not memory's: a texel in a word's upper half not read from it - nor
                    // from a Z24 depth buffer itself, read as its CT24 view.)
                    ok = tx >= 0 && ty >= 0 && (*sw32)[src_word] != 0 &&
                         !((o.psm == gs::PSMCT24 || o.psm == gs::PSMZ24) && (src & 2));
                }
                if (ok && one) ok = dst16 ? (tx == x && ty == y) : src_word == dst_word;
            }
        if (verdicts.size() > 4096) verdicts.clear();
        known = verdicts.emplace(key, ok).first;
    }
    if (!known->second) return false;
    const u32 fbmsk = u32(c.frame >> 32);
    u32 write16 = 0;
    for (u32 k = 0; k < 5; ++k) {
        if (!((fbmsk >> (3 + k)) & 1)) write16 |= 1u << k;
        if (!((fbmsk >> (11 + k)) & 1)) write16 |= 1u << (5 + k);
        if (!((fbmsk >> (19 + k)) & 1)) write16 |= 1u << (10 + k);
    }
    if (!(fbmsk >> 31)) write16 |= 0x8000;
    if (!write16) return true;
    Use(s, o.fbp, o.fbw, o.psm, o.depth, o.width, o.height, 1);     // (growing neither)
    Use(s, t.fbp, t.fbw, t.psm, false, t.width, t.height, 1);
    ps2gpu::GsShuffle sh;
    sh.fbp = t.fbp;
    sh.fbw = t.fbw;
    sh.view_fbp = fbp;
    sh.view_psm = frame_psm;
    sh.x0 = qx0;
    sh.y0 = qy0;
    sh.x1 = qx1;
    sh.y1 = qy1;
    sh.du = du;
    sh.dv = dv;
    sh.tbp = tbp;
    sh.tbw = tbw;
    sh.tex_psm = tex_psm;
    sh.write16 = write16;
    sh.ta0 = Bits(call.texa, 0, 8);
    sh.ta1 = Bits(call.texa, 32, 8);
    sh.aem = Bits(call.texa, 15, 1) != 0;
    sh.fba = Bits(c.fba, 0, 1) != 0;
    sh.src_kind = depth_itself ? 3 : src16 ? 2 : 1;
    sh.img_fbp = o.fbp;
    sh.img_fbw = o.fbw;
    sh.img_psm = o.psm;
    sh.img_width = o.width;
    sh.img_height = o.height;
    if (depth_itself) {
        sh.zbp = o.fbp;
        sh.zwidth = o.width;
        sh.zheight = o.height;
        ++g_shuffles_from_depth;
    }
    sh.dst16 = dst16;
    s.renderer->ChannelShuffle(sh);
    if (dst16) Drew(s, t, u32(qx0), u32(qx1), u32(qy1), u32(qy0));
    else Drew(s, t, u32(qx0) / 64 * 64, (u32(qx1) + 63) / 64 * 64, (u32(qy1) + 63) / 64 * 32, u32(qy0) / 64 * 32);
    return true;
}

/* GsShuffle: a sprite into a 16-bit view of a 32-bit target, its texels a
   16-bit view of the depth buffer, copied 1:1, done on the target's image
   (ChannelShuffle) - not a 16-bit image of its own, its write-back and the
   target's reload. Burnout 3's fog puts its depth into the picture's alpha
   so, 40 sprites a frame: the 16-bit image, its write-back, the picture's,
   the depth buffer's and two reloads, all at the internal resolution, were
   most of the fog's cost. Only what it does exactly as the GS would: the
   texel unchanged (DECAL, TCC; no blend, or one that gives Cs; no fog), no
   test that could fail and no Z written, nearest texels at their centres,
   inside the texture; the view and the texture at the start of the target
   and the depth buffer or whole pages into them (Containing; Burnout 3's
   player 2); each pixel and texel inside their images, a Z24 texel's top
   byte (not in the image) never read - checked once for each sprite's place.
   False: drawn as it is. PS2HOST_GPU_NO_SHUFFLE: never. */
bool Shuffle(Bridge& s, const gs::Gs::DrawCall& call, const gs::Context& c, u32 frame_psm) {
    static const bool off = std::getenv("PS2HOST_GPU_NO_SHUFFLE") != nullptr;
    if (off || call.count < 2 || !s.renderer->CanShuffle()) return false;
    const u32 tex_psm = Bits(c.tex0, 20, 6);
    const bool colour = tex_psm == gs::PSMCT16 || tex_psm == gs::PSMCT16S;     // ShuffleFromColour, below
    if (tex_psm != gs::PSMZ16 && tex_psm != gs::PSMZ16S && !colour) return false;
    if (!Bits(c.tex0, 34, 1) || Bits(c.tex0, 35, 2) != 1) return false;          // TCC, DECAL
    if ((call.prim >> 5) & 1 || !((call.prim >> 8) & 1)) return false;          // no fog; UV
    if (((call.prim >> 6) & 1) && !(Bits(c.alpha, 0, 2) == Bits(c.alpha, 2, 2) && Bits(c.alpha, 6, 2) == 0))
        return false;                                                           // blending to Cs alone
    const u64 test = c.test;
    if (Bits(test, 14, 1)) return false;                                        // DATE
    if (Bits(test, 0, 1) && !(Bits(test, 1, 3) == 1 || (Bits(test, 1, 3) == 0 && Bits(test, 12, 2) == 1)))
        return false;                                                           // ATST ALWAYS, or NEVER with FB_ONLY
    if (Bits(test, 16, 1) && Bits(test, 17, 2) != 1) return false;              // ZTST ALWAYS
    if (!Bits(c.zbuf, 32, 1)) return false;                                     // ZMSK
    if (Bits(c.tex1, 5, 4)) return false;                                       // MMAG, MMIN nearest
    // The pixels drawn - the sprite's [ceil x0, ceil x1) x [ceil y0, ceil y1) inside the scissor - and each one's
    // texel as the software GS takes it (gs_draw.cpp's DrawSprite, the nearest: floor of u and v, stepped in float):
    // the pixel plus (du, dv) for all of them, or not done here. (Whole corners only until 2026-12-02: God of War
    // II's comb sprites end at y 1023.375 - rows 0-1023, each its own texel row - and were drawn through 16-bit
    // images, three round trips of the picture a frame.)
    int qx0 = 0, qx1 = 0, qy0 = 0, qy1 = 0, du = 0, dv = 0;
    if (!SpriteOneToOne(call.vertices[0], call.vertices[1], c, &qx0, &qx1, &qy0, &qy1, &du, &dv)) return false;
    if (qx1 <= qx0 || qy1 <= qy0) return true;                                  // nothing drawn
    const int tw = 1 << std::min(Bits(c.tex0, 26, 4), 10u), th = 1 << std::min(Bits(c.tex0, 30, 4), 10u);
    if (qx0 + du < 0 || qy0 + dv < 0 || qx1 + du > tw || qy1 + dv > th) return false;
    const u32 fbp = Bits(c.frame, 0, 9), fbw = std::max(1u, Bits(c.frame, 16, 6));
    const u32 tbp = Bits(c.tex0, 0, 14), tbw = std::max(1u, Bits(c.tex0, 14, 6));
    if (tbp % 32) return false;
    if (colour)
        return ShuffleFromColour(s, call, c, frame_psm, {qx0, qx1, qy0, qy1}, du, dv, fbp, fbw, tbp, tbw, tex_psm);
    Owned* target = nullptr;
    if (auto at = s.owned.find(std::make_tuple(fbp, fbw, u32(gs::PSMCT32), false)); at != s.owned.end())
        target = &at->second;
    u32 down = 0;
    if (!target) target = Containing(s, fbp, fbw, gs::PSMCT32, &down);
    if (!target || !target->width) return false;
    // The depth buffer the texture starts in: at its ZBP, or whole pages in.
    Owned* depth = nullptr;
    for (auto& [k, o] : s.owned)
        if (o.depth && o.width && o.fbw == tbw && (o.psm == gs::PSMZ24 || o.psm == gs::PSMZ32) && o.fbp <= tbp / 32 &&
            (tbp / 32 - o.fbp) % tbw == 0 && (tbp / 32 - o.fbp) / tbw * 32 < o.height &&
            (!depth || o.fbp > depth->fbp))
            depth = &o;
    if (!depth) return false;
    // The depth buffer's memory drawn into since through another image (God of War II draws a CT24 view over its Z
    // just before its depth comb): the depth image is not what memory holds there - its blocks came out wrong
    // (P1's software-GS check, 2026-12-02). A CT24 / CT32 view at the same base and width: from that image
    // (ShuffleFromColour, its 16-bit view as Z16 addresses it); any other newer image over those blocks: drawn as
    // it is.
    {
        // A CT24 / CT32 view at the same base and width: always from it - Use() brings it to what memory holds (the
        // depth buffer written back first where that is newer), which the depth image itself need not be: in God of
        // War II the view was written back after its drawing and the depth image, not marked stale, kept the old
        // bits (P1's diagnosis, 5a8b871 / d676af1: with the view 63 of 63 identical, by serials or by unwritten
        // drawing never chosen). Any other image drawn over the blocks and not written back: drawn as it is.
        // PS2HOST_GPU_LOG: the first 40 Z16 shuffles - the depth buffer, every image over its blocks, the way taken.
        static const bool gpu_log = std::getenv("PS2HOST_GPU_LOG") != nullptr;
        static int lines = 0;
        const bool say = gpu_log && lines < 40;
        if (say) {
            ++lines;
            std::fprintf(stderr, "[gpu] Z16 shuffle into %X/%u/%02X from tbp %X tbw %u: depth %X/%u/%02X serial %llu%s%s\n",
                         unsigned(fbp), unsigned(fbw), unsigned(frame_psm), unsigned(tbp), unsigned(tbw),
                         unsigned(depth->fbp), unsigned(depth->fbw), unsigned(depth->psm),
                         (unsigned long long)depth->drawn_serial, depth->stale ? " STALE" : "",
                         depth->gpu_newer ? " newer" : "");
            for (auto& [k, o] : s.owned)
                if (&o != depth && o.width && o.begin < depth->full_end && depth->begin < o.full_end)
                    std::fprintf(stderr, "[gpu]   over it: %s %X/%u/%02X serial %llu%s%s dirty %X-%X\n",
                                 o.depth ? "Z" : "C", unsigned(o.fbp), unsigned(o.fbw), unsigned(o.psm),
                                 (unsigned long long)o.drawn_serial, o.stale ? " STALE" : "",
                                 o.gpu_newer ? " newer" : "", unsigned(o.dirty_begin), unsigned(o.dirty_end));
        }
        Owned* newer_colour = nullptr;
        for (auto& [k, o] : s.owned) {
            if (&o == depth || !o.width) continue;
            const bool view = !o.depth && o.fbp == depth->fbp && o.fbw == tbw &&
                              (o.psm == gs::PSMCT24 || o.psm == gs::PSMCT32);
            if (view) {
                if (!newer_colour || o.drawn_serial > newer_colour->drawn_serial) newer_colour = &o;
                continue;
            }
            if (o.gpu_newer && o.dirty_begin < depth->full_end && depth->begin < o.dirty_end) {
                if (say)
                    std::fprintf(stderr, "[gpu]   -> drawn as it is (%s %X/%u/%02X newer over the blocks)\n",
                                 o.depth ? "Z" : "C", unsigned(o.fbp), unsigned(o.fbw), unsigned(o.psm));
                return false;
            }
        }
        // No such view yet: made now over the depth buffer (CT24 over Z24, CT32 over Z32 - Use converts it from the
        // depth at the internal resolution) and the comb taken from it, the way checked exact (12-02): the depth
        // image's own way draws other bytes (P1's log on fe75c6f with PS2HOST_GPU_DEPTH_POINTWISE=1, where the view
        // was never made - the invert strips that made it left out - 0/63). PS2HOST_GPU_Z16_VIEW=0: from the depth
        // image, as before.
        static const bool z16_view = [] {
            const char* e = std::getenv("PS2HOST_GPU_Z16_VIEW");
            return !(e && *e == '0');
        }();
        // No such view, or one older than the depth buffer (STALE: Use would convert it from the depth first - God of
        // War II's comb, ~0.6 ms a picture at 5x, P1 12-04): from the depth buffer itself, each word as that view
        // would hold it once converted (shuffle16.comp's DEPTH_SOURCE: the same image pixel of the depth for each of
        // the view's), the view not made. PS2HOST_GPU_Z16_DEPTH=0: through the view, as before.
        static const bool z16_depth = [] {
            const char* e = std::getenv("PS2HOST_GPU_Z16_DEPTH");
            return !(e && *e == '0');
        }();
        if (z16_depth && (!newer_colour || newer_colour->stale) && !depth->stale && depth->fbw == tbw &&
            s.renderer->CanShuffle16Depth()) {
            if (say) std::fprintf(stderr, "[gpu]   -> from the depth buffer itself\n");
            return ShuffleFromColour(s, call, c, frame_psm, {qx0, qx1, qy0, qy1}, du, dv, fbp, fbw, tbp, tbw, tex_psm,
                                     nullptr, depth);
        }
        if (!newer_colour && z16_view && depth->fbw == tbw) {
            const u32 view_psm = depth->psm == gs::PSMZ24 ? u32(gs::PSMCT24) : u32(gs::PSMCT32);
            Owned& view = Use(s, depth->fbp, tbw, view_psm, false, depth->width, depth->height, depth->height);
            if (view.width) newer_colour = &view;
        }
        if (say)
            std::fprintf(stderr, "[gpu]   -> %s\n", newer_colour ? "from the colour view" : "from the depth image");
        if (newer_colour)
            return ShuffleFromColour(s, call, c, frame_psm, {qx0, qx1, qy0, qy1}, du, dv, fbp, fbw, tbp, tbw, tex_psm,
                                     newer_colour);
    }
    Owned& t = *target;
    Owned& z = *depth;
    const u32 zpsm = z.psm;
    // Each pixel's word in the target's image, each texel's in the depth
    // buffer's, a Z24 texel's top half never read: once for each place.
    static std::map<std::tuple<u32, u32, u32, u32, u32, u32, int, int, int, int, int, int, u32, u32>, bool> verdicts;
    const auto key = std::make_tuple(fbp | t.fbp << 16, fbw, frame_psm, tbp | z.fbp << 16, tbw, tex_psm, qx0, qy0,
                                     qx1, qy1, du, dv, t.width | t.height << 16, z.width | z.height << 16 | zpsm << 28);
    auto known = verdicts.find(key);
    if (known == verdicts.end()) {
        static WordPixels target_words, depth_words;
        const std::vector<u32>& tw32 = target_words.For(t.fbp * 32, fbw, gs::PSMCT32, t.width, t.height);
        const std::vector<u32>& zw32 = depth_words.For(z.fbp * 32, tbw, zpsm, z.width, z.height);
        bool ok = true;
        for (int y = qy0; y < qy1 && ok; ++y)
            for (int x = qx0; x < qx1 && ok; ++x) {
                u32 nibble = 0;
                const u32 dst = gs::Memory::Address(fbp * 32, fbw, u32(x), u32(y), frame_psm, &nibble);
                const u32 src = gs::Memory::Address(tbp, tbw, u32(x + du), u32(y + dv), tex_psm, &nibble);
                ok = tw32[(dst >> 2) & ((1u << 20) - 1)] && zw32[(src >> 2) & ((1u << 20) - 1)] &&
                     !(zpsm == gs::PSMZ24 && (src & 2));
            }
        if (verdicts.size() > 4096) verdicts.clear();
        known = verdicts.emplace(key, ok).first;
    }
    if (!known->second) return false;
    const u32 fbmsk = u32(c.frame >> 32);
    u32 write16 = 0;
    for (u32 k = 0; k < 5; ++k) {
        if (!((fbmsk >> (3 + k)) & 1)) write16 |= 1u << k;
        if (!((fbmsk >> (11 + k)) & 1)) write16 |= 1u << (5 + k);
        if (!((fbmsk >> (19 + k)) & 1)) write16 |= 1u << (10 + k);
    }
    if (!(fbmsk >> 31)) write16 |= 0x8000;
    if (!write16) return true;
    Use(s, t.fbp, fbw, gs::PSMCT32, false, t.width, t.height, 1);       // (growing neither)
    Use(s, z.fbp, tbw, zpsm, true, z.width, z.height, 1);
    ps2gpu::GsShuffle sh;
    sh.fbp = t.fbp;
    sh.fbw = fbw;
    sh.view_fbp = fbp;
    sh.view_psm = frame_psm;
    sh.x0 = qx0;
    sh.y0 = qy0;
    sh.x1 = qx1;
    sh.y1 = qy1;
    sh.du = du;
    sh.dv = dv;
    sh.tbp = tbp;
    sh.tbw = tbw;
    sh.tex_psm = tex_psm;
    sh.zbp = z.fbp;
    sh.zwidth = z.width;
    sh.zheight = z.height;
    sh.write16 = write16;
    sh.ta0 = Bits(call.texa, 0, 8);
    sh.ta1 = Bits(call.texa, 32, 8);
    sh.aem = Bits(call.texa, 15, 1) != 0;
    sh.fba = Bits(c.fba, 0, 1) != 0;
    s.renderer->ChannelShuffle(sh);
    // The 32-bit pages the 16-bit ones are (a page each way: 64 by 64 16-bit
    // pixels, 64 by 32 32-bit ones).
    Drew(s, t, u32(qx0) / 64 * 64, (u32(qx1) + 63) / 64 * 64, down + (u32(qy1) + 63) / 64 * 32,
         down + u32(qy0) / 64 * 32);
    return true;
}

void OnDrawOne(const gs::Gs::DrawCall& call);

/* A primitive (Gs::on_draw). AA1 (PRIM bit 7) on an untextured triangle as the software GS draws it (gs_aa1.h):
   its inside with alpha 0x80 (without ABE every pixel's; blended either way), then each edge pixel as a point,
   its coverage the alpha (with ABE only where the alpha is 0x80), no depth written - God of War II's button
   icons, outlines under a pixel wide (2026-11-26). Textured AA1 triangles still drawn without it. */
/* PS2HOST_GS_STATS=1 (P, 2026-12-02): the GS thread's time in the bridge by its own clock (the time-stamp counter;
   the sampler's split of that thread did not hold: taking ~20 % of it away by its account changed nothing) - every
   primitive's OnDraw, and of it the fast path's misses; a line every 60 frames (GpuShadowFrame). */
const bool kGsStats = [] {
    const char* e = std::getenv("PS2HOST_GS_STATS");
    return e && *e && *e != '0';
}();
u64 g_stats_draw_ticks = 0, g_stats_draws = 0, g_stats_slow_ticks = 0, g_stats_slows = 0;
// PS2HOST_GS_STATS=2: OnDrawOne's fast path in three: to the triangles made (Triangles), to the fast path's choice,
// its body - each from the stamp before (g_stats_mark).
const bool kGsStatsSplit = [] {
    const char* e = std::getenv("PS2HOST_GS_STATS");
    return e && *e == '2';
}();
u64 g_stats_split[3] = {}, g_stats_mark = 0;
// PS2HOST_GS_STATS=3: LeanDraw alone (the lean fast path's own time), against OnDraw's.
const bool kGsStatsLean = [] {
    const char* e = std::getenv("PS2HOST_GS_STATS");
    return e && *e == '3';
}();
u64 g_stats_lean_ticks = 0, g_stats_leans = 0;
inline void StatsStep(int i) {
    if (!kGsStatsSplit) return;
    const u64 now = ps2rt::Ticks();
    if (i >= 0) g_stats_split[i] += now - g_stats_mark;
    g_stats_mark = now;
}
struct TicksInto {
    u64& sum;
    u64 began;
    explicit TicksInto(u64& into) : sum(into), began(ps2rt::Ticks()) {}
    TicksInto(const TicksInto&) = delete;
    TicksInto& operator=(const TicksInto&) = delete;
    ~TicksInto() { sum += ps2rt::Ticks() - began; }
};

void OnDrawTimed(const gs::Gs::DrawCall& call);
void OnDraw(const gs::Gs::DrawCall& call) {
    if (!kGsStats) return OnDrawTimed(call);
    ++g_stats_draws;
    TicksInto timed{g_stats_draw_ticks};
    OnDrawTimed(call);
}

void OnDrawTimed(const gs::Gs::DrawCall& call) {
    const u32 type = u32(call.prim & 7);
    if (!((call.prim >> 7) & 1) || type < 3 || type > 5 || call.count < 3) return OnDrawOne(call);
    if ((call.prim >> 4) & 1) {
        static bool told = false;
        if (!told) {
            told = true;
            std::fprintf(stderr, "[gpu] AA1 on a textured triangle: drawn without its edges (frame %llu)\n",
                         (unsigned long long)g_bridge->frame);
        }
        return OnDrawOne(call);
    }
    const bool abe = (call.prim >> 6) & 1, iip = (call.prim >> 3) & 1;
    const u64 aa1 = u64(1) << 7, abe_bit = u64(1) << 6;
    ++g_aa1_triangles;
    struct Cause {
        ~Cause() { g_lean_off_cause = 8; }
    } cause;
    gs::Vertex inside[3] = {call.vertices[0], call.vertices[1], call.vertices[2]};
    if (!abe)
        for (gs::Vertex& v : inside) v.a = 0x80;
    gs::Gs::DrawCall in = call;
    in.generation = 0;                  // other registers than the GS's: compared
    in.prim = (call.prim & ~aa1) | abe_bit;
    in.vertices = inside;
    in.count = 3;
    OnDrawOne(in);
    // The edge pixels: points, no depth written (ZBUF.ZMSK in a copy of the context).
    static gs::Context edge_context;
    edge_context = *call.context;
    edge_context.zbuf |= u64(1) << 32;
    const gs::Context& c = *call.context;
    const gs::Vertex& a = call.vertices[0];
    const gs::Vertex& b = call.vertices[1];
    const gs::Vertex& d = call.vertices[2];
    const double area = (double(b.x) - a.x) * (double(d.y) - a.y) - (double(b.y) - a.y) * (double(d.x) - a.x);
    if (area == 0) return;
    const float vx[3] = {a.x, b.x, d.x}, vy[3] = {a.y, b.y, d.y};
    gs::AaTriangleEdges(vx, vy, int(Bits(c.scissor, 0, 11)), int(Bits(c.scissor, 32, 11)),
                        int(Bits(c.scissor, 16, 11)), int(Bits(c.scissor, 48, 11)),
                        [&](int x, int y, double px, double py, int cov) {
        // The attributes at the edge's point (barycentric, as the software GS's).
        const double w1 = ((px - a.x) * (double(d.y) - a.y) - (py - a.y) * (double(d.x) - a.x)) / area;
        const double w2 = ((double(b.x) - a.x) * (py - a.y) - (double(b.y) - a.y) * (px - a.x)) / area;
        const double c1 = std::clamp(w1, 0.0, 1.0), c2 = std::clamp(w2, 0.0, 1.0 - c1), c0 = 1.0 - c1 - c2;
        const auto mix = [&](double p, double q, double r) { return p * c0 + q * c1 + r * c2; };
        gs::Vertex p = d;
        if (iip) {
            p.r = u8(mix(a.r, b.r, d.r));
            p.g = u8(mix(a.g, b.g, d.g));
            p.b = u8(mix(a.b, b.b, d.b));
            p.a = u8(mix(a.a, b.a, d.a));
        }
        p.fog = u8(mix(a.fog, b.fog, d.fog));
        p.z = u32(std::clamp(mix(a.z, b.z, d.z), 0.0, 4294967295.0));
        if (!abe || p.a == 0x80) p.a = u8(cov);
        p.x = float(x);
        p.y = float(y);
        gs::Gs::DrawCall e = call;
        e.generation = 0;
        e.prim = (call.prim & ~(aa1 | 7)) | abe_bit;       // a point
        e.context = &edge_context;
        e.vertices = &p;
        e.count = 1;
        ++g_aa1_points;
        OnDrawOne(e);
    });
}

/* OnDrawOne's fast path: the registers of the primitive before, and nothing changed since - its state, target and
   depth buffer again (most of a frame's tens of thousands of primitives; the lookups and checks were half the GS
   thread's time). */
struct FastState {
    bool valid = false;
    u64 mutations = 0, clut_mutations = 0;
    const gs::Context* context = nullptr;
    u64 regs[12] = {};
    u32 rows = 0, zmax = 0;
    ps2gpu::GsDrawState state;
    Owned* target = nullptr;
    Owned* depth = nullptr;
    Owned* source = nullptr;    // a target sampled as the texture: fast only while it is not stale
    bool draws_colour = false;
    u32 y_offset = 0, t_offset = 0, th = 1;     // Containing's: the target's rows, the texture's
    u64 last_draw = ~0ull;      // g_draws after the last draw of this state
    // The GS's register generation the registers were last found the same in (DrawCall::generation; 0 none):
    // the same again, they are - no comparison (2026-12-02).
    u64 generation = 0;
    const Cached* partial = nullptr;    // its texture decoded in part: fast only inside that part
};
FastState g_fast;

/* The lean fast path (PS2HOST_GPU_RUNS, 2026-12-03): a primitive of the run kept back's own generation, context and
   PRIM, with nothing mutated since - everything OnDrawOne decides per state (the register array and its compare,
   frame and scissor fields, the fast path's condition, the run's checks) is as it was for the one before, so only
   what is its own is done: its triangles, its bounds and scissor test, DrewQuiet for its images, its vertices into
   the run. Anything else (rows past the state's, a partly decoded texture, offsets, another gouraud, a Drew that
   would not be quiet): false before anything is changed, and OnDrawOne takes it the whole way. */
struct Lean {
    bool on = false;
    u64 generation = 0, prim = 0, mutations = 0;
    const gs::Context* context = nullptr;
    bool fst = false;
    u32 tw = 1, th = 1, frame_width = 0, frame_height = 0;
    int sx0 = 0, sx1 = 0, sy0 = 0, sy1 = 0;
};
Lean g_lean;
void LeanOff() { g_lean.on = false; }
/* Why a GS batch's draw went to OnDraw, not the lean way (counted, in the summary): [0] lean off, [1] no run open,
   [2] another generation (or none), [3] another PRIM or context, [4] a display wait or a dump, [5] LeanDraw said no.
   And LeanDraw's no: [0] partial / offsets / mutations, [1] more rows, [2] another gouraud, [3] target not quiet,
   [4] depth not quiet. */
u64 g_batch_slow[6] = {}, g_lean_no[5] = {};
u64 g_lean_off_by[10] = {};     // [0]'s draws by g_lean_off_cause
/* A GS batch's draw that LeanDraw (or RawLean) just declined: OnDrawOne does not try the lean way again for it (the
   same Triangles and checks twice - P1's counts on d440b4a, God of War II: each "more rows" counted twice). */
bool g_lean_tried = false;
// OnDrawBatch asked SymbolDraw about the draw it hands OnDraw (before 2026-12-09 only where it had tried the lean
// path - the others asked twice, a plate's pieces kept twice).
bool g_symbol_asked = false;
/* The fast state's rows, or more of them in the same rows of pages of the target and the depth buffer (OnDrawOne's
   same_pages: every check by rows goes through Blocks, so it decides the same) - then those rows become the fast
   state's, so that the lean ways take the next such primitive too (P1, d440b4a at 1080p: ~3,500 of God of War II's
   batch draws a frame went to OnDrawOne for "more rows" alone). PS2HOST_GPU_FAST_ROWS=0: rows <= the fast state's. */
bool FastRowsCover(FastState& fast, const gs::Context& c, u32 rows) {
    if (rows <= fast.rows) return true;
    static const bool fast_rows = [] {
        const char* e = std::getenv("PS2HOST_GPU_FAST_ROWS");
        return !(e && e[0] == '0');
    }();
    if (!fast_rows || fast.y_offset) return false;
    const ps2gpu::GsDrawState& fs = fast.state;
    const u32 zpsm = 0x30 | Bits(c.zbuf, 24, 4);
    if (Blocks(fs.fbp, fs.fbw, fs.psm, rows) != Blocks(fs.fbp, fs.fbw, fs.psm, fast.rows) ||
        Blocks(fs.zbp, fs.fbw, zpsm, rows) != Blocks(fs.zbp, fs.fbw, zpsm, fast.rows))
        return false;
    fast.rows = rows;
    return true;
}

bool LeanDraw(Bridge& s, const gs::Gs::DrawCall& call) {
    FastState& fast = g_fast;
    if (fast.y_offset || fast.t_offset || fast.mutations != g_mutations) return ++g_lean_no[0], false;
    ps2gpu::GsVertex v[6];
    bool gouraud = (call.prim >> 3) & 1;
    const std::size_t n = Triangles(call, g_lean.fst, g_lean.tw, g_lean.th, v, &gouraud);
    if (!n) return true;                            // (as OnDrawOne: nothing drawn)
    // A texture decoded in part: inside that part, as OnDrawOne's fast path checks (inside_decoded) - God of War II's
    // fight, P1 on 8bb3626: ~950 batch draws a frame went to OnDrawOne for it alone, where its fast path took them.
    if (fast.partial) {
        u32 w = g_lean.tw, h = g_lean.th;
        DecodeExtent(*call.context, g_lean.tw, g_lean.th, 1, v, n, &w, &h);
        if (w > fast.partial->dec_w || h > fast.partial->dec_h) return ++g_lean_no[0], false;
    }
    float lo_x = v[0].x, lo_y = v[0].y, hi_x = v[0].x, hi_y = v[0].y;
    for (std::size_t i = 1; i < n; ++i) {
        lo_x = std::min(lo_x, v[i].x);
        lo_y = std::min(lo_y, v[i].y);
        hi_x = std::max(hi_x, v[i].x);
        hi_y = std::max(hi_y, v[i].y);
    }
    const float fw = float(g_lean.frame_width), fh = float(g_lean.frame_height);
    const float low_x = std::min(fw, lo_x), high_x = std::max(0.0f, hi_x);
    const float low_y = std::min(fh, lo_y), high_y = std::max(0.0f, hi_y);
    u32 x0 = u32(std::clamp(std::floor(low_x), 0.0f, fw));
    u32 x1 = u32(std::clamp(std::ceil(high_x), 0.0f, fw));
    u32 y0 = u32(std::clamp(std::floor(low_y), 0.0f, fh));
    u32 y1 = u32(std::clamp(std::ceil(high_y), 0.0f, fh));
    y0 = std::max(y0, u32(std::max(g_lean.sy0, 0)));
    x0 = std::max(x0, u32(std::max(g_lean.sx0, 0)));
    x1 = std::min(x1, u32(g_lean.sx1 + 1));
    y1 = std::min(y1, u32(g_lean.sy1 + 1));
    {
        const float left = float(std::max(g_lean.sx0, 0)), top = float(std::max(g_lean.sy0, 0));
        const float right = float(std::min(g_lean.sx1, int(g_lean.frame_width) - 1));
        const float bottom = float(std::min(g_lean.sy1, int(g_lean.frame_height) - 1));
        if (std::floor(hi_x) < left || std::ceil(lo_x) > right || std::floor(hi_y) < top || std::ceil(lo_y) > bottom)
            return true;                            // (as OnDrawOne: wholly outside the scissor)
    }
    if (!FastRowsCover(fast, *call.context, std::max(1u, y1))) return ++g_lean_no[1], false;
    if (gouraud != g_run.gouraud) return ++g_lean_no[2], false;
    if (g_run.target && !DrewQuiet(*g_run.target, x0, x1, y1, y0)) return ++g_lean_no[3], false;
    if (g_run.depth && !DrewQuiet(*g_run.depth, x0, x1, y1, y0)) return ++g_lean_no[4], false;
    for (std::size_t i = 0; i < n; ++i) v[i].z = std::min(v[i].z, fast.zmax);
    ++g_run_kept;
    s.renderer->RunAdd(v, n);
    g_run.x0 = std::min(g_run.x0, x0), g_run.x1 = std::max(g_run.x1, x1);
    g_run.y0 = std::min(g_run.y0, y0), g_run.y1 = std::max(g_run.y1, y1);
    ++g_draws;
    g_last_draw_site = 0;
    fast.last_draw = g_draws;
    ++g_fast_hits;
    return true;
}

/* PS2HOST_GPU_RAW=1 (step R1 of gow2 docs/gs_raw_vertex_design_2026-12-03.md, the maintainer's OK 2026-12-03 07:17):
   the lean way for the rest of a GS batch with no vertex work on the GS thread - each primitive's bounds straight from
   the GS's vertices (a triangle's three, a sprite's two: the same bounds as its triangles'), its scissor test, its
   rows and the images' quiet check as LeanDraw's, and its vertices handed over as they are (RunAddRaw); the renderer's
   thread makes the triangles (RawTriangles: Triangles itself, the Z clamp after) and draws them as RunAdd's. Not
   points or lines (their quads reach past their vertices). Returns how many of `calls` it took (0: none) - the rest
   goes the usual way, from the first it would not take. */
// Default on since 2026-12-03 (P1, d440b4a at 1080p with ALPHA TEST FAST, two pairs: 52.4 -> 60.4 pictures a second,
// GS thread -0.8 ms a frame, 63/63 in both alpha test modes; ZOE 168/168). PS2HOST_GPU_RAW=0: off.
bool RawOn() {
    static const bool on = [] {
        const char* e = std::getenv("PS2HOST_GPU_RAW");
        return !(e && *e == '0');
    }();
    return on;
}
// RunAddRaw's convert: words[0] PRIM, [1] the vertices of a primitive, [2] TW | TH << 32, [3] FST | Z's clamp << 32.
std::size_t RawTriangles(const void* primitive, const ps2gpu::GsRenderer::RawParams& p, ps2gpu::GsVertex* v) {
    gs::Gs::DrawCall call{};
    call.prim = p.words[0];
    call.vertices = static_cast<const gs::Vertex*>(primitive);
    call.count = u32(p.words[1]);
    bool gouraud = (call.prim >> 3) & 1;
    const std::size_t n = Triangles(call, (p.words[3] & 1) != 0, u32(p.words[2]), u32(p.words[2] >> 32), v, &gouraud);
    const u32 zmax = u32(p.words[3] >> 32);
    for (std::size_t i = 0; i < n; ++i) v[i].z = std::min(v[i].z, zmax);
    return n;
}
u64 g_raw_kept = 0, g_raw_spans = 0, g_raw_quiet_cached = 0;
std::size_t RawLean(Bridge& s, const gs::Gs::DrawCall* calls, std::size_t count) {
    FastState& fast = g_fast;
    if (fast.partial || fast.y_offset || fast.t_offset || fast.mutations != g_mutations) return 0;
    const u32 type = u32(calls[0].prim & 7);
    const u32 per = type == 6 ? 2 : type >= 3 && type <= 5 ? 3 : 0;
    if (!per) return 0;
    // (Triangles' gouraud: a sprite's always, the others' PRIM.IIP.)
    if ((type == 6 || ((calls[0].prim >> 3) & 1)) != g_run.gouraud) return 0;
    const float fw = float(g_lean.frame_width), fh = float(g_lean.frame_height);
    const float left = float(std::max(g_lean.sx0, 0)), top = float(std::max(g_lean.sy0, 0));
    const float right = float(std::min(g_lean.sx1, int(g_lean.frame_width) - 1));
    const float bottom = float(std::min(g_lean.sy1, int(g_lean.frame_height) - 1));
    ps2gpu::GsRenderer::RawParams params{};
    params.words[0] = calls[0].prim;
    params.words[1] = per;
    params.words[2] = u64(g_lean.tw) | u64(g_lean.th) << 32;
    params.words[3] = (g_lean.fst ? 1u : 0u) | u64(fast.zmax) << 32;
    // The images' pages a primitive found quiet (DrewQuiet depends only on the pages and rows of pages a rectangle
    // reaches - a rectangle inside those reaches no others): the next inside them needs no check. 64 by 32 pixels,
    // as fine as a page of any format.
    struct Quiet { bool valid = false; u32 x0 = 0, x1 = 0, y0 = 0, y1 = 0; } quiet;
    const auto quiet_pages = [&](u32 x0, u32 x1, u32 y1, u32 y0) {
        const u32 qx0 = x0 / 64, qx1 = (std::max(x1, x0 + 1) - 1) / 64;
        const u32 qy0 = y0 / 32, qy1 = (std::max(y1, y0 + 1) - 1) / 32;
        if (quiet.valid && qx0 >= quiet.x0 && qx1 <= quiet.x1 && qy0 >= quiet.y0 && qy1 <= quiet.y1) {
            ++g_raw_quiet_cached;
            return true;
        }
        if (g_run.target && !DrewQuiet(*g_run.target, x0, x1, y1, y0)) return false;
        if (g_run.depth && !DrewQuiet(*g_run.depth, x0, x1, y1, y0)) return false;
        quiet = {true, qx0, qx1, qy0, qy1};
        return true;
    };
    u32 ux0 = ~0u, ux1 = 0, uy0 = ~0u, uy1 = 0;
    std::size_t span = 0, i = 0, kept = 0;
    // A span's draws a step of vertices apart: `per` (one draw after another), or 1 - a strip's triangles with the
    // GS's shared vertices (Gs::Batching: each strip vertex once, a triangle the next three) - the stride then one
    // vertex, the last triangle's two more read past it (tail).
    std::ptrdiff_t step = per;
    const auto hand_over = [&](std::size_t to) {
        if (to > span) {
            s.renderer->RunAddRaw(calls[span].vertices, std::size_t(step) * sizeof(gs::Vertex), to - span, RawTriangles,
                                  params, std::size_t(per - step) * sizeof(gs::Vertex));
            ++g_raw_spans;
        }
    };
    for (; i < count; ++i) {
        const gs::Vertex* v = calls[i].vertices;
        // (A GS batch's vertices lie one draw after another, or a strip's a vertex apart; anything else ends the span.)
        if (calls[i].count != per) break;
        if (i == span + 1) {
            const std::ptrdiff_t d = v - calls[i - 1].vertices;
            if (d == per || (d == 1 && type == 4)) step = d;
            else hand_over(i), span = i, step = per;
        } else if (i > span && v != calls[i - 1].vertices + step) {
            hand_over(i), span = i, step = per;
        }
        float lo_x = v[0].x, lo_y = v[0].y, hi_x = v[0].x, hi_y = v[0].y;
        for (u32 k = 1; k < per; ++k) {
            lo_x = std::min(lo_x, v[k].x);
            lo_y = std::min(lo_y, v[k].y);
            hi_x = std::max(hi_x, v[k].x);
            hi_y = std::max(hi_y, v[k].y);
        }
        if (std::floor(hi_x) < left || std::ceil(lo_x) > right || std::floor(hi_y) < top || std::ceil(lo_y) > bottom) {
            hand_over(i);                           // (as OnDrawOne: wholly outside the scissor, nothing drawn)
            span = i + 1;
            step = per;
            continue;
        }
        u32 x0 = u32(std::clamp(std::floor(std::min(fw, lo_x)), 0.0f, fw));
        u32 x1 = u32(std::clamp(std::ceil(std::max(0.0f, hi_x)), 0.0f, fw));
        u32 y0 = u32(std::clamp(std::floor(std::min(fh, lo_y)), 0.0f, fh));
        u32 y1 = u32(std::clamp(std::ceil(std::max(0.0f, hi_y)), 0.0f, fh));
        y0 = std::max(y0, u32(std::max(g_lean.sy0, 0)));
        x0 = std::max(x0, u32(std::max(g_lean.sx0, 0)));
        x1 = std::min(x1, u32(g_lean.sx1 + 1));
        y1 = std::min(y1, u32(g_lean.sy1 + 1));
        if (!FastRowsCover(fast, *calls[i].context, std::max(1u, y1)) || !quiet_pages(x0, x1, y1, y0)) break;
        ux0 = std::min(ux0, x0), ux1 = std::max(ux1, x1), uy0 = std::min(uy0, y0), uy1 = std::max(uy1, y1);
        ++kept;
    }
    hand_over(i);
    if (kept) {
        g_run_kept += kept;
        g_raw_kept += kept;
        g_draws += kept;
        g_fast_hits += kept;
        g_run.x0 = std::min(g_run.x0, ux0), g_run.x1 = std::max(g_run.x1, ux1);
        g_run.y0 = std::min(g_run.y0, uy0), g_run.y1 = std::max(g_run.y1, uy1);
        g_last_draw_site = 0;
        fast.last_draw = g_draws;
    }
    return i;
}

void OnDraw(const gs::Gs::DrawCall& call);
/* The GS's batch (Gs::on_draw_batch, PS2HOST_GPU_RUNS): each draw in order - the run kept back's own straight the
   lean way (no call through the GS's std::function, no OnDraw on the way: half of a lean primitive's ~95 ns, P1's
   GS_STATS=3 on 84b19a8), the rest as OnDraw takes them. */
/* LeanDraw for the rest of a GS batch at once (its draws share generation, PRIM and context): each one's triangles,
   bounds and scissor test in one loop, DrewQuiet once on their union (quiet there, quiet for each - the same marks
   later), their vertices into the run. False before any change where a draw needs more (its rows past the state's,
   another gouraud) or the union is not quiet: then one by one. P1's --sample-gs on 0b2f9fd: LeanDraw, Triangles and
   DrewQuiet each primitive ~24 % of the GS thread. */
bool LeanBatch(Bridge& s, const gs::Gs::DrawCall* calls, std::size_t count) {
    FastState& fast = g_fast;
    if (fast.partial || fast.y_offset || fast.t_offset || fast.mutations != g_mutations) return false;
    static std::vector<ps2gpu::GsVertex> vertices;
    static std::vector<u32> sizes;
    vertices.resize(count * 6);
    sizes.clear();
    const float fw = float(g_lean.frame_width), fh = float(g_lean.frame_height);
    const float left = float(std::max(g_lean.sx0, 0)), top = float(std::max(g_lean.sy0, 0));
    const float right = float(std::min(g_lean.sx1, int(g_lean.frame_width) - 1));
    const float bottom = float(std::min(g_lean.sy1, int(g_lean.frame_height) - 1));
    u32 ux0 = ~0u, ux1 = 0, uy0 = ~0u, uy1 = 0;
    std::size_t used = 0;
    for (std::size_t i = 0; i < count; ++i) {
        ps2gpu::GsVertex* v = vertices.data() + used;
        bool gouraud = (calls[i].prim >> 3) & 1;
        const std::size_t n = Triangles(calls[i], g_lean.fst, g_lean.tw, g_lean.th, v, &gouraud);
        if (!n) {
            sizes.push_back(0);
            continue;
        }
        float lo_x = v[0].x, lo_y = v[0].y, hi_x = v[0].x, hi_y = v[0].y;
        for (std::size_t k = 1; k < n; ++k) {
            lo_x = std::min(lo_x, v[k].x);
            lo_y = std::min(lo_y, v[k].y);
            hi_x = std::max(hi_x, v[k].x);
            hi_y = std::max(hi_y, v[k].y);
        }
        if (std::floor(hi_x) < left || std::ceil(lo_x) > right || std::floor(hi_y) < top || std::ceil(lo_y) > bottom) {
            sizes.push_back(0);                     // (as OnDrawOne: wholly outside the scissor, nothing drawn)
            continue;
        }
        u32 x0 = u32(std::clamp(std::floor(std::min(fw, lo_x)), 0.0f, fw));
        u32 x1 = u32(std::clamp(std::ceil(std::max(0.0f, hi_x)), 0.0f, fw));
        u32 y0 = u32(std::clamp(std::floor(std::min(fh, lo_y)), 0.0f, fh));
        u32 y1 = u32(std::clamp(std::ceil(std::max(0.0f, hi_y)), 0.0f, fh));
        y0 = std::max(y0, u32(std::max(g_lean.sy0, 0)));
        x0 = std::max(x0, u32(std::max(g_lean.sx0, 0)));
        x1 = std::min(x1, u32(g_lean.sx1 + 1));
        y1 = std::min(y1, u32(g_lean.sy1 + 1));
        if (std::max(1u, y1) > fast.rows || gouraud != g_run.gouraud) return false;
        ux0 = std::min(ux0, x0), ux1 = std::max(ux1, x1), uy0 = std::min(uy0, y0), uy1 = std::max(uy1, y1);
        for (std::size_t k = 0; k < n; ++k) v[k].z = std::min(v[k].z, fast.zmax);
        sizes.push_back(u32(n));
        used += n;
    }
    if (used) {
        if (g_run.target && !DrewQuiet(*g_run.target, ux0, ux1, uy1, uy0)) return false;
        if (g_run.depth && !DrewQuiet(*g_run.depth, ux0, ux1, uy1, uy0)) return false;
    }
    // Committed: each drawn one as LeanDraw would have it.
    const ps2gpu::GsVertex* v = vertices.data();
    for (u32 n : sizes) {
        if (!n) continue;
        s.renderer->RunAdd(v, n);
        v += n;
        ++g_run_kept;
        ++g_draws;
        ++g_fast_hits;
    }
    if (used) {
        g_run.x0 = std::min(g_run.x0, ux0), g_run.x1 = std::max(g_run.x1, ux1);
        g_run.y0 = std::min(g_run.y0, uy0), g_run.y1 = std::max(g_run.y1, uy1);
        g_last_draw_site = 0;
        fast.last_draw = g_draws;
    }
    return true;
}

/* The rest of the batch the draw being made came in (OnDrawBatch), for its cover (BatchCover): the draws after it,
   nothing else between them. */
const gs::Gs::DrawCall* g_batch_next = nullptr;
std::size_t g_batch_left = 0;
std::size_t g_batch_skip = 0;   // the next draws of the batch already made (PointwiseDepthBatch)

void OnDrawBatch(const gs::Gs::DrawCall* calls, std::size_t count) {
    Bridge& s = *g_bridge;
    struct Clear {
        ~Clear() { g_batch_next = nullptr, g_batch_left = 0, g_batch_skip = 0; }
    } clear;
    g_batch_skip = 0;
    // (Untextured button symbols replaced - prompts::SetSymbolColours: each its own, so no fast run or look-ahead
    // reaches past the next one; found once forward, O(count) a batch.)
    const bool symbols = prompts::SymbolsWanted();
    // (Calls [scanned, next_symbol) the look-ahead found no symbol's: SymbolDrawKnownNone for them.)
    const bool frame_known = g_symbols.frame == s.frame;     // (the look-ahead asked with this frame's state)
    std::size_t scanned = 0;
    std::size_t next_symbol = symbols ? NextSymbol(calls, 0, count) : count;
    for (std::size_t i = 0; i < count; ++i) {
        if (g_batch_skip) {
            --g_batch_skip;
            continue;
        }
        const gs::Gs::DrawCall& call = calls[i];
        if (g_draw_probe) ProbeDraw(s, call);
        if (symbols && next_symbol < i) scanned = i, next_symbol = NextSymbol(calls, i, count);
        if (symbols && frame_known && i >= scanned && i < next_symbol ? SymbolDrawKnownNone(s, call)
                                                                      : SymbolDraw(s, call))
            continue;
        if (symbols && next_symbol <= i) scanned = i + 1, next_symbol = NextSymbol(calls, i + 1, count);
        const std::size_t end = next_symbol;        // (count without symbols)
        g_batch_next = calls + i + 1;
        g_batch_left = end - i - 1;
        if (!g_draw_probe && g_lean.on && g_run.active && call.generation && call.generation == g_lean.generation &&
            call.context == g_lean.context && call.prim == g_lean.prim && !g_present_waits && !s.Dumping()) {
            // (The rest of the batch shares this one's generation, PRIM and context: up to 64 of it at once - a chunk
            // that fails costs no more than its own (the whole rest each time was quadratic: 14c19ad at 1080p, 3-5
            // pictures a second, P1), and a smaller union is quiet more often.)
            // (LeanBatch: off - P1's A/B on cee0fe9, 1080p in the fight: the unions were often not quiet, every
            // failed chunk made its triangles twice, RUNS=1 -18 %. One by one, as on fa2fa08.)
            static const bool lean_batch = std::getenv("PS2HOST_GPU_LEAN_BATCH") != nullptr;
            const std::size_t chunk = std::min<std::size_t>(64, end - i);
            if (lean_batch && LeanBatch(s, calls + i, chunk)) {
                i += chunk - 1;
                continue;
            }
            // (PS2HOST_GPU_RAW: the rest without vertex work here, as far as it goes - RawLean.)
            if (RawOn()) {
                const std::size_t took = RawLean(s, calls + i, end - i);
                if (took) {
                    i += took - 1;
                    continue;
                }
            }
            if (LeanDraw(s, call)) continue;
            ++g_batch_slow[5];
            g_lean_tried = true;
        } else {
            if (!g_lean.on) ++g_lean_off_by[g_lean_off_cause];
            ++g_batch_slow[!g_lean.on ? 0 : !g_run.active ? 1 : !call.generation || call.generation != g_lean.generation ? 2
                           : call.context != g_lean.context || call.prim != g_lean.prim ? 3 : 4];
        }
        g_symbol_asked = true;                      // (asked above: OnDrawOne need not ask again)
        OnDraw(call);
        g_lean_tried = false;
        g_symbol_asked = false;
    }
}

void OnDrawOne(const gs::Gs::DrawCall& call) {
    // Timed only past the fast path below: two clock reads a primitive were
    // a twentieth of the GS thread.
    std::optional<Timed> timed;
    StatsStep(-1);                                  // (PS2HOST_GS_STATS=2)
    Bridge& s = *g_bridge;
    if (g_draw_probe && !g_lean_tried) ProbeDraw(s, call);     // (a batch's: seen in OnDrawBatch)
    if (!g_symbol_asked && SymbolDraw(s, call)) return;         // (a batch's: asked in OnDrawBatch)
    // The lean fast path: one more of the run kept back's own (Lean) - not again for a batch's draw it just declined.
    if (!g_draw_probe && !g_lean_tried && g_lean.on && g_run.active && call.generation && call.generation == g_lean.generation &&
        call.context == g_lean.context && call.prim == g_lean.prim && !g_present_waits && !s.Dumping()) {
        // (PS2HOST_GS_STATS=3: LeanDraw's own time, against OnDraw's - where a lean primitive's ~80 ns go.)
        std::optional<TicksInto> lean_timed;
        if (kGsStatsLean) ++g_stats_leans, lean_timed.emplace(g_stats_lean_ticks);
        if (LeanDraw(s, call)) return;
    }
    const u32 type = u32(call.prim & 7);
    if (type == 7) return;
    if (!s.primary && type < 3) return;                 // the shadow compares what it has always drawn
    const gs::Context& c = *call.context;
    if (g_present_waits) {
        u32 fbp = 0, fbw = 0, psm = 0;
        if (!gs::TheGs().Displayed(&fbp, &fbw, &psm) || Bits(c.frame, 0, 9) != fbp) PresentWaiting();
    }
    // The frame and scissor as the registers have them; the draw's whole
    // state (a large struct) is made past the fast path below, which reuses
    // the one before.
    const u32 frame_psm = Bits(c.frame, 24, 6), frame_width = std::min(2048u, std::max(1u, Bits(c.frame, 16, 6)) * 64);
    // The rows a page holds twice over in a 16-bit format: a 16-bit view of a
    // 448-row picture is 896 rows (Burnout 3 writes its depth into the
    // picture's alpha through one - at 512 rows, the lower half went unwritten,
    // its haze and the sun's halo with it).
    const u32 frame_height = Is16(frame_psm) ? 1024 : 512;
    const int scissor_x0 = int(Bits(c.scissor, 0, 11)), scissor_x1 = int(Bits(c.scissor, 16, 11));
    const int scissor_y0 = int(Bits(c.scissor, 32, 11)), scissor_y1 = int(Bits(c.scissor, 48, 11));
    const bool fst = (call.prim >> 8) & 1;
    const u32 tw = 1u << std::min(Bits(c.tex0, 26, 4), 10u), th = 1u << std::min(Bits(c.tex0, 30, 4), 10u);
    // The primitive as triangles, and the pixels it can reach.
    ps2gpu::GsVertex v[6];
    bool gouraud = (call.prim >> 3) & 1;
    const std::size_t n = Triangles(call, fst, tw, th, v, &gouraud);
    if (!n) return;
    StatsStep(0);
    // The vertices' extremes, then rounded once (floor, ceil and the clamp
    // keep order: the same bounds as rounding each vertex).
    // (The vertices' own extremes once - the scissor check below wants them unclamped.)
    float lo_x = v[0].x, lo_y = v[0].y, hi_x = v[0].x, hi_y = v[0].y;
    for (std::size_t i = 1; i < n; ++i) {
        lo_x = std::min(lo_x, v[i].x);
        lo_y = std::min(lo_y, v[i].y);
        hi_x = std::max(hi_x, v[i].x);
        hi_y = std::max(hi_y, v[i].y);
    }
    const float low_x = std::min(float(frame_width), lo_x), high_x = std::max(0.0f, hi_x);
    const float low_y = std::min(float(frame_height), lo_y), high_y = std::max(0.0f, hi_y);
    u32 x0 = u32(std::clamp(std::floor(low_x), 0.0f, float(frame_width)));
    // Exclusive: the GS draws the pixels whose centres lie before the far edge.
    u32 x1 = u32(std::clamp(std::ceil(high_x), 0.0f, float(frame_width)));
    u32 y0 = u32(std::clamp(std::floor(low_y), 0.0f, float(frame_height)));
    u32 y1 = u32(std::clamp(std::ceil(high_y), 0.0f, float(frame_height)));
    y0 = std::max(y0, u32(std::max(scissor_y0, 0)));
    x0 = std::max(x0, u32(std::max(scissor_x0, 0)));
    x1 = std::min(x1, u32(scissor_x1 + 1));
    y1 = std::min(y1, u32(scissor_y1 + 1));
    if (s.primary) {
        // Wholly outside the scissor (or the buffer): nothing to draw, and no
        // image to bring up to date for it. Burnout 3's garage sends thousands
        // a frame to FRAME 0, FBW 1, whose colour and Z alias the same page.
        const float left = float(std::max(scissor_x0, 0)), top = float(std::max(scissor_y0, 0));
        const float right = float(std::min(scissor_x1, int(frame_width) - 1));
        const float bottom = float(std::min(scissor_y1, int(frame_height) - 1));
        if (std::floor(hi_x) < left || std::ceil(lo_x) > right || std::floor(hi_y) < top || std::ceil(lo_y) > bottom)
            return;
        if (Bits(c.test, 16, 1) && Bits(c.test, 17, 2) == 0) return;    // ZTST NEVER: every pixel fails
    }
    if (s.primary && type == 6 && Is16(frame_psm) && ((call.prim >> 4) & 1)) {
        FlushRun(s, kRunOtherWay);                  // (a run kept back goes first: PendingRun)
        if (Shuffle(s, call, c, frame_psm)) return;
    }
    const u32 rows = std::max(1u, y1);
    // The registers of the primitive before, and nothing changed since: its
    // state, target and depth buffer again (most of a frame's tens of
    // thousands of primitives; the lookups and checks were half the GS
    // thread's time).
    FastState& fast = g_fast;       // (FastState, above OnDrawOne: the lean fast path reads it too)
    // The registers compared; found the same, their generation is remembered so that the next draw of it skips this.
    const auto SameRegs = [&](const u64* now, const u64* before, u64 generation) {
        if (std::memcmp(now, before, 12 * sizeof(u64)) != 0) return false;
        fast.generation = generation;
        return true;
    };
    const u64 regs[12] = {call.prim, c.frame, c.scissor, c.tex0, c.tex1, c.clamp, c.alpha, c.test, c.zbuf,
                          call.texa, call.fogcol | (u64(call.pabe) << 63), c.miptbp1 ^ (c.miptbp2 * 31)};
    // PS2HOST_GPU_TEXDUMP's texture (from PS2HOST_GPU_TEXDUMP_FROM's frame): each draw of it, the fast path's
    // too - what it sampled (the key, a target, the format), the CLUT the draw named (palette: its version) beside
    // the GS model's CLUT then (id, hash), 400 lines at most (God of War II's HUD under --gpu, 2026-11-25).
    const auto log_draw = [&](const char* path, const ps2gpu::GsDrawState& st) {
        static const char* const want = std::getenv("PS2HOST_GPU_TEXDUMP");
        static const unsigned long long from =
            std::getenv("PS2HOST_GPU_TEXDUMP_FROM") ? std::strtoull(std::getenv("PS2HOST_GPU_TEXDUMP_FROM"), nullptr, 10) : 0;
        static int lines = 0;
        if (!want || !st.textured || Bits(c.tex0, 0, 14) != u32(std::strtoul(want, nullptr, 16)) || s.frame < from ||
            lines >= 400)
            return;
        ++lines;
        const auto& clut = gs::TheGs().Clut();
        const u64 model = Hash(reinterpret_cast<const unsigned char*>(clut.data()), 1024) | 1;
        std::fprintf(stderr, "[texdraw] frame %llu prim %llu %s: tex0 %016llX key %llu target %d format %u %s "
                     "version %016llX; model's CLUT id %llu hash %016llX %s\n", (unsigned long long)s.frame,
                     (unsigned long long)gs::TheGs().primitives(), path, (unsigned long long)c.tex0,
                     (unsigned long long)st.texture, int(st.texture_target), unsigned(st.tex_format),
                     st.palette ? "palette" : "baked", (unsigned long long)st.clut_version,
                     (unsigned long long)gs::TheGs().clut_id(), (unsigned long long)model,
                     st.palette && st.clut_version != model ? "<- NOT THE MODEL'S" : "");
    };
    const auto inside_decoded = [&](const Cached* t) {
        u32 w = tw, h = th;
        DecodeExtent(c, tw, th, 1, v, n, &w, &h);
        return w <= t->dec_w && h <= t->dec_h;
    };
    // More rows than the cached primitive's, but in the same rows of pages of the target and of the depth buffer:
    // every check the slow path makes by rows goes through Blocks (target growth, texture overlap, colour / Z
    // overlap, the depth buffer's growth), so it would decide the same (2026-11-19: 4.5 M of the hangar's 34 M
    // primitives missed only so). Not where the target lies inside another (Containing's offset).
    // PS2HOST_GPU_FAST_ROWS=0: the old check (rows <= the cached primitive's).
    static const bool fast_rows = [] {
        const char* e = std::getenv("PS2HOST_GPU_FAST_ROWS");
        return !(e && e[0] == '0');
    }();
    const auto same_pages = [&] {
        if (!fast_rows || fast.y_offset) return false;
        const ps2gpu::GsDrawState& fs = fast.state;
        const u32 zpsm_fast = 0x30 | Bits(c.zbuf, 24, 4);
        return Blocks(fs.fbp, fs.fbw, fs.psm, rows) == Blocks(fs.fbp, fs.fbw, fs.psm, fast.rows) &&
               Blocks(fs.zbp, fs.fbw, zpsm_fast, rows) == Blocks(fs.zbp, fs.fbw, zpsm_fast, fast.rows);
    };
    // COLCLAMP 0 the fast way too where the state cannot wrap (MayWrap: DrawWrapped's states alone draw otherwise) -
    // God of War II draws most with COLCLAMP 0: 4.7 M of its 15 M fast-path misses (P1's GS stats on 9932fb9).
    // PS2HOST_GPU_FAST_COLCLAMP0=0: never (as before 2026-12-06).
    static const bool fast_colclamp0 = [] {
        const char* e = std::getenv("PS2HOST_GPU_FAST_COLCLAMP0");
        return !(e && e[0] == '0');
    }();
    if (s.primary && fast.valid && (call.colclamp || fast_colclamp0) &&
        fast.mutations == g_mutations && fast.context == call.context &&
        (rows <= fast.rows || same_pages()) &&
        ((call.generation && call.generation == fast.generation) || SameRegs(regs, fast.regs, call.generation)) &&
        !s.Dumping() &&
        (!fast.source || !fast.source->stale) && (!fast.partial || inside_decoded(fast.partial))) {
        StatsStep(1);
        // (Taken for the same rows of pages: those rows the fast state's from now, so the lean ways take the next
        // such primitive too - FastRowsCover.)
        if (rows > fast.rows) fast.rows = rows;
        ps2gpu::GsDrawState& st = fast.state;      // (the renderer copies what it keeps)
        st.gouraud = gouraud;
        for (std::size_t i = 0; i < n; ++i) v[i].z = std::min(v[i].z, fast.zmax);
        if (fast.y_offset) {
            for (std::size_t i = 0; i < n; ++i) v[i].y += float(fast.y_offset);
            y0 += fast.y_offset;
            y1 += fast.y_offset;
        }
        if (fast.t_offset)
            for (std::size_t i = 0; i < n; ++i) v[i].t += float(fast.t_offset) * v[i].q / float(fast.th);
        // COLCLAMP 0 of a state that may wrap (God of War II's shadow volumes, ~1 k a frame): as the slow path draws
        // it (DrawWrapped, else DrawOn), no run or repeat - the renderer's last draw may be the wrap's subtraction.
        if (!call.colclamp && MayWrap(st)) {
            FlushRun(s, kRunOtherWay);
            const bool wrapped = DrawWrapped(s, st, v, n);
            if (!wrapped) DrawOn(s, st, v, n, 0);
            fast.last_draw = wrapped ? ~0ull : g_draws;
            if (fast.draws_colour) Drew(s, *fast.target, x0, x1, y1, y0);
            if (fast.depth) Drew(s, *fast.depth, x0, x1, y1, y0);
            ++g_fast_hits;
            StatsStep(2);
            return;
        }
        // The renderer's last draw this state's (but for gouraud) when
        // nothing has drawn since the one before this.
        log_draw("fast", st);
        // Primitive runs (a measure first, 2026-12-02): the renderer's last draw again, of a state a run of
        // primitives could be drawn in one call - not sampling a target (feedback), no alpha test the renderer
        // draws in two passes (its two_pass: AFAIL FB_ONLY/ZB_ONLY with depth written, or RGB_ONLY), no DATE, no
        // blend the renderer does in the shader (ShaderBlend's cases, near enough for a count). `run` tells the
        // renderer (DrawTrianglesAgain; PS2HOST_GPU_RUN_STATS times those draws on its thread).
        // (Counted only with PS2HOST_GS_STATS or PS2HOST_GPU_RUN_STATS: the renderer's two virtual calls and the
        // tests a primitive were 2 % of the GS thread - his souls capture at 1080p, 2026-12-10 - for statistics.)
        static const bool count_runs = kGsStats || [] {
            const char* e = std::getenv("PS2HOST_GPU_RUN_STATS");
            return e && *e && *e != '0';
        }();
        bool run = false;
        if (count_runs && fast.last_draw == g_draws) {
            const bool two_pass = s.renderer->DrawsInTwoPasses(st);     // (the renderer's own rule: RgbOnlyOnePass)
            // (ShaderBlend's rule but its soft DATE: 16-bit target; A != B with C = Ad on a tiny target or a sprite, or
            // C = FIX over 0x80.)
            const bool shader_blend =
                st.blend && (Is16(st.psm) || (st.a != st.b && ((st.c == ps2gpu::BlendAlpha::Dest &&
                                                                 (st.fbw <= 2 || st.sprite_prim)) ||
                                                                (st.c == ps2gpu::BlendAlpha::Fix && st.fix > 0x80))));
            if (st.texture_target) ++g_run_not[0];
            else if (st.date) ++g_run_not[1];
            else if (two_pass) ++g_run_not[2];
            else if (shader_blend) ++g_run_not[3];
            else ++g_run_able, run = true;
        }
        // PS2HOST_GPU_RUNS (PendingRun): kept back with the run's others where it is right after the last and inside
        // the marked rectangles; not sampling a target (whose staleness the next primitive's fast path reads).
        const bool runs = RunsOn();
        Owned* const run_target = fast.draws_colour ? fast.target : nullptr;
        // (Not a state sampling a target: its feedback copies grew with the runs - P1's GPU profile on 1382d86,
        // "draws into 108 from target 108" 1.4 -> 4.4 %, feedback copies 1.5 -> 4.0 %.)
        bool keep = runs && fast.last_draw == g_draws && !fast.source && !st.texture_target && GsThreadRunning() &&
                    (!run_target || DrewQuiet(*run_target, x0, x1, y1, y0)) &&
                    (!fast.depth || DrewQuiet(*fast.depth, x0, x1, y1, y0));
        if (keep) {
            if (g_run.active && (g_run.key != &st || g_run.gouraud != st.gouraud || g_run.target != run_target ||
                                 g_run.depth != fast.depth))
                FlushRun(s, kRunNewState);
            if (!g_run.active && s.renderer->RunBegin(st)) {
                g_run.active = true;
                g_run.key = &st;
                g_run.gouraud = st.gouraud;
                g_run.target = run_target;
                g_run.depth = fast.depth;
                g_run.x0 = x0, g_run.x1 = x1, g_run.y0 = y0, g_run.y1 = y1;
            }
            keep = g_run.active;
        }
        if (keep) {
            ++g_run_kept;
            s.renderer->RunAdd(v, n);
            // The next of this generation, context and PRIM the lean way (Lean) - not sprites into a 16-bit view
            // (Shuffle's choice is the sprite's own), not where the texture dump logs each draw.
            static const bool texdump = std::getenv("PS2HOST_GPU_TEXDUMP") != nullptr;
            g_lean.on = call.generation != 0 && !texdump && !(type == 6 && Is16(frame_psm) && ((call.prim >> 4) & 1));
            if (!g_lean.on) g_lean_off_cause = 9;
            g_lean.generation = call.generation;
            g_lean.prim = call.prim;
            g_lean.mutations = g_mutations;
            g_lean.context = call.context;
            g_lean.fst = fst;
            g_lean.tw = tw, g_lean.th = th;
            g_lean.frame_width = frame_width, g_lean.frame_height = frame_height;
            g_lean.sx0 = scissor_x0, g_lean.sx1 = scissor_x1, g_lean.sy0 = scissor_y0, g_lean.sy1 = scissor_y1;
            g_run.x0 = std::min(g_run.x0, x0), g_run.x1 = std::max(g_run.x1, x1);
            g_run.y0 = std::min(g_run.y0, y0), g_run.y1 = std::max(g_run.y1, y1);
            ++g_draws;
            g_last_draw_site = 0;
            fast.last_draw = g_draws;
            ++g_fast_hits;
            StatsStep(2);
            return;
        }
        if (runs) ++g_run_refused[fast.last_draw != g_draws ? 2 : fast.source ? 0 : 1];
        FlushRun(s, kRunOtherWay);
        if (fast.last_draw == g_draws) {
            ++g_draws;
            g_last_draw_site = 0;
            s.renderer->DrawTrianglesAgain(st, v, n, run);
        } else {
            ++g_run_broken_by[fast.last_draw == ~0ull ? 7 : g_last_draw_site];
            DrawOn(s, st, v, n, 0);
        }
        fast.last_draw = g_draws;
        if (fast.draws_colour) Drew(s, *fast.target, x0, x1, y1, y0);
        if (fast.depth) Drew(s, *fast.depth, x0, x1, y1, y0);
        ++g_fast_hits;
        StatsStep(2);
        return;
    }
    // The rest - a fast-path miss: the state made, images found and brought up to date - out of line, so that the
    // fast path above (most primitives) does not pay its prologue: a 1.6 KB frame and nine vector registers saved
    // on every call were a few % of God of War II's GS thread at 1080p (P1's --sample-gs, 2026-12-02).
#if defined(__clang__) || defined(__GNUC__)
#define PS2HOST_OUT_OF_LINE __attribute__((noinline))
#else
#define PS2HOST_OUT_OF_LINE
#endif
    [&]() PS2HOST_OUT_OF_LINE {
    std::optional<TicksInto> slow_timed;            // (PS2HOST_GS_STATS)
    if (kGsStats) ++g_stats_slows, slow_timed.emplace(g_stats_slow_ticks);
    FlushRun(s, kRunOtherWay);                      // (a run kept back goes first: PendingRun)
    if (s.primary) {
        int why = 5;
        const bool clut_only = g_mutations - fast.mutations == g_clut_mutations - fast.clut_mutations;
        bool regs_same = true, tex0_clut_only = true;
        for (int i = 0; i < 12; ++i)
            if (regs[i] != fast.regs[i]) {
                regs_same = false;
                if (i != 3 || ((regs[i] ^ fast.regs[i]) & ((u64(1) << 37) - 1))) tex0_clut_only = false;
            }
        if (!fast.valid) why = 0;
        else if (!clut_only) why = 3;
        else if (fast.mutations != g_mutations && regs_same) why = 1;
        else if (fast.mutations != g_mutations && tex0_clut_only) why = 2;
        else if (!regs_same) why = 4;
        ++g_fast_misses[why];
        // Diagnosis 2 (2026-11-19): which registers differ ("other registers"), and whether one of the last
        // eight cacheable states would have matched (a small multi-entry fast path); the rest split by cause.
        if (why == 3) ++g_miss_site[g_last_mutation_site];
        if (why == 4) {
            int differ = 0;
            for (int i = 0; i < 12; ++i)
                if (regs[i] != fast.regs[i]) { ++g_miss_reg[i]; ++differ; }
            if (differ == 1) ++g_miss_single;
            for (const auto& r : g_fast_ring)
                if (r.mutations == g_mutations && r.context == call.context &&
                    std::memcmp(r.regs, regs, sizeof regs) == 0) { ++g_miss_ring_hit; break; }
        } else if (why == 5) {
            if (fast.context != call.context) ++g_miss_rest[0];
            else if (rows > fast.rows) ++g_miss_rest[1];
            else if (s.Dumping()) ++g_miss_rest[2];
            else if (fast.source && fast.source->stale) ++g_miss_rest[3];
            else if (!call.colclamp) ++g_miss_rest[5];  // (COLCLAMP 0: never the fast path)
            else ++g_miss_rest[4];
        }
    }
    fast.valid = false;
    timed.emplace(Section::GpuBridge);
    ps2gpu::GsDrawState state;
    state.fbp = Bits(c.frame, 0, 9);
    state.fbw = std::max(1u, Bits(c.frame, 16, 6));
    state.psm = frame_psm;
    state.fbmsk = u32(c.frame >> 32);
    state.width = frame_width;
    state.height = frame_height;
    state.scissor_x0 = scissor_x0;
    state.scissor_x1 = scissor_x1;
    state.scissor_y0 = scissor_y0;
    state.scissor_y1 = scissor_y1;
    state.gouraud = gouraud;
    state.textured = (call.prim >> 4) & 1;
    state.sprite = type == 6 && s.renderer->Scale().Upscaled();     // (at 1x it would only split batches)
    state.sprite_prim = type == 6;
    if (s.primary && s.Dumping()) {
        const auto key = std::make_tuple(state.fbp, state.fbw, state.psm);
        if (key != s.last_target) {
            if (std::get<0>(s.last_target) != ~0u) DumpPass(s, s.last_target);
            ++s.pass;
            std::fprintf(stderr, "[gpu-pass] %03u: frame %X/%u/%02X fbmsk %08X; prim %llX tex0 %llX clamp %llX; "
                                 "alpha %llX test %llX zbuf %llX\n",
                         unsigned(s.pass), unsigned(state.fbp), unsigned(state.fbw), unsigned(state.psm),
                         unsigned(state.fbmsk), static_cast<unsigned long long>(call.prim),
                         static_cast<unsigned long long>(c.tex0), static_cast<unsigned long long>(c.clamp),
                         static_cast<unsigned long long>(c.alpha), static_cast<unsigned long long>(c.test),
                         static_cast<unsigned long long>(c.zbuf));
            s.last_target = key;
        }
    }
    Owned* target = nullptr;
    Owned* tex_source = nullptr;
    const Cached* tex_partial = nullptr;    // the texture, decoded in part (CachedTexture)
    u32 tex_wrap_end = 0;                   // ...its part past the end of memory, from block 0 (CachedTexture)
    bool tex_tinted = false;                // ...a port's tint on its vertices (no fast path then)
    u32 y_offset = 0, t_offset = 0, x_offset = 0;
    u32 draw_rows = rows;
    u32 z_shift = 0;                    // the depth buffer's pages, moved with the target
    if (s.primary && !s.owned.count(std::make_tuple(state.fbp, state.fbw, state.psm, false))) {
        Owned* base = Containing(s, state.fbp, state.fbw, state.psm, &y_offset, &x_offset);
        // Pages across: the draw inside the base's width.
        if (base && x_offset && x1 + x_offset > base->fbw * 64) base = nullptr;
        // Its depth buffer as far into the base's (Burnout 3's player 2 has
        // its Z 224 rows into the picture's depth buffer too): there, or the
        // buffer stays apart - or, pages across (no depth buffer moves so),
        // a Z that only goes into the target's own memory (ZTST ALWAYS:
        // ZIntoColour) or none.
        if (base && Bits(c.test, 16, 1)) {
            const u32 pages = state.fbp - base->fbp, zbp = Bits(c.zbuf, 0, 9);
            const u32 zpsm_early = 0x30 | Bits(c.zbuf, 24, 4);
            const auto colour = Blocks(state.fbp, state.fbw, state.psm, rows);
            const auto z = Blocks(zbp, state.fbw, zpsm_early, rows);
            const bool z_inside = Bits(c.test, 17, 2) == 1 &&
                                  (Bits(c.zbuf, 32, 1) || (colour.first < z.second && z.first < colour.second) ||
                                   (base->begin < z.second && z.first < base->full_end));
            if (!x_offset && zbp >= pages && s.owned.count(std::make_tuple(zbp - pages, state.fbw, zpsm_early, true)))
                z_shift = pages;
            else if (!(x_offset && z_inside)) base = nullptr, y_offset = 0, x_offset = 0;
        }
        if (base && x_offset) {
            state.scissor_x0 += int(x_offset);
            state.scissor_x1 += int(x_offset);
            for (std::size_t i = 0; i < n; ++i) v[i].x += float(x_offset);
            x0 += x_offset;
            x1 += x_offset;
        }
        if (base) {
            state.fbp = base->fbp;
            state.scissor_y0 += int(y_offset);
            state.scissor_y1 += int(y_offset);
            for (std::size_t i = 0; i < n; ++i) v[i].y += float(y_offset);
            y0 += y_offset;
            y1 += y_offset;
            draw_rows = std::max(1u, y1);
        }
    }
    // A sprite writing every bit kept over all it covers (Use's cover: its stale rows need not come back first): no
    // blending, alpha test off or ALWAYS, no DATE, depth test off or ALWAYS, FBMSK over no stored bit (colour) / ZMSK
    // off (depth), not sampling the image's own memory; its corners inside the scissor. God of War II's glow chain
    // redraws whole views that were stale from each other (P1, 2026-12-03: ~11 conversions a frame, 10 % of the GPU
    // at 2880x2160).
    const auto sprite_cover = [&](bool for_depth, u32 bp, u32 bw, u32 psm, u32 height, Cover* out) {
        if (type != 6 || !n) return out->no = 1, true;
        const u64 test = c.test;
        // Blending refuses only where its equation reads the target: (A - B) * C + D with Cd in A, B or D, or Ad as
        // C - A == B leaves D alone (P1's c5cd77b counts, 2026-12-03: 78 % of the refused were "blending").
        if ((call.prim >> 6) & 1) {
            const u32 a = Bits(c.alpha, 0, 2), bb = Bits(c.alpha, 2, 2), cc = Bits(c.alpha, 4, 2), d = Bits(c.alpha, 6, 2);
            const bool same = a == bb;
            if (d == 1 || (!same && (a == 1 || bb == 1 || cc == 1))) return out->no = 2, true;
        }
        if (Bits(test, 0, 1) && Bits(test, 1, 3) != 1) return out->no = 3, true;
        if (Bits(test, 14, 1)) return out->no = 4, true;
        if (for_depth) {
            if (!Bits(test, 16, 1) || Bits(test, 17, 2) != 1) return out->no = 5, true;
            if (Bits(c.zbuf, 32, 1)) return out->no = 6, true;
        } else {
            const u32 stored = psm == gs::PSMCT24 ? 0xFFFFFFu : Is16(psm) ? 0x80F8F8F8u : 0xFFFFFFFFu;
            if (Bits(test, 16, 1) && Bits(test, 17, 2) != 1) return out->no = 5, true;
            if (state.fbmsk & stored) return out->no = 6, true;
        }
        if ((call.prim >> 4) & 1) {
            const u32 tbp = Bits(c.tex0, 0, 14), tbw = Bits(c.tex0, 14, 6), tpsm = Bits(c.tex0, 20, 6);
            const u32 tend = std::min(16384u, tbp + std::max(1u, tbw * 64 * th * PixelBits(tpsm) / 8 / 256 + 32));
            const auto ib = Blocks(bp, bw, psm, height);
            if (tbp < ib.second && ib.first < tend) return out->no = 7, true;
        }
        float lx = v[0].x, ly = v[0].y, hx = v[0].x, hy = v[0].y;
        for (std::size_t i = 1; i < n; ++i) {
            lx = std::min(lx, v[i].x), ly = std::min(ly, v[i].y);
            hx = std::max(hx, v[i].x), hy = std::max(hy, v[i].y);
        }
        out->x0 = std::max(lx, float(state.scissor_x0));
        out->y0 = std::max(ly, float(state.scissor_y0));
        out->x1 = std::min(hx, float(state.scissor_x1 + 1));
        out->y1 = std::min(hy, float(state.scissor_y1 + 1));
        // With the rest of its batch (OnDrawBatch): sprites of the same registers drawn right after it, nothing
        // between. God of War II copies its picture into its depth buffer's memory as 16 strips 32 wide - each alone
        // "not the whole width", so the first brought the whole image back (a full-size conversion a picture,
        // ~2.6 % of the GPU at 5x), though the strips together write every pixel of those rows (PCSX2 sees the
        // batch as one draw). The union where it is one rectangle with this one: the same rows, no gap across.
        // PS2HOST_GPU_BATCH_COVER=0: this sprite alone, as before.
        static const bool batch_cover = [] {
            const char* e = std::getenv("PS2HOST_GPU_BATCH_COVER");
            return !(e && *e == '0');
        }();
        // (The sprite's own rows from its two GS vertices, as the next ones' - by now `v` holds it as two triangles,
        // six vertices: a first cut tested n == 2 and never took a batch, P1's A/B on 775369a.)
        if (batch_cover && g_batch_left && !x_offset && !y_offset && call.generation && call.count == 2) {
            const float ly = std::min(call.vertices[0].y, call.vertices[1].y);
            const float hy = std::max(call.vertices[0].y, call.vertices[1].y);
            float spans[128][2];
            std::size_t found = 0;
            for (std::size_t j = 0; j < g_batch_left && found < 128; ++j) {
                const gs::Gs::DrawCall& next = g_batch_next[j];
                if (next.generation != call.generation || next.prim != call.prim || next.context != call.context ||
                    next.count != 2)
                    break;
                const gs::Vertex& a = next.vertices[0];
                const gs::Vertex& e = next.vertices[1];
                if (std::min(a.y, e.y) != ly || std::max(a.y, e.y) != hy) continue;
                spans[found][0] = std::max(std::min(a.x, e.x), float(state.scissor_x0));
                spans[found][1] = std::min(std::max(a.x, e.x), float(state.scissor_x1 + 1));
                ++found;
            }
            for (bool grew = true; grew;) {
                grew = false;
                for (std::size_t j = 0; j < found; ++j)
                    if (spans[j][0] < spans[j][1] && spans[j][0] <= out->x1 && spans[j][1] >= out->x0 &&
                        (spans[j][0] < out->x0 || spans[j][1] > out->x1)) {
                        out->x0 = std::min(out->x0, spans[j][0]);
                        out->x1 = std::max(out->x1, spans[j][1]);
                        grew = true;
                    }
            }
        }
        return true;
    };
    // PS2HOST_GPU_WHATIF_ZTRIP=1 (diagnosis only - WRONG pictures): a draw into a CT24 view over a depth buffer's own
    // memory (the same FBP and FBW) is left out - no conversion there or back. What God of War II's depth "invert"
    // round trips cost (Z -> CT24 view, strips of Cs - Cd, back: P 12-04, design depth_pointwise_op).
    static const bool whatif_ztrip = [] {
        const char* e = std::getenv("PS2HOST_GPU_WHATIF_ZTRIP");
        return e && *e == '1';
    }();
    if (whatif_ztrip && s.primary && state.psm == gs::PSMCT24 &&
        (s.owned.count(std::make_tuple(state.fbp, state.fbw, u32(gs::PSMZ32), true)) ||
         s.owned.count(std::make_tuple(state.fbp, state.fbw, u32(gs::PSMZ24), true))))
        return;
    // A batch of untextured sprites blending a flat colour into a CT24 view over a Z24 depth buffer's own memory (the
    // same FBP and FBW), tiling whole pages of it: one pass on the depth buffer itself (PointwiseDepth), not the depth
    // through the view and back - God of War II inverts its depth so twice a picture (strips of 255 - Cd), each trip
    // three full-size passes (~1.4 ms a trip at 5x: P1's ZTRIP what-if on 96b156d, 12-04). Each byte's result
    // depends on that byte alone, so over whole pages either layout gives the same. ON by default since 12-04: exact
    // with zop.frag's round-trip mapping (f0c9caf) and, with the whole image changed, no copy (ping-pong, a26798e) -
    // P1: native 63/63, 5x vs rgb2 63/63, -0.50 ms a picture at 5x. (c90ddb9 was not exact: the image pixel's own
    // depth at a fractional scale.) PS2HOST_GPU_DEPTH_POINTWISE=0: the trip through the view, as before.
    static const bool depth_pointwise = [] {
        const char* e = std::getenv("PS2HOST_GPU_DEPTH_POINTWISE");
        return !(e && *e == '0');
    }();
    if (depth_pointwise && s.primary && state.psm == gs::PSMCT24 && type == 6 && call.count == 2 && call.generation &&
        !x_offset && !y_offset && s.renderer->CanPointwiseDepth()) {
        const u64 prim = call.prim, test = c.test;
        const u32 a = Bits(c.alpha, 0, 2), bb = Bits(c.alpha, 2, 2), cc = Bits(c.alpha, 4, 2), d = Bits(c.alpha, 6, 2);
        auto zit = s.owned.find(std::make_tuple(state.fbp, state.fbw, u32(gs::PSMZ32), true));
        if (zit == s.owned.end()) zit = s.owned.find(std::make_tuple(state.fbp, state.fbw, u32(gs::PSMZ24), true));
        // Blended (else the cover path), untextured, no fog, no antialiasing; FIX 0x80 as C, no 3s among A, B, D; no
        // PABE; alpha test off or ALWAYS, no DATE; no depth test or ALWAYS without Z written; every stored bit written.
        const bool ok_state = zit != s.owned.end() && zit->second.psm == gs::PSMZ24 && ((prim >> 6) & 1) &&
                              !((prim >> 4) & 1) && !((prim >> 5) & 1) && !((prim >> 7) & 1) && cc == 2 &&
                              Bits(c.alpha, 32, 8) == 0x80 && a < 3 && bb < 3 && d < 3 && !call.pabe &&
                              (!Bits(test, 0, 1) || Bits(test, 1, 3) == 1) && !Bits(test, 14, 1) &&
                              (!Bits(test, 16, 1) || (Bits(test, 17, 2) == 1 && Bits(c.zbuf, 32, 1))) &&
                              (state.fbmsk & 0xFFFFFFu) == 0;
        // The batch: this sprite and the next ones of the same registers, integer corners, the same rows, side by
        // side without gaps or overlaps from column 0 to the view's width, whole pages (32 rows) down, all inside the
        // scissor; one colour (a sprite's is its second vertex's).
        const auto whole = [](float f) { return f == std::floor(f) && f >= 0.0f; };
        const gs::Vertex& v0 = call.vertices[0];
        const gs::Vertex& v1 = call.vertices[1];
        const float ly = std::min(v0.y, v1.y), hy = std::max(v0.y, v1.y);
        std::size_t used = 0;
        bool ok = ok_state && whole(ly) && whole(hy) && hy > ly && u32(ly) % 32 == 0 && u32(hy) % 32 == 0 &&
                  int(ly) >= state.scissor_y0 && int(hy) <= state.scissor_y1 + 1 && state.scissor_x0 <= 0 &&
                  state.scissor_x1 + 1 >= int(state.fbw * 64);
        if (ok) {
            std::vector<std::pair<float, float>> spans;
            spans.emplace_back(std::min(v0.x, v1.x), std::max(v0.x, v1.x));
            const u32 rgb = u32(v1.r) | u32(v1.g) << 8 | u32(v1.b) << 16;
            for (std::size_t j = 0; j < g_batch_left; ++j) {
                const gs::Gs::DrawCall& next = g_batch_next[j];
                if (next.generation != call.generation || next.prim != call.prim || next.context != call.context ||
                    next.count != 2)
                    break;
                const gs::Vertex& a0 = next.vertices[0];
                const gs::Vertex& a1 = next.vertices[1];
                if (std::min(a0.y, a1.y) != ly || std::max(a0.y, a1.y) != hy) break;
                if ((u32(a1.r) | u32(a1.g) << 8 | u32(a1.b) << 16) != rgb) break;
                spans.emplace_back(std::min(a0.x, a1.x), std::max(a0.x, a1.x));
                ++used;
            }
            std::sort(spans.begin(), spans.end());
            float at = 0.0f;
            for (const auto& [x0s, x1s] : spans) {
                if (!whole(x0s) || !whole(x1s) || x0s != at || x1s <= x0s) {
                    ok = false;
                    break;
                }
                at = x1s;
            }
            ok = ok && at == float(state.fbw * 64);
            // PS2HOST_GPU_LOG: the first 40 batches of that state, made or not, with what they cover.
            static const bool gpu_log = std::getenv("PS2HOST_GPU_LOG") != nullptr;
            static int lines = 0;
            if (gpu_log && lines < 40) {
                ++lines;
                std::fprintf(stderr, "[gpu] PointwiseDepth %s: view %X/%u rows %.0f-%.0f, %zu strips (of %zu left in "
                             "the batch) to column %.0f of %u; Z %X/%u/%02X %ux%u; colour %06X ops A%u B%u D%u%s\n",
                             ok ? "made" : "NOT made", unsigned(state.fbp), unsigned(state.fbw), ly, hy, spans.size(),
                             g_batch_left, at, unsigned(state.fbw * 64), unsigned(zit->second.fbp),
                             unsigned(zit->second.fbw), unsigned(zit->second.psm), unsigned(zit->second.width),
                             unsigned(zit->second.height), unsigned(rgb), unsigned(a), unsigned(bb), unsigned(d),
                             call.colclamp ? " COLCLAMP" : "");
            }
            // (Every strip of the same registers and rows after it counts: one drawn twice overlaps, and is refused.)
            if (ok) {
                const u32 y0 = u32(ly), y1 = u32(hy);
                Owned& z = Use(s, zit->second.fbp, zit->second.fbw, zit->second.psm, true, zit->second.width,
                               zit->second.height, y1);
                const u32 ops = a | bb << 2 | d << 6 | (call.colclamp ? 256u : 0u);
                // (ops bits 16-21: the depth buffer's FBW - zop.frag's layouts.)
                s.renderer->PointwiseDepth(z.fbp, z.width, z.height, y0, y1 - y0, ops | (z.fbw & 63u) << 16, rgb);
                // Every other image over those pages stale now - Drew's quick ways (inside the last rectangle, or
                // already newer than memory there) take the others as made stale back then, but a view brought up
                // to date since by a conversion (not through memory) is not: God of War II's CT24 view, converted
                // from the depth between the two inverts, kept the first one's bytes and its depth comb (a Z16
                // shuffle reading that view) drew from them (P1's mid-frame bisect on 047f16b, 12-04).
                z.rect_dirty = false;
                z.gpu_newer = false;
                Drew(s, z, 0, state.fbw * 64, y1, y0);
                ++g_depth_pointwise;
                g_batch_skip = used;
                return;
            }
        }
    }
    Cover colour_cover;
    if (s.primary) {
        sprite_cover(false, state.fbp, state.fbw, state.psm, state.height, &colour_cover);
        target = &Use(s, state.fbp, state.fbw, state.psm, false, state.width, state.height, draw_rows, &colour_cover);
    }
    if (state.textured) {
        const u32 tex_psm = Bits(c.tex0, 20, 6), tbp_blocks = Bits(c.tex0, 0, 14);
        // A target read as PSMT8H (Burnout 3's glow and blur passes, ~900 a
        // picture in a race) indexes the GPU's CLUT by its alpha byte in the
        // shader (4): it was swizzled into GPU memory and decoded again each
        // time. PS2HOST_GPU_NO_8H_TARGET=1: not so - swizzled into memory and decoded, as any texture
        // (diagnosis: God of War II's glow reads its frame as PSMT8H through a CLUT the GPU drew, 2026-11-25).
        static const bool no_8h_target = std::getenv("PS2HOST_GPU_NO_8H_TARGET") != nullptr;
        const u32 tex_format = tex_psm == gs::PSMCT32 ? 0 : tex_psm == gs::PSMCT24 ? 1
                             : (tex_psm == gs::PSMCT16 || tex_psm == gs::PSMCT16S) ? 2
                             : (tex_psm == gs::PSMT8H && s.primary && !no_8h_target) ? 4 : 3;
        state.tw = tw;
        state.th = th;
        // A texture that is a target the GPU has drawn is sampled from it
        // (render to texture).
        if ((s.primary || s.targets_as_textures) && tex_format != 3 && tbp_blocks % 32 == 0) {
            const u32 candidates[2] = {tex_format == 2 ? tex_psm : gs::PSMCT32,
                                       tex_format == 2 ? tex_psm : tex_format == 4 ? gs::PSMCT32 : gs::PSMCT24};
            const u32 tex_fbw = Bits(c.tex0, 14, 6);
            for (u32 psm : candidates) {
                u32 tex_fbp = tbp_blocks / 32;
                // Inside another target (Containing): that one, its rows lower.
                if (s.primary && !s.owned.count(std::make_tuple(tex_fbp, tex_fbw, psm, false))) {
                    u32 offset = 0;
                    if (Owned* base = Containing(s, tex_fbp, tex_fbw, psm, &offset)) {
                        tex_fbp = base->fbp;
                        t_offset = offset;
                        for (std::size_t i = 0; i < n; ++i) v[i].t += float(offset) * v[i].q / float(th);
                    }
                }
                const bool known = s.primary ? s.owned.count(std::make_tuple(tex_fbp, tex_fbw, psm, false)) != 0
                                             : s.renderer->HasTarget(tex_fbp, tex_fbw, psm);
                if (!known) {
                    if (t_offset)
                        for (std::size_t i = 0; i < n; ++i) v[i].t -= float(t_offset) * v[i].q / float(th);
                    t_offset = 0;
                    continue;
                }
                if (s.primary) {
                    Owned& source = s.owned[std::make_tuple(tex_fbp, tex_fbw, psm, false)];
                    Pages sampled;
                    if (SampledPages(source, c.clamp, tw, th, v, n, &sampled)) Sample(s, source, sampled);
                    else {
                        g_sampling = true;
                        Use(s, tex_fbp, tex_fbw, psm, false, source.width, source.height, 1);   // sampling grows nothing
                        g_sampling = false;
                    }
                    tex_source = &source;
                    // PS2HOST_GPU_VIEW_LOG=1: a target sampled through an image of the other 32/24-bit format
                    // than the texture's (a CT24 texture from the CT32 image first, the candidates' order), with
                    // both images' last drawing - 200 at most (God of War II's glow buffers under --gpu,
                    // 2026-11-25: live only, they differ from a replay's). PS2HOST_GPU_VIEW_LOG_FROM=<frame>: only
                    // from that frame on, so the 200 lines are not used up before the point of interest.
                    static const bool view_log = std::getenv("PS2HOST_GPU_VIEW_LOG") != nullptr;
                    static const unsigned long long view_from = [] {
                        const char* v = std::getenv("PS2HOST_GPU_VIEW_LOG_FROM");
                        return v ? std::strtoull(v, nullptr, 10) : 0ull;
                    }();
                    static int view_lines = 0;
                    if (view_log && s.frame >= view_from && psm != tex_psm && tex_format != 4 && view_lines < 200) {
                        const auto other = s.owned.find(std::make_tuple(tex_fbp, tex_fbw, tex_psm, false));
                        ++view_lines;
                        std::fprintf(stderr, "[view] frame %llu prim %llu: tex psm %02X %X/%u sampled from the %02X "
                                     "image (drawn %llu, %s); the %02X image %s (drawn %llu)\n",
                                     (unsigned long long)s.frame, (unsigned long long)gs::TheGs().primitives(),
                                     unsigned(tex_psm), unsigned(tex_fbp), unsigned(tex_fbw), unsigned(psm),
                                     (unsigned long long)source.drawn_serial, source.stale ? "stale" : "current",
                                     unsigned(tex_psm), other == s.owned.end() ? "none" : "exists",
                                     other == s.owned.end() ? 0ull : (unsigned long long)other->second.drawn_serial);
                    }
                }
                if (tex_format == 4 && b_clut_rows_cpu_only(s)) {
                    // The CLUT rows only the CPU has, over to the GPU's first.
                    s.renderer->ClutRows(gs::TheGs().Clut().data(), s.clut_cpu & ~s.clut_gpu);
                    s.clut_gpu |= s.clut_cpu;
                }
                state.texture_target = true;
                state.tex_fbp = tex_fbp;
                state.tex_fbw = tex_fbw;
                state.tex_target_psm = psm;
                break;
            }
            state.tex_format = tex_format;
            state.ta0 = Bits(call.texa, 0, 8);
            state.ta1 = Bits(call.texa, 32, 8);
            state.aem = Bits(call.texa, 15, 1) != 0;
        }
        if (!state.texture_target) {
            if (s.primary) {
                bool palette = false;
                const Cached* tinted = nullptr;
                state.texture = CachedTexture(s, c, call.texa, tw, th, v, n, &tex_partial, &palette, &tex_wrap_end,
                                              &tinted);
                // A port's tint (texture_pack::SetTint): the vertices' RGB the tint's, their brightness kept. Never
                // the fast ways (they take the next primitives' vertices as they come).
                if (tinted) {
                    tex_tinted = true;
                    static const bool tint_log = std::getenv("PS2HOST_TINT_LOG") != nullptr;
                    static int tint_draws = 0;
                    if (tint_log && tint_draws < 20) {
                        ++tint_draws;
                        std::fprintf(stderr, "[tint] frame %llu: a draw tinted %06X, first vertex %02X%02X%02X\n",
                                     (unsigned long long)s.frame, unsigned(tinted->tint), unsigned(v[0].r),
                                     unsigned(v[0].g), unsigned(v[0].b));
                    }
                    const u32 rgb = u32(tinted->tint), ref = tinted->tint_reference;
                    const u32 tr = rgb >> 16 & 0xFF, tg = rgb >> 8 & 0xFF, tb = rgb & 0xFF;
                    for (std::size_t i = 0; i < n; ++i) {
                        const u32 m = std::max({u32(v[i].r), u32(v[i].g), u32(v[i].b)});
                        v[i].r = u8(std::min(255u, tr * m / ref));
                        v[i].g = u8(std::min(255u, tg * m / ref));
                        v[i].b = u8(std::min(255u, tb * m / ref));
                    }
                }
                if (palette) {
                    // The CLUT as the GS model holds it, named by its entries' hash, to the renderer when it
                    // changed (a CLUT load bumps g_mutations: no fast primitive skips this). A load that left the
                    // CLUT as it was is not sent again: hashed, 1 KB through the render thread's queue and
                    // dropped there (the same version) for every draw of ZOE's, which loads a CLUT per draw.
                    static u64 sent_changes = ~0ull, sent_version = 0, palette_epoch = 0;
                    const bool reset = palette_epoch != g_palette_epoch;     // (ResetEachFrame: all sent again)
                    if (reset) palette_epoch = g_palette_epoch, sent_changes = ~0ull, sent_version = 0;
                    if (gs::TheGs().clut_changes() != sent_changes) {
                        sent_changes = gs::TheGs().clut_changes();
                        const auto& entries = gs::TheGs().Clut();
                        // Each CLUT's hash once, by its id (Gs::clut_id: the same id, the same entries) - ZOE
                        // alternates a few CLUTs, each change hashed 1 KB again (~1 % of the GS thread, 2026-11-19).
                        struct Known { u64 id = ~0ull, version = 0; };
                        static Known known[16];
                        if (reset)
                            for (Known& each : known) each = Known{};
                        const u64 id = gs::TheGs().clut_id();
                        Known& k = known[id % 16];
                        if (k.id != id) {
                            k.id = id;
                            k.version = Hash(reinterpret_cast<const unsigned char*>(entries.data()), 1024) | 1;
                        }
                        // The same entries as the CLUT sent last: the renderer has them (it drops it anyway).
                        if (k.version != sent_version) {
                            sent_version = k.version;
                            s.renderer->ClutVersion(sent_version, entries.data());
                        }
                    }
                    const u32 tpsm = Bits(c.tex0, 20, 6);
                    state.palette = true;
                    state.palette_eight = tpsm == gs::PSMT8 || tpsm == gs::PSMT8H;
                    state.csa = Bits(c.tex0, 56, 5);
                    state.clut_version = sent_version;
                }
                // The texels' alpha range: the rows it reads, where the GS model holds them (not the GPU only) - for
                // the palette's indices and as well for a palette baked into the texels (TEXTURE FILTERING FAST,
                // PS2HOST_GPU_BAKED_CLUT): the same CLUT's alphas either way.
                if (const u32 tpsm = Bits(c.tex0, 20, 6); ClutRowsOf(tpsm, Bits(c.tex0, 56, 5))) {
                    const u32 rows = ClutRowsOf(tpsm, Bits(c.tex0, 56, 5));
                    if (rows && !(rows & ~s.clut_cpu)) {
                        static u64 ranged = ~0ull;
                        static int row_lo[16], row_hi[16];
                        if (gs::TheGs().clut_changes() != ranged) {
                            ranged = gs::TheGs().clut_changes();
                            const auto& entries = gs::TheGs().Clut();
                            for (u32 r = 0; r < 16; ++r) {
                                row_lo[r] = 255, row_hi[r] = 0;
                                for (u32 i = 0; i < 16; ++i) {
                                    const int a = int(entries[r * 16 + i] >> 24);
                                    row_lo[r] = std::min(row_lo[r], a), row_hi[r] = std::max(row_hi[r], a);
                                }
                            }
                        }
                        int lo = 255, hi = 0;
                        for (u32 r = 0; r < 16; ++r)
                            if (rows >> r & 1) lo = std::min(lo, row_lo[r]), hi = std::max(hi, row_hi[r]);
                        state.tex_alpha_lo = lo;
                        state.tex_alpha_hi = hi;
                    }
                }
            } else {
                // Decoded again when the texture's registers change, local memory
                // is uploaded into, or a draw since went into the texture's blocks.
                const auto key = std::make_tuple(c.tex0, c.clamp, call.texa, gs::TheGs().uploads());
                const u32 tbp = Bits(c.tex0, 0, 14);
                const u32 tex_blocks = std::max(1u, Bits(c.tex0, 14, 6) * 64 * th * PixelBits(tex_psm) / 8 / 256);
                if (key != s.texture_state || s.drawn_into(tbp, tex_blocks)) {
                    std::vector<u32> pixels;
                    u32 w = 0, h = 0;
#if !PS2HOST_NO_TIER_E      // (the shadow modes are tier E's: StartGpuRenderer refuses them without it)
                    gs::TheGs().DecodeTexture(&pixels, &w, &h);
#endif
                    // Named by the registers that place it: decoding it again
                    // replaces it rather than adding another.
                    s.texture_key = c.tex0 & 0x1FFFFFFFFFFFFFFFull;
                    s.renderer->UploadTexture(s.texture_key, pixels.data(), w, h);
                    s.texture_state = key;
                    s.since_decode.clear();
                }
                state.texture = s.texture_key;
            }
        }
        state.tfx = ps2gpu::TextureFunction(Bits(c.tex0, 35, 2));
        state.tcc = Bits(c.tex0, 34, 1) != 0;
        const int k = int(std::int32_t(Bits(c.tex1, 32, 12) << 20) >> 20);
        const u32 mmin = Bits(c.tex1, 6, 3);
        state.bilinear = k <= 0 ? Bits(c.tex1, 5, 1) != 0 : (mmin == 1 || mmin == 4 || mmin == 5);
        // Mipmapped, per pixel (gs.frag's Sample): the levels decoded with it
        // (CachedTexture). A texture of K alone that never minifies, as before.
        state.mip = s.primary && !state.texture_target ? gs::MipMode(c) : 0;
        state.wms = Bits(c.clamp, 0, 2);
        state.wmt = Bits(c.clamp, 2, 2);
        state.minu = Bits(c.clamp, 4, 10);
        state.maxu = Bits(c.clamp, 14, 10);
        state.minv = Bits(c.clamp, 24, 10);
        state.maxv = Bits(c.clamp, 34, 10);
        if (t_offset && state.wmt == 2) {       // REGION_CLAMP's rows, as far down
            state.minv += t_offset;
            state.maxv += t_offset;
        }
    }
    state.alpha_test = Bits(c.test, 0, 1) != 0;
    state.atst = Bits(c.test, 1, 3);
    state.aref = Bits(c.test, 4, 8);
    state.afail = Bits(c.test, 12, 2);
    state.date = Bits(c.test, 14, 1) != 0 && state.psm != gs::PSMCT24;
    state.datm = Bits(c.test, 15, 1);
    state.blend = (call.prim >> 6) & 1;
    state.a = ps2gpu::BlendColour(std::min(2u, Bits(c.alpha, 0, 2)));
    state.b = ps2gpu::BlendColour(std::min(2u, Bits(c.alpha, 2, 2)));
    state.c = ps2gpu::BlendAlpha(std::min(2u, Bits(c.alpha, 4, 2)));
    state.d = ps2gpu::BlendColour(std::min(2u, Bits(c.alpha, 6, 2)));
    state.fix = Bits(c.alpha, 32, 8);
    state.pabe = call.pabe;
    state.fog = (call.prim >> 5) & 1;
    state.fogcol = u32(call.fogcol & 0xFFFFFF);
    // Depth: ZTE with ZBUF.
    const u32 zpsm = 0x30 | Bits(c.zbuf, 24, 4);
    const u32 zmax = zpsm == gs::PSMZ32 ? 0xFFFFFFFFu : zpsm == gs::PSMZ24 ? 0xFFFFFFu : 0xFFFFu;
    state.depth = Bits(c.test, 16, 1) != 0;
    state.ztst = Bits(c.test, 17, 2);
    state.zbp = Bits(c.zbuf, 0, 9) - z_shift;
    state.depth_write = Bits(c.zbuf, 32, 1) == 0;
    // An alpha test failing every pixel (ATST NEVER) writes Z only for AFAIL
    // ZB_ONLY: otherwise none, whatever ZMSK says. Burnout 3's glow passes
    // (ATST NEVER, FB_ONLY, ZTST ALWAYS, ZMSK 0) were taken as writing their
    // depth buffer - over the glow images' own memory: each pass made those
    // stale, and reloaded the depth buffer (at 4x, a third of the GPU's time
    // went to moving pictures to and from its memory).
    if (state.alpha_test && state.atst == 0 && state.afail != 2) state.depth_write = false;
    // ZTST ALWAYS with ZMSK: the depth buffer plays no part. Burnout 3's race
    // blurs into scratch targets at its depth buffer's address with ZBUF left
    // there; treating that as a depth buffer would bring it up to date - a
    // write-back and a reload - for every one of their draws.
    if (state.depth && state.ztst == 1 && !state.depth_write) state.depth = false;
    // ZTST ALWAYS into a depth buffer over the colour target's own memory:
    // the GS writes each pixel's colour and its Z into the same memory, the Z
    // in its own layout - other words of it. As a depth buffer that is no
    // use; as memory it is: the race's glow passes lay their threshold grey
    // down this way, as colour and again as Z (the Z = the grey). So the Z
    // is drawn as colour into a view of that memory in the Z format, which
    // GPU memory reconciles with the colour like any two views.
    bool z_as_colour = false;
    if (s.primary && state.depth && state.ztst == 1) {
        const auto colour = Blocks(state.fbp, state.fbw, state.psm, rows);
        const auto z = Blocks(state.zbp, state.fbw, zpsm, rows);
        if (colour.first < z.second && z.first < colour.second) {
            state.depth = false;
            // An alpha test that fails every pixel writes Z only for AFAIL
            // ZB_ONLY (the race's glow passes: ATST NEVER, FB_ONLY - no Z).
            const bool none_pass = state.alpha_test && state.atst == 0;
            z_as_colour = state.depth_write && (!none_pass || state.afail == 2);
        }
    }
    Owned* depth = nullptr;
    if (state.depth) {
        if (s.primary) {
            Cover depth_cover;          // (as the target's: sprite_cover above)
            sprite_cover(true, state.zbp, state.fbw, zpsm, 512, &depth_cover);
            depth = &Use(s, state.zbp, state.fbw, zpsm, true, state.width, 512, rows,    // (the renderer's kDepthRows)
                         &depth_cover);
        } else if (s.depth_seeded.insert(state.zbp).second) {
            // Each depth buffer starts the frame as local memory has it, so the
            // GPU tests against what the software GS drew.
            std::vector<u32> z(std::size_t(state.width) * state.height);
            const gs::Gs& g = gs::TheGs();
            for (u32 y = 0; y < state.height; ++y)
                for (u32 x = 0; x < state.width; ++x)
                    z[std::size_t(y) * state.width + x] = g.memory.Read(state.zbp * 32, state.fbw, x, y, zpsm);
            s.renderer->UploadDepth(state.zbp, state.width, state.height, z.data());
        }
    }

    for (std::size_t i = 0; i < n; ++i) v[i].z = std::min(v[i].z, zmax);
    if (s.primary) log_draw("slow", state);
    // Not timed apart: tens of millions of primitives a race, and a timer's
    // two clock reads each cost as much as recording one.
    const bool wrapped = !call.colclamp && DrawWrapped(s, state, v, n);
    if (!wrapped) DrawOn(s, state, v, n, 4);
    if (s.primary) {
        // FBMSK over every bit the format stores: the colour is not written.
        const u32 stored = state.psm == gs::PSMCT24 ? 0xFFFFFFu : Is16(state.psm) ? 0x80F8F8F8u : 0xFFFFFFFFu;
        const bool draws_colour = (state.fbmsk & stored) != stored;
        if (draws_colour) Drew(s, *target, x0, x1, y1, y0);
        if (depth && state.depth_write) Drew(s, *depth, x0, x1, y1, y0);
        // The next primitive may take the fast path - unless this one's
        // texture is a target, lies over what it draws (each primitive
        // makes it stale), or its Z goes in as colour.
        bool may = !z_as_colour && !x_offset && !s.Dumping();
        int no_cache = z_as_colour ? 0 : x_offset ? 1 : !may ? 2 : -1;
        // A target that samples itself (feedback) sees each primitive's drawing in the next: the renderer's own
        // rule, per primitive whichever way it came (its batch ends or FEEDBACK FAST), the image the same - the
        // fast state kept (memory written in between ends it: g_mutations; a stale source is checked). God of War
        // II's lightning haze: ~2.5 k such draws a frame the whole way, ~0.5 us each (P1's GS stats, 2026-12-10).
        // PS2HOST_GPU_FAST_FEEDBACK=0: the whole way, as before.
        static const bool fast_feedback = [] {
            const char* e = std::getenv("PS2HOST_GPU_FAST_FEEDBACK");
            return !(e && e[0] == '0');
        }();
        if (may && state.texture_target && tex_source == target && !fast_feedback) may = false, no_cache = 3;
        if (may && state.textured && !state.texture_target) {
            const u32 tbp = Bits(c.tex0, 0, 14), tbw = Bits(c.tex0, 14, 6), tpsm = Bits(c.tex0, 20, 6);
            const u32 tend = std::min(16384u, tbp + std::max(1u, tbw * 64 * th * PixelBits(tpsm) / 8 / 256 + 32));
            // Over the rows a fast primitive can draw (it reaches no further
            // than this one's rows), not all the target could hold: the
            // race keeps textures past its depth buffer's 448 rows.
            const u32 colour_end = Blocks(state.fbp, state.fbw, state.psm, draw_rows).second;
            // A texture of the words' top byte alone (PSMT8H / 4HL / 4HH) under a 24-bit target or depth buffer
            // (CT24 / Z24 write the low three bytes, never the top one): drawing there leaves every texel it reads
            // as it was - the next primitive may take the fast path. God of War II's PSMT8H at TBP 0 under its Z24
            // buffer at 0x100: ~1.2 k slow draws a frame left no fast state, each then a miss (P1's GS stats on
            // f1234ef, 2026-12-06). PS2HOST_GPU_FAST_HIGH_BYTE=0: refused as before.
            static const bool fast_high_byte = [] {
                const char* e = std::getenv("PS2HOST_GPU_FAST_HIGH_BYTE");
                return !(e && e[0] == '0');
            }();
            const bool top_byte_texture =
                fast_high_byte && (tpsm == gs::PSMT8H || tpsm == gs::PSMT4HL || tpsm == gs::PSMT4HH);
            const auto untouched = [&](u32 psm) { return top_byte_texture && (psm == gs::PSMCT24 || psm == gs::PSMZ24); };
            if (target->begin < tend && tbp < colour_end && !untouched(target->psm)) may = false, no_cache = 4;
            if (may && depth && depth->begin < tend && tbp < Blocks(depth->fbp, depth->fbw, depth->psm, rows).second &&
                !untouched(depth->psm))
                may = false, no_cache = 5;
            // A texture past the end of memory reading on from block 0 into the target or depth buffer drawn:
            // each primitive checked on its own (CachedTexture: whether the pages its texels wrap to were drawn
            // into since it was decoded) - the next with the same registers may read others (ZOE's slots at
            // 0x3E90 / 0x3F81 over its frame buffer at block 0).
            if (may && tex_wrap_end && (target->begin < tex_wrap_end || (depth && depth->begin < tex_wrap_end)))
                may = false, no_cache = 6;
        }
        if (may && tex_tinted) may = false, no_cache = 2;
        ++g_slow_cache[may ? 7 : no_cache];
        if (may) {
            fast.valid = true;
            fast.mutations = g_mutations;
            fast.clut_mutations = g_clut_mutations;
            {
                FastRingEntry& r = g_fast_ring[g_fast_ring_next++ & 7];
                r.mutations = g_mutations;
                r.context = call.context;
                std::memcpy(r.regs, regs, sizeof regs);
            }
            fast.context = call.context;
            std::memcpy(fast.regs, regs, sizeof regs);
            fast.generation = call.generation;
            fast.rows = rows;
            fast.zmax = zmax;
            fast.state = state;
            // (the draw just made, above - not a repeat after a wrap: the renderer's last was its subtraction)
            fast.last_draw = wrapped ? ~0ull : g_draws;
            fast.target = target;
            fast.depth = depth && state.depth_write ? depth : nullptr;
            fast.source = state.texture_target ? tex_source : nullptr;
        fast.partial = state.texture_target ? nullptr : tex_partial;
            fast.draws_colour = draws_colour;
            fast.y_offset = y_offset;
            fast.t_offset = t_offset;
            fast.th = th;
        }
        if (z_as_colour && z_shift == 0 &&
            ZIntoColour(s, *target, state, zpsm, v, n, int(x_offset), int(y_offset))) {
            // (drawn into the target where the Z's memory is)
        } else if (z_as_colour) {
            // The Z, as the bytes the Z format stores, into the Z-format view.
            ps2gpu::GsDrawState zs;
            zs.fbp = state.zbp;
            zs.fbw = state.fbw;
            zs.psm = zpsm;
            zs.width = state.width;
            zs.height = state.height;
            zs.scissor_x0 = state.scissor_x0 - int(x_offset);
            zs.scissor_y0 = state.scissor_y0;
            zs.scissor_x1 = state.scissor_x1 - int(x_offset);
            zs.scissor_y1 = state.scissor_y1;
            zs.gouraud = state.gouraud;
            if (zpsm == gs::PSMZ24) zs.fbmsk = 0xFF000000u;
            ps2gpu::GsVertex zv[6];
            for (std::size_t i = 0; i < n; ++i) {
                zv[i] = v[i];
                zv[i].x -= float(x_offset);         // (the Z's own view: not moved with the target)
                const u32 z = v[i].z;
                const u32 c = Is16(zpsm) ? From16(z & 0xFFFF) : z;
                zv[i].r = u8(c);
                zv[i].g = u8(c >> 8);
                zv[i].b = u8(c >> 16);
                zv[i].a = u8(c >> 24);
            }
            Owned& view = Use(s, zs.fbp, zs.fbw, zs.psm, false, zs.width, zs.height, rows);
            DrawOn(s, zs, zv, n, 5);
            Drew(s, view, x0 - x_offset, x1 - x_offset, y1, y0);
        }
        return;
    }
    Extent& e = s.drawn[std::make_tuple(state.fbp, state.fbw, state.psm)];
    e.x1 = std::max(e.x1, x1);
    e.y1 = std::max(e.y1, y1);
    u32& blocks = s.since_decode[state.fbp * 32];
    blocks = std::max(blocks, std::max(1u, state.fbw * 64 * e.y1 * PixelBits(state.psm) / 8 / 256));
    }();
}

/* `alpha`: the pixels' own (else opaque). */
void WriteBmp(const std::string& path, const std::vector<u32>& rgba, u32 stride, u32 w, u32 h, bool alpha) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    const u32 data = w * h * 4, file = 54 + data;
    unsigned char header[54] = {'B', 'M'};
    auto put32 = [&](int at, u32 v) { for (int i = 0; i < 4; ++i) header[at + i] = (v >> (8 * i)) & 0xFF; };
    put32(2, file);
    put32(10, 54);
    put32(14, 40);
    put32(18, w);
    put32(22, u32(-std::int32_t(h)));                   // top-down
    header[26] = 1;
    header[28] = 32;
    put32(34, data);
    std::fwrite(header, 1, 54, f);
    for (u32 y = 0; y < h; ++y)
        for (u32 x = 0; x < w; ++x) {
            const u32 c = rgba[std::size_t(y) * stride + x];
            const unsigned char px[4] = {(unsigned char)(c >> 16), (unsigned char)(c >> 8), (unsigned char)c,
                                         alpha ? (unsigned char)(c >> 24) : (unsigned char)0xFF};
            std::fwrite(px, 1, 4, f);
        }
    std::fclose(f);
}

}  // namespace

/* The displayed buffer to the window from the GPU's target (the software
   picture where the GPU has none), on the thread the GS runs on. */
/* RENDER RESOLUTION (the ports' rule, porting guide 4; Orta's RECOMP OPTIONS): display sizes per shape
   (RenderSizes below), NATIVE first. A step the device cannot hold (its image limits, or images that failed to
   allocate at it) is refused. (No supersampling since 2026-12-07: a size above the window is averaged down by the
   display.) */
namespace {
constexpr u32 kOne = ps2gpu::kScaleOne;
std::atomic<u32> g_unfit{~0u};      // the lowest scale (larger axis, 1/1024ths) whose images failed to allocate: it and above refused

/* RENDER RESOLUTION as display sizes (porting guide 4, the maintainer 2026-11-18: "nobody has a 1024x896
   display"): NATIVE (the game's own picture) first, then the usual screen sizes of the picture's shape - width and
   height each scaled to that size (PS2 pixels are not square: 512 columns for a 4:3 picture, the same 512 for a
   wide one). Each shape keeps its own choice (render_size_4:3, _16:9, _16:10, _21:9: "1920x1080" or "native"). Up
   to about 4K: 8x the columns, 5.4x the lines; a size the device cannot hold is not stepped to. */
struct RenderSize { u32 w = 0, h = 0; };            // 0 x 0: NATIVE
void Shown(u32* w, u32* h);                         // the shown picture's size (below)
u32 ShownLinesReal();

const char* ShapeName() {
    const float a = PictureAspect();
    return a < 1.4f ? "4:3" : a < 1.7f ? "16:10" : a < 2.0f ? "16:9" : "21:9";
}

std::vector<RenderSize> RenderSizes() {
    std::vector<RenderSize> all;
    const std::string shape = ShapeName();
    if (shape == "4:3") all = {{960, 720}, {1440, 1080}, {1920, 1440}, {2880, 2160}};
    else if (shape == "16:10") all = {{1280, 800}, {1920, 1200}, {2560, 1600}, {3840, 2400}};
    else if (shape == "16:9") all = {{1280, 720}, {1920, 1080}, {2560, 1440}, {3840, 2160}};
    else
        for (u32 lines : {1080u, 1440u, 2160u}) {     // 21:9: the width from the exact shape (2560, 3440, 5120)
            const u32 w = u32(float(lines) * PictureAspect() + 0.5f);
            all.push_back({w + (w & 1u), lines});
        }
    u32 sw = 0, sh = 0;
    Shown(&sw, &sh);
    std::vector<RenderSize> sizes{{0, 0}};
    for (const RenderSize& s : all)
        if (double(s.w) / sw <= 8.0 && double(s.h) / ShownLinesReal() <= 10.0) sizes.push_back(s);
    return sizes;
}

std::string SizeKey() { return std::string("render_size_") + ShapeName(); }

std::string SizeText(const RenderSize& s) {
    return s.w ? std::to_string(s.w) + "x" + std::to_string(s.h) : std::string("native");
}

// The saved size's place in RenderSizes (NATIVE where none or another is saved).
std::size_t RenderSizeIndex(const std::vector<RenderSize>& sizes) {
    const std::string v = Setting(SizeKey(), "native");
    for (std::size_t i = 0; i < sizes.size(); ++i)
        if (SizeText(sizes[i]) == v) return i;
    // (Said once a value: a size not offered ran NATIVE unseen - P1's "4x" legs at 2048x1792, 2026-12-06.)
    static std::mutex warned_lock;
    static std::string warned;
    std::lock_guard<std::mutex> hold(warned_lock);
    if (v != warned) {
        warned = v;
        std::string offered;
        for (const RenderSize& s : sizes) offered += (offered.empty() ? "" : ", ") + SizeText(s);
        std::fprintf(stderr, "[gpu] %s=%s is not one of the sizes offered (%s): NATIVE\n", SizeKey().c_str(),
                     v.c_str(), offered.c_str());
    }
    return 0;
}

// The lines a shown picture really has: 224 for a game drawing fields (ZOE US), else the shown height - a size's
// lines are the window's lines (1080 means 1080).
u32 ShownLinesReal() {
    u32 sw = 0, sh = 0;
    Shown(&sw, &sh);
    const u32 lines = gs::TheGs().ShownLines();
    return lines >= 64 && lines < sh ? lines : sh;
}

// The renderer's scale for a size (at most 8x the columns and 10x the lines, the shape kept).
ps2gpu::GsScale ScaleOfSize(const RenderSize& s) {
    u32 sw = 0, sh = 0;
    Shown(&sw, &sh);
    double x = double(kOne), y = double(kOne);
    if (s.w) {
        x = double(s.w) * kOne / sw;
        y = double(s.h) * kOne / ShownLinesReal();
    }
    if (x > 8.0 * kOne || y > 10.0 * kOne) {
        const double down = std::min(8.0 * kOne / x, 10.0 * kOne / y);
        x *= down;
        y *= down;
    }
    return ps2gpu::GsScale{std::max(kOne, u32(x + 0.5)), std::max(kOne, u32(y + 0.5))};
}

// The shown picture's size; 640 x 448 where DISPLAY says less than 64 pixels either way (none set yet).
void Shown(u32* w, u32* h) {
    gs::TheGs().ShownSize(w, h);
    if (*w < 64 || *h < 64) {
        *w = 640;
        *h = 448;
    }
}

/* The frame buffer's lines shown (field mode's half: 224 for ZOE US): DISPLAY's, at most 448 where it is an NTSC
   display's (480 lines or fewer: the 448 every NTSC port showed), a PAL one's all - God of War II EU's 512, the
   bottom 64 with the Power Up screen's button legend cut away at 448 (P1 2026-11-26). */
u32 PresentedLines() {
    u32 w = 0, h = 0;
    gs::TheGs().ShownSize(&w, &h);
    return std::min(gs::TheGs().ShownLines(), h <= 480 ? 448u : 576u);
}

// A GS replay's factor (GpuSetScale): the same both ways.
ps2gpu::GsScale ScaleFor(u32 q) { return ps2gpu::GsScale{std::max(kOne, q), std::max(kOne, q)}; }

bool RenderFits(const RenderSize& s) {
    const ps2gpu::GsScale k = ScaleOfSize(s);
    if (s.w && std::max(k.x, k.y) >= g_unfit.load()) return false;
    if (!g_bridge) return true;
    u32 w = 0, h = 0;
    Shown(&w, &h);
    // The widest target an image is drawn larger at (ScaleOf: under 1024 columns), the tallest 512 lines.
    return g_bridge->renderer->ScaleFits(k, std::max(w, 1023u), std::max(h, 512u));
}

std::atomic<u32> g_replay_scale{0};     // GpuSetScale's (a GS replay's): the setting's otherwise
ps2gpu::GsScale g_good;                 // the last scale that ran a frame without a failed image
}  // namespace

// An FSR preset's size (UPSCALING FSR QUALITY / BALANCED / PERFORMANCE, the maintainer 2026-11-20): the shown
// picture's size over the preset's ratio, in steps of 16 (a window dragged does not draw anew at each pixel);
// 0 x 0 for none or before the first picture.
RenderSize FsrPresetSize() {
    const float ratio = FsrPresetRatio();
    u32 w = 0, h = 0;
    if (ratio > 0.0f) WindowShownSize(&w, &h);
    if (!w || !h) return {};
    auto step = [&](u32 v) { return std::max(16u, (u32(float(v) / ratio + 8.0f) / 16u) * 16u); };
    return {step(w), step(h)};
}

ps2gpu::GsScale WantedScale() {
    // PS2HOST_REPLAY_SCALE_XY=<x>,<y> (diagnosis, a replay): the two factors as given - a wide picture's unequal ones
    static const char* const xy = std::getenv("PS2HOST_REPLAY_SCALE_XY");
    double sx = 0, sy = 0;
    if (xy && std::sscanf(xy, "%lf,%lf", &sx, &sy) == 2 && sx >= 1.0 && sy >= 1.0)
        return ps2gpu::GsScale{u32(sx * ps2gpu::kScaleOne + 0.5), u32(sy * ps2gpu::kScaleOne + 0.5)};
    if (const u32 q = g_replay_scale.load()) return ScaleFor(q);
#if !defined(PS2HOST_NO_DEBUG_PANEL)
    // PS2HOST_DEBUG_RENDER_4X=1 (developer builds only - never a player's, his decision 2026-12-06): PCSX2's 4x, 4.0
    // both ways whatever the shown frame (2048x1792 at 448 lines, 2048x2048 at 512), for reference values against
    // it; not a RENDER RESOLUTION choice, no setting.
    static const bool render_4x = [] {
        const char* e = std::getenv("PS2HOST_DEBUG_RENDER_4X");
        return e && *e == '1';
    }();
    if (render_4x) return ScaleFor(4 * kOne);
#endif
    const RenderSize preset = FsrPresetSize();
    if (preset.w) return ScaleOfSize(preset);
    const std::vector<RenderSize> sizes = RenderSizes();
    return ScaleOfSize(sizes[RenderSizeIndex(sizes)]);
}

std::string RenderResolutionText() {
    const RenderSize preset = FsrPresetSize();
    if (preset.w) return "FSR " + std::to_string(preset.w) + "X" + std::to_string(preset.h);
    const std::vector<RenderSize> sizes = RenderSizes();
    const RenderSize& s = sizes[RenderSizeIndex(sizes)];
    if (s.w) return std::to_string(s.w) + "X" + std::to_string(s.h);
    u32 w = 0, h = 0;
    Shown(&w, &h);
    return "NATIVE " + std::to_string(w) + "X" + std::to_string(h);
}

bool StepRenderScale(int step) {
    const std::vector<RenderSize> sizes = RenderSizes();
    const long at = long(RenderSizeIndex(sizes)) + step;
    if (at < 0 || at >= long(sizes.size())) return false;          // the ends stop, as Orta's
    if (!RenderFits(sizes[std::size_t(at)])) return false;         // refused: the device cannot hold it
    SetSetting(SizeKey(), SizeText(sizes[std::size_t(at)]));
    return true;                    // applied between frames (the GS frame handler)
}

/* A new internal resolution: what the GPU drew goes to its local memory
   first, the renderer drops its targets and depth buffers, and every image
   comes back from memory at the new size as it is next used. */
// Every image's drawing into GPU memory, then each image reloaded from it when next used (Rescale's, and
// PS2HOST_GPU_RESET_EACH_FRAME's).
void ResetImages(Bridge& b, const ps2gpu::GsScale* scale) {
    for (auto& [key, o] : b.owned)
        if (o.gpu_newer) WriteBack(b, o);
    if (scale) b.renderer->SetScale(*scale);
    for (auto& [key, o] : b.owned) {
        o.stale = true;
        o.stale_beyond = false;
        o.why = 0;
        o.by16 = false;
        o.stale_mixed = true;           // (from memory: the images are gone)
        o.stale_views_only = false;
        o.stale_row0 = 0;
        o.stale_row1 = ~0u;
        o.stale_pages.set();
        o.gpu_newer = false;
        o.dirty_begin = ~0u;
        o.dirty_end = 0;
        o.dirty_pages.reset();
        o.rect_dirty = false;
        o.checked = 0;
    }
    ++b.newer_epoch;
    Mutate(kMutNewerEpoch);
}

void Rescale(Bridge& b, ps2gpu::GsScale scale) {
    ResetImages(b, &scale);
    std::fprintf(stderr, "[gpu] internal resolution: %.3fx %.3fx\n", scale.x / double(kOne), scale.y / double(kOne));
}

/* PS2HOST_GPU_RESET_EACH_FRAME=1 (diagnosis): at each frame every image reloaded from memory (ResetImages) and
   every texture decoded again - the GPU's state only what memory holds, as a replay starts (God of War II's glow
   under --gpu: wrong from one point of a run on and staying so, right in a replay of the same frames, 2026-11-25). */
void ResetEachFrame(Bridge& b) {
    static const bool on = std::getenv("PS2HOST_GPU_RESET_EACH_FRAME") != nullptr;
    if (!on) return;
    ResetImages(b, nullptr);
    b.InvalidateTextures(0, 16384);
    for (auto& [key, t] : b.textures) t.decoded = false;
    // The CLUT side too (P1, 2026-11-26): the rows the model holds uploaded again, the palette caches cleared.
    // Rows only the GPU loaded (LoadClut's GPU way) stay - PS2HOST_GPU_CPU_CLUT=1 makes none.
    b.clut_gpu &= ~b.clut_cpu;
    ++g_palette_epoch;
}

/* The picture handed over without waiting for the renderer's queue (DisplayTargetThen): the target's image
   presented from the renderer's thread when the queue gets there, the GS thread on to the next frame meanwhile. If
   the renderer had no such target after all (none drawn there yet: not owned by the GPU, it is seen here first), the
   next picture goes the waiting way, with the software picture where there is none - each frame after it handed
   over again. PS2HOST_PRESENT_WAIT: always the waiting way (agent L, 2026-11-21). */
static std::atomic<bool> g_present_missed{false};

/* The target the buffer shown is: (fbp, fbw, psm)'s, or - shown as CT24, drawn as CT32 or the other way, the same
   layout with the alpha left out - the other one's; with both, the one drawn into last. God of War II shows its
   FBP 0x88 as CT24 (DISPFB 0x9088) and draws it as CT32: looked up by the shown format alone the target was "not
   the GPU's" and the stale software picture was shown, frozen, without the HUD (P1, 2026-11-24); and once a CT24
   target stood there too (made from 2670 on), the exact match won over the one drawn into - frozen again (P1,
   2026-11-25). `psm` becomes the target's. */
std::map<std::tuple<u32, u32, u32, bool>, Owned>::iterator ShownTarget(Bridge& s, u32 fbp, u32 fbw, u32* psm) {
    auto found = s.owned.find(std::make_tuple(fbp, fbw, *psm, false));
    if (*psm != 0x00 && *psm != 0x01) return found;
    const u32 other = *psm == 0x00 ? 0x01u : 0x00u;
    const auto alike = s.owned.find(std::make_tuple(fbp, fbw, other, false));
    if (alike == s.owned.end()) return found;
    if (found == s.owned.end() || alike->second.drawn_serial > found->second.drawn_serial) {
        *psm = other;
        return alike;
    }
    return found;
}

void PresentGpuPicture(ps2gpu::Display& display, u64 due_ns) {
    u32 fbp = 0, fbw = 0, psm = 0;
    static const bool wait = std::getenv("PS2HOST_PRESENT_WAIT") != nullptr;
    if (g_bridge && gs::TheGs().Displayed(&fbp, &fbw, &psm)) {
        auto found = ShownTarget(*g_bridge, fbp, fbw, &psm);
        if (!wait && found != g_bridge->owned.end() && !found->second.stale && !g_present_missed.exchange(false)) {
            // What the picture's size takes of the GS's state, now; the rest on the renderer's thread.
            const ps2gpu::GsScale k = g_bridge->renderer->Scale();
            const u32 lines = PresentedLines();
            g_bridge->renderer->DisplayTargetThen(
                fbp, fbw, psm, [&display, k, lines, due_ns](bool ok, std::uint64_t image, int layout, u32 w, u32 h) {
                    if (!ok) {
                        g_present_missed = true;
                        return;
                    }
                    const u32 sw = std::min(w, ps2gpu::ScaleSize(640u, k.x)), sh = std::min(h, ps2gpu::ScaleSize(lines, k.y));
                    display.SetPictureCrop(k.x > kOne ? (k.x + 2 * kOne - 1) / (2 * kOne) : 0u,
                                           k.y > kOne ? (k.y + 2 * kOne - 1) / (2 * kOne) : 0u);
                    if (due_ns) display.PresentImageAt(image, layout, sw, sh, due_ns);
                    else display.PresentImage(image, layout, sw, sh);
                });
            return;
        }
        std::uint64_t image = 0;
        int layout = 0;
        u32 w = 0, h = 0;
        if (found != g_bridge->owned.end() && !found->second.stale &&
            g_bridge->renderer->DisplayTarget(fbp, fbw, psm, &image, &layout, &w, &h)) {
            // The target's own pixels, as many as the picture's (640 x 448, PAL's 512) at the
            // internal resolution.
            const ps2gpu::GsScale k = g_bridge->renderer->Scale();
            const u32 lines = PresentedLines();    // 224 in field mode
            const u32 sw = std::min(w, ps2gpu::ScaleSize(640u, k.x)), sh = std::min(h, ps2gpu::ScaleSize(lines, k.y));
            // Drawn larger, the first PS2 column and row are only half drawn where a game's picture ends at 0.0
            // (ZOE: its scene's geometry stops there, the rest of the column an earlier picture - 2026-11-20
            // issue 11, a band down the left and top edges): half a PS2 pixel left out of what is shown.
            display.SetPictureCrop(k.x > kOne ? (k.x + 2 * kOne - 1) / (2 * kOne) : 0u,
                                   k.y > kOne ? (k.y + 2 * kOne - 1) / (2 * kOne) : 0u);
            if (due_ns) display.PresentImageAt(image, layout, sw, sh, due_ns);
            else display.PresentImage(image, layout, sw, sh);
            return;
        }
    }
    std::vector<u32> pixels;
    u32 w = 0, h = 0;
    if (gs::TheGs().Picture(&pixels, &w, &h)) display.Present(pixels.data(), w, h);
}

/* Texture packs (texture_pack.h; the maintainer 2026-11-17, in place of the boot animation): the "textures" folder
   beside the PC settings - the player's own folder, made at the first start so it can be found - holds one folder
   per pack, as a pack comes (a PCSX2 pack's SLUS-20148\replacements\... works as it is: only the files' names
   count). Files right in "textures" are a pack of their own ("textures"). The "texture_pack" setting names the one
   drawn, or "off"; unset (or "on", as the setting was before): the first pack by name. PS2HOST_TEXTURE_PACK: a
   folder used as the one pack (tests). Not for a scripted run (no PC settings): the game's own textures. */
namespace {
std::string g_textures_dir;                 // the "textures" folder ("" without PC settings)
std::vector<std::string> g_packs;           // its packs, by name
std::string g_pack;                         // the one open, "" none

std::string PackDir(const std::string& name) {
    namespace fs = std::filesystem;
    return name == "textures" ? g_textures_dir : (fs::u8path(g_textures_dir) / fs::u8path(name)).u8string();
}

void OpenPack(const std::string& name) {
    g_pack = name;
    if (name.empty()) {
        texture_pack::SetEnabled(false);
        return;
    }
    texture_pack::SetBlockCompression(g_bridge->renderer->BlockCompression());
    const std::size_t files = texture_pack::Open(PackDir(name));
    texture_pack::SetEnabled(files != 0);
    std::fprintf(stderr, "[texture pack] %s: %zu textures (Tab turns it on and off)\n", name.c_str(), files);
}
}  // namespace

std::vector<std::string> TexturePacks() { return g_packs; }
std::string TexturePack() { return g_pack.empty() ? "off" : g_pack; }

void SelectTexturePack(const std::string& name) {
    const bool known = std::find(g_packs.begin(), g_packs.end(), name) != g_packs.end();
    SetSetting("texture_pack", known ? name : "off");
    if (!g_bridge) return;
    OpenPack(known ? name : "");
}

void OpenTexturePack() {
    namespace fs = std::filesystem;
    if (const char* dir = std::getenv("PS2HOST_TEXTURE_PACK")) {
        texture_pack::SetBlockCompression(g_bridge->renderer->BlockCompression());
        const std::size_t files = texture_pack::Open(dir);
        texture_pack::SetEnabled(files != 0);
        std::fprintf(stderr, "[texture pack] %zu textures in %s\n", files, dir);
        return;
    }
    if (SettingsPath().empty()) return;
    g_textures_dir = (fs::path(SettingsPath()).parent_path() / "textures").u8string();
    std::error_code error;
    fs::create_directories(fs::u8path(g_textures_dir), error);
    g_packs.clear();
    bool loose = false;
    for (fs::directory_iterator it(fs::u8path(g_textures_dir), fs::directory_options::skip_permission_denied, error), end;
         !error && it != end; it.increment(error)) {
        if (it->is_directory(error)) g_packs.push_back(it->path().filename().u8string());
        else if (it->is_regular_file(error)) loose = true;
    }
    std::sort(g_packs.begin(), g_packs.end());
    if (loose) g_packs.insert(g_packs.begin(), "textures");
    std::string want = Setting("texture_pack", "on");
    if (want == "off") return OpenPack("");
    if (std::find(g_packs.begin(), g_packs.end(), want) == g_packs.end()) want = g_packs.empty() ? "" : g_packs[0];
    OpenPack(want);
}

bool StartGpuRenderer(std::string* error, GpuMode mode, bool show) {
#if PS2HOST_NO_TIER_E
    // The shadow modes check the GPU against the software GS: tier E, not in a build without it.
    if (mode != GpuMode::Primary) {
        if (error) *error = "--gpu-shadow is tier E's (this build has PS2HOST_TIER_E=OFF)";
        return false;
    }
#endif
    static Bridge bridge;
    // On the window's device when there is a window: one Vulkan device for both.
    ps2gpu::Gpu* device = WindowGpu();
    if (!device) {
        ApplyGpuBlendingSetting();      // GPU BLENDING, before the device is made
        bridge.gpu = ps2gpu::CreateGpu(error);
        if (!bridge.gpu) return false;
        device = bridge.gpu.get();
    }
    ps2gpu::SetPipelineHints(g_pipeline_hints.data(), g_pipeline_hints.size());
    // The pipeline cache beside the PC settings - a player's only: a scripted
    // run's settings are beside its memory card, in %TEMP% (what every
    // game's runs there would share), and it makes every pipeline at once.
    // (PS2HOST_PLAYER_PIPELINES=1: a scripted run with the player's cache too - a benchmark measuring what a
    // player meets, not every pipeline made cold in the middle of a fight; 2026-11-22.)
    static const bool player_pipelines = std::getenv("PS2HOST_PLAYER_PIPELINES") != nullptr;
    if (!SettingsPath().empty() && (!VirtualClock() || player_pipelines))
        ps2gpu::SetPipelineCacheDir(std::filesystem::path(SettingsPath()).parent_path().u8string());
    ApplyShaderCompileSetting();        // SHADER COMPILE (RECOMP OPTIONS; a scripted run makes all at once anyway)
    ApplyAnisotropySetting();           // ANISOTROPIC FILTER (off unless chosen)
    ApplyTextureFilteringSetting();     // TEXTURE FILTERING (auto: FAST on Android)
    bridge.renderer = ps2gpu::CreateGsRenderer(*device, error);
    if (!bridge.renderer) return false;
    // Vulkan's recording on a thread of its own, beside the GS thread's
    // (PS2HOST_GPU_THREAD=0: on the GS thread, as before).
    const char* threaded = std::getenv("PS2HOST_GPU_THREAD");
    // The renderer's thread: its core hint (HintCore), and --sample-render's sampler.
    ps2gpu::SetRenderThreadStart([] {
        HintCore(3);
        if (SampleRenderThread()) StartSampler();
    });
    if (!threaded || std::strcmp(threaded, "0") != 0)
        bridge.renderer = ps2gpu::MakeThreadedGsRenderer(std::move(bridge.renderer));
    g_bridge = &bridge;
    OpenTexturePack();
    bridge.primary = mode == GpuMode::Primary;
    // The CPU's waits for the GPU, on the profiler's timeline, by why.
    ps2gpu::SetGpuWaitObserver([](const char* why, std::uint64_t from_ns, std::uint64_t to_ns) {
        timeline::Span(why, from_ns, to_ns);
    });
    if (const char* dump = std::getenv("PS2HOST_GPU_DUMP_FRAME")) bridge.dump_frame = std::atoll(dump);
    if (const char* dir = std::getenv("PS2HOST_GPU_DUMP_DIR")) bridge.dump_passes = dir;
    bridge.targets_as_textures = mode == GpuMode::ShadowRtt;
    gs::Gs& g = gs::TheGs();
    g.on_draw = OnDraw;
    if (bridge.primary) {
        g.rasterize = false;
        // (Each first hands over a run kept back: PendingRun.)
        g.on_memory = [](u32 begin, u32 end, bool write) {
            FlushRun(*g_bridge, kRunHook);
            g_bridge->cause = write ? 2 : 1;
            Sync(*g_bridge, begin, end, write);
        };
        g.on_write = [](u32 begin, u32 end, const u8* cover) {
            FlushRun(*g_bridge, kRunHook);
            g_bridge->cause = 2;
            SyncWrite(*g_bridge, begin, end, cover);
        };
        g.on_clut_load = [](u64 tex0, u64 texa) {
            FlushRun(*g_bridge, kRunHook);
            return LoadClut(*g_bridge, tex0, texa);
        };
        g.on_transfer_done = [] {
            FlushRun(*g_bridge, kRunHook);
            ApplyPatch(*g_bridge);
        };
        g.on_flush = [](int why) {
            if (g_bridge) FlushRun(*g_bridge, why);     // (gs::Gs::FlushWhy: 0-3)
        };
        GsKeepsBack(RunsOn());                          // (SyncGs asks for runs kept back: gs_thread.cpp)
        if (RunsOn()) g.on_draw_batch = OnDrawBatch;    // (the GS's draws in batches: Gs::on_draw_batch)
        g.stats = kGsStats;                             // (the GS thread's ring and batch ticks: GpuShadowFrame)
    }
    if (show || bridge.primary) {
        // The window shows the GPU's picture: the displayed buffer read back
        // from its target (the software picture where the GPU has none).
        SetPictureSource([](std::vector<u32>* pixels, u32* width, u32* height) {
            u32 fbp = 0, fbw = 0, psm = 0;
            if (!g_bridge || !gs::TheGs().Displayed(&fbp, &fbw, &psm)) return false;
            if (g_bridge->primary) {
                auto found = g_bridge->owned.find(std::make_tuple(fbp, fbw, psm, false));
                if (found == g_bridge->owned.end() || found->second.stale) return false;
            }
            std::vector<u32> rgba;
            u32 w = 0, h = 0;
            if (!g_bridge->renderer->ReadTarget(fbp, fbw, psm, &rgba, &w, &h)) return false;
            const u32 shown_w = std::min(w, 640u), shown_h = std::min(h, std::max(PresentedLines(), 448u));
            pixels->resize(std::size_t(shown_w) * shown_h);
            for (u32 y = 0; y < shown_h; ++y)
                for (u32 x = 0; x < shown_w; ++x) {
                    const u32 c = rgba[std::size_t(y) * w + x];
                    (*pixels)[std::size_t(y) * shown_w + x] = (c & 0xFF00FF00u) | ((c & 0xFF) << 16) | ((c >> 16) & 0xFF);
                }
            *width = shown_w;
            *height = shown_h;
            return true;
        });
    }
    if (bridge.primary) {
        // The end of each frame on the GS thread, at its place in the stream:
        // the frame to the GPU, and the window's picture straight from the
        // displayed target (no read-back) - at once, or once the stream has
        // moved past the displayed buffer (SetPresentAtBlankEnd); the EE goes
        // on meanwhile.
        SetGsFrameHandler([](u64 frame) {
            PresentWaiting();               // the last frame's, nothing having moved it on
            GpuShadowFrame(frame, std::string());
            // The internal resolution, between frames (the GS thread's).
            ps2gpu::GsScale scale = WantedScale();
            if (g_bridge->renderer->TakeScaleFailure()) {
                // Images that did not fit the device's memory at this scale: back to the last one that ran, the
                // factor and those above it refused from now on (RenderFits), the saved value undone.
                const ps2gpu::GsScale failed = g_bridge->renderer->Scale();
                g_unfit = std::min(g_unfit.load(), std::max(failed.x, failed.y));   // the scale
                std::fprintf(stderr, "[gpu] internal resolution %.3fx %.3fx failed to allocate - back to %.3fx %.3fx\n",
                             failed.x / double(kOne), failed.y / double(kOne), g_good.x / double(kOne),
                             g_good.y / double(kOne));
                // The saved size back to the largest below the failed one (NATIVE at least).
                if (!g_replay_scale.load()) {
                    const std::vector<RenderSize> sizes = RenderSizes();
                    std::size_t keep = 0;
                    for (std::size_t i = 0; i < sizes.size(); ++i)
                        if (sizes[i].w && std::max(ScaleOfSize(sizes[i]).x, ScaleOfSize(sizes[i]).y) < g_unfit.load())
                            keep = i;
                    SetSetting(SizeKey(), SizeText(sizes[keep]));
                }
                scale = g_good;
            } else {
                g_good = g_bridge->renderer->Scale();
            }
            if (scale != g_bridge->renderer->Scale()) Rescale(*g_bridge, scale);
            ResetEachFrame(*g_bridge);
            // The game's own pictures - GamePictures, what the game's speed is when it moves a step a picture (the
            // maintainer 2026-11-22: ZOE slows with its pictures while its blanks go on): a frame with a new one
            // since the last by the GS model's count (gs::DisplayFlips), the one the [frames] lines read - a
            // double-buffered game's flip, and a game that never flips drawing into the buffer shown
            // (NoteBlankForPictures). Its own look at the shown buffer before saw no picture of God of War II's,
            // which draws into the one buffer it shows: the overlay's FPS and SPEED stood (the maintainer's play
            // session, 2026-11-27) while the [frames] lines counted.
            {
                static u64 last_flips = 0;
                const u64 flips = gs::DisplayFlips();
                if (flips != last_flips) {
                    last_flips = flips;
                    const u64 now = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                            std::chrono::steady_clock::now().time_since_epoch()).count());
                    std::lock_guard<std::mutex> hold(g_picture_times_lock);
                    const u64 n = g_game_pictures.load(std::memory_order_relaxed);
                    if (n) {
                        const u64 gap = now - g_picture_times[(n - 1) & 255];
                        for (u64& longest : g_picture_longest) longest = std::max(longest, gap);
                    }
                    g_picture_times[n & 255] = now;
                    g_game_pictures.fetch_add(1, std::memory_order_relaxed);
                }
            }
            g_present_frame = frame;
            g_present_waits = true;
            if (!g_present_at_blank_end || VirtualClock()) PresentWaiting();
        });
    }
    std::fprintf(stderr, "gpu: drawing on %s %s\n", device->Describe().c_str(),
                 bridge.primary ? "instead of the software GS" : "beside the software GS");
    return true;
}

u64 GamePictures() { return g_game_pictures.load(std::memory_order_relaxed); }

int GamePicturesInLast(u64 window_ns) {
    const u64 now = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count());
    std::lock_guard<std::mutex> hold(g_picture_times_lock);
    const u64 n = g_game_pictures.load(std::memory_order_relaxed);
    int count = 0;
    for (u64 i = n; i > 0 && n - i < 256 && now - g_picture_times[(i - 1) & 255] <= window_ns; --i) ++count;
    return count;
}

double TakeLongestGamePictureGap(int reader) {
    const u64 now = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count());
    std::lock_guard<std::mutex> hold(g_picture_times_lock);
    const u64 n = g_game_pictures.load(std::memory_order_relaxed);
    u64 longest = std::exchange(g_picture_longest[reader & 1], 0);
    if (n) longest = std::max(longest, now - g_picture_times[(n - 1) & 255]);    // a wait going on now counts
    return double(longest) / 1e6;
}

void SetGamePictureRate(double per_second) { g_game_picture_rate = per_second; }
double GamePictureRate() { return g_game_picture_rate; }

bool GpuPrimary() { return g_bridge && g_bridge->primary; }

void GpuSetScale(double factor) {
    g_replay_scale = factor >= 1.0 ? u32(factor * kOne + 0.5) : 0u;
    if (!g_bridge) return;
    const ps2gpu::GsScale scale = WantedScale();
    if (scale != g_bridge->renderer->Scale()) Rescale(*g_bridge, scale);
}

void GpuSetSoftDate(u32 fbp, u32 radius, u32 multiply) { ps2gpu::SetSoftDate(fbp, radius, multiply); }
void GpuSetAlphaTestFast(bool fast) { ps2gpu::SetAlphaTestFast(fast); }
void GpuSetFeedbackFast(bool fast) { ps2gpu::SetFeedbackFast(fast); }

void ApplyShaderCompileSetting() {
    const std::string v = Setting("shader_compile", "hybrid");
    ps2gpu::SetShaderCompileMode(v == "off"    ? ps2gpu::kShaderOff
                                 : v == "skip" ? ps2gpu::kShaderSkip
                                 : v == "wait" ? ps2gpu::kShaderWait
                                               : ps2gpu::kShaderHybrid);
}

bool GpuBuildingShaders() { return ps2gpu::BuildingShaders(); }

void ApplyAnisotropySetting() {
    const std::string v = Setting("anisotropic", "off");
    ps2gpu::SetAnisotropy(v == "off" ? 0 : std::atoi(v.c_str()));
}

void SetPaletteBakedDefault(bool on) {
    g_palette_baked_default.store(on, std::memory_order_relaxed);
    std::fprintf(stderr, "[gpu] palettes baked into the texels by default: %s\n", on ? "yes" : "no");
}

void ApplyTextureFilteringSetting() {
#ifdef __ANDROID__
    const char* automatic = "fast";         // a phone's GPU: the GS's filter in the shader is its per-pixel cost
#else
    const char* automatic = "accurate";
#endif
    std::string v = Setting("texture_filtering", "auto");
    if (v != "accurate" && v != "fast") v = automatic;
    // PS2HOST_TEXTURE_FILTERING=accurate|fast (a measured run, the settings file aside).
    if (const char* e = std::getenv("PS2HOST_TEXTURE_FILTERING"); e && (std::string(e) == "accurate" || std::string(e) == "fast"))
        v = e;
    ps2gpu::SetTextureFiltering(v == "fast" ? 1 : 0);
    std::fprintf(stderr, "[gpu] texture filtering %s\n", v.c_str());
}

void PresentWaiting() {
    if (!g_present_waits) return;
    if (g_bridge) FlushRun(*g_bridge, kRunPresent); // (a run kept back goes first: PendingRun)
    g_present_waits = false;
    if (ps2gpu::Display* display = WindowDisplay()) {
        const bool pace = !VirtualClock() && FramePacingPaced();    // (FRAME PACING: PACED or IMMEDIATE)
        PresentGpuPicture(*display, pace ? FrameDue(g_present_frame) : 0);
    }
}

void SetPresentAtBlankEnd(bool on) { g_present_at_blank_end = on; }

void GpuCaptureBegin(u64 frame, const std::string& passes_dir) {
    if (!g_bridge) return;
    g_bridge->dump_passes = passes_dir;
    g_bridge->dump_frame = (long long)frame;
    g_bridge->dump_last = (long long)frame + 1;     // a game drawing a picture every other blank
}

std::string GpuCaptureScreen(const std::string& dir) {
    if (!g_bridge) return "no GPU";
    Bridge& s = *g_bridge;
    u32 fbp = 0, fbw = 0, psm = 0;
    gs::TheGs().Displayed(&fbp, &fbw, &psm);
    ShownTarget(s, fbp, fbw, &psm);             // as PresentGpuPicture (CT24 shown, CT32 drawn)
    std::vector<u32> pixels;
    u32 w = 0, h = 0;
    char text[160];
    const ps2gpu::GsScale k = s.renderer->Scale();
    // The lines the picture has (224 for a game drawing fields: ZOE), each written twice then - the picture as the
    // window shows it, not squeezed into the top half of a 448-line one (his session 2026-11-20).
    const u32 lines = PresentedLines();
    const bool fields = lines >= 64 && lines < 300;
    const u32 frame = fields ? lines : std::max(lines, 448u);     // PAL's 512 whole (P1 2026-11-26)
    auto write = [&](const std::string& path, u32 cw, u32 ch) {
        if (!fields) {
            WriteBmp(path, pixels, w, cw, ch);
            return;
        }
        std::vector<u32> doubled(std::size_t(cw) * ch * 2);
        for (u32 y = 0; y < ch; ++y)
            for (u32 r = 0; r < 2; ++r)
                std::memcpy(&doubled[(std::size_t(y) * 2 + r) * cw], &pixels[std::size_t(y) * w], std::size_t(cw) * 4);
        WriteBmp(path, doubled, cw, cw, ch * 2);
    };
    if (s.renderer->ReadTargetFull(fbp, fbw, psm, &pixels, &w, &h)) {
        const u32 cw = std::min(w, ps2gpu::ScaleSize(640u, k.x)), ch = std::min(h, ps2gpu::ScaleSize(frame, k.y));
        write(dir + "/screen.bmp", cw, ch);
        // screen_shown.bmp: with the GameText layers over it as the window shows them - a port's menus, subtitles,
        // the prompts' icons (P1 2026-12-09: his "symbols looked wrong" had to be seen as he saw them). Drawn at the
        // capture's own size (its pixels not square: letters a little wider or narrower than in the window).
        // Over the picture as shown (gs ShownSize: 512 of the 640 columns in God of War II's menu, P1's capture
        // 2026-12-09 - drawn over all 640 its icon landed right of its symbol), as the window lays them.
        const std::vector<GameText> texts = ShownGameTexts();
        std::vector<u32> layer;
        u32 shown_w = 0, shown_h = 0;
        gs::TheGs().ShownSize(&shown_w, &shown_h);
        const u32 lw = shown_w ? std::min(cw, ps2gpu::ScaleSize(shown_w, k.x)) : cw;
        // shown_texts.txt: what was composited - each entry's kind and rectangle (P1 2026-12-09: a plate's icon in
        // the window but not in screen_shown.bmp - what the capture saw, not a guess).
        if (std::FILE* list = std::fopen((dir + "/shown_texts.txt").c_str(), "w")) {
            std::fprintf(list, "shown %ux%u gs, layer %ux%u of %ux%u captured; %zu entries\n", unsigned(shown_w),
                         unsigned(shown_h), unsigned(lw), unsigned(ch), unsigned(cw), unsigned(ch), texts.size());
            for (const GameText& t : texts)
                std::fprintf(list, "%s x %.4f y %.4f w %.4f h %.4f%s%s\n", !t.image.empty() ? "image" : t.mask.empty() ? "text" : "mask",
                             t.x, t.y, t.width, t.height, t.text.empty() ? "" : " text ", t.text.c_str());
            std::fclose(list);
        }
        if (!texts.empty() && DrawGameTexts(texts, lw, ch, &layer)) {
            for (u32 y = 0; y < ch; ++y)
                for (u32 x = 0; x < lw; ++x) {
                    const u32 t = layer[std::size_t(y) * lw + x], a = t >> 24;
                    if (!a) continue;
                    u32& p = pixels[std::size_t(y) * w + x];
                    auto mix = [&](u32 top, u32 below) { return (top * a + below * (255 - a) + 127) / 255; };
                    p = mix(t >> 16 & 0xFF, p & 0xFF) | mix(t >> 8 & 0xFF, p >> 8 & 0xFF) << 8 |
                        mix(t & 0xFF, p >> 16 & 0xFF) << 16 | (p & 0xFF000000u);
                }
        }
        write(dir + "/screen_shown.bmp", cw, ch);
    }
    if (s.renderer->ReadTarget(fbp, fbw, psm, &pixels, &w, &h))
        write(dir + "/screen_1x.bmp", std::min(w, 640u), std::min(h, frame));
    std::snprintf(text, sizeof text, "shown: FBP %X FBW %u PSM %02X; internal resolution %.3fx %.3fx", unsigned(fbp),
                  unsigned(fbw), unsigned(psm), k.x / double(kOne), k.y / double(kOne));
    return text;
}

bool GpuDumpTarget(const std::string& prefix, u32 fbp, u32 fbw, u32 psm) {
    if (!g_bridge) return false;
    std::vector<u32> pixels;
    u32 w = 0, h = 0;
    if (!g_bridge->renderer->ReadTargetFull(fbp, fbw, psm, &pixels, &w, &h)) return false;
    WriteBmp(prefix + "_target.bmp", pixels, w, w, h);
    std::vector<u32> alpha(pixels.size());
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        const u32 a = pixels[i] >> 24;
        alpha[i] = a | a << 8 | a << 16 | 0xFF000000u;
    }
    WriteBmp(prefix + "_alpha.bmp", alpha, w, w, h);
    return true;
}

bool GpuWriteFrame(const std::string& path) {
    if (!g_bridge || !g_bridge->primary) return false;
    Bridge& s = *g_bridge;
    u32 fbp = 0, fbw = 0, psm = 0;
    if (!gs::TheGs().Displayed(&fbp, &fbw, &psm)) return false;
    const u32 shown_psm = psm;
    const auto target = ShownTarget(s, fbp, fbw, &psm);                    // as PresentGpuPicture
    // PS2HOST_GPU_DUMP_LOG: which target each dump took, and every colour target there is (P1 2026-11-25: frozen
    // dumps of God of War II with ShownTarget).
    if (std::getenv("PS2HOST_GPU_DUMP_LOG")) {
        std::fprintf(stderr, "[gpu] dump: shown %X/%u/%02X -> %s psm %02X serial now %llu\n", unsigned(fbp),
                     unsigned(fbw), unsigned(shown_psm), target == s.owned.end() ? "none" : "target", unsigned(psm),
                     (unsigned long long)s.serial);
        for (const auto& [key, o] : s.owned)
            if (!o.depth)
                std::fprintf(stderr, "[gpu]   C %X/%u/%02X drawn %llu stale %d gpu_newer %d %ux%u\n", unsigned(o.fbp),
                             unsigned(o.fbw), unsigned(o.psm), (unsigned long long)o.drawn_serial, int(o.stale),
                             int(o.gpu_newer), unsigned(o.x1), unsigned(o.y1));
    }
    if (target == s.owned.end()) return false;
    std::vector<u32> pixels;
    u32 w = 0, h = 0;
    if (!s.renderer->ReadTarget(fbp, fbw, psm, &pixels, &w, &h)) return false;
    // The picture as the display shows it, as local memory's dump (Gs::Picture) had it: DISPLAY's height, a game
    // drawing fields (ZOE US: 224 lines of a 447-line display) each line twice - beef17c wrote the 224 at the top of
    // a black 448 - and a PAL picture's 512 whole (P1 2026-11-26).
    u32 sw = 0, sh = 0;
    Shown(&sw, &sh);
    const u32 lines = gs::TheGs().ShownLines();
    const u32 width = std::min(w, 640u);
    if (lines >= 64 && lines < sh && lines <= h) {
        const u32 repeat = std::max(1u, sh / lines), out_h = sh;     // (Picture's: y / repeat, all of DISPLAY's)
        std::vector<u32> doubled(std::size_t(width) * out_h);
        for (u32 y = 0; y < out_h; ++y)
            std::memcpy(&doubled[std::size_t(y) * width], &pixels[std::size_t(std::min(y / repeat, h - 1)) * w],
                        std::size_t(width) * 4);
        WriteBmp(path, doubled, width, width, out_h, true);
        return true;
    }
    // (Alpha kept, as local memory's dump has it: the regression CRCs take the whole pixel.)
    WriteBmp(path, pixels, w, width, std::min(h, std::max(PresentedLines(), 448u)), true);
    return true;
}

void GpuSymbolsFrameEnd() {
    if (g_symbols.frame != ~0ull && !g_symbols.ended) EndSymbolFrame(g_symbols);
}

void GpuShadowFrame(u64 frame, const std::string& dump_dir) {
    if (!g_bridge) return;
    Bridge& s = *g_bridge;
    if (s.primary) {
        if (s.Dumping() && std::get<0>(s.last_target) != ~0u) DumpPass(s, s.last_target);
        s.frame = frame + 1;
        // The frame's drawing to the GPU now, to run while the next is made,
        // rather than when something next waits on the GPU.
        {
            Timed timed(Section::GpuRender);
            s.renderer->Kick();
        }
        // PS2HOST_GS_STATS: the bridge's share of the GS thread, every 60 frames (ticks to ms by the steady clock).
        if (kGsStats && frame % 60 == 0) {
            static u64 ticks_then = ps2rt::Ticks();
            static auto then = std::chrono::steady_clock::now();
            const u64 ticks_now = ps2rt::Ticks();
            const auto now = std::chrono::steady_clock::now();
            const double ns_per_tick =
                std::chrono::duration<double, std::nano>(now - then).count() / double(std::max<u64>(1, ticks_now - ticks_then));
            ticks_then = ticks_now;
            then = now;
            const double frames = 60.0;
            // The GS thread's whole time at work, and of it the frame handler's (this very code's caller: the
            // picture's present and pacing, waits included), by the steady clock.
            static u64 busy_then = GsBusyMicroseconds(), handler_then = GsFrameHandlerMicroseconds();
            const u64 busy_now = GsBusyMicroseconds(), handler_now = GsFrameHandlerMicroseconds();
            std::fprintf(stderr, "[gs stats] last 60 frames: the GS thread at work %.2f ms a frame, of it the frame "
                         "handler %.2f ms\n", double(busy_now - busy_then) / 1e3 / frames,
                         double(handler_now - handler_then) / 1e3 / frames);
            busy_then = busy_now;
            handler_then = handler_now;
            {
                gs::Gs& gs_model = gs::TheGs();
                std::fprintf(stderr, "[gs stats] last 60 frames: the ring's entries %.2f ms a frame, of it the "
                             "batches handed to the bridge %.2f ms (%.0f a frame)\n",
                             double(gs_model.stats_ring_ticks) * ns_per_tick / 1e6 / frames,
                             double(gs_model.stats_batch_ticks) * ns_per_tick / 1e6 / frames,
                             double(gs_model.stats_batches) / frames);
                gs_model.stats_ring_ticks = gs_model.stats_batch_ticks = gs_model.stats_batches = 0;
            }
            std::fprintf(stderr,
                         "[gs stats] last 60 frames: OnDraw %.0f a frame, %.2f ms a frame (%.0f ns each); of it the "
                         "fast path's misses %.0f a frame, %.2f ms a frame\n",
                         double(g_stats_draws) / frames, double(g_stats_draw_ticks) * ns_per_tick / 1e6 / frames,
                         g_stats_draws ? double(g_stats_draw_ticks) * ns_per_tick / double(g_stats_draws) : 0.0,
                         double(g_stats_slows) / frames, double(g_stats_slow_ticks) * ns_per_tick / 1e6 / frames);
            if (kGsStatsSplit)
                std::fprintf(stderr, "[gs stats] the fast path's hits: to the triangles %.2f ms a frame, to the choice "
                             "%.2f ms, its body %.2f ms\n", double(g_stats_split[0]) * ns_per_tick / 1e6 / frames,
                             double(g_stats_split[1]) * ns_per_tick / 1e6 / frames,
                             double(g_stats_split[2]) * ns_per_tick / 1e6 / frames);
            if (kGsStatsLean)
                std::fprintf(stderr, "[gs stats] lean: %.0f a frame, %.2f ms a frame (%.0f ns each)\n",
                             double(g_stats_leans) / frames, double(g_stats_lean_ticks) * ns_per_tick / 1e6 / frames,
                             g_stats_leans ? double(g_stats_lean_ticks) * ns_per_tick / double(g_stats_leans) : 0.0);
            if (kGsStatsLean) {
                // The GS batches' draws to OnDraw by why, a frame (the summary's line, but for these 60 frames).
                static u64 slow_then[6] = {}, no_then[5] = {}, off_then[10] = {}, aa1_then[2] = {};
                const auto per = [&](u64 now, u64& then) {
                    const double d = double(now - then) / frames;
                    then = now;
                    return d;
                };
                std::fprintf(stderr, "[gs stats] last 60 frames, batch draws to OnDraw a frame: lean off %.0f (by: "
                             "SIGNAL/FINISH/LABEL %.0f, privileged %.0f, frame %.0f, ring's end %.0f, another state "
                             "%.0f, another way %.0f, hooks %.0f, display wait %.0f, AA1 %.0f, generation 0 %.0f), "
                             "another generation %.0f, PRIM/context %.0f, LeanDraw no %.0f (partial %.0f, rows %.0f, "
                             "target %.0f, depth %.0f); AA1 triangles %.0f, edge points %.0f\n",
                             per(g_batch_slow[0], slow_then[0]), per(g_lean_off_by[0], off_then[0]),
                             per(g_lean_off_by[1], off_then[1]), per(g_lean_off_by[2], off_then[2]),
                             per(g_lean_off_by[3], off_then[3]), per(g_lean_off_by[4], off_then[4]),
                             per(g_lean_off_by[5], off_then[5]), per(g_lean_off_by[6], off_then[6]),
                             per(g_lean_off_by[7], off_then[7]), per(g_lean_off_by[8], off_then[8]),
                             per(g_lean_off_by[9], off_then[9]), per(g_batch_slow[2], slow_then[2]),
                             per(g_batch_slow[3], slow_then[3]), per(g_batch_slow[5], slow_then[5]),
                             per(g_lean_no[0], no_then[0]), per(g_lean_no[1], no_then[1]),
                             per(g_lean_no[3], no_then[3]), per(g_lean_no[4], no_then[4]),
                             per(g_aa1_triangles, aa1_then[0]), per(g_aa1_points, aa1_then[1]));
                // The fast path's misses by why, a frame (the summary's "missed:" and "the rest:", for these frames).
                static u64 miss_then[6] = {}, rest_then[6] = {}, reg_then[12] = {};
                const double m[6] = {per(g_fast_misses[0], miss_then[0]), per(g_fast_misses[1], miss_then[1]),
                                     per(g_fast_misses[2], miss_then[2]), per(g_fast_misses[3], miss_then[3]),
                                     per(g_fast_misses[4], miss_then[4]), per(g_fast_misses[5], miss_then[5])};
                const double r[6] = {per(g_miss_rest[0], rest_then[0]), per(g_miss_rest[1], rest_then[1]),
                                     per(g_miss_rest[2], rest_then[2]), per(g_miss_rest[3], rest_then[3]),
                                     per(g_miss_rest[4], rest_then[4]), per(g_miss_rest[5], rest_then[5])};
                double g[12];
                for (int i = 0; i < 12; ++i) g[i] = per(g_miss_reg[i], reg_then[i]);
                std::fprintf(stderr, "[gs stats] last 60 frames, misses a frame: none to repeat %.0f, CLUT only %.0f, "
                             "CLUT + TEX0 %.0f, other changes %.0f, other registers %.0f (prim %.0f frame %.0f tex0 "
                             "%.0f tex1 %.0f clamp %.0f alpha %.0f test %.0f zbuf %.0f texa %.0f), the rest %.0f "
                             "(context %.0f, more rows %.0f, dumping %.0f, stale source %.0f, partial texture %.0f, COLCLAMP 0 %.0f)\n",
                             m[0], m[1], m[2], m[3], m[4], g[0], g[1], g[3], g[4], g[5], g[6], g[7], g[8], g[9], m[5],
                             r[0], r[1], r[2], r[3], r[4], r[5]);
                static u64 cache_then[8] = {};
                double k[8];
                for (int i = 0; i < 8; ++i) k[i] = per(g_slow_cache[i], cache_then[i]);
                std::fprintf(stderr, "[gs stats] last 60 frames, slow draws a frame leaving a fast state %.0f, not: Z as "
                             "colour %.0f, x offset %.0f, dumping %.0f, own target %.0f, texture over colour %.0f, "
                             "over depth %.0f, wrap %.0f\n", k[7], k[0], k[1], k[2], k[3], k[4], k[5], k[6]);
            }
            g_stats_lean_ticks = g_stats_leans = 0;
            g_stats_split[0] = g_stats_split[1] = g_stats_split[2] = 0;
            g_stats_draw_ticks = g_stats_draws = g_stats_slow_ticks = g_stats_slows = 0;
        }
        // PS2HOST_GPU_WATCH=<first block>-<last block> (hex, diagnosis, 2026-11-26): at each frame's end the GPU's
        // copy of those blocks read back (a wait for the GPU) and its words' top bytes compared with the CPU's -
        // a line whenever a block's state or its count of differing top bytes changes. God of War II's HUD indices
        // (PSMT8H at D1C, under 24-bit images the GPU draws) go wrong with no CPU write after their upload.
        static const char* const watch = std::getenv("PS2HOST_GPU_WATCH");
        if (watch) {
            static u32 lo = 0, hi = 0;
            static bool parsed = std::sscanf(watch, "%x-%x", &lo, &hi) == 2;
            static std::vector<u32> last_diff, last_state;
            if (parsed && hi >= lo && hi < 16384) {
                last_diff.resize(hi - lo + 1, ~0u);
                last_state.resize(hi - lo + 1, ~0u);
                std::vector<u8> gpu(256);
                const u8* cpu = gs::TheGs().memory.data();
                for (u32 blk = lo; blk <= hi; ++blk) {
                    s.renderer->MemoryRead(blk, blk + 1, gpu.data());
                    u32 diff = 0;
                    for (u32 i = 3; i < 256; i += 4) diff += gpu[i] != cpu[std::size_t(blk) * 256 + i];
                    const u32 state = s.blocks[blk];
                    if (diff != last_diff[blk - lo] || state != last_state[blk - lo])
                        std::fprintf(stderr, "[watch] frame %llu block %X state %c: %u of 64 top bytes differ GPU/CPU\n",
                                     (unsigned long long)frame, unsigned(blk),
                                     state == Bridge::kCpuNewer ? 'C' : state == Bridge::kGpuNewer ? 'G' : '.',
                                     unsigned(diff));
                    last_diff[blk - lo] = diff;
                    last_state[blk - lo] = state;
                }
            }
        }
        if (frame % 100 == 0)
            std::fprintf(stderr, "[gpu] frame %llu: %llu draws, %llu write-backs, %llu reloads, %llu decodes, %zu images, %zu textures%s\n",
                         static_cast<unsigned long long>(frame), static_cast<unsigned long long>(s.serial),
                         static_cast<unsigned long long>(s.write_backs), static_cast<unsigned long long>(s.reloads),
                         static_cast<unsigned long long>(s.decodes), s.owned.size(), s.textures.size(),
                         s.converts ? (" (" + std::to_string(s.converts) + " of the reloads from another view)").c_str() : "");
        if (frame % 100 == 0 && s.reloads)
            std::fprintf(stderr, "[gpu] frame %llu: reloads not from another view: stale from several %llu, another base "
                         "%llu, view gone %llu, view stale/empty %llu, not its whole width %llu, pages missing %llu, "
                         "formats %llu, new %llu; not reloaded, the draw covering them %llu; reloaded though, the "
                         "asking draw's cover not whole as: not a draw %llu, not a sprite %llu, blending %llu, alpha "
                         "test %llu, DATE %llu, depth test %llu, FBMSK/ZMSK %llu, samples its own memory %llu, not the "
                         "whole width %llu, not every stale row %llu\n",
                         static_cast<unsigned long long>(frame),
                         (unsigned long long)g_convert_not[0], (unsigned long long)g_convert_not[1],
                         (unsigned long long)g_convert_not[2], (unsigned long long)g_convert_not[3],
                         (unsigned long long)g_convert_not[4], (unsigned long long)g_convert_not[5],
                         (unsigned long long)g_convert_not[6], (unsigned long long)g_convert_not[7],
                         (unsigned long long)g_overwrites, (unsigned long long)g_cover_no[0],
                         (unsigned long long)g_cover_no[1], (unsigned long long)g_cover_no[2],
                         (unsigned long long)g_cover_no[3], (unsigned long long)g_cover_no[4],
                         (unsigned long long)g_cover_no[5], (unsigned long long)g_cover_no[6],
                         (unsigned long long)g_cover_no[7], (unsigned long long)g_cover_no[8],
                         (unsigned long long)g_cover_no[9]);
        if (frame % 100 == 0 && g_zconv_all_rows[0] + g_zconv_all_rows[1])
            std::fprintf(stderr, "[gpu] frame %llu: depth into colour views: for texture reads %llu, draws %llu, other "
                         "%llu, rows %llu of %llu; colour views into depth: texture reads %llu, draws %llu, other %llu, "
                         "rows %llu of %llu; reloads of fewer rows (the draw covering the rest) %llu, not made %llu\n",
                         static_cast<unsigned long long>(frame),
                         (unsigned long long)g_zconv[0][0], (unsigned long long)g_zconv[0][1],
                         (unsigned long long)g_zconv[0][2], (unsigned long long)g_zconv_rows[0],
                         (unsigned long long)g_zconv_all_rows[0], (unsigned long long)g_zconv[1][0],
                         (unsigned long long)g_zconv[1][1], (unsigned long long)g_zconv[1][2],
                         (unsigned long long)g_zconv_rows[1], (unsigned long long)g_zconv_all_rows[1],
                         (unsigned long long)g_overwrite_rows, (unsigned long long)g_overwrites);
        if (frame % 100 == 0 && g_depth_pointwise)
            std::fprintf(stderr, "[gpu] frame %llu: depth changed in place through a CT24 view's batch (PointwiseDepth) "
                         "%llu\n", static_cast<unsigned long long>(frame), (unsigned long long)g_depth_pointwise);
        if (frame % 100 == 0 && g_shuffles_from_depth)
            std::fprintf(stderr, "[gpu] frame %llu: Z16 shuffles from the depth buffer itself (no view made) %llu\n",
                         static_cast<unsigned long long>(frame), (unsigned long long)g_shuffles_from_depth);
        if (frame % 300 == 0 && std::getenv("PS2HOST_GPU_PROFILE"))
            std::fprintf(stderr, "[gpu] frame %llu: %s\n", static_cast<unsigned long long>(frame),
                         ps2gpu::GpuProfileReport().c_str());
        if (frame % 100 == 0 && std::getenv("PS2HOST_GPU_COUNT")) {
            std::fprintf(stderr, "[gpu]   last 100 frames: %s\n", ps2gpu::RendererCounters().c_str());
            static u64 last_partial[3] = {};
            const u64* p = s.partial_texels;
            std::fprintf(stderr, "[gpu]   GPU decodes: %llu, %.1f M texels of %.1f M whole (lazy decode)\n",
                         (unsigned long long)(p[0] - last_partial[0]), double(p[1] - last_partial[1]) / 1e6,
                         double(p[2] - last_partial[2]) / 1e6);
            std::memcpy(last_partial, p, sizeof last_partial);
            std::vector<std::pair<u64, std::string>> kinds;
            for (const auto& [k, n] : g_decode_kinds) kinds.emplace_back(n, k);
            std::sort(kinds.rbegin(), kinds.rend());
            for (std::size_t i = 0; i < kinds.size() && i < 12; ++i)
                std::fprintf(stderr, "[gpu]     GPU decodes %llu: %s\n", (unsigned long long)kinds[i].first, kinds[i].second.c_str());
            g_decode_kinds.clear();
        }
        static const bool gpu_log = std::getenv("PS2HOST_GPU_LOG") != nullptr;
        if (gpu_log) {
            std::fprintf(stderr, "[gpu]   KB to the CPU: %llu for textures, %llu for reads, %llu for writes;",
                         static_cast<unsigned long long>(s.downloads_by[0] / 4),
                         static_cast<unsigned long long>(s.downloads_by[1] / 4),
                         static_cast<unsigned long long>(s.downloads_by[2] / 4));
            for (const auto& [kind, blocks] : s.texture_downloads)
                std::fprintf(stderr, " psm %02X tbw %u: %llu KB", unsigned(kind >> 16), unsigned(kind & 0xFFFF),
                             static_cast<unsigned long long>(blocks / 4));
            std::fprintf(stderr, "\n");
        }
        if (gpu_log)
            for (const auto& [key, o] : s.owned)
                std::fprintf(stderr, "[gpu]   %s %X/%u/%02X blocks %X-%X drawn to %X, %ux%u; reloads new %llu memory %llu draw %llu write-back %llu\n",
                             o.depth ? "Z" : "C", unsigned(o.fbp), unsigned(o.fbw), unsigned(o.psm), unsigned(o.begin),
                             unsigned(o.end), unsigned(o.drawn_end), unsigned(o.x1), unsigned(o.y1),
                             static_cast<unsigned long long>(o.reloads[0]), static_cast<unsigned long long>(o.reloads[1]),
                             static_cast<unsigned long long>(o.reloads[2]), static_cast<unsigned long long>(o.reloads[3]));
        return;
    }
    if (!dump_dir.empty()) s.dump_dir = dump_dir;
    s.renderer->Flush();
    const gs::Gs& g = gs::TheGs();
    u32 shown_fbp = 0, shown_fbw = 0, shown_psm = 0;
    g.Displayed(&shown_fbp, &shown_fbw, &shown_psm);
    std::string line;
    u64 total = 0, close = 0;
    for (const auto& [key, extent] : s.drawn) {
        const auto [fbp, fbw, psm] = key;
        std::vector<u32> pixels;
        u32 w = 0, h = 0;
        if (!s.renderer->ReadTarget(fbp, fbw, psm, &pixels, &w, &h)) continue;
        const u32 x1 = std::min(extent.x1, w), y1 = std::min(extent.y1, h);
        const bool sixteen = psm == gs::PSMCT16 || psm == gs::PSMCT16S;
        const int slack = sixteen ? 8 : 2;
        u64 n = 0, ok = 0;
        for (u32 y = 0; y < y1; ++y)
            for (u32 x = 0; x < x1; ++x) {
                const u32 want = g.FramePixel(fbp, fbw, psm, x, y), got = pixels[std::size_t(y) * w + x];
                bool same = true;
                for (int shift = 0; shift < (psm == gs::PSMCT32 ? 32 : 24); shift += 8) {   // alpha too where it is stored
                    const int a = int((want >> shift) & 0xFF), b = int((got >> shift) & 0xFF);
                    if (std::abs(a - b) > slack) same = false;
                }
                ++n;
                ok += same;
            }
        total += n;
        close += ok;
        char text[96];
        std::snprintf(text, sizeof text, " %X/%u/%02X %ux%u %.1f%%", unsigned(fbp), unsigned(fbw), unsigned(psm),
                      unsigned(x1), unsigned(y1), n ? 100.0 * double(ok) / double(n) : 100.0);
        line += text;
        if (!s.dump_dir.empty() && x1 && y1) {
            char name[96];
            std::snprintf(name, sizeof name, "/gpu_%06llu_%X.bmp", static_cast<unsigned long long>(frame),
                          unsigned(fbp));
            WriteBmp(s.dump_dir + name, pixels, w, x1, y1);
            // The software GS's, beside it.
            std::vector<u32> reference(std::size_t(x1) * y1);
            for (u32 y = 0; y < y1; ++y)
                for (u32 x = 0; x < x1; ++x) reference[std::size_t(y) * x1 + x] = g.FramePixel(fbp, fbw, psm, x, y);
            std::snprintf(name, sizeof name, "/soft_%06llu_%X.bmp", static_cast<unsigned long long>(frame),
                          unsigned(fbp));
            WriteBmp(s.dump_dir + name, reference, x1, x1, y1);
        }
    }
    if (total) {
        ++s.frames;
        s.agreement_sum += double(close) / double(total);
        std::fprintf(stderr, "[gpu-shadow] frame %llu:%s (shown %X)\n", static_cast<unsigned long long>(frame),
                     line.c_str(), unsigned(shown_fbp));
    }
    if (!s.drawn.empty()) s.dump_dir.clear();
    s.drawn.clear();
    s.depth_seeded.clear();
}

void GpuDecodeCounts(u64 counts[4]) {
    counts[0] = g_bridge ? g_bridge->decodes : 0;
    counts[1] = g_bridge ? g_bridge->taken_back : 0;
    counts[2] = g_bridge ? g_bridge->gpu_decodes : 0;
    counts[3] = g_bridge ? g_bridge->kept_let_go : 0;
}

std::string GpuShadowSummary() {
    if (!g_bridge) return "";
    char text[512];
    if (g_bridge->primary) {
        std::snprintf(text, sizeof text,
                      "gpu: %llu images into GPU local memory, %llu out of it; %llu KB to the CPU, %llu KB"
                      " from it; %llu textures decoded (%llu more found unchanged, %llu taken back), %llu on the GPU;"
                      " %llu CLUTs loaded on the GPU",
                      static_cast<unsigned long long>(g_bridge->write_backs),
                      static_cast<unsigned long long>(g_bridge->reloads),
                      static_cast<unsigned long long>(g_bridge->downloads / 4),
                      static_cast<unsigned long long>(g_bridge->uploads / 4),
                      static_cast<unsigned long long>(g_bridge->decodes),
                      static_cast<unsigned long long>(g_bridge->unchanged),
                      static_cast<unsigned long long>(g_bridge->taken_back),
                      static_cast<unsigned long long>(g_bridge->gpu_decodes),
                      static_cast<unsigned long long>(g_bridge->gpu_clut_loads));
        std::string summary = std::string(text) + "\ngpu: " + ps2gpu::SubmitStats();
        std::snprintf(text, sizeof text,
                      "\ngpu: fast path %llu primitives (%llu of them a run could take - counted with PS2HOST_GS_STATS"
                      " or PS2HOST_GPU_RUN_STATS); missed: %llu none to repeat,"
                      " %llu CLUT loads only, %llu CLUT loads + TEX0's CLUT fields, %llu other changes, %llu other"
                      " registers, %llu the rest",
                      static_cast<unsigned long long>(g_fast_hits), static_cast<unsigned long long>(g_run_able),
                      static_cast<unsigned long long>(g_fast_misses[0]),
                      static_cast<unsigned long long>(g_fast_misses[1]), static_cast<unsigned long long>(g_fast_misses[2]),
                      static_cast<unsigned long long>(g_fast_misses[3]), static_cast<unsigned long long>(g_fast_misses[4]),
                      static_cast<unsigned long long>(g_fast_misses[5]));
        summary += text;
        std::snprintf(text, sizeof text,
                      "\ngpu: fast path, a draw of another state between: fast path %llu, COLCLAMP 0 up %llu, down %llu,"
                      " shuffle depth %llu, slow path %llu, its depth copy %llu, none yet %llu; of the last state's, no"
                      " run for: sampling a target %llu, DATE %llu, two passes %llu, shader blend %llu",
                      (unsigned long long)g_run_broken_by[0], (unsigned long long)g_run_broken_by[1],
                      (unsigned long long)g_run_broken_by[2], (unsigned long long)g_run_broken_by[3],
                      (unsigned long long)g_run_broken_by[4], (unsigned long long)g_run_broken_by[5],
                      (unsigned long long)g_run_broken_by[7], (unsigned long long)g_run_not[0],
                      (unsigned long long)g_run_not[1], (unsigned long long)g_run_not[2],
                      (unsigned long long)g_run_not[3]);
        summary += text;
        if (g_run_kept || g_run_refused[0] || g_run_refused[1] || g_run_refused[2]) {
            std::snprintf(text, sizeof text,
                          "\ngpu: runs (PS2HOST_GPU_RUNS): %llu primitives kept in %llu runs; not kept: a target sampled "
                          "%llu, outside the marked rectangles %llu, not right after the last draw %llu",
                          (unsigned long long)g_run_kept, (unsigned long long)g_run_flushes,
                          (unsigned long long)g_run_refused[0], (unsigned long long)g_run_refused[1],
                          (unsigned long long)g_run_refused[2]);
            summary += text;
            if (g_raw_kept) {
                std::snprintf(text, sizeof text,
                              "\ngpu: raw (PS2HOST_GPU_RAW): %llu primitives handed over raw in %llu spans, %llu quiet "
                              "checks spared",
                              (unsigned long long)g_raw_kept, (unsigned long long)g_raw_spans,
                              (unsigned long long)g_raw_quiet_cached);
                summary += text;
            }
            std::snprintf(text, sizeof text,
                          "\ngpu: GS batches' draws to OnDraw: lean off %llu, no run open %llu, another generation %llu,"
                          " another PRIM/context %llu, display wait/dump %llu, LeanDraw no %llu (partial/offsets/mutations"
                          " %llu, more rows %llu, gouraud %llu, target not quiet %llu, depth not quiet %llu)",
                          (unsigned long long)g_batch_slow[0], (unsigned long long)g_batch_slow[1],
                          (unsigned long long)g_batch_slow[2], (unsigned long long)g_batch_slow[3],
                          (unsigned long long)g_batch_slow[4], (unsigned long long)g_batch_slow[5],
                          (unsigned long long)g_lean_no[0], (unsigned long long)g_lean_no[1],
                          (unsigned long long)g_lean_no[2], (unsigned long long)g_lean_no[3],
                          (unsigned long long)g_lean_no[4]);
            summary += text;
            std::snprintf(text, sizeof text,
                          "\ngpu: runs handed over for: SIGNAL/FINISH/LABEL %llu, privileged %llu, frame %llu, GS ring's "
                          "end %llu, another state %llu, another way %llu, GS hooks %llu, display wait %llu",
                          (unsigned long long)g_run_why[0], (unsigned long long)g_run_why[1],
                          (unsigned long long)g_run_why[2], (unsigned long long)g_run_why[3],
                          (unsigned long long)g_run_why[4], (unsigned long long)g_run_why[5],
                          (unsigned long long)g_run_why[6], (unsigned long long)g_run_why[7]);
            summary += text;
        }
        {
            static const char* const kRegNames[12] = {"prim", "frame", "scissor", "tex0", "tex1", "clamp", "alpha",
                                                      "test", "zbuf", "texa", "fogcol", "miptbp"};
            std::string line = "\ngpu: other registers differ:";
            for (int i = 0; i < 12; ++i)
                line += " " + std::string(kRegNames[i]) + " " + std::to_string(g_miss_reg[i]);
            line += "; one register only " + std::to_string(g_miss_single) + "; a ring of 8 would hit " +
                    std::to_string(g_miss_ring_hit) + "; the rest: context " + std::to_string(g_miss_rest[0]) +
                    ", more rows " + std::to_string(g_miss_rest[1]) + ", dumping " + std::to_string(g_miss_rest[2]) +
                    ", stale source " + std::to_string(g_miss_rest[3]) + ", partial texture " +
                    std::to_string(g_miss_rest[4]) + ", COLCLAMP 0 " + std::to_string(g_miss_rest[5]);
            static const char* const kSiteNames[kMutSites] = {
                "mark-stale", "write-back", "sync", "sync-write", "use-check", "drew-outside", "load-clut",
                "replacement", "new-texture", "texture-invalid", "clut-rows", "evict", "newer-epoch"};
            line += "\ngpu: mutation sites (all / last before an other-changes miss):";
            for (int i = 0; i < kMutSites; ++i)
                line += " " + std::string(kSiteNames[i]) + " " + std::to_string(g_mutation_site_count[i]) + "/" +
                        std::to_string(g_miss_site[i]);
            summary += line;
        }
        if (texture_pack::Count())
            summary += "\ngpu: texture pack of " + std::to_string(texture_pack::Count()) + " files, " +
                       std::to_string(g_bridge->replacements) + " textures replaced";
        return summary;
    }
    if (!g_bridge->frames) return "";
    std::snprintf(text, sizeof text, "gpu-shadow: %llu frames compared, %.1f%% of pixels agree on average",
                  static_cast<unsigned long long>(g_bridge->frames), 100.0 * g_bridge->agreement_sum / double(g_bridge->frames));
    return text;
}

#else

bool StartGpuRenderer(std::string* error, GpuMode, bool) {
    if (error) *error = "built without the GPU renderer (PS2HOST_VULKAN)";
    return false;
}
void GpuSetScale(double) {}
void GpuSetSoftDate(u32, u32, u32) {}
void GpuSetAlphaTestFast(bool) {}
void GpuSetFeedbackFast(bool) {}
std::string RenderResolutionText() { return "640X448"; }
bool StepRenderScale(int) { return false; }
void GpuShadowFrame(gs::u64, const std::string&) {}
void GpuSymbolsFrameEnd() {}
bool GpuWriteFrame(const std::string&) { return false; }
bool GpuDumpTarget(const std::string&, u32, u32, u32) { return false; }
std::string GpuShadowSummary() { return ""; }
void GpuDecodeCounts(u64 counts[4]) { counts[0] = counts[1] = counts[2] = counts[3] = 0; }
u64 GpuBusyMicroseconds() { return 0; }
std::string GpuProfileText() { return ""; }

#endif

}  // namespace ps2host
