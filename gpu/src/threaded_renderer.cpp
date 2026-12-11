/*
 * A GsRenderer on a thread of its own (MakeThreadedGsRenderer): the calls
 * that only hand work over - draws, uploads, decodes, swizzles - are copied
 * into a queue and made on the renderer's thread, in order; a call that
 * answers or reads (MemoryRead, TargetToMemory, DisplayTarget...) waits for
 * the queue to empty and is made on the caller's thread, the renderer's own
 * standing still meanwhile. The caller (the host's GS thread) goes on with
 * the next primitives while Vulkan records the last ones.
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ps2gpu/gs_renderer.h"

namespace ps2gpu {

namespace {
std::atomic<RenderThreadStart> g_render_thread_start{nullptr};
std::atomic<std::uint64_t> g_renderer_busy_ns{0};      // RendererBusyNanoseconds
}  // namespace

void SetRenderThreadStart(RenderThreadStart start) { g_render_thread_start = start; }
std::uint64_t RendererBusyNanoseconds() { return g_renderer_busy_ns.load(std::memory_order_relaxed); }

namespace {

/* A chunk's bytes: grown without zeroing them first (std::vector's resize zeroed every record's bytes, then Put
   copied over them - 2026-11-19: ~2 % of the GS thread in the hangar; a no-init allocator still constructed them
   one by one). */
class Bytes {
public:
    const std::uint8_t* data() const { return p_.get(); }
    std::size_t size() const { return n_; }
    std::size_t capacity() const { return cap_; }
    bool empty() const { return n_ == 0; }
    void clear() { n_ = 0; }
    void reserve(std::size_t cap) {
        if (cap <= cap_) return;
        std::unique_ptr<std::uint8_t[]> grown(new std::uint8_t[cap]);
        if (n_) std::memcpy(grown.get(), p_.get(), n_);
        p_ = std::move(grown);
        cap_ = cap;
    }
    // `size` more bytes at the end, not written yet: where they go.
    std::uint8_t* Grow(std::size_t size) {
        if (n_ + size > cap_) reserve(std::max(cap_ * 2, n_ + size));
        std::uint8_t* at = p_.get() + n_;
        n_ += size;
        return at;
    }
    Bytes() = default;
    Bytes(Bytes&& o) noexcept : p_(std::move(o.p_)), n_(o.n_), cap_(o.cap_) { o.n_ = o.cap_ = 0; }
    Bytes& operator=(Bytes&& o) noexcept {
        p_ = std::move(o.p_);
        n_ = o.n_;
        cap_ = o.cap_;
        o.n_ = o.cap_ = 0;
        return *this;
    }

private:
    std::unique_ptr<std::uint8_t[]> p_;
    std::size_t n_ = 0, cap_ = 0;
};

class ThreadedGsRenderer final : public GsRenderer {
public:
    explicit ThreadedGsRenderer(std::unique_ptr<GsRenderer> inner) : inner_(std::move(inner)) {
        scale_ = inner_->Scale();
        open_.reserve(kChunk + 4096);
        thread_ = std::thread([this] {
            if (RenderThreadStart start = g_render_thread_start.load()) start();
            Run();
        });
    }
    ~ThreadedGsRenderer() override {
        Drain();
        {
            std::lock_guard<std::mutex> hold(lock_);
            stop_ = true;
        }
        wake_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    // ---- handed over

    void DrawTriangles(const GsDrawState& state, const GsVertex* vertices, std::size_t count) override {
        const std::uint32_t n = std::uint32_t(count);
        // The images its batch makes (VulkanGsRenderer::Flush): its target,
        // and its depth buffer as large as the target was made.
        // (The last ones kept: a draw's target and depth buffer are nearly
        // always the last draw's, and the sets' hashing for each was 5% of
        // the GS thread in splitscreen.)
        if (n >= 3) {
            const std::uint64_t target = TargetKey(state.fbp, state.fbw, state.psm);
            if (target != last_target_) {
                last_made_ = Made(state.fbp, state.fbw, state.psm, state.width, state.height);
                last_target_ = target;
            }
            if (state.depth) {
                const std::uint64_t depth = DepthKey(state.zbp, last_made_.w, std::min(last_made_.h, kDepthRows));
                if (depth != last_depth_) {
                    depths_.insert(depth);
                    last_depth_ = depth;
                }
            }
        }
        if (has_last_ && SameStateBytes(state, last_)) {
            Op(kDrawSame, sizeof n + n * sizeof(GsVertex));
            Put(&n, sizeof n);
        } else {
            std::memcpy(&last_, &state, sizeof state);
            has_last_ = true;
            Op(kDraw, sizeof state + sizeof n + n * sizeof(GsVertex));
            Put(&state, sizeof state);
            Put(&n, sizeof n);
        }
        Put(vertices, n * sizeof(GsVertex));
        End();
    }
    /* The last state again (the bridge's fast path): its 200 bytes not
       compared - 4.5% of the GS thread in splitscreen - where `gouraud`, the
       one field that path changes, is the last one's too. */
    void DrawTrianglesAgain(const GsDrawState& state, const GsVertex* vertices, std::size_t count,
                            bool run = false) override {
        CloseRun();
        if (!has_last_ || state.gouraud != last_.gouraud) return DrawTriangles(state, vertices, count);
        const std::uint32_t n = std::uint32_t(count);
        // The record in one piece: its head, the count, the vertices (most of the queue's records). kDrawRun (the
        // same, timed) for a primitive run's under PS2HOST_GPU_RUN_STATS.
        const std::uint32_t head[3] = {run && RunStats() ? std::uint32_t(kDrawRun) : std::uint32_t(kDrawSame),
                                       std::uint32_t(sizeof n + n * sizeof(GsVertex)), n};
        std::uint8_t* at = open_.Grow(sizeof head + n * sizeof(GsVertex));
        std::memcpy(at, head, sizeof head);
        std::memcpy(at + sizeof head, vertices, n * sizeof(GsVertex));
        End();
    }
    /* A run (the bridge's, PS2HOST_GPU_RUNS): one record - the primitives' count, their sizes (padded to words),
       all vertices - played as DrawTriangles of each in turn, exactly as their own records would be. */
    void DrawTrianglesRun(const GsDrawState& state, const GsVertex* vertices, const std::uint8_t* sizes,
                          std::size_t primitives) override {
        if (!RunBegin(state)) return GsRenderer::DrawTrianglesRun(state, vertices, sizes, primitives);
        for (std::size_t i = 0; i < primitives; vertices += sizes[i], ++i) RunAdd(vertices, sizes[i]);
        RunEnd();
    }
    /* A kDrawMany record built in place: its head (op, size, primitives) where it began (run_at_), then each
       primitive's count and vertices; closed by RunEnd - or by anything else put in the queue (CloseRun). */
    bool RunBegin(const GsDrawState& state) override {
        CloseRun();
        if (!has_last_ || state.gouraud != last_.gouraud) return false;
        run_at_ = open_.size();
        run_n_ = 0;
        const std::uint32_t head[3] = {kDrawMany, 0, 0};
        std::memcpy(open_.Grow(sizeof head), head, sizeof head);
        return true;
    }
    void RunAdd(const GsVertex* vertices, std::size_t count) override {
        const std::uint32_t n = std::uint32_t(count);
        std::uint8_t* at = open_.Grow(sizeof n + n * sizeof(GsVertex));
        std::memcpy(at, &n, sizeof n);
        std::memcpy(at + sizeof n, vertices, n * sizeof(GsVertex));
        ++run_n_;
    }
    /* Raw primitives (PS2HOST_GPU_RAW): one entry of the open run - kRawEntry in place of a count, then the stride,
       the primitives' number, `convert`, the params and the bytes - made into triangles on the renderer's thread. */
    void RunAddRaw(const void* raw, std::size_t stride, std::size_t primitives, RawConvert convert,
                   const RawParams& params, std::size_t tail = 0) override {
        if (run_at_ == kNoRun) {                    // (no run open - not the bridge's way: each drawn as the last)
            GsVertex v[6];
            const auto* p = static_cast<const std::uint8_t*>(raw);
            for (std::size_t i = 0; i < primitives; ++i, p += stride)
                if (const std::size_t n = convert(p, params, v)) DrawTrianglesAgain(last_, v, n);
            return;
        }
        const std::size_t bytes = stride * primitives + tail;
        const std::uint32_t head[4] = {kRawEntry, std::uint32_t(stride), std::uint32_t(primitives), std::uint32_t(tail)};
        // (Padded to whole words: the run's next entry stays aligned.)
        const std::size_t padded = (bytes + 3) & ~std::size_t(3);
        std::uint8_t* at = open_.Grow(sizeof head + sizeof convert + sizeof params + padded);
        std::memcpy(at, head, sizeof head);
        at += sizeof head;
        std::memcpy(at, &convert, sizeof convert);
        at += sizeof convert;
        std::memcpy(at, &params, sizeof params);
        at += sizeof params;
        std::memcpy(at, raw, bytes);
        ++run_n_;
    }
    void RunEnd() override {
        CloseRun();
        End();
    }
    void Flush() override { Op(kFlush, 0); End(); }
    void Kick() override {
        Op(kKick, 0);
        End();
        Submit();               // the frame's end: the renderer's thread takes what is left now
        if (RunStats() && ++run_kicks_ % 60 == 0) {
            // (played_ns_ read, not taken: PS2HOST_GPU_THREAD_LOG's line takes it - one of the two at a time.)
            const std::uint64_t played = played_ns_.load(std::memory_order_relaxed);
            const std::uint64_t work = played - run_played_seen_;
            run_played_seen_ = played;
            const std::uint64_t ns = run_ns_.exchange(0), draws = run_draws_.exchange(0), verts = run_vertices_.exchange(0);
            std::fprintf(stderr,
                         "[gpu runs] last 60 frames: %llu joinable draws (%.1f vertices each), %.2f ms a frame of "
                         "the renderer's %.2f ms (%.1f %%), %.0f ns each; %llu run draws after another op\n",
                         (unsigned long long)draws, draws ? double(verts) / double(draws) : 0.0, ns / 60e6, work / 60e6,
                         work ? 100.0 * double(ns) / double(work) : 0.0, draws ? double(ns) / double(draws) : 0.0,
                         (unsigned long long)run_not_after_draw_.exchange(0));
        }
        static const bool log = std::getenv("PS2HOST_GPU_THREAD_LOG") != nullptr;
        if (log && ++kicks_ % 60 == 0) {
            std::fprintf(stderr, "[gpu thread] last 60 frames, waits for the queue:");
            for (int i = 0; i < kWhys; ++i)
                if (drains_[i])
                    std::fprintf(stderr, " %s %u (%.2f ms a frame)", kWhyNames[i], drains_[i], waited_ns_[i] / 60e6);
            std::fprintf(stderr, "; the renderer's thread at work %.2f ms a frame", played_ns_.exchange(0) / 60e6);
            static std::uint64_t queue_waited = 0;
            const std::uint64_t q = QueueWaitNanoseconds();
            static std::uint64_t gpu_waited = 0;
            const std::uint64_t g = GpuWaitNanoseconds();
            std::fprintf(stderr, " (waiting for the queue's lock %.2f ms, for the GPU %.2f ms of it)", (q - queue_waited) / 60e6,
                         (g - gpu_waited) / 60e6);
            queue_waited = q;
            gpu_waited = g;
            std::fprintf(stderr, "; handing pictures to the window %.2f ms a frame", display_ns_.exchange(0) / 60e6);
            static std::uint64_t stand_ins_before = 0;
            const std::uint64_t si = ShaderStandIns();
            std::fprintf(stderr, "; pipeline stand-ins / waits %llu", (unsigned long long)(si - stand_ins_before));
            stand_ins_before = si;
            const unsigned wrong = wrong_.exchange(0);
            if (wrong) std::fprintf(stderr, "; %u write-backs answered wrong", wrong);
            std::fprintf(stderr, "\n");
            std::memset(drains_, 0, sizeof drains_);
            std::memset(waited_ns_, 0, sizeof waited_ns_);
        }
    }
    // Answered from what the queue has made by then (the images known),
    // made in turn; the renderer's own answer counted when it differs.
    bool TargetToMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t cols,
                        std::uint32_t rows, std::uint32_t first_row, std::uint32_t first_col) override {
        const std::uint32_t known = targets_.count(TargetKey(fbp, fbw, psm)) ? 1 : 0;
        const std::uint32_t a[8] = {fbp, fbw, psm, cols, rows, first_row, known, first_col};
        Op(kTargetToMemory, sizeof a);
        Put(a, sizeof a);
        End();
        return known != 0;
    }
    bool DepthToMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                       std::uint32_t zpsm, std::uint32_t cols, std::uint32_t rows, std::uint32_t first_row,
                       std::uint32_t first_col) override {
        const std::uint32_t known = depths_.count(DepthKey(zbp, width, height)) ? 1 : 0;
        const std::uint32_t a[10] = {zbp, width, height, fbw, zpsm, cols, rows, first_row, known, first_col};
        Op(kDepthToMemory, sizeof a);
        Put(a, sizeof a);
        End();
        return known != 0;
    }
    void UploadTexture(std::uint64_t key, const std::uint32_t* pixels, std::uint32_t width,
                       std::uint32_t height) override {
        const std::size_t bytes = std::size_t(width) * height * 4;
        Op(kUploadTexture, sizeof key + 8 + bytes);
        Put(&key, sizeof key);
        Put(&width, 4);
        Put(&height, 4);
        Put(pixels, bytes);
        End();
    }
    void UseReplacement(std::uint64_t key, std::uint64_t id) override {
        Op(kUseReplacement, 16);
        Put(&key, 8);
        Put(&id, 8);
        End();
    }
    void UploadDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, const std::uint32_t* z) override {
        depths_.insert(DepthKey(zbp, width, height));
        const std::size_t bytes = std::size_t(width) * height * 4;
        Op(kUploadDepth, 12 + bytes);
        Put(&zbp, 4);
        Put(&width, 4);
        Put(&height, 4);
        Put(z, bytes);
        End();
    }
    void UploadTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, const std::uint32_t* pixels,
                      std::uint32_t width, std::uint32_t height) override {
        Made(fbp, fbw, psm, width, height);
        const std::size_t bytes = std::size_t(width) * height * 4;
        const std::uint32_t a[5] = {fbp, fbw, psm, width, height};
        Op(kUploadTarget, sizeof a + bytes);
        Put(a, sizeof a);
        Put(pixels, bytes);
        End();
    }
    void ReleaseTexture(std::uint64_t key) override {
        Op(kReleaseTexture, 8);
        Put(&key, 8);
        End();
    }
    void MemoryWrite(std::uint32_t begin, std::uint32_t end, const std::uint8_t* bytes) override {
        const std::size_t size = end > begin ? std::size_t(end - begin) * 256 : 0;
        Op(kMemoryWrite, 8 + size);
        Put(&begin, 4);
        Put(&end, 4);
        Put(bytes, size);
        End();
    }
    void MemoryPatch(const std::uint32_t* words, std::size_t count) override {
        const std::uint64_t n = count;
        Op(kMemoryPatch, 8 + count * 12);
        Put(&n, 8);
        Put(words, count * 12);
        End();
    }
    void TargetFromMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t width,
                          std::uint32_t height) override {
        Made(fbp, fbw, psm, width, height);
        const std::uint32_t a[5] = {fbp, fbw, psm, width, height};
        Op(kTargetFromMemory, sizeof a);
        Put(a, sizeof a);
        End();
    }
    void DepthFromMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                         std::uint32_t zpsm) override {
        depths_.insert(DepthKey(zbp, width, height));
        const std::uint32_t a[5] = {zbp, width, height, fbw, zpsm};
        Op(kDepthFromMemory, sizeof a);
        Put(a, sizeof a);
        End();
    }
    void TextureFromMemory(std::uint64_t key, const GsTextureDecode& decode) override {
        // A CLUT of the caller's goes along (the decode reads it later).
        const std::uint32_t with_clut = decode.clut ? 1 : 0;
        Op(kTextureFromMemory, 8 + sizeof decode + 4 + (with_clut ? 1024 : 0));
        Put(&key, 8);
        Put(&decode, sizeof decode);
        Put(&with_clut, 4);
        if (with_clut) Put(decode.clut, 1024);
        End();
    }
    void ClutFromMemory(const GsClutLoad& load) override {
        Op(kClutFromMemory, sizeof load);
        Put(&load, sizeof load);
        End();
    }
    bool CanShuffle() const override { return inner_->CanShuffle(); }
    bool CanShuffle16() const override { return inner_->CanShuffle16(); }
    bool CanShuffle16Depth() const override { return inner_->CanShuffle16Depth(); }
    void ChannelShuffle(const GsShuffle& shuffle) override {
        Op(kChannelShuffle, sizeof shuffle);
        Put(&shuffle, sizeof shuffle);
        End();
    }
    void ClutRows(const std::uint32_t* clut, std::uint32_t rows) override {
        Op(kClutRows, 4 + 1024);
        Put(&rows, 4);
        Put(clut, 1024);
        End();
    }
    bool ReadClut(std::uint32_t* entries) override {
        Drain(13);
        return inner_->ReadClut(entries);
    }
    bool CanPaletteInShader() const override { return inner_->CanPaletteInShader(); }
    bool DrawsInTwoPasses(const GsDrawState& s) const override { return inner_->DrawsInTwoPasses(s); }
    void ClutVersion(std::uint64_t version, const std::uint32_t* entries) override {
        Op(kClutVersion, 8 + 1024);
        Put(&version, 8);
        Put(entries, 1024);
        End();
    }
    void ReloadKeepsColour(bool keep) override {
        const std::uint32_t k = keep;
        Op(kReloadKeepsColour, 4);
        Put(&k, 4);
        End();
    }
    void TargetRowsFromMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t width,
                              std::uint32_t height, std::uint32_t first_row, std::uint32_t rows,
                              std::uint32_t first_col, std::uint32_t end_col) override {
        Made(fbp, fbw, psm, width, height);         // (made whole if it was not)
        const std::uint32_t a[9] = {fbp, fbw, psm, width, height, first_row, rows, first_col, end_col};
        Op(kTargetRowsFromMemory, sizeof a);
        Put(a, sizeof a);
        End();
    }
    bool CanConvert() const override { return inner_->CanConvert(); }
    void ConvertTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t width,
                       std::uint32_t height, std::uint32_t first_row, std::uint32_t rows,
                       std::uint32_t src_psm, std::uint32_t src_fbw) override {
        Made(fbp, fbw, psm, width, height);         // (made whole if it was not)
        const std::uint32_t a[9] = {fbp, fbw, psm, width, height, first_row, rows, src_psm, src_fbw};
        Op(kConvertTarget, sizeof a);
        Put(a, sizeof a);
        End();
    }
    void DepthRowsFromMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                             std::uint32_t zpsm, std::uint32_t first_row, std::uint32_t rows) override {
        depths_.insert(DepthKey(zbp, width, height));
        const std::uint32_t a[7] = {zbp, width, height, fbw, zpsm, first_row, rows};
        Op(kDepthRowsFromMemory, sizeof a);
        Put(a, sizeof a);
        End();
    }
    bool CanConvertDepth() const override { return inner_->CanConvertDepth(); }
    bool CanPointwiseDepth() const override { return inner_->CanPointwiseDepth(); }
    void PointwiseDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t first_row,
                        std::uint32_t rows, std::uint32_t ops, std::uint32_t cs) override {
        const std::uint32_t a[7] = {zbp, width, height, first_row, rows, ops, cs};
        Op(kPointwiseDepth, sizeof a);
        Put(a, sizeof a);
        End();
    }
    void ConvertDepthToTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t width,
                              std::uint32_t height, std::uint32_t first_row, std::uint32_t rows, std::uint32_t zpsm,
                              std::uint32_t z_width, std::uint32_t z_height, std::uint32_t z_fbw) override {
        Made(fbp, fbw, psm, width, height);         // (made whole if it was not)
        const std::uint32_t a[11] = {fbp, fbw, psm, width, height, first_row, rows, zpsm, z_width, z_height, z_fbw};
        Op(kConvertDepthToTarget, sizeof a);
        Put(a, sizeof a);
        End();
    }
    void ConvertTargetToDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                              std::uint32_t zpsm, std::uint32_t first_row, std::uint32_t rows,
                              std::uint32_t src_psm, std::uint32_t src_fbw) override {
        depths_.insert(DepthKey(zbp, width, height));
        const std::uint32_t a[9] = {zbp, width, height, fbw, zpsm, first_row, rows, src_psm, src_fbw};
        Op(kConvertTargetToDepth, sizeof a);
        Put(a, sizeof a);
        End();
    }

    // ---- answered: the queue first

    GsScale Scale() const override { return scale_; }
    bool ScaleFits(GsScale scale, std::uint32_t w, std::uint32_t h) const override {
        return inner_->ScaleFits(scale, w, h);      // the device's limits: fixed, no queue to wait for
    }
    bool TakeScaleFailure() override { return inner_->TakeScaleFailure(); }     // (an atomic flag)
    void SetScale(GsScale scale) override {
        Drain(0);
        inner_->SetScale(scale);
        if (inner_->Scale() != scale_) {            // every image dropped
            targets_.clear();
            depths_.clear();
            last_target_ = last_depth_ = ~std::uint64_t(0);
        }
        scale_ = inner_->Scale();
    }
    bool UploadReplacement(std::uint64_t id, std::uint32_t format, std::uint32_t width, std::uint32_t height,
                           std::uint32_t levels, const std::uint8_t* data, std::size_t bytes) override {
        Drain(1);
        return inner_->UploadReplacement(id, format, width, height, levels, data, bytes);
    }
    bool HasReplacement(std::uint64_t id) const override {
        Drain(2);
        return inner_->HasReplacement(id);
    }
    bool BlockCompression() const override {
        Drain(3);
        return inner_->BlockCompression();
    }
    bool HasTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm) const override {
        Drain(4);
        return inner_->HasTarget(fbp, fbw, psm);
    }
    void MemoryRead(std::uint32_t begin, std::uint32_t end, std::uint8_t* bytes) override {
        Drain(5);
        inner_->MemoryRead(begin, end, bytes);
    }
    bool ReadDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height,
                   std::vector<std::uint32_t>* z) override {
        Drain(8);
        return inner_->ReadDepth(zbp, width, height, z);
    }
    bool ReadTexture(std::uint64_t key, std::vector<std::uint32_t>* pixels, std::uint32_t* width,
                     std::uint32_t* height) override {
        Drain(9);
        return inner_->ReadTexture(key, pixels, width, height);
    }
    bool DisplayTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint64_t* image, int* layout,
                       std::uint32_t* width, std::uint32_t* height) override {
        Drain(10);
        return inner_->DisplayTarget(fbp, fbw, psm, image, layout, width, height);
    }
    void DisplayTargetThen(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm,
                           std::function<void(bool, std::uint64_t, int, std::uint32_t, std::uint32_t)> then) override {
        // The call itself in the queue (its function by pointer, freed where it is played), handed over now: the
        // frame's end, as Kick.
        DisplayThen* call = new DisplayThen(std::move(then));
        const std::uint32_t args[3] = {fbp, fbw, psm};
        Op(kDisplayThen, sizeof args + sizeof call);
        Put(args, sizeof args);
        Put(&call, sizeof call);
        End();
        Submit();
    }
    bool ReadTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::vector<std::uint32_t>* pixels,
                    std::uint32_t* width, std::uint32_t* height) override {
        Drain(11);
        return inner_->ReadTarget(fbp, fbw, psm, pixels, width, height);
    }
    bool ReadTargetFull(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::vector<std::uint32_t>* pixels,
                        std::uint32_t* width, std::uint32_t* height) override {
        Drain(12);
        return inner_->ReadTargetFull(fbp, fbw, psm, pixels, width, height);
    }

private:
    enum : std::uint32_t {
        kDraw, kDrawSame, kFlush, kKick, kUploadTexture, kUseReplacement, kUploadDepth, kUploadTarget,
        kReleaseTexture, kMemoryWrite, kMemoryPatch, kTargetFromMemory, kDepthFromMemory, kTextureFromMemory,
        kClutFromMemory, kClutRows, kReloadKeepsColour, kTargetRowsFromMemory, kDepthRowsFromMemory,
        kTargetToMemory, kDepthToMemory, kChannelShuffle, kClutVersion, kDisplayThen, kConvertTarget,
        kConvertDepthToTarget, kConvertTargetToDepth, kPointwiseDepth,
        kDrawRun,       // kDrawSame, of a primitive run (PS2HOST_GPU_RUN_STATS only)
        kDrawMany,      // DrawTrianglesRun: the last state, several primitives
    };
    /* PS2HOST_GPU_RUN_STATS=1 (the maintainer 2026-12-02: GS primitive grouping only once its gain is shown): the
       renderer's thread's time in the draws a primitive run would have joined to the draw before them - a run's
       second and later primitives (the bridge's `run`), right after a draw in the queue - against all its work, a
       line every 60 frames. Their whole time is the most grouping could save (each primitive's vertices stay). */
    static bool RunStats() {
        static const bool on = [] {
            const char* e = std::getenv("PS2HOST_GPU_RUN_STATS");
            return e && *e && *e != '0';
        }();
        return on;
    }
    using DisplayThen = std::function<void(bool, std::uint64_t, int, std::uint32_t, std::uint32_t)>;
    // The images the queue has made by its end, as VulkanGsRenderer makes
    // them: a target by (FBP, FBW, PSM) at the size first asked for, a depth
    // buffer by (ZBP, width, height); all dropped by a new scale.
    static constexpr std::uint32_t kDepthRows = 512;    // (gs_renderer.cpp's)
    struct Size { std::uint32_t w, h; };
    static std::uint64_t TargetKey(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm) {
        return std::uint64_t(fbp) << 32 | std::uint64_t(fbw) << 16 | psm;
    }
    static std::uint64_t DepthKey(std::uint32_t zbp, std::uint32_t width, std::uint32_t height) {
        return std::uint64_t(zbp) << 32 | std::uint64_t(width) << 16 | height;
    }
    Size Made(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t width, std::uint32_t height) {
        return targets_.emplace(TargetKey(fbp, fbw, psm), Size{width, height}).first->second;
    }
    // What a chunk holds before it goes to the renderer's thread: a few
    // hundred primitives, so that each hand-over (a lock, a wake) is shared.
    static constexpr std::size_t kChunk = 64 * 1024;
    // Chunks queued at most. PS2HOST_GPU_QUEUE_AHEAD=<n> (a test, P 2026-12-06): God of War II at 1080/120 waited
    // here ~1.8 ms of the GS thread's ~9 ms a picture (queue full, in bursts: the renderer's thread ~45 % busy on
    // average) - a deeper queue to take the bursts, nothing else changed (the same chunks, the same order).
    static inline const std::size_t kAhead = [] {
        const char* e = std::getenv("PS2HOST_GPU_QUEUE_AHEAD");
        const long n = e && *e ? std::strtol(e, nullptr, 10) : 0;
        return n >= 4 && n <= 4096 ? std::size_t(n) : std::size_t(32);
    }();

    // A record: its operation and its payload's size, then the payload.
    // An open run's head completed: its size and count (RunBegin).
    void CloseRun() const {
        if (run_at_ == kNoRun) return;
        std::uint8_t* head = const_cast<std::uint8_t*>(open_.data()) + run_at_;
        const std::uint32_t size = std::uint32_t(open_.size() - run_at_ - 2 * sizeof(std::uint32_t));
        std::memcpy(head + sizeof(std::uint32_t), &size, sizeof size);
        std::memcpy(head + 2 * sizeof(std::uint32_t), &run_n_, sizeof run_n_);
        run_at_ = kNoRun;
    }
    void Op(std::uint32_t op, std::size_t size) {
        CloseRun();
        const std::uint32_t head[2] = {op, std::uint32_t(size)};
        Put(head, sizeof head);
    }
    void Put(const void* data, std::size_t size) {
        if (!size) return;
        std::memcpy(open_.Grow(size), data, size);
    }
    void End() {
        if (open_.size() >= kChunk) Submit();
    }
    // The open chunk to the renderer's thread.
    void Submit() const {
        CloseRun();
        if (open_.empty()) return;
        {
            std::unique_lock<std::mutex> hold(lock_);
            // No further ahead than this: the caller waits for the renderer
            // rather than queue a frame after another without end.
            if (full_.size() >= kAhead) {
                ++drains_[kWhys - 1];
                const auto from = std::chrono::steady_clock::now();
                drained_.wait(hold, [this] { return full_.size() < kAhead; });
                waited_ns_[kWhys - 1] += std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - from).count());
            }
            full_.push_back(std::move(open_));
            // PS2HOST_GPU_QUEUE_FIFO=1 (a test, P 2026-12-02): the chunk played longest ago, not the last one -
            // its lines likelier out of the renderer's core's caches, so the caller's writes there need not take
            // them back from it (God of War II's GS thread: ~65-90 ns a primitive in the fast path's body,
            // most of it copying vertices into the chunk).
            static const bool fifo = [] {
                const char* e = std::getenv("PS2HOST_GPU_QUEUE_FIFO");
                return e && *e && *e != '0';
            }();
            if (!spare_.empty() && fifo) {
                open_ = std::move(spare_.front());
                spare_.pop_front();
            } else if (!spare_.empty()) {
                open_ = std::move(spare_.back());
                spare_.pop_back();
            } else {
                open_ = Bytes();
            }
        }
        open_.clear();
        if (open_.capacity() < kChunk) open_.reserve(kChunk + 4096);
        wake_.notify_one();
    }
    // Everything handed over, made: the renderer's thread idle after it.
    void Drain(int why = kWhys - 1) const {
        ++drains_[why];
        Submit();
        const auto from = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> hold(lock_);
        drained_.wait(hold, [this] { return full_.empty() && !busy_; });
        waited_ns_[why] += std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - from).count());
    }

    void Run() {
        std::unique_lock<std::mutex> hold(lock_);
        for (;;) {
            wake_.wait(hold, [this] { return stop_ || !full_.empty(); });
            if (full_.empty()) return;
            Bytes chunk = std::move(full_.front());
            full_.pop_front();
            busy_ = true;
            hold.unlock();
            const auto from = std::chrono::steady_clock::now();
            Play(chunk);
            const std::uint64_t played = std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - from).count());
            played_ns_.fetch_add(played, std::memory_order_relaxed);
            g_renderer_busy_ns.fetch_add(played, std::memory_order_relaxed);
            chunk.clear();
            hold.lock();
            spare_.push_back(std::move(chunk));
            if (full_.empty()) busy_ = false;
            drained_.notify_all();      // (Drain, and a caller held back by kAhead)
        }
    }

    template <typename T>
    static T Take(const std::uint8_t*& at) {
        T value;
        std::memcpy(&value, at, sizeof value);
        at += sizeof value;
        return value;
    }

    void Play(const Bytes& chunk) {
        const std::uint8_t* at = chunk.data();
        const std::uint8_t* const end = at + chunk.size();
        GsRenderer& r = *inner_;
        // PS2HOST_GPU_SLOW_OPS: an op that took longer than 50 ms said (which, how long) - the boss fight's
        // occasional half-second stall (2026-11-22).
        // (Its own switch, PS2HOST_GPU_SLOW_OPS: two clock reads an op cost the renderer a third of its time on the
        // Odin 2, whose clock_gettime is ~1.5 us - the thread log must not measure itself, 2026-11-22.)
        static const bool slow_log = std::getenv("PS2HOST_GPU_SLOW_OPS") != nullptr;
        while (at < end) {
            const std::uint32_t op = Take<std::uint32_t>(at);
            const std::uint32_t size = Take<std::uint32_t>(at);
            const std::uint8_t* const next = at + size;
            const auto op_from = slow_log ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            struct SlowOp {
                bool on;
                std::uint32_t op;
                std::chrono::steady_clock::time_point from;
                ~SlowOp() {
                    if (!on) return;
                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
                    if (ms > 50.0) std::fprintf(stderr, "[gpu thread] op %u took %.1f ms\n", unsigned(op), ms);
                }
            } slow_op{slow_log, op, op_from};
            // (PS2HOST_GPU_RUN_STATS: a run's draw right after a draw, timed - the ones grouping would join.)
            const bool after_draw = prev_op_ == kDraw || prev_op_ == kDrawSame || prev_op_ == kDrawRun;
            // A draw of played_ right after another (played_ changes only at kDraw): DrawTrianglesSame - the replay's
            // and the bridge's fast path's primitives come one kDrawSame record each, not as kDrawMany.
            const bool same_ok = after_draw || prev_op_ == kDrawMany;
            prev_op_ = op;
            if (op == kDrawRun && after_draw) {
                const std::uint32_t n = Take<std::uint32_t>(at);
                const auto from = std::chrono::steady_clock::now();
                if (reinterpret_cast<std::uintptr_t>(at) % alignof(GsVertex) == 0) {
                    r.DrawTriangles(played_, reinterpret_cast<const GsVertex*>(at), n);
                } else {
                    vertices_.resize(n);
                    std::memcpy(vertices_.data(), at, n * sizeof(GsVertex));
                    r.DrawTriangles(played_, vertices_.data(), n);
                }
                run_ns_.fetch_add(std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now() - from).count()),
                                  std::memory_order_relaxed);
                run_draws_.fetch_add(1, std::memory_order_relaxed);
                run_vertices_.fetch_add(n, std::memory_order_relaxed);
                at = next;
                continue;
            }
            switch (op) {
                case kDraw:
                case kDrawSame:
                case kDrawRun: {
                    if (op == kDrawRun) run_not_after_draw_.fetch_add(1, std::memory_order_relaxed);
                    if (op == kDraw) std::memcpy(&played_, at, sizeof played_), at += sizeof played_;
                    const std::uint32_t n = Take<std::uint32_t>(at);
                    // Read where they lie in the chunk when aligned (every op's size is whole words: always) -
                    // a copy of every vertex was a tenth of this thread (ZOE's boss fight, 2026-11-22).
                    const bool same = op != kDraw && same_ok;
                    const GsVertex* vertices = reinterpret_cast<const GsVertex*>(at);
                    if (reinterpret_cast<std::uintptr_t>(at) % alignof(GsVertex) != 0) {
                        vertices_.resize(n);
                        std::memcpy(vertices_.data(), at, n * sizeof(GsVertex));
                        vertices = vertices_.data();
                    }
                    if (same) r.DrawTrianglesSame(played_, vertices, n);
                    else r.DrawTriangles(played_, vertices, n);
                    break;
                }
                case kDrawMany: {
                    // (RunBegin's record: the primitives' number, then each one's count and vertices.)
                    const std::uint32_t n = Take<std::uint32_t>(at);
                    // Its primitives all of played_'s state, nothing else between: after the first drawn, each as
                    // DrawTrianglesSame (the renderer skips comparing the state - 239k of God of War II's 241k
                    // primitives a lightning frame, P's PS2HOST_GPU_COUNT on 53a035b).
                    bool drawn = same_ok;               // (right after another draw: its first too)
                    const auto draw = [&](const GsVertex* vertices, std::size_t made) {
                        if (drawn) r.DrawTrianglesSame(played_, vertices, made);
                        else r.DrawTriangles(played_, vertices, made), drawn = true;
                    };
                    for (std::uint32_t i = 0; i < n; ++i) {
                        const std::uint32_t count = Take<std::uint32_t>(at);
                        if (count == kRawEntry) {           // (RunAddRaw's: raw primitives, made here)
                            const std::uint32_t stride = Take<std::uint32_t>(at);
                            const std::uint32_t primitives = Take<std::uint32_t>(at);
                            const std::uint32_t tail = Take<std::uint32_t>(at);
                            const RawConvert convert = Take<RawConvert>(at);
                            const RawParams params = Take<RawParams>(at);
                            GsVertex v[6];
                            for (std::uint32_t k = 0; k < primitives; ++k, at += stride)
                                if (const std::size_t made = convert(at, params, v)) draw(v, made);
                            const std::size_t bytes = std::size_t(stride) * primitives + tail;
                            at += tail + (bytes % 4 ? 4 - bytes % 4 : 0);
                            continue;
                        }
                        if (reinterpret_cast<std::uintptr_t>(at) % alignof(GsVertex) == 0) {
                            draw(reinterpret_cast<const GsVertex*>(at), count);
                        } else {
                            vertices_.resize(count);
                            std::memcpy(vertices_.data(), at, count * sizeof(GsVertex));
                            draw(vertices_.data(), count);
                        }
                        at += count * sizeof(GsVertex);
                    }
                    break;
                }
                case kFlush: r.Flush(); break;
                case kKick: r.Kick(); break;
                case kDisplayThen: {
                    const auto display_from = std::chrono::steady_clock::now();   // (a picture's: a clock read a frame)
                    struct DisplayTimed {
                        std::chrono::steady_clock::time_point from;
                        std::atomic<std::uint64_t>* sum;
                        ~DisplayTimed() {
                            sum->fetch_add(std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               std::chrono::steady_clock::now() - from).count()), std::memory_order_relaxed);
                        }
                    } display_timed{display_from, &display_ns_};
                    const auto fbp = Take<std::uint32_t>(at), fbw = Take<std::uint32_t>(at), psm = Take<std::uint32_t>(at);
                    std::unique_ptr<DisplayThen> then(Take<DisplayThen*>(at));
                    std::uint64_t image = 0;
                    int layout = 0;
                    std::uint32_t w = 0, h = 0;
                    const bool ok = r.DisplayTarget(fbp, fbw, psm, &image, &layout, &w, &h);
                    (*then)(ok, image, layout, w, h);
                    break;
                }
                case kUploadTexture: {
                    const auto key = Take<std::uint64_t>(at);
                    const auto w = Take<std::uint32_t>(at), h = Take<std::uint32_t>(at);
                    words_.resize(std::size_t(w) * h);
                    std::memcpy(words_.data(), at, words_.size() * 4);
                    r.UploadTexture(key, words_.data(), w, h);
                    break;
                }
                case kUseReplacement: {
                    const auto key = Take<std::uint64_t>(at);
                    r.UseReplacement(key, Take<std::uint64_t>(at));
                    break;
                }
                case kUploadDepth: {
                    const auto zbp = Take<std::uint32_t>(at), w = Take<std::uint32_t>(at), h = Take<std::uint32_t>(at);
                    words_.resize(std::size_t(w) * h);
                    std::memcpy(words_.data(), at, words_.size() * 4);
                    r.UploadDepth(zbp, w, h, words_.data());
                    break;
                }
                case kUploadTarget: {
                    std::uint32_t a[5];
                    std::memcpy(a, at, sizeof a);
                    at += sizeof a;
                    words_.resize(std::size_t(a[3]) * a[4]);
                    std::memcpy(words_.data(), at, words_.size() * 4);
                    r.UploadTarget(a[0], a[1], a[2], words_.data(), a[3], a[4]);
                    break;
                }
                case kReleaseTexture: r.ReleaseTexture(Take<std::uint64_t>(at)); break;
                case kMemoryWrite: {
                    const auto b = Take<std::uint32_t>(at), e = Take<std::uint32_t>(at);
                    r.MemoryWrite(b, e, at);
                    break;
                }
                case kMemoryPatch: {
                    const auto n = Take<std::uint64_t>(at);
                    words_.resize(std::size_t(n) * 3);
                    std::memcpy(words_.data(), at, words_.size() * 4);
                    r.MemoryPatch(words_.data(), std::size_t(n));
                    break;
                }
                case kTargetFromMemory: {
                    std::uint32_t a[5];
                    std::memcpy(a, at, sizeof a);
                    r.TargetFromMemory(a[0], a[1], a[2], a[3], a[4]);
                    break;
                }
                case kDepthFromMemory: {
                    std::uint32_t a[5];
                    std::memcpy(a, at, sizeof a);
                    r.DepthFromMemory(a[0], a[1], a[2], a[3], a[4]);
                    break;
                }
                case kTextureFromMemory: {
                    const auto key = Take<std::uint64_t>(at);
                    GsTextureDecode d = Take<GsTextureDecode>(at);
                    const auto with_clut = Take<std::uint32_t>(at);
                    if (with_clut) {
                        std::memcpy(clut_, at, sizeof clut_);
                        d.clut = clut_;
                    }
                    r.TextureFromMemory(key, d);
                    break;
                }
                case kClutFromMemory: r.ClutFromMemory(Take<GsClutLoad>(at)); break;
                case kChannelShuffle: r.ChannelShuffle(Take<GsShuffle>(at)); break;
                case kClutRows: {
                    const auto rows = Take<std::uint32_t>(at);
                    std::memcpy(clut_, at, sizeof clut_);
                    r.ClutRows(clut_, rows);
                    break;
                }
                case kClutVersion: {
                    const auto version = Take<std::uint64_t>(at);
                    std::memcpy(clut_, at, sizeof clut_);
                    r.ClutVersion(version, clut_);
                    break;
                }
                case kReloadKeepsColour: r.ReloadKeepsColour(Take<std::uint32_t>(at) != 0); break;
                case kTargetRowsFromMemory: {
                    std::uint32_t a[9];
                    std::memcpy(a, at, sizeof a);
                    r.TargetRowsFromMemory(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8]);
                    break;
                }
                case kDepthRowsFromMemory: {
                    std::uint32_t a[7];
                    std::memcpy(a, at, sizeof a);
                    r.DepthRowsFromMemory(a[0], a[1], a[2], a[3], a[4], a[5], a[6]);
                    break;
                }
                case kConvertTarget: {
                    std::uint32_t a[9];
                    std::memcpy(a, at, sizeof a);
                    r.ConvertTarget(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8]);
                    break;
                }
                case kConvertDepthToTarget: {
                    std::uint32_t a[11];
                    std::memcpy(a, at, sizeof a);
                    r.ConvertDepthToTarget(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10]);
                    break;
                }
                case kConvertTargetToDepth: {
                    std::uint32_t a[9];
                    std::memcpy(a, at, sizeof a);
                    r.ConvertTargetToDepth(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8]);
                    break;
                }
                case kPointwiseDepth: {
                    std::uint32_t a[7];
                    std::memcpy(a, at, sizeof a);
                    r.PointwiseDepth(a[0], a[1], a[2], a[3], a[4], a[5], a[6]);
                    break;
                }
                case kTargetToMemory: {
                    std::uint32_t a[8];
                    std::memcpy(a, at, sizeof a);
                    if (r.TargetToMemory(a[0], a[1], a[2], a[3], a[4], a[5], a[7]) != (a[6] != 0)) ++wrong_;
                    break;
                }
                case kDepthToMemory: {
                    std::uint32_t a[10];
                    std::memcpy(a, at, sizeof a);
                    if (r.DepthToMemory(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[9]) != (a[8] != 0)) ++wrong_;
                    break;
                }
                default: break;
            }
            at = next;
        }
    }

    std::unique_ptr<GsRenderer> inner_;
    GsScale scale_;
    std::unordered_map<std::uint64_t, Size> targets_;
    std::unordered_set<std::uint64_t> depths_;
    std::uint64_t last_target_ = ~std::uint64_t(0), last_depth_ = ~std::uint64_t(0);
    Size last_made_{};
    std::atomic<unsigned> wrong_{0};
    // PS2HOST_GPU_THREAD_LOG: the waits for the queue, by what waited.
    static constexpr int kWhys = 15;
    static constexpr const char* kWhyNames[kWhys] = {
        "SetScale", "UploadReplacement", "HasReplacement", "BlockCompression", "HasTarget", "MemoryRead",
        "TargetToMemory", "DepthToMemory", "ReadDepth", "ReadTexture", "DisplayTarget", "ReadTarget",
        "ReadTargetFull", "ReadClut", "queue full"};
    mutable unsigned drains_[kWhys] = {};
    mutable std::uint64_t waited_ns_[kWhys] = {};       // the caller's time in those waits
    std::atomic<std::uint64_t> played_ns_{0};
    // PS2HOST_GPU_RUN_STATS (RunStats): the renderer's thread's - the run draws it timed, their count and vertices;
    // run draws not right after a draw (not joinable: counted, not timed); the op before (Play's, across chunks);
    // and the caller's view of played_ns_ at the last line.
    std::atomic<std::uint64_t> run_ns_{0}, run_draws_{0}, run_vertices_{0}, run_not_after_draw_{0};
    std::uint32_t prev_op_ = ~0u;
    // An open kDrawMany record (RunBegin): where its head is in open_, its primitives so far.
    static constexpr std::size_t kNoRun = ~std::size_t(0);
    static constexpr std::uint32_t kRawEntry = ~std::uint32_t(0);     // a kDrawMany entry of raw primitives (RunAddRaw)
    mutable std::size_t run_at_ = kNoRun;
    mutable std::uint32_t run_n_ = 0;
    std::uint64_t run_played_seen_ = 0, run_kicks_ = 0;
    std::atomic<std::uint64_t> display_ns_{0};          // of it in kDisplayThen (the picture handed to the window)           // the renderer's thread in Play
    unsigned kicks_ = 0;
    // The caller's side.
    mutable Bytes open_;
    GsDrawState last_;
    bool has_last_ = false;
    // Between the two.
    mutable std::mutex lock_;
    mutable std::condition_variable wake_, drained_;
    mutable std::deque<Bytes> full_;
    mutable std::deque<Bytes> spare_;
    mutable bool busy_ = false;
    bool stop_ = false;
    // The renderer's thread.
    GsDrawState played_;
    std::vector<GsVertex> vertices_;
    std::vector<std::uint32_t> words_;
    std::uint32_t clut_[256] = {};
    std::thread thread_;
};

}  // namespace

std::unique_ptr<GsRenderer> MakeThreadedGsRenderer(std::unique_ptr<GsRenderer> inner) {
    if (!inner) return inner;
    return std::make_unique<ThreadedGsRenderer>(std::move(inner));
}

}  // namespace ps2gpu
