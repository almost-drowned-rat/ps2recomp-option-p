/*
 * The GS on a thread of its own (run.h: StartGsThread).
 *
 * On the console the GS draws while the EE and VU1 go on; to the EE it is a
 * sink - the host answers CSR reads itself, and nothing the GS does comes back
 * before the frame is shown. So the host's GS model (and the GPU bridge behind
 * it) can take its packets on another thread: the EE side writes each call -
 * a quadword, a run of words, a privileged register - into a ring, in order,
 * and the GS thread makes the same calls in the same order. Nothing reads the
 * GS's state but at the end of a frame (the picture, the GPU's frame, the
 * dumps) and of the run, and there SyncGs waits for the ring to empty: the GS
 * sees the same calls as without the thread, and a scripted run draws the
 * same pictures.
 *
 * One producer (the EE thread, which runs the DMA, VIF and VU1 that feed the
 * GS) and one consumer. An exception on the GS thread is handed to the EE
 * thread at its next call here.
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include "ps2host/gs.h"
#include "ps2host/timeline.h"
#include "ps2host/profile.h"
#include "ps2host/run.h"
#include "ps2host/vif1_split.h"
#include "ps2rt/fp_mode.h"          // (ps2rt::Ticks: Gs::stats)

namespace ps2host {

std::uint64_t SteadyNowNs();

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

// Words (16 MB). PS2HOST_GS_RING_KB=<power of two, 1024-16384> (a test, P 2026-12-06): a smaller ring, its lines
// likelier still in the L3 cache when the copy into it (GsWords' memmove, ~5.5 % of God of War II's stage 2) and
// the GS thread's reading come round to them. kRingMask: the index (a power of two).
const u32 kRing = [] {
    const char* e = std::getenv("PS2HOST_GS_RING_KB");
    const unsigned long kb = e && *e ? std::strtoul(e, nullptr, 10) : 0;
    if (kb >= 256 && kb <= 16384 && (kb & (kb - 1)) == 0) return u32(kb * 256);
    // 1 MB by default since 2026-12-06 (was 16): P1's fixed-work gate, God of War II to 8400 - stage 2 -2.5 % busy
    // (512 KB the same, 256 KB worse, the stage-2 ring's size no matter); real time at 1080/120 114.4 -> 117.8
    // pictures a second, at the 120 cap in 5 of 9 seconds, the GS thread 59-81 % busy against 79-101 %.
    return 1u << 18;
}();
const u32 kRingMask = kRing - 1;
// What wakes the GS thread at once: this much waiting (256 KB), or a frame's
// end, a privileged register, the producer waiting for it. Less waits for
// its next look (kLookMs): woken for every few packets, it slept and woke
// 10,000-13,000 times a second - 30% of a core in waits through gameplay.
// 65536 words since 2026-12-05 (was 4096): God of War II at 1080p/120, its GS thread idle ~40 %, woke for every
// 16 KB - the wakes 2.6 % of VIF1's stage 2 (the wall), and 81.6 against 76.2 pictures a second with 65536 (P1's
// interleaved legs on 20ddbef; 16384: 78.9).
// PS2HOST_GS_WAKE_WORDS: another threshold.
const u32 kWakeWords = [] {
    const char* e = std::getenv("PS2HOST_GS_WAKE_WORDS");
    const u32 words = e ? u32(std::strtoul(e, nullptr, 10)) : 65536u;
    return std::min(words, kRing / 4);      // (a small ring: woken before it is full)
}();
constexpr int kLookMs = 1;
const u32 kMaxRun = kRing / 8;              // the longest run of words one entry carries
enum : u32 { kQword = 1, kWord = 2, kWords = 3, kPrivileged = 4, kWrap = 5, kFrame = 6 };

std::atomic<u64> g_gs_busy_us{0};       // the GS thread at work, not waiting for more (--frame-times)
// ...of it in the frame handler (the GPU bridge's frame end: its picture presented, paced - waits counted as work;
// PS2HOST_GS_STATS, 2026-12-03).
std::atomic<u64> g_gs_frame_us{0};
std::atomic<u64> g_gs_ee_wait_ns{0};    // the EE's waits for the GS thread to catch up (Sync, a full ring), ns
std::atomic<u64> g_gs_vif1_wait_ns{0};  // VIF1's (stage 2's) the same

// GsFrame's work, on the GS thread at the frame's place in the stream.
std::function<void(u64)> g_frame_handler;

// Early GS events (SetGsEarlyEvents): SIGNAL / FINISH / LABEL raised as the producer (VIF1's worker) hands
// their A+D write to the GS thread's ring - in stream order, everything before them already queued - not when
// the GS thread reaches them. As PCSX2's MTVU (Gif_HandlerAD_MTVU: raised on the VU thread as the XGKICK passes
// the write; MTGS's drawing never waited for). God of War II kicks a picture and sleeps until its handler sees
// FINISH: the worker sat empty ~1.3 ms a wait while the GS thread finished the picture's tail (P1 timeline
// 2026-12-04). A light GIF-tag walk per path: only PACKED tags with an A+D descriptor are looked into.
std::function<void(u32, u64)> g_early_event;

struct ScanPath {
    u32 pending[4];
    u32 pending_count = 0;
    u32 loops = 0, format = 0, nregs = 0, reg = 0;
    u64 tag_high = 0;
    bool ad = false;                    // the tag's descriptors hold an A+D (0xE)
};
ScanPath g_scan[4];

void ScanQword(int path, u64 low, u64 high) {
    ScanPath& p = g_scan[path & 3];
    if (!p.loops) {
        p.loops = u32(low & 0x7FFF);
        p.format = u32(low >> 58) & 3;
        p.nregs = u32(low >> 60) & 15;
        if (!p.nregs) p.nregs = 16;
        p.reg = 0;
        p.tag_high = high;
        p.ad = false;
        if (p.format == 0)
            for (u32 r = 0; r < p.nregs; ++r)
                if ((u32(high >> (4 * r)) & 15) == 0xE) p.ad = true;
        return;
    }
    if (p.format == 0) {
        if (p.ad && (u32(p.tag_high >> (4 * p.reg)) & 15) == 0xE) {
            const u32 address = u32(high & 0xFF);
            if (address >= 0x60 && address <= 0x62) g_early_event(address, low);
        }
        if (++p.reg == p.nregs) { p.reg = 0; --p.loops; }
    } else if (p.format == 1) {
        for (int half = 0; half < 2 && p.loops; ++half)
            if (++p.reg == p.nregs) { p.reg = 0; --p.loops; }
    } else {
        --p.loops;
    }
}

void ScanWords(int path, const u32* words, u32 count) {
    ScanPath& p = g_scan[path & 3];
    for (u32 i = 0; i < count;) {
        if (p.pending_count == 0 && count - i >= 4) {
            // Whole loops skipped at once: IMAGE, and PACKED / REGLIST without an A+D.
            if (p.loops && (p.format >= 2 || (p.format == 0 && !p.ad))) {
                const u32 per_loop = p.format >= 2 ? 1 : p.nregs;
                const u32 left = p.format >= 2 ? p.loops : (p.loops - 1) * p.nregs + (p.nregs - p.reg);
                const u32 qwords = std::min(left, (count - i) / 4);
                u32 done = qwords;
                if (p.format >= 2) {
                    p.loops -= done;
                } else {
                    const u32 to_loop_end = p.nregs - p.reg;
                    if (done < to_loop_end) {
                        p.reg += done;
                    } else {
                        done -= to_loop_end;
                        --p.loops;
                        p.loops -= done / per_loop;
                        p.reg = done % per_loop;
                    }
                }
                i += 4 * qwords;
                continue;
            }
            // PACKED with an A+D among the descriptors: qword by qword to the tag's end, only an A+D slot's address
            // looked at - not ScanQword's two 64-bit halves made up and its format tested each time (ScanWords +
            // ScanQword ~3 % of God of War II's stage 2, P1's sample on 7996c63, P 2026-12-06).
            // PS2HOST_GS_SCAN_LOOP=0: through ScanQword, as before (the fixed-work gate's A/B in one exe).
            static const bool scan_loop = [] {
                const char* e = std::getenv("PS2HOST_GS_SCAN_LOOP");
                return !(e && *e == '0');
            }();
            if (scan_loop && p.loops && p.format == 0) {
                while (p.loops && count - i >= 4) {
                    if ((u32(p.tag_high >> (4 * p.reg)) & 15) == 0xE) {
                        const u32 address = words[i + 2] & 0xFF;
                        if (address >= 0x60 && address <= 0x62)
                            g_early_event(address, u64(words[i]) | u64(words[i + 1]) << 32);
                    }
                    if (++p.reg == p.nregs) { p.reg = 0; --p.loops; }
                    i += 4;
                }
                continue;
            }
            ScanQword(path, u64(words[i]) | u64(words[i + 1]) << 32, u64(words[i + 2]) | u64(words[i + 3]) << 32);
            i += 4;
            continue;
        }
        p.pending[p.pending_count++] = words[i++];
        if (p.pending_count == 4) {
            p.pending_count = 0;
            ScanQword(path, u64(p.pending[0]) | u64(p.pending[1]) << 32, u64(p.pending[2]) | u64(p.pending[3]) << 32);
        }
    }
}

// When the EE ended each of the last frames (GsFrame), by frame number.
std::atomic<u64> g_frame_ended[256];

// PS2HOST_HITCH: each frame's way to the screen - when the EE ended it (and
// its idle time and VIF1's worker's busy time then), when the worker passed
// it on, when the GS thread took and finished it - and a frame that came a
// period late, or took long on its way, told.
struct FrameWay { std::atomic<u64> ee{0}, worker{0}, idle{0}, worker_us{0}; };
FrameWay g_way[256];
const bool g_hitch = std::getenv("PS2HOST_HITCH") != nullptr;
// PS2HOST_HITCH=all: every frame's line, not only the late ones - where in a frame each stage ends, for a frame
// rate held at 2.5 blanks a picture with no thread full (God of War II at 120 Hz, 2026-11-27).
const bool g_hitch_all = [] {
    const char* e = std::getenv("PS2HOST_HITCH");
    return e && std::strcmp(e, "all") == 0;
}();

void HitchFrame(u64 frame, u64 took, u64 done) {
    static u64 last_blank = 0, last_busy = 0;
    const u64 blank = g_frame_ended[frame & 255].load(std::memory_order_relaxed);
    const u64 busy = g_gs_busy_us.load(std::memory_order_relaxed);
    const u64 gap = blank && last_blank && blank > last_blank ? blank - last_blank : 0;
    const auto ms = [&](u64 t) { return t && blank ? (double(t) - double(blank)) / 1e6 : -1.0; };
    const FrameWay& w = g_way[frame & 255];
    const FrameWay& before = g_way[(frame - 1) & 255];
    const u64 idle = w.idle.load(std::memory_order_relaxed), idle_before = before.idle.load(std::memory_order_relaxed);
    const u64 vu = w.worker_us.load(std::memory_order_relaxed), vu_before = before.worker_us.load(std::memory_order_relaxed);
    const u64 ee = w.ee.load(std::memory_order_relaxed), ee_before = before.ee.load(std::memory_order_relaxed);
    // Not under the virtual clock (a run's part before --real-time-from): its times against the real clock's are
    // no hitches (P1, 2026-11-27: 6,500 lines of "EE -109572664.9 ms" before the real-time part).
    if (VirtualClock()) {
        last_blank = blank;
        last_busy = busy;
        return;
    }
    if (g_hitch_all || ms(done) > 22.0 || gap > 20'000'000)
        std::fprintf(stderr, "[hitch] frame %llu: blank %+.1f ms after the last; EE %.1f, VIF1 %.1f, GS took %.1f done %.1f ms after it; GS busy %.1f ms; EE frame %.1f ms, idle %.1f, VIF1 worker busy %.1f\n",
                     (unsigned long long)frame, last_blank ? gap / 1e6 : 0.0, ms(ee),
                     ms(w.worker.load(std::memory_order_relaxed)), ms(took), ms(done),
                     (busy - last_busy) / 1e3, ee > ee_before ? (ee - ee_before) / 1e6 : -1.0,
                     idle >= idle_before ? (idle - idle_before) / 1e6 : -1.0,
                     vu >= vu_before ? (vu - vu_before) / 1e3 : -1.0);
    last_blank = blank;
    last_busy = busy;
}

// With VIF1 on its worker (vif1_worker.cpp) the worker feeds the GS: what
// the EE would feed it goes through the worker's queue, in turn (privileged
// registers, frame ends), or waits for the queue to empty first.
struct Producing {
    Producing() {
        if (Vif1Async() && !OnVif1Worker()) JoinVif1("producing");
    }
};

u32 Header(u32 type, int path, u32 count) { return type << 28 | u32(path & 0xF) << 24 | (count & 0xFFFFFF); }

void Pause() {
#if defined(_MSC_VER)
    _mm_pause();
#endif
}

// GsKeepsBack: an on_draw keeps primitives back (the GPU bridge's runs) - SyncGs then asks for them (Feed::Sync).
std::atomic<bool> g_gs_keeps_back{false};

struct Feed {
    std::vector<u32> ring = std::vector<u32>(kRing);
    // Positions in words, counted from the start (the ring index is mod kRing).
    // Each on a cache line of its own (P 2026-12-09, as VIF1's stage-2 ring): head (the feeding thread stores it every
    // publish) and tail (the GS thread as it goes) shared one with sleeping / has_failed, which the feeder reads every
    // publish and reserve - the line went between the cores. Only where they lie changes.
    alignas(64) std::atomic<u64> head{0};       // written up to, by the EE thread
    alignas(64) std::atomic<u64> tail{0};       // done up to, by the GS thread
    alignas(64) std::atomic<bool> stop{false};
    std::atomic<bool> sleeping{false};
    std::mutex mutex;
    std::condition_variable wake;
    std::exception_ptr failed;                  // set by the GS thread, taken by the EE's
    std::atomic<bool> has_failed{false};
    std::thread thread;

    ~Feed() { Stop(); }

    void Stop() {
        if (!thread.joinable()) return;
        stop = true;
        {
            std::lock_guard<std::mutex> lock(mutex);
            wake.notify_one();
        }
        thread.join();
    }

    void Rethrow() {
        if (has_failed.load()) {
            has_failed = false;
            std::rethrow_exception(failed);
        }
    }

    /* Room for `words` contiguous words: their index in the ring. */
    u32* Reserve(u32 words) {
        Rethrow();
        u64 at = head.load(std::memory_order_relaxed);
        if ((at & kRingMask) + words > kRing) {       // no room before the end: wrap
            WaitFor(kRing - u32(at & kRingMask));
            ring[at & kRingMask] = Header(kWrap, 0, 0);
            at += kRing - (at & kRingMask);
            head.store(at, std::memory_order_release);
        }
        WaitFor(words);
        return &ring[at & kRingMask];
    }

    void WaitFor(u32 words) {
        const u64 at = head.load(std::memory_order_relaxed);
        if (at + words - tail.load(std::memory_order_acquire) <= kRing) return;
        Wake();
        Timed timed(Section::GsWait);
        const auto began = std::chrono::steady_clock::now();
        while (at + words - tail.load(std::memory_order_acquire) > kRing) {
            Rethrow();
            std::this_thread::yield();
        }
        NoteWait(began);
    }
    // A wait for the GS thread, by whose: the EE's (its busy line) or VIF1's stage 2 (its busy time holds it - the
    // ring full or a sync: GS-bound, not VU1-bound; P1's 16:9 baseline 2026-12-06, stage 2 at 94-101 %, GS 61-91 %).
    static void NoteWait(std::chrono::steady_clock::time_point began) {
        const u64 ns = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                                                began).count());
        (OnVif1Worker() ? g_gs_vif1_wait_ns : g_gs_ee_wait_ns).fetch_add(ns, std::memory_order_relaxed);
    }

    void Publish(u32 words, bool now = false) {
        const u64 h = head.load(std::memory_order_relaxed) + words;
        head.store(h, std::memory_order_release);
        if (sleeping.load() && (now || h - tail.load(std::memory_order_acquire) >= kWakeWords)) Wake();
    }

    void Wake() {
        if (!sleeping.load()) return;
        // The mutex taken and let go before the notify, not held over it: sleeping is set under it, so once we
        // have had it the GS thread is in its wait (or out of it again), and the notify finds it - but woken under
        // our lock it ran into the mutex at once and our unlock had to wake it a second time (VIF1 worker: 2.2 %
        // _Mtx_unlock in GsWords from VU1's XGKICKs, P1's 137-us sample, 2026-12-05).
        { std::lock_guard<std::mutex> lock(mutex); }
        wake.notify_one();
    }

    // SyncGs / GsDrain's request for what an on_draw keeps back (GsKeepsBack: the GPU bridge's runs): counted here,
    // served by the GS thread at its ring's end or before it sleeps (ServeSync: Gs::on_flush) - not at every end of
    // the ring as before, which handed runs over every few primitives (VIF1's packets empty it all the time).
    std::atomic<u64> sync_req{0}, sync_done{0};
    void ServeSync(gs::Gs& g) {
        const u64 r = sync_req.load(std::memory_order_acquire);
        if (r == sync_done.load(std::memory_order_relaxed)) return;
        g.Flush(gs::Gs::kFlushRingEnd);             // (the GS's batch, then the bridge's run)
        sync_done.store(r, std::memory_order_release);
    }
    void Sync() {
        const u64 target = head.load(std::memory_order_relaxed);
        const bool keeps_back = g_gs_keeps_back.load(std::memory_order_relaxed);
        if (!keeps_back && tail.load(std::memory_order_acquire) >= target) return Rethrow();
        const u64 req = keeps_back ? sync_req.fetch_add(1, std::memory_order_acq_rel) + 1 : 0;
        Wake();
        Timed timed(Section::GsWait);
        const auto began = std::chrono::steady_clock::now();
        for (int spins = 0; tail.load(std::memory_order_acquire) < target ||
                            (keeps_back && sync_done.load(std::memory_order_acquire) < req);
             ++spins) {
            Rethrow();
            if (spins < 4096) Pause();
            else std::this_thread::yield();
        }
        NoteWait(began);
        Rethrow();
    }

    void Run() {
        gs::Gs& g = gs::TheGs();
        while (true) {
            u64 t = tail.load(std::memory_order_relaxed);
            u64 h = head.load(std::memory_order_acquire);
            if (t == h) {
                ServeSync(g);                       // (a SyncGs waiting for what is kept back: before sleeping)
                // Briefly busy, then asleep until there is more. Briefly: a
                // pause is up to 140 cycles (Skylake on), and 200 of them each
                // time the ring ran dry were a third of the thread's time in
                // gameplay (20-26% of a core -> 14-16% with 16, the pictures'
                // pacing the same). PS2HOST_GS_SPIN to measure another.
                static const int kSpins = [] {
                    const char* n = std::getenv("PS2HOST_GS_SPIN");
                    return n ? std::atoi(n) : 16;
                }();
                // (A SyncGs ends the spin too: one waiting out the whole spin made PS2HOST_GS_SPIN=2000000 crawl,
                //  P1 2026-12-05.)
                for (int spins = 0; spins < kSpins && t == h; ++spins) {
                    if (sync_req.load(std::memory_order_acquire) != sync_done.load(std::memory_order_relaxed) ||
                        stop.load(std::memory_order_relaxed))
                        break;
                    Pause();
                    h = head.load(std::memory_order_acquire);
                }
                if (t == h) {
                    std::unique_lock<std::mutex> lock(mutex);
                    sleeping = true;
                    wake.wait_for(lock, std::chrono::milliseconds(kLookMs), [&] {
                        return stop.load() || head.load() != tail.load() || sync_req.load() != sync_done.load();
                    });
                    sleeping = false;
                    if (stop.load() && head.load() == tail.load()) return;
                    continue;
                }
            }
            const auto began = std::chrono::steady_clock::now();
            struct Busy {
                std::chrono::steady_clock::time_point began;
                ~Busy() {
                    const auto now = std::chrono::steady_clock::now();
                    g_gs_busy_us.fetch_add(u64(std::chrono::duration_cast<std::chrono::microseconds>(now - began).count()),
                                           std::memory_order_relaxed);
                    if (timeline::On())
                        timeline::Span("busy", u64(std::chrono::duration_cast<std::chrono::nanoseconds>(began.time_since_epoch()).count()),
                                       u64(std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count()));
                }
            } busy{began};
            try {
                const u64 ring_from = g.stats ? ps2rt::Ticks() : 0;     // (Gs::stats: the entries' ticks)
                struct RingTicks {
                    gs::Gs& g;
                    u64 from;
                    ~RingTicks() { if (g.stats) g.stats_ring_ticks += ps2rt::Ticks() - from; }
                } ring_ticks{g, ring_from};
                while (t < h) {
                    const u32 at = u32(t & kRingMask);
                    const u32* e = &ring[at];
                    const u32 type = e[0] >> 28, count = e[0] & 0xFFFFFF;
                    const int path = int((e[0] >> 24) & 0xF);
                    u32 size = 1;
                    switch (type) {
                        case kQword:
                            g.Qword(path, u64(e[1]) | u64(e[2]) << 32, u64(e[3]) | u64(e[4]) << 32);
                            size = 5;
                            break;
                        case kWord:
                            g.Word(path, e[1]);
                            size = 2;
                            break;
                        case kWords:
                            g.Words(path, e + 2, count, e[1]);
                            size = 2 + count;
                            break;
                        case kPrivileged:
                            g.Flush(gs::Gs::kFlushPrivileged);      // (before the display registers change)
                            g.SetPrivileged(e[1], u64(e[2]) | u64(e[3]) << 32);
                            size = 4;
                            break;
                        case kFrame:
                            g.Flush(gs::Gs::kFlushFrame);
                            g.RecordFrameEnd();         // (a capture's stream: the frame's end, for --gs-replay)
                            if (g_frame_handler) {
                                const u64 frame = u64(e[1]) | u64(e[2]) << 32;
                                // (The steady clock, as the blank's stamp: ClockNs goes on from a virtual clock's
                                // time after --real-time-from, every offset off by its lead - P1's HITCH=all run.)
                                const u64 took = g_hitch ? SteadyNowNs() : 0;
                                const auto handler_from = std::chrono::steady_clock::now();
                                g_frame_handler(frame);
                                g_gs_frame_us.fetch_add(u64(std::chrono::duration_cast<std::chrono::microseconds>(
                                                            std::chrono::steady_clock::now() - handler_from).count()),
                                                        std::memory_order_relaxed);
                                if (g_hitch) HitchFrame(frame, took, SteadyNowNs());
                            }
                            size = 3;
                            break;
                        case kWrap:
                            size = kRing - at;
                            break;
                        default:
                            break;
                    }
                    t += size;
                    // The ring's last entry here: what an on_draw kept back done if a SyncGs / GsDrain waits for it
                    // (ServeSync) - before the ring reads empty.
                    if (t >= h) ServeSync(g);
                    tail.store(t, std::memory_order_release);
                }
            } catch (...) {
                failed = std::current_exception();
                has_failed = true;
                // Skip what is left: the EE thread stops at its next call.
                tail.store(head.load(std::memory_order_acquire), std::memory_order_release);
            }
        }
    }
};

Feed* g_feed = nullptr;

Feed& TheFeed() {
    static Feed feed;
    return feed;
}

}  // namespace

void StartGsThread() {
    if (g_feed) return;
    g_feed = &TheFeed();
    gs::TheGs().batch_draws = true;                 // (only with the GS on its own thread: Gs::on_draw_batch)
    g_feed->thread = std::thread([] {
        timeline::NameThread("GS");
        FastThread();
        HintCore(1);
        if (SampleGsThread()) StartSampler();
        g_feed->Run();
    });
}

bool GsThreadRunning() { return g_feed != nullptr; }
u64 GsEeWaitNanoseconds() { return g_gs_ee_wait_ns.load(std::memory_order_relaxed); }
u64 GsVif1WaitNanoseconds() { return g_gs_vif1_wait_ns.load(std::memory_order_relaxed); }
void GsKeepsBack(bool on) { g_gs_keeps_back.store(on, std::memory_order_relaxed); }

void GsDrain() {
    if (Vif1Async() && !OnVif1Worker()) JoinVif1("drain");
    if (g_feed) g_feed->Sync();
}

void StopGsThread() {
    if (!g_feed) return;
    // VIF1's worker first: what it still has queued (a VU1 program's XGKICKs,
    // DIRECT) feeds the GS thread, and a feed gone under it was a crash at the
    // run's end (GsWords between its check of g_feed and its use; seen with
    // the car select's garage at 60 pictures a second keeping VU1 busy). The
    // EE has stopped: nothing more is queued. A failure of the worker's at
    // this point changes nothing - the run is over.
    if (Vif1Async() && !OnVif1Worker()) {
        try {
            JoinVif1("stop");
        } catch (...) {
        }
    }
    g_feed->Sync();
    g_feed->Stop();
    g_feed = nullptr;
    gs::TheGs().FlushDraws();
    gs::TheGs().batch_draws = false;
}

void SyncGs() {
    JoinVif1("syncgs");
    if (g_feed) g_feed->Sync();
}

void GsQword(int path, u64 low, u64 high) {
    if (!g_feed) return gs::TheGs().Qword(path, low, high);
    Producing producing;
    if (g_early_event) ScanQword(path, low, high);
    u32* e = g_feed->Reserve(5);
    e[0] = Header(kQword, path, 0);
    e[1] = u32(low);
    e[2] = u32(low >> 32);
    e[3] = u32(high);
    e[4] = u32(high >> 32);
    g_feed->Publish(5);
}

void GsWord(int path, u32 word) {
    if (!g_feed) return gs::TheGs().Word(path, word);
    Producing producing;
    if (g_early_event) ScanWords(path, &word, 1);
    u32* e = g_feed->Reserve(2);
    e[0] = Header(kWord, path, 0);
    e[1] = word;
    g_feed->Publish(2);
}

void GsWords(int path, const u32* words, u32 count, u32 from) {
    if (!g_feed) return gs::TheGs().Words(path, words, count, from);
    Producing producing;
    if (g_early_event) ScanWords(path, words, count);
    while (count) {
        const u32 run = count < kMaxRun ? count : kMaxRun;
        u32* e = g_feed->Reserve(2 + run);
        e[0] = Header(kWords, path, run);
        e[1] = from;
        std::memcpy(e + 2, words, std::size_t(run) * 4);
        g_feed->Publish(2 + run);
        words += run;
        count -= run;
        if (from != gs::Gs::kNoSource) from += 4 * run;
    }
    // The feed's next 4 KB toward this core for writing (PS2HOST_VIF1_PREFETCH bit 2): the GS thread read them
    // last, the next copy's stores would each wait for the line.
#if defined(__clang__) || defined(__GNUC__)
    if (Vif1Prefetch() & 2) {
        const u64 at = g_feed->head.load(std::memory_order_relaxed);
        for (u64 w = at; w < at + 1024; w += 16) __builtin_prefetch(&g_feed->ring[w & kRingMask], 1, 2);
    }
#endif
}

void SetGsFrameHandler(std::function<void(u64)> handler) { g_frame_handler = std::move(handler); }

void SetGsEarlyEvents(std::function<void(u32, u64)> raise) { g_early_event = std::move(raise); }
bool GsEarlyEvents() { return bool(g_early_event); }


u64 FrameEndedNs(u64 frame) { return g_frame_ended[frame & 255].load(std::memory_order_relaxed); }

/* The steady clock, as the vertical blank's timer and the display keep time
   (ClockNs goes on from a virtual clock's time after --real-time-from). */
u64 SteadyNowNs() {
    return u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count());
}

u64 FrameDue(u64 frame) {
    // The delay each frame came with, the longest of the last 120 (two
    // seconds: a race's heavy moments come together) the one
    // every frame keeps to (and half a millisecond more), so frames go out
    // a frame's period apart however much each took on its way; never more
    // than a period and a half behind - a frame later than that goes at once.
    static u64 delays[120] = {};
    static int next = 0;
    const u64 ended = FrameEndedNs(frame);
    const u64 now = SteadyNowNs();
    if (!ended || now < ended) return now;
    delays[next] = now - ended;
    next = (next + 1) % 120;
    if (timeline::On()) timeline::Instant("frame's delay (us)", timeline::Now(), (now - ended) / 1000);
    u64 keep = 0;
    for (u64 d : delays) keep = std::max(keep, d);
    // At least 6 ms: a frame that alone takes longer on its way (a heavy
    // frame's VU1 work, 12 ms past its blank) still goes out on time, for
    // under a third of a frame's delay where all is quick.
    keep = std::min<u64>(std::max<u64>(keep + 500'000, 6'000'000), 25'000'000);
    const u64 due = std::max(now, ended + keep);
    // Its blank to its time to be shown: the host's share of what a press
    // takes to reach the screen (the display's refresh and compositor after).
    if (timeline::On()) timeline::Instant("due after its blank (us)", timeline::Now(), (due - ended) / 1000);
    return due;
}

u64 GsBusyMicroseconds() { return g_gs_busy_us.load(std::memory_order_relaxed); }
u64 GsFrameHandlerMicroseconds() { return g_gs_frame_us.load(std::memory_order_relaxed); }

bool GsFrame(u64 frame) {
    if (!g_frame_handler) return false;
    if (!OnVif1Worker()) {
        // The frame's vertical blank as the timer had it: frames a period
        // apart however late the EE took each (a long loop runs on to its
        // next loop head first).
        const u64 blank = VirtualClock() ? 0 : LastVblankNs();
        g_frame_ended[frame & 255].store(blank ? blank : SteadyNowNs(), std::memory_order_relaxed);
        if (g_hitch) {
            g_way[frame & 255].ee.store(SteadyNowNs(), std::memory_order_relaxed);
            g_way[frame & 255].idle.store(IdleNanoseconds(), std::memory_order_relaxed);
            g_way[frame & 255].worker_us.store(Vif1BusyMicroseconds(), std::memory_order_relaxed);
        }
    } else if (g_hitch) {
        g_way[frame & 255].worker.store(SteadyNowNs(), std::memory_order_relaxed);
    }
    if (Vif1Async() && !OnVif1Worker()) {
        Vif1RunFrame([frame] { GsFrame(frame); });
        return true;
    }
    if (!g_feed) {
        gs::TheGs().RecordFrameEnd();               // (a capture's stream: the frame's end, for --gs-replay)
        g_frame_handler(frame);
        return true;
    }
    u32* e = g_feed->Reserve(3);
    e[0] = Header(kFrame, 0, 0);
    e[1] = u32(frame);
    e[2] = u32(frame >> 32);
    g_feed->Publish(3, true);
    return true;
}

void GsPrivileged(u32 address, u64 value) {
    if (Vif1Async() && !OnVif1Worker()) {
        Vif1Run([address, value] { Vif1Forward([address, value] { GsPrivileged(address, value); }); });
        return;
    }
    if (!g_feed) return gs::TheGs().SetPrivileged(address, value);
    u32* e = g_feed->Reserve(4);
    e[0] = Header(kPrivileged, 0, 0);
    e[1] = address;
    e[2] = u32(value);
    e[3] = u32(value >> 32);
    g_feed->Publish(4, true);
}

}  // namespace ps2host
