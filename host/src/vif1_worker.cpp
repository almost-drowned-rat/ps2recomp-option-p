/*
 * VIF1, VU1 and what they feed the GS, on a thread of their own (real time;
 * run.h: StartVif1Worker) - as PCSX2's MTVU does it.
 *
 * On the console VIF1, VU1 and the GS work through a frame's display list
 * while the EE goes on to the next frame's logic. Walked on the EE's thread,
 * the list - VIF1's unpacking, every VU1 program it starts, their XGKICKs -
 * was most of the thread's time, and the EE's own work waited behind it: the
 * race drew a picture every other vertical blank where the console draws one
 * each, its VU1 work alone 15 ms of the 16.7.
 *
 * Here what goes to VIF1 and the GS is a queue of commands the worker runs in
 * order (Vif1Run): a VIF1 transfer's words, copied out of memory as its DMA
 * chain is walked on the EE's thread (the transfer ends there and then, its
 * interrupt as before); a PATH3 transfer's, likewise, so the GIF takes it in
 * turn with VIF1's; the GS's privileged registers the EE writes (the display
 * flip); the end of each frame (the picture shown). So a frame's picture
 * comes after all its drawing, while the EE makes the next.
 *
 * The EE waits for the queue to empty (JoinVif1) before anything that could
 * see the worker's state or race with it: VIF1's and the GIF's registers and
 * FIFOs, VU1's memories (memory.cpp), and anything else it would feed the GS
 * directly. Virtual time runs each command at once, on the EE's thread: its
 * runs stay the same run.
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include <cstring>
#include <memory>
#include <vector>

#include "ps2host/profile.h"
#include "ps2host/timeline.h"
#include "ps2host/run.h"
#include "ps2host/vif1_split.h"
#include "ps2host/vu.h"

namespace ps2host {

Vif1ShadowMemory g_vif1_shadow;

namespace {

thread_local bool t_on_worker = false;
thread_local bool t_stage1 = false;         // VIF1's worker with PS2HOST_VIF1_SPLIT (Vif1Shadowing)
bool g_split_default = true;                // SetVif1SplitDefault (a port's, before the worker starts)

void SpinPause();

/* A cache line toward this core's L2 (all compilers we build with: clang, GCC; NEON's PRFM too). */
inline void PrefetchRead(const void* p) {
#if defined(__clang__) || defined(__GNUC__)
    __builtin_prefetch(p, 0, 2);
#else
    (void)p;
#endif
}

/* PS2HOST_VIF1_SPLIT's stage 2 (run.h): a ring of records from stage 1, each a header word (kind << 24 | the
   words after it) - the GS thread's feed's way, no lock or allocation a record. */
struct Stage2 {
    enum : u32 { kWrap = 1, kApply = 2, kStart = 3, kMicro = 4, kDirect = 5, kFunction = 6, kUnpack = 7 };
    static constexpr u32 kUnpackHeader = 10;            // kUnpack's words before its data (Vif1ForwardUnpack)
    // Words (16 MB). PS2HOST_VIF1_RING_KB=<power of two, 1024-16384> (a test, P 2026-12-06): a smaller ring, its
    // lines likelier in the L3 cache when stage 1 writes them again and stage 2 reads them (UnpackPlain's loads and
    // the applies' copies stall on them - ~5 % of stage 2; AHEAD_KB shortened the lead, not the ring's round).
    static inline const u64 kRing = [] {
        const char* e = std::getenv("PS2HOST_VIF1_RING_KB");
        const unsigned long long kb = e && *e ? std::strtoull(e, nullptr, 10) : 0;
        // (512 at the least: a DIRECT record is up to kDirectRun words, 256 KB.)
        if (kb >= 512 && kb <= 16384 && (kb & (kb - 1)) == 0) return u64(kb) * 256;
        return u64(1) << 22;
    }();
    static inline const u64 kRingMask = kRing - 1;
    static constexpr u32 kDirectRun = 1u << 16;         // DIRECT's words a record at most
    std::vector<u32> ring = std::vector<u32>(kRing);
    // Each on a cache line of its own (P 2026-12-09): head (stage 1 stores it every publish) and tail (stage 2 every
    // record) shared one with the flags stage 2 reads every record (has_failed, producer_waiting) and stage 1 every
    // publish (sleeping) - the line went between the two cores twice a record (an atomic<bool> load 1.9 % of stage 2,
    // P1's sample on 601a20c). Only where they lie changes.
    alignas(64) std::atomic<u64> head{0};               // written up to, by stage 1
    alignas(64) std::atomic<u64> tail{0};               // run up to, by stage 2
    alignas(64) std::atomic<bool> sleeping{false}, stop{false};
    std::mutex mutex;
    std::condition_variable wake;
    std::thread thread;
    std::exception_ptr failed;
    alignas(64) std::atomic<bool> has_failed{false};    // (with busy_us / busy_ns: stage 2's own)
    std::atomic<u64> busy_us{0};
    // The same in nanoseconds, summed so (busy_us its thousandth): a JOINED run's many short sections each lost
    // their part of a microsecond - the fixed-work gate's number (P/P1 2026-12-06, the exit line below).
    std::atomic<u64> busy_ns{0};

    u32* Reserve(u32 words) {
        u64 at = head.load(std::memory_order_relaxed);
        if ((at & kRingMask) + words + 1 > kRing) {     // no room before the end (and a word for a wrap): wrap
            WaitFor(at, kRing - (at & kRingMask));
            ring[at & kRingMask] = kWrap << 24;
            at += kRing - (at & kRingMask);
            head.store(at, std::memory_order_seq_cst);
        }
        WaitFor(at, words);
        return &ring[at & kRingMask];
    }
    // PS2HOST_VIF1_STAGE2_AHEAD_KB (a test, 2026-12-05): how far stage 1 may write ahead of stage 2 - the whole
    // ring by default. Less keeps what stage 2 copies in (a shared) cache: its copies of the shadow's runs were
    // 14 % of it, the wall (memmove 9.7 % self - cold lines? P1's sample on 526f92f).
    const u64 lead = [] {
        const char* e = std::getenv("PS2HOST_VIF1_STAGE2_AHEAD_KB");
        const u64 words = e ? u64(std::strtoull(e, nullptr, 10)) * 256 : kRing;
        return std::clamp<u64>(words, kDirectRun + 2, kRing);
    }();
    // Stage 1 waiting for room: a few spins, then asleep until stage 2 has run a record (its tail store, then
    // producer_waiting: both seq_cst, as head and sleeping) - it spun and yielded before, a core busy-waiting where
    // the lead is short (AHEAD_KB 256: stage 1 94 % busy, P1 2026-12-05).
    alignas(64) std::atomic<bool> producer_waiting{false};
    std::mutex producer_mutex;
    std::condition_variable producer_wake;
    void WaitFor(u64 at, u64 words) {
        const u64 room = words > lead ? kRing : lead;
        const auto full = [&] { return at + words - tail.load(std::memory_order_seq_cst) > room; };
        for (int spins = 0; full(); ++spins) {
            WakeIfSleeping();
            if (spins < 64) {
                SpinPause();
                continue;
            }
            std::unique_lock<std::mutex> lock(producer_mutex);
            producer_waiting.store(true, std::memory_order_seq_cst);
            producer_wake.wait_for(lock, std::chrono::milliseconds(1), [&] { return !full(); });
            producer_waiting.store(false, std::memory_order_seq_cst);
        }
    }
    void Advance(u64 t) {
        tail.store(t, std::memory_order_seq_cst);
        if (producer_waiting.load(std::memory_order_seq_cst)) {
            { std::lock_guard<std::mutex> lock(producer_mutex); }
            producer_wake.notify_one();
        }
    }
    void Publish(u32 words) {
        head.store(head.load(std::memory_order_relaxed) + words, std::memory_order_seq_cst);
        WakeIfSleeping();
    }
    void WakeIfSleeping() {
        if (!sleeping.load(std::memory_order_seq_cst)) return;
        { std::lock_guard<std::mutex> lock(mutex); }
        wake.notify_one();
    }
    bool Busy() const { return tail.load(std::memory_order_acquire) != head.load(std::memory_order_acquire); }
    // Everything published run (JoinVif1): the EE's thread waits.
    void Drain() {
        int spins = 0;
        while (Busy()) {
            if (++spins < 256) SpinPause();
            else std::this_thread::yield();
        }
    }

    static inline const u32 kTailBatch = [] {
        const char* e = std::getenv("PS2HOST_VIF1_TAIL_BATCH");
        const unsigned long n = e ? std::strtoul(e, nullptr, 10) : 1ul;
        return u32(std::clamp<unsigned long>(n, 1ul, 1024ul));
    }();

    void Run() {
        t_on_worker = true;
        FastThread();
        HintCore(2);
        // --sample-vif1 samples this stage with the split on (VU1's), unless PS2HOST_SAMPLE_VIF1_STAGE=1.
        if (SampleVif1Thread() && !(std::getenv("PS2HOST_SAMPLE_VIF1_STAGE") &&
                                    std::atoi(std::getenv("PS2HOST_SAMPLE_VIF1_STAGE")) == 1))
            StartSampler();
        Vu& vu = Vu1();
        for (;;) {
            u64 t = tail.load(std::memory_order_relaxed);
            u64 h = head.load(std::memory_order_acquire);
            if (t == h) {
                for (int spins = 0; spins < 2000 && t == h && !stop.load(std::memory_order_relaxed); ++spins) {
                    SpinPause();
                    h = head.load(std::memory_order_acquire);
                }
                if (t == h) {
                    std::unique_lock<std::mutex> lock(mutex);
                    sleeping.store(true, std::memory_order_seq_cst);
                    wake.wait_for(lock, std::chrono::milliseconds(1), [&] {
                        return stop.load() || head.load(std::memory_order_seq_cst) != tail.load();
                    });
                    sleeping.store(false, std::memory_order_seq_cst);
                    if (stop.load() && head.load() == tail.load()) return;
                    continue;
                }
            }
            const auto began = std::chrono::steady_clock::now();
            u32 since_advance = 0;
            while (t != h) {
                const u32* e = &ring[t & kRingMask];
                const u32 kind = e[0] >> 24, words = e[0] & 0xFFFFFF;
                if (kind == kWrap) {
                    t += kRing - (t & kRingMask);
                    Advance(t);
                    continue;
                }
                // A program's run is long: the records stage 1 has published after it to the cache meanwhile
                // (they were written on stage 1's core - the apply's copy read them from there, 2026-12-05).
                if (kind == kStart && (Vif1Prefetch() & 1)) PrefetchAfter(t + 1 + words, h);
                if (!has_failed.load(std::memory_order_relaxed)) {
                    try {
                        RunRecord(vu, kind, e + 1, words);
                    } catch (...) {
                        failed = std::current_exception();
                        has_failed = true;
                    }
                } else if (kind == kFunction) {
                    std::function<void()>* f;
                    std::memcpy(&f, e + 1, sizeof f);
                    delete f;
                }
                t += 1 + words;
                // The tail published every PS2HOST_VIF1_TAIL_BATCH records and at the batch's end (t == h): each
                // Advance a seq_cst store and load - a full fence a record, 18 % of this loop's own samples in God of
                // War II's fixed-work run (P1's stage-2 sample on 5f790dc). Stage 1 sees its room a few records later
                // at most; JoinVif1 / Drain the whole batch done, as before. Default 1 = every record: 64 was -6.0 %
                // stage 2 busy in P1's fixed-work gate (72f09cb, pictures exact) but -3.9 % fps in real time (5294e99)
                // - back to 1 until the waiting-aware flush below is measured in real time.
                // Also at once when stage 1 waits for room (a plain load, no fence: it has gone to sleep on
                // producer_wake, and a tail kept back would leave it there up to its 1 ms - P1's real-time legs at 64
                // were -3.9 %, the fixed-work gate can't see that wait).
                if (++since_advance >= kTailBatch || t == h || producer_waiting.load(std::memory_order_relaxed)) {
                    Advance(t);
                    since_advance = 0;
                }
            }
            const u64 ns = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                                                    began).count());
            busy_ns.fetch_add(ns, std::memory_order_relaxed);
            busy_us.store(busy_ns.load(std::memory_order_relaxed) / 1000, std::memory_order_relaxed);
        }
    }

    // Up to 16 KB of the ring from `from` to `to` (published), a line at a time, into this core's L2.
    void PrefetchAfter(u64 from, u64 to) const {
        static constexpr u64 kAhead = 4096;              // words
        const u64 end = std::min(to, from + kAhead);
        for (u64 w = from; w < end; w += 16) PrefetchRead(&ring[w & kRingMask]);
    }

    static void RunRecord(Vu& vu, u32 kind, const u32* p, u32 words) {
        switch (kind) {
            case kApply:                // the shadow's marked fields into VU1's data memory
                for (u32 i = 0; i < words;) {           // runs (FlushShadow): first | fields << 12 | count << 16
                    const u32 index = p[i] & 0x3FF, lanes = (p[i] >> 12) & 0xF, count = p[i] >> 16;
                    u32* q = vu.Quad(index);
                    if (lanes == 0xF) std::memcpy(q, p + i + 1, std::size_t(count) * 16);
                    else
                        for (u32 f = 0; f < 4; ++f)
                            if (lanes & (1u << f)) q[f] = p[i + 1 + f];
                    i += 1 + 4 * count;
                }
                break;
            case kUnpack: {             // packed UNPACK data, unpacked here (PS2HOST_VIF1_PACKED)
                Vif1PlainUnpack u;
                u.format = p[0] & 0xFF;
                u.zero_extend = (p[0] >> 8) & 1;
                u.offset = (p[0] >> 9) & 1;
                u.address = p[1];
                u.k = p[2];
                u.wl = p[3];
                u.cl = p[4];
                for (int f = 0; f < 4; ++f) u.row[f] = p[5 + f];
                UnpackPlain(vu, u, p + kUnpackHeader, p[9]);
                break;
            }
            case kStart:
                vu.top = p[2];
                vu.itop = p[3];
                vu.Run(p[1] ? vu.resume : p[0]);
                break;
            case kMicro: {
                const std::size_t at = p[0] & (vu.micro.size() - 1);
                if (std::memcmp(vu.micro.data() + at, &p[1], 4) != 0) {
                    std::memcpy(vu.micro.data() + at, &p[1], 4);
                    vu.MicroWritten();
                }
                break;
            }
            case kDirect: {
                const std::function<void(const u32*, u32, u32)>* sink;
                std::memcpy(&sink, p, sizeof sink);
                (*sink)(p + 3, words - 3, p[2]);
                break;
            }
            case kFunction: {
                std::function<void()>* f;
                std::memcpy(&f, p, sizeof f);
                std::unique_ptr<std::function<void()>> owned(f);
                (*f)();
                break;
            }
            default: break;
        }
    }

    void Rethrow() {
        if (!has_failed.load()) return;
        has_failed = false;
        std::rethrow_exception(failed);
    }
};

Stage2* g_stage2 = nullptr;

// Stage 1: the shadow's marked fields to stage 2, ahead of whatever comes next.
void FlushShadow() {
    Vif1ShadowMemory& s = g_vif1_shadow;
    if (!s.count) return;
    // Runs: consecutive quadwords with all four fields written (an UNPACK's, nearly all) as one header (first
    // quadword | fields << 12 | count << 16) and their words, one copy on stage 2; a quadword with some fields
    // alone (count 1). (A header and a field test a quadword were 7.9 % of stage 2, P1's sample 2026-12-05.)
    // PS2HOST_VIF1_SHADOW_RUNS=0: every quadword a run of its own (as before 2026-12-05's runs - an A/B).
    static const bool runs = [] {
        const char* e = std::getenv("PS2HOST_VIF1_SHADOW_RUNS");
        return !(e && *e == '0');
    }();
    u32* e = g_stage2->Reserve(1 + 5 * s.count);       // (at most: every quadword its own run)
    u32* p = e + 1;
    for (u32 k = 0; k < s.count;) {
        const u32 index = s.dirty[k], lanes = s.marks[index];
        u32 count = 1;
        if (lanes == 0xF && runs)
            while (k + count < s.count && s.dirty[k + count] == index + count && s.marks[index + count] == 0xF)
                ++count;
        p[0] = index | lanes << 12 | count << 16;
        std::memcpy(p + 1, s.quads[index], std::size_t(count) * 16);
        for (u32 i = 0; i < count; ++i) s.marks[index + i] = 0;
        p += 1 + 4 * count;
        k += count;
    }
    const u32 words = u32(p - (e + 1));
    e[0] = Stage2::kApply << 24 | words;
    g_stage2->Publish(1 + words);
    s.count = 0;
}

void SpinPause() {
#if defined(_MSC_VER)
    _mm_pause();
#endif
}

// Queued and not yet run, at most: past these the EE waits (the worker runs
// behind the EE by this many commands, no more).
constexpr std::size_t kMaxQueued = 4096;

struct Worker {
    std::thread thread;
    std::mutex mutex;
    std::condition_variable wake, drained;
    std::deque<std::function<void()>> queue;
    bool stop = false;
    std::atomic<std::size_t> pending{0};    // queued or running
    std::atomic<int> frames{0};             // frame ends queued or running (Vif1RunFrame)
    std::exception_ptr failed;
    std::atomic<u64> busy_us{0};            // --frame-times: the worker's working time
    // --frame-times: the worker's waits for work (Vif1IdleCounts). queued_ns: when the command that
    // ended the queue's emptiness was queued (under mutex).
    std::atomic<u64> empties{0}, idle_us{0}, wake_us{0};
    std::chrono::steady_clock::time_point queued_at{};

    void Run() {
        t_on_worker = true;
        t_stage1 = g_stage2 != nullptr;
        FastThread();
        HintCore(g_stage2 ? 4 : 2);
        if (SampleVif1Thread() && (!g_stage2 || (std::getenv("PS2HOST_SAMPLE_VIF1_STAGE") &&
                                                 std::atoi(std::getenv("PS2HOST_SAMPLE_VIF1_STAGE")) == 1)))
            StartSampler();
        // PS2HOST_VIF1_SPIN_US=n: with the queue empty, look again for up to n microseconds before sleeping
        // (what-if: is the wake after an empty queue what the worker loses?).
        static const long long spin_us = [] {
            const char* e = std::getenv("PS2HOST_VIF1_SPIN_US");
            return e ? std::atoll(e) : 0ll;
        }();
        for (;;) {
            std::function<void()> command;
            if (spin_us > 0 && pending.load(std::memory_order_acquire) == 0) {
                const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us);
                while (pending.load(std::memory_order_acquire) == 0 && std::chrono::steady_clock::now() < until)
                    SpinPause();
            }
            {
                std::unique_lock<std::mutex> lock(mutex);
                if (queue.empty() && !stop) {
                    const auto slept = std::chrono::steady_clock::now();
                    wake.wait(lock, [&] { return stop || !queue.empty(); });
                    const auto woke = std::chrono::steady_clock::now();
                    ++empties;
                    idle_us += u64(std::chrono::duration_cast<std::chrono::microseconds>(woke - slept).count());
                    if (!queue.empty() && queued_at > slept)
                        wake_us += u64(std::chrono::duration_cast<std::chrono::microseconds>(woke - queued_at).count());
                }
                if (queue.empty()) return;          // stopping, all run
                command = std::move(queue.front());
                queue.pop_front();
            }
            const auto began = std::chrono::steady_clock::now();
            try {
                if (!failed) command();
                // With the split: what the command UNPACKed and nothing after it has taken along yet, to VU1's
                // memory now - a join after it sees VU1's memory whole, as with one stage.
                if (t_stage1) FlushShadow();
            } catch (...) {
                failed = std::current_exception();
            }
            const auto ended = std::chrono::steady_clock::now();
            busy_us += u64(std::chrono::duration_cast<std::chrono::microseconds>(ended - began).count());
            if (timeline::On())
                timeline::Span("busy", u64(std::chrono::duration_cast<std::chrono::nanoseconds>(began.time_since_epoch()).count()),
                               u64(std::chrono::duration_cast<std::chrono::nanoseconds>(ended.time_since_epoch()).count()));
            {
                std::lock_guard<std::mutex> lock(mutex);
                --pending;
            }
            drained.notify_all();
        }
    }
};

Worker* g_worker = nullptr;

// --frame-times: the EE's time waiting for the worker - for the queue to
// empty (JoinVif1), for it to come within kFramesBehind frames, for room.
std::atomic<u64> g_join_us{0}, g_frame_wait_us{0}, g_full_us{0};
std::atomic<u64> g_join_ns{0};      // JoinVif1's waits in nanoseconds (Vif1JoinNanoseconds: the EE's busy line)

struct Waited {
    std::atomic<u64>& total;
    std::chrono::steady_clock::time_point began = std::chrono::steady_clock::now();
    ~Waited() {
        total += u64(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - began)
                         .count());
    }
};

Worker& TheWorker() {
    static Worker worker;
    return worker;
}

void StopWorker() {
    if (!g_worker) return;
    {
        std::lock_guard<std::mutex> lock(g_worker->mutex);
        g_worker->stop = true;
    }
    g_worker->wake.notify_all();
    if (g_worker->thread.joinable()) g_worker->thread.join();
    g_worker = nullptr;
}

void Rethrow(Worker& w) {
    if (!w.failed) return;
    std::exception_ptr failed = w.failed;
    w.failed = nullptr;
    std::rethrow_exception(failed);
}

}  // namespace

void SetVif1SplitDefault(bool on) { g_split_default = on; }

void StartVif1Worker() {
    if (g_worker) return;
    // On by default since 2026-12-05 (God of War II 1080/120: 80.4 against 74.9 pictures a second, every picture
    // the same as with one stage - P1's PS2HOST_VIF1_JOINED checks, 5x and native, 63/63); PS2HOST_VIF1_SPLIT=0 off,
    // =1 on. A port may choose its default (SetVif1SplitDefault: ZOE's off, 2026-12-08 - its boss fight's game speed
    // 92.7 % without against 90.4-91.5 % with, v0.8.7 93.1-93.6 %).
    const char* e = std::getenv("PS2HOST_VIF1_SPLIT");
    const bool split = e && *e ? *e != '0' : g_split_default;
    if (split && !g_stage2) {
        static Stage2 stage2;
        g_stage2 = &stage2;
        g_stage2->thread = std::thread([] {
            timeline::NameThread("VIF1 stage 2");
            g_stage2->Run();
        });
        std::fprintf(stderr, "[vif1] split: UNPACK and VIFcodes on the worker, VU1 and the GS on stage 2\n");
        std::atexit([] {
            if (!g_stage2) return;
            g_stage2->stop = true;
            { std::lock_guard<std::mutex> lock(g_stage2->mutex); }
            g_stage2->wake.notify_all();
            if (g_stage2->thread.joinable()) g_stage2->thread.join();
            SayVif1Stage2();
        });
    }
    g_worker = &TheWorker();
    g_worker->thread = std::thread([] {
        timeline::NameThread("VIF1 worker");
        g_worker->Run();
    });
    std::atexit(StopWorker);
}

namespace {
/* PS2HOST_VIF1_JOINED=1 (a check, 2026-12-05): VIF1's worker (and with PS2HOST_VIF1_SPLIT its stage 2) in any
   time, virtual too, started at the first question, and every command it is given waited for at once - its code
   paths (chain copies, early events, the split's shadow and forwarding) run as in real time, but each finished
   where one thread would have done it: a virtual-time run's pictures, frame for frame, against the one-thread
   path's (--frames-every; P1 found the pixel checks never ran the worker). */
bool Joined() {
    static const bool on = [] {
        const char* e = std::getenv("PS2HOST_VIF1_JOINED");
        return e && *e == '1';
    }();
    return on;
}
}  // namespace

bool Vif1Async() {
    if (!g_worker && Joined() && !t_on_worker) {
        static std::once_flag started;
        std::call_once(started, [] {
            std::fprintf(stderr, "[vif1] joined: the worker in every time, each command waited for\n");
            StartVif1Worker();
        });
    }
    return g_worker != nullptr;
}

bool OnVif1Worker() { return t_on_worker; }

/* Stage 2's work as a number of its own, once (the run's end - host.cpp after StopGsThread, which has drained it -
   or the exit): the fixed-work gate's - a JOINED run in virtual time to a set frame does the same work each time,
   and its busy time, not pictures a second, shows a 1 % change (P/P1 2026-12-06). */
u64 Vif1EeWaitNanoseconds() {
    return g_join_ns.load() + (g_frame_wait_us.load() + g_full_us.load()) * 1000;
}

void SayVif1Stage2() {
    static std::atomic<bool> said{false};
    if (!g_stage2 || said.exchange(true)) return;
    u64 pairs = 0;
    for (const u64 n : Vu1().start_pairs()) pairs += n;
    const u64 ns = g_stage2->busy_ns.load();
    std::fprintf(stderr, "[vif1] stage 2: %.3f ms busy, %llu VU1 pairs (%.3f ns a pair)\n", ns / 1e6,
                 (unsigned long long)pairs, pairs ? double(ns) / double(pairs) : 0.0);
    // (a separate line: P1's tools read the one above as it is)
    std::fprintf(stderr, "[vif1] stage 2 waited for the GS thread %.3f ms of it\n", GsVif1WaitNanoseconds() / 1e6);
}

bool Vif1Busy() {
    return g_worker && (g_worker->pending.load(std::memory_order_acquire) != 0 || (g_stage2 && g_stage2->Busy()));
}

// (With the split: stage 2's - VU1's, the wall - and stage 1's said at the end.)
u64 Vif1BusyMicroseconds() {
    if (g_stage2) {
        static const bool told = [] {
            std::atexit([] {
                if (g_worker && g_stage2)
                    std::fprintf(stderr, "[vif1] split busy: stage 1 %llu us, stage 2 %llu us\n",
                                 (unsigned long long)g_worker->busy_us.load(),
                                 (unsigned long long)g_stage2->busy_us.load());
            });
            return true;
        }();
        (void)told;
        return g_stage2->busy_us.load();
    }
    return g_worker ? g_worker->busy_us.load() : 0;
}

u64 Vif1Stage1BusyMicroseconds() { return g_stage2 && g_worker ? g_worker->busy_us.load() : 0; }

bool Vif1Shadowing() { return t_stage1; }

int Vif1Prefetch() {
    static const int bits = [] {
        const char* e = std::getenv("PS2HOST_VIF1_PREFETCH");
        return e ? std::atoi(e) : 0;
    }();
    return bits;
}

void Vif1Forward(std::function<void()> command) {
    if (!t_stage1) {
        command();
        return;
    }
    FlushShadow();
    auto* f = new std::function<void()>(std::move(command));
    u32* e = g_stage2->Reserve(1 + 2);
    e[0] = Stage2::kFunction << 24 | 2;
    std::memcpy(e + 1, &f, sizeof f);
    g_stage2->Publish(3);
}

bool Vif1PackedUnpacks() {
    static const bool on = [] {
        // Default ON since 2026-12-06 (P1: JOINED pixel 5x + native 63/63 exact, 1080/120 105.2 vs 103.1 pics/s,
        // stage 1 42-44 -> 19-20 % busy, stage 2's copies 12.9 -> 5.9 %); PS2HOST_VIF1_PACKED=0 off.
        const char* e = std::getenv("PS2HOST_VIF1_PACKED");
        return !(e && *e == '0');
    }();
    return on;
}

void Vif1ForwardUnpack(const Vif1PlainUnpack& p, const u32* words, u32 elements) {
    FlushShadow();                                      // (what the shadow holds was written first)
    const u32 per = p.format == 0xC ? 4 : (p.format == 0xD || p.format == 0x4) ? 2 : 1;
    Vif1PlainUnpack piece = p;
    while (elements) {
        const u32 n = std::min(elements, Stage2::kDirectRun / per);
        u32* e = g_stage2->Reserve(1 + Stage2::kUnpackHeader + n * per);
        e[0] = Stage2::kUnpack << 24 | (Stage2::kUnpackHeader + n * per);
        e[1] = piece.format | (piece.zero_extend ? 1u << 8 : 0u) | (piece.offset ? 1u << 9 : 0u);
        e[2] = piece.address;
        e[3] = piece.k;
        e[4] = piece.wl;
        e[5] = piece.cl;
        for (int f = 0; f < 4; ++f) e[6 + f] = piece.row[f];
        e[10] = n;
        std::memcpy(e + 1 + Stage2::kUnpackHeader, words, std::size_t(n) * per * 4);
        g_stage2->Publish(1 + Stage2::kUnpackHeader + n * per);
        words += n * per;
        elements -= n;
        piece.k += n;
    }
}

void Vif1ForwardStart(u32 pc, bool resume, u32 top, u32 itop) {
    FlushShadow();
    u32* e = g_stage2->Reserve(1 + 4);
    e[0] = Stage2::kStart << 24 | 4;
    e[1] = pc;
    e[2] = resume ? 1u : 0u;
    e[3] = top;
    e[4] = itop;
    g_stage2->Publish(5);
}

void Vif1ForwardMicro(u32 at, u32 word) {
    FlushShadow();
    u32* e = g_stage2->Reserve(1 + 2);
    e[0] = Stage2::kMicro << 24 | 2;
    e[1] = at;
    e[2] = word;
    g_stage2->Publish(3);
}

void Vif1ForwardDirect(const std::function<void(const u32*, u32, u32)>* sink, const u32* words, u32 count, u32 from) {
    FlushShadow();
    while (count) {
        const u32 run = count < Stage2::kDirectRun ? count : Stage2::kDirectRun;
        u32* e = g_stage2->Reserve(1 + 3 + run);
        e[0] = Stage2::kDirect << 24 | (3 + run);
        std::memcpy(e + 1, &sink, sizeof sink);
        e[3] = from;
        std::memcpy(e + 4, words, std::size_t(run) * 4);
        g_stage2->Publish(4 + run);
        words += run;
        count -= run;
        from += 4 * run;
    }
}

void Vif1WaitMicroseconds(u64* join, u64* frame, u64* full) {
    *join = g_join_us.load();
    *frame = g_frame_wait_us.load();
    *full = g_full_us.load();
}

void Vif1IdleCounts(u64* empties, u64* idle_us, u64* wake_us) {
    *empties = g_worker ? g_worker->empties.load() : 0;
    *idle_us = g_worker ? g_worker->idle_us.load() : 0;
    *wake_us = g_worker ? g_worker->wake_us.load() : 0;
}

void Vif1Run(std::function<void()> command) {
    if (!Vif1Async() || t_on_worker) {
        command();
        return;
    }
    Worker& w = *g_worker;
    std::unique_lock<std::mutex> lock(w.mutex);
    if (w.pending.load() >= kMaxQueued) {
        Timed timed(Section::GsWait);
        Waited waited{g_full_us};
        w.drained.wait(lock, [&] { return w.pending.load() < kMaxQueued / 2; });
    }
    ++w.pending;
    if (w.queue.empty()) w.queued_at = std::chrono::steady_clock::now();
    w.queue.push_back(std::move(command));
    lock.unlock();
    w.wake.notify_one();
    if (Joined()) JoinVif1("joined");
}

void Vif1RunFrame(std::function<void()> command) {
    if (!g_worker || t_on_worker) {
        command();
        return;
    }
    Worker& w = *g_worker;
    // The worker at most kFramesBehind frames behind the EE: what is shown
    // lags what the game has done by no more (input to picture), and the EE
    // waits for the worker, not the other way round.
    // PS2HOST_VIF1_FRAMES_BEHIND=n: another depth (a frame more absorbs a stage's late frame, a frame more lag).
    static const int kFramesBehind = [] {
        const char* e = std::getenv("PS2HOST_VIF1_FRAMES_BEHIND");
        const int n = e ? std::atoi(e) : 0;
        return n >= 1 && n <= 8 ? n : 2;
    }();
    if (w.frames.load() >= kFramesBehind) {
        Timed timed(Section::GsWait);
        Waited waited{g_frame_wait_us};
        std::unique_lock<std::mutex> lock(w.mutex);
        w.drained.wait(lock, [&] { return w.frames.load() < kFramesBehind; });
    }
    ++w.frames;
    Vif1Run([&w, command = std::move(command)] {
        // (With the split the frame's end is stage 2's: what it shows comes after all VU1's drawing - counted
        //  down there, the EE told then.)
        Vif1Forward([&w, command] {
            command();
            --w.frames;
            if (g_stage2) {
                { std::lock_guard<std::mutex> lock(w.mutex); }
                w.drained.notify_all();
            }
        });
    });
}

namespace {

// PS2HOST_JOIN_LOG: the EE's waits for the worker by what waited (a memory
// read or write by its address), at exit - where to look when --frame-times
// shows the EE waiting.
std::mutex g_join_log_mutex;
std::map<std::pair<std::string, u32>, std::pair<u64, u64>> g_join_log;     // joins, microseconds

void LogJoin(const char* why, u32 address, u64 us) {
    std::lock_guard<std::mutex> lock(g_join_log_mutex);
    if (g_join_log.empty())
        std::atexit([] {
            for (const auto& [key, joins] : g_join_log)
                std::fprintf(stderr, "[join] %s %08X: %llu joins, %llu us\n", key.first.c_str(), unsigned(key.second),
                             (unsigned long long)joins.first, (unsigned long long)joins.second);
        });
    auto& joins = g_join_log[{why ? why : "?", address}];
    ++joins.first;
    joins.second += us;
}

}  // namespace

void JoinVif1(const char* why, u32 address) {
    if (!g_worker || t_on_worker) return;
    Worker& w = *g_worker;
    if (w.pending.load(std::memory_order_acquire) != 0) {
        Timed timed(Section::GsWait);
        const auto began = std::chrono::steady_clock::now();
        {
            std::unique_lock<std::mutex> lock(w.mutex);
            w.drained.wait(lock, [&] { return w.pending.load() == 0; });
        }
        if (g_stage2) g_stage2->Drain();
        const u64 ns = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now() - began).count());
        const u64 us = ns / 1000;
        g_join_us += us;
        g_join_ns.fetch_add(ns, std::memory_order_relaxed);
        static const bool log = std::getenv("PS2HOST_JOIN_LOG") != nullptr;
        if (log) LogJoin(why, address, us);
    } else if (g_stage2 && g_stage2->Busy()) {
        Timed timed(Section::GsWait);
        const auto began = std::chrono::steady_clock::now();
        g_stage2->Drain();
        const u64 ns = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now() - began).count());
        g_join_us += ns / 1000;
        g_join_ns.fetch_add(ns, std::memory_order_relaxed);
    }
    Rethrow(w);
    if (g_stage2) g_stage2->Rethrow();
}

}  // namespace ps2host
