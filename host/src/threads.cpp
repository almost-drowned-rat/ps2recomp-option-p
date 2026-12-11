/*
 * EE threads, semaphores and interrupts, as the EE kernel schedules them.
 *
 * Each guest thread is a host fiber with its own register context and native
 * stack; translated code takes its context as an argument, so it runs unchanged
 * on any of them. Scheduling follows the kernel: the ready thread with the best
 * (lowest) priority runs, first-come among equals, and keeps running until it
 * blocks (WaitSema on zero, SleepThread), yields (RotateThreadReadyQueue), exits,
 * or makes a better thread ready - there is no time slicing.
 *
 * Interrupts run the handlers the game registered, in interrupt context, at a
 * safe point: the running thread's next loop head (lifted::loop_head_hook, which
 * a spent budget reaches - the host spends it to get control there), or between
 * threads. Two sources:
 *   - DMA completion (PostDmac), posted by the transfer and delivered after the
 *     store that started it, since code goes on to set up for its interrupt;
 *   - the vertical blank, start and end, 60 times a second in real time, as the
 *     display raises it whatever the processor is doing - code busy-waiting on
 *     work a vblank handler does depends on it. When every thread waits, frames
 *     are delivered at once instead, so idle time costs nothing. Runs with an
 *     explicit --budget have no real-time vblank, so they are deterministic.
 * If no thread becomes ready even after many frames, the program is deadlocked
 * here, and the run stops with each thread's state in the report.
 *
 * A fault inside a fiber cannot unwind across fibers, so it is caught there and
 * rethrown by the scheduler, on the host's own stack.
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <cstdio>
#include <exception>
#include <thread>
#include <map>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "ps2host/host.h"
#include "ps2host/timeline.h"
#include "ps2host/iop_vm.h"
#include "ps2host/memory.h"
#include "ps2host/run.h"
#include "ps2host/profile.h"
#include "ps2host/settings.h"
#include "ps2platform/platform.h"

namespace ps2host {

using ps2platform::CreateFiber;
using ps2platform::DeleteFiber;
using ps2platform::Fiber;
using ps2platform::SwitchFiber;

namespace {

// FrameWait: a host wait (SleepUntilNextFrame) - asleep until the next vertical blank, not a guest sleep (the
// game's WakeupThread only counts a wakeup for later, as for a running thread).
// EventWait: a host wait (SleepUntilNextInterrupt) - asleep until the next interrupt delivered (any handler run:
// a blank, a timer, a DMA channel, the IOP's answer, an alarm), as a library's wait on its interrupt's semaphore.
enum class State { Dormant, Ready, Running, Waiting, Sleeping, FrameWait, EventWait };

// Interrupts delivered so far (RunHandlers, alarms, blanks): what an EventWait waits to see change.
u64 g_interrupts_delivered = 0;

const char* StateName(State s) {
    switch (s) {
        case State::Dormant: return "dormant";
        case State::Ready: return "ready";
        case State::Running: return "running";
        case State::Waiting: return "waiting on a semaphore";
        case State::Sleeping: return "sleeping";
        case State::FrameWait: return "waiting for the next frame (a host wait)";
        case State::EventWait: return "waiting for the next interrupt (a host wait)";
    }
    return "?";
}

struct Thread {
    u32 id = 0;
    u32 entry = 0, stack = 0, stack_size = 0, gp = 0;
    s32 priority = 0;
    s32 initial_priority = 0;       // CreateThread's, for ReferThreadStatus
    State state = State::Dormant;
    u64 queued = 0;                 // order among ready threads of equal priority
    u64 interrupts_seen = 0;        // EventWait: g_interrupts_delivered when it went to sleep
    u32 waiting_on = 0;             // the semaphore, while Waiting
    s32 wakeups = 0;                // WakeupThread calls not yet consumed by a sleep
    bool suspended = false;         // SuspendThread: not run, whatever its state, until resumed
    // SuspendThread on itself: the console's kernel takes it (the result is the id) and
    // reports the running thread suspended (0x08) until it is next scheduled; it runs on.
    bool suspended_running = false;
    bool deleted = false;           // ExitDeleteThread: gone, freed once off its fiber
    u64 runs = 0;                  // times the scheduler switched to it, for the report
    lifted::Context context = NewContext();
    std::vector<u32> calls;         // the guest call stack, for the report
    Fiber* fiber = nullptr;         // the fiber it runs on now (a coroutine's, while one runs)
    // Guest coroutines (run.h): the thread's own fiber while one of them runs,
    // which runs, and the thread's own call stack meanwhile.
    Fiber* home = nullptr;
    Coroutine* coroutine = nullptr;
    std::vector<u32> home_calls;
};

}  // namespace

struct Coroutine {
    Fiber* fiber = nullptr;
    std::function<void()> body;
    std::vector<u32> calls;         // its guest call stack, while it is not running
    bool finished = false;
};

namespace {

struct Semaphore {
    s32 count = 0, max = 0;
};

struct Handler {
    u32 cause, function, argument;      // cause: the INTC cause, or the DMA channel
};

// Handlers in the order the kernel runs them (ps2autotests kernel/ee/interrupt, M8 2026-11-14): Add's
// `next` -1 puts one last, 0 first, another handler's id just before that one.
struct HandlerList {
    std::map<u32, Handler> by_id;
    std::vector<u32> order;
    void Add(u32 id, const Handler& h, s32 next) {
        by_id[id] = h;
        auto at = order.end();
        if (next == 0) at = order.begin();
        else if (next > 0) at = std::find(order.begin(), order.end(), u32(next));
        order.insert(at, id);
    }
    void Remove(u32 id) {
        by_id.erase(id);
        order.erase(std::remove(order.begin(), order.end(), id), order.end());
    }
};

// INTC causes the frame delivers: vertical blank start and end.
constexpr u32 kVblankStart = 2, kVblankEnd = 3;
// The stack interrupt handlers and alarm callbacks run on: the top of the kernel's own 512 KB (0x00000000-0x0007FFFF,
// where no program is loaded), as the console's kernel keeps its interrupt stack there. It was 0x01F80000 - the
// program's own RAM: God of War II builds a DMA packet across it at its title (0x01F7FE40, 0xCC3 quadwords) that
// its catapult calls again; each blank's handlers wrote their frames into it and the VIF met vertex data where its
// codes were (the hang on the way to the first save point; P, 2026-12-01).
constexpr u32 kInterruptStack = 0x00080000u;
// Frames that may pass with every thread waiting before the run is called stuck.
constexpr u64 kIdleFrames = 600;

struct Scheduler {
    std::map<u32, std::unique_ptr<Thread>> threads;
    u32 next_thread = 1;
    Thread* current = nullptr;
    Fiber* host_fiber = nullptr;
    u64 counter = 0;
    std::exception_ptr stop;
    std::map<u32, Semaphore> semaphores;
    u32 next_semaphore = 1;
    HandlerList handlers;                   // INTC handlers
    HandlerList dmac_handlers;              // DMA-completion handlers
    u32 next_handler = 1;
    u32 intc_mask = 0;
    u32 dmac_mask = 0;
    s64 loop_budget = 0;
    u64 frames = 0;
    bool in_interrupt = false;
    lifted::Context interrupt_context = NewContext();
    u32 pending_dmac = 0;                   // channels whose interrupt waits
    u32 dmac_missed = 0;                    // channels that ended while their interrupt was off
    bool realtime = false;                  // a vblank timer runs (unlimited budget)
    // --virtual-time: the scheduler keeps the clock. A thread runs a slice of
    // loop iterations at a time; each slice is a fixed span of time.
    bool virtual_time = false;
    u64 next_vblank_ns = 0;
    std::atomic<bool> vblank_due{false};    // set by the timer, taken by LoopHead
    std::atomic<u32> vblank_owed{0};        // real time: more that came while one was due (TakeVblank)
    std::atomic<bool> timer_due{false};     // an EE timer's interrupt time has come
    std::atomic<lifted::Context*> running{nullptr};     // the thread on the processor
    bool delivery_requested = false;        // the current thread's budget was zeroed
    s64 saved_budget = 0;                   // ...and this is what it was
    std::vector<u32> interrupt_calls;
    // SetAlarm: a callback after a number of horizontal blanks (15,734 a
    // second, NTSC), run in interrupt context when the host clock passes it.
    // The timer thread wakes for the next one, as for a timer interrupt.
    struct Alarm { u32 callback, common, time; u64 due_ns; };
    std::map<s32, Alarm> alarms;
    s32 next_alarm = 1;
    std::mutex alarms_lock;                 // the timer thread reads the next due time
};

// From a pointer set when it is first made, as GuestMemory (memory.h): reached
// on every guest call (CurrentCalls), and a function-local static's guard
// each time was 5.7% of the EE thread in ZOE's movies (M3, 2026-11-12).
std::atomic<Scheduler*> g_scheduler{nullptr};

Scheduler& SFirst() {
    static Scheduler scheduler;
    g_scheduler.store(&scheduler, std::memory_order_relaxed);
    return scheduler;
}

inline Scheduler& S() {
    Scheduler* s = g_scheduler.load(std::memory_order_relaxed);
    return s ? *s : SFirst();
}

void MakeReady(Thread& t) {
    t.state = State::Ready;
    t.queued = ++S().counter;
}

Thread* Find(u32 id) {
    auto found = S().threads.find(id);
    return found == S().threads.end() || found->second->deleted ? nullptr : found->second.get();
}

// A thread ends (ExitThread, or returning from its entry): dormant, its priority the initial one
// again (ps2autotests kernel/ee/thread/exit, M8 2026-11-14).
void EndThread(Thread& t) {
    t.state = State::Dormant;
    t.priority = t.initial_priority;
}

// Give the processor back to the scheduler; returns when this thread runs again.
void GiveWay() {
    Scheduler& s = S();
    if (s.in_interrupt || !s.current) return;     // handlers never block
    SwitchFiber(s.host_fiber);
}

// Called after a thread became ready: run it now if it is better than this one.
void Preempt(Thread& woken) {
    Scheduler& s = S();
    if (s.in_interrupt || !s.current || woken.priority >= s.current->priority) return;
    MakeReady(*s.current);
    GiveWay();
}

void ThreadMain(void* parameter) {
    Thread& t = *static_cast<Thread*>(parameter);
    try {
        Dispatch(t.context, t.entry);
        EndThread(t);                           // returning from its entry ends a thread
    } catch (...) {
        S().stop = std::current_exception();
    }
    SwitchFiber(S().host_fiber);                // never resumed
}

Thread* PickReady() {
    Thread* best = nullptr;
    // Host waits for an interrupt (SleepUntilNextInterrupt): ready once one was delivered since.
    for (auto& [id, t] : S().threads)
        if (t->state == State::EventWait && t->interrupts_seen != g_interrupts_delivered) MakeReady(*t);
    for (auto& [id, t] : S().threads) {
        if (t->state != State::Ready || t->suspended) continue;
        if (!best || t->priority < best->priority ||
            (t->priority == best->priority && t->queued < best->queued))
            best = t.get();
    }
    return best;
}

// Run the handlers registered for `cause` among `handlers`, in interrupt context.
// A handler that returns a negative value ends the chain: the later ones do not run.
bool RunHandlers(const HandlerList& handlers, u32 cause) {
    Scheduler& s = S();
    bool ran = false;
    ++g_interrupts_delivered;
    const std::vector<u32> order = handlers.order;      // a handler may add or remove handlers
    for (u32 id : order) {
        auto found = handlers.by_id.find(id);
        if (found == handlers.by_id.end()) continue;
        const Handler h = found->second;
        if (h.cause != cause) continue;
        lifted::Context& c = s.interrupt_context;
        c.r[4] = cause;
        c.r[5] = h.argument;
        c.r[29] = kInterruptStack;              // an interrupt stack clear of the threads' (and the program's)
        c.r[31] = 0;
        // The kernel leaves $gp as the interrupted code had it: the program's.
        if (s.current) c.r[28] = s.current->context.r[28];
        else if (!s.threads.empty()) c.r[28] = s.threads.begin()->second->context.r[28];
        c.budget = StopRequested() ? -1 : s.loop_budget;     // a handler stops too
        c.r[2] = 0;                             // a handler that sets no result lets the next run
        const bool nested = s.in_interrupt;
        s.in_interrupt = true;
        Dispatch(c, h.function);
        s.in_interrupt = nested;
        ran = true;
        if (s32(c.r[2]) < 0) break;
    }
    return ran;
}

// Alarms whose time has come: each callback(id, time, common), in interrupt
// context, once.
u64 NowNs() { return ClockNs(); }

bool DeliverAlarms() {
    Scheduler& s = S();
    bool ran = false;
    for (;;) {
        s32 id = 0;
        Scheduler::Alarm alarm{};
        {
            std::lock_guard<std::mutex> hold(s.alarms_lock);
            const u64 now = NowNs();
            auto it = s.alarms.begin();
            while (it != s.alarms.end() && it->second.due_ns > now) ++it;
            if (it == s.alarms.end()) break;
            id = it->first;
            alarm = it->second;
            s.alarms.erase(it);
        }
        lifted::Context& c = s.interrupt_context;
        c.r[4] = u64(s64(id));
        c.r[5] = alarm.time;
        c.r[6] = alarm.common;
        c.r[29] = kInterruptStack;
        c.r[31] = 0;
        if (s.current) c.r[28] = s.current->context.r[28];
        else if (!s.threads.empty()) c.r[28] = s.threads.begin()->second->context.r[28];
        c.budget = StopRequested() ? -1 : s.loop_budget;
        const bool nested = s.in_interrupt;
        s.in_interrupt = true;
        ++g_interrupts_delivered;
        Dispatch(c, alarm.callback);
        s.in_interrupt = nested;
        ran = true;
    }
    return ran;
}

// Host time to the next alarm, < 0 when none is set.
s64 NanosToNextAlarm() {
    Scheduler& s = S();
    std::lock_guard<std::mutex> hold(s.alarms_lock);
    if (s.alarms.empty()) return -1;
    u64 next = ~u64(0);
    for (const auto& [id, a] : s.alarms) next = std::min(next, a.due_ns);
    const u64 now = NowNs();
    return next > now ? s64(next - now) : 0;
}

void StartRealTime();
u64 g_real_time_from = 0;               // SetRealTimeFrom

// INTC_STAT (0x1000F000): the causes raised since the game last cleared them
// (writing 1 clears). libgraph's sceGsSyncV clears VBLANK_START and polls for
// it - read as plain memory, the 1 it wrote, it never waited: Mister Mosquito's
// main loop ran five times a frame, its clocks with it.
std::atomic<u32> g_intc_stat{0};

using ps2platform::SleepUntil;          // to a tenth of a millisecond or so (platform.h)
bool g_paced = false;                   // SetPaced
// LastVblankNs: the real-time timer's blank (steady clock), or with a virtual clock the blank's own time - frames
// x NTSC's period, the same in a recording and its replay. Without it a virtual-time run (a recorded session)
// read 0 forever: ZOE's Shows3d / SelectAllowed never true - SELECT's menu never opened, the HUD placed as a 2D
// screen's (the maintainer 2026-11-24).
std::atomic<u64> g_last_vblank_ns{0};
std::atomic<u64> g_guest_frame{0};        // GuestFrame's

// One frame's interrupts, delivered to the handlers registered for them.
bool DeliverFrame() {
    Scheduler& s = S();
    ++s.frames;
    g_guest_frame.store(s.frames, std::memory_order_relaxed);
    ++g_interrupts_delivered;                   // the blank, handlers or not
    if (g_paced && s.virtual_time) {
        // No sooner than the display's next blank (NTSC's 59.94 a second): the
        // run stays exact, only slowed to where it can be played.
        static auto next = std::chrono::steady_clock::now();
        const u64 blank_ns = GuestBlankNs();
        next += std::chrono::nanoseconds(blank_ns == 16683333u ? 16683350u : blank_ns);     // (NTSC's as ever)
        const auto now = std::chrono::steady_clock::now();
        if (next < now - std::chrono::milliseconds(100)) next = now;   // fell behind: no catching up
        SleepUntil(next);
    }
    // (A guest rate changed mid-run moves this grid; only the HUD's "recently" tests read it.)
    if (s.virtual_time) {
        const u64 blank_ns = GuestBlankNs();
        g_last_vblank_ns.store(u64(s.frames) * (blank_ns == 16683333u ? 16683334u : blank_ns),   // (NTSC's as ever)
                               std::memory_order_relaxed);
    }
    g_intc_stat.fetch_or((1u << kVblankStart) | (1u << kVblankEnd), std::memory_order_relaxed);
    KernelVblank(s.frames);                    // SetVSyncFlag's words, with the blank's INTC bit
    if (s.virtual_time && g_real_time_from && s.frames >= g_real_time_from) StartRealTime();
    {
        Timed timed(Section::Iop);
        iop::Run();                         // the IOP's timers and sound interrupts
    }
    FrameDone(s.frames);
    bool ran = false;
    for (u32 cause : {kVblankStart, kVblankEnd})
        if (s.intc_mask & (1u << cause)) ran |= RunHandlers(s.handlers, cause);
    ran |= DeliverAlarms();
    // Host waits for the next frame (SleepUntilNextFrame): ready now, after the frame's interrupts.
    for (auto& [id, t] : s.threads)
        if (t->state == State::FrameWait) {
            MakeReady(*t);
            ran = true;
        }
    return ran;
}

void DeliverPendingDmac() {
    Scheduler& s = S();
    while (s.pending_dmac) {
        u32 channel = 0;
        while (!((s.pending_dmac >> channel) & 1)) ++channel;
        s.pending_dmac &= s.pending_dmac - 1;
        RaiseDmac(channel);
    }
}

// PostIntc's causes, raised from another thread (VIF1's worker), delivered here between threads.
std::atomic<u32> g_posted_intc{0};
void DeliverPostedIntc() {
    u32 posted = g_posted_intc.exchange(0, std::memory_order_acq_rel);
    while (posted) {
        u32 cause = 0;
        while (!((posted >> cause) & 1)) ++cause;
        posted &= posted - 1;
        RaiseIntc(cause);
    }
}

void SpendBudget(lifted::Context& c) {
    *static_cast<volatile u32*>(&c.attention) = 1;   // read at its next loop head (lifted::Tick)
    reinterpret_cast<std::atomic<s64>*>(&c.budget)->store(0);
}

std::atomic<u64> g_lost_vblanks{0};
std::atomic<u64> g_idle_ns{0};      // real time: the EE asleep, every thread waiting (--frame-times)

// The EE's wait, on the profiler's timeline (timeline.h).
void IdleSpan(std::chrono::steady_clock::time_point from) {
    if (!timeline::On()) return;
    const u64 from_ns = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(from.time_since_epoch()).count());
    timeline::Span("idle", from_ns, timeline::Now());
}
bool g_vif1_worker_wanted = true;   // --vif1-sync turns it off

// A vertical blank that comes while the last is still undelivered is owed,
// not dropped: the game counts blanks for its time (a movie's pictures
// among it) while the sound keeps the real clock, so each one lost put the
// picture further behind. Up to this many wait; past them the EE is that far
// behind, and they are lost (--frame-times counts them).
constexpr u32 kOwedVblanks = 3;

// The timer thread, stopped and joined as the process exits: left running,
// it read the scheduler while the statics were being destroyed (a crash at
// exit, after the run's report).
std::atomic<bool> g_timer_stop{false};
std::thread& TimerThread() {
    static std::thread thread;
    return thread;
}
std::thread& DisplayThread();
void StopTimer() {
    g_timer_stop = true;
    if (TimerThread().joinable()) TimerThread().join();
    if (DisplayThread().joinable()) DisplayThread().join();    // (its wait ends within a refresh, 100 ms at most)
}

// Takes a due vertical blank, leaving the next one due at once if one is owed.
// PS2HOST_HITCH: when the last blank came due (the timer's), to tell how
// late the EE took it - and what it did meanwhile, for the sampler.
std::atomic<u64> g_blank_due_ns{0};
const bool g_hitch_blanks = std::getenv("PS2HOST_HITCH") != nullptr;

bool TakeVblank(Scheduler& s) {
    if (!s.vblank_due.exchange(false)) return false;
    if (g_hitch_blanks) {
        const u64 due = g_blank_due_ns.load(std::memory_order_relaxed), now = ClockNs();
        if (due && now > due + 4'000'000) {
            // The sampler's times are the steady clock's, which the host's
            // clock is not after --real-time-from (it carries on from the
            // virtual one): the same span, ending now on the steady clock.
            const u64 steady = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now().time_since_epoch()).count());
            SampleOnly(steady - (now - due) + 500'000, steady);
            std::fprintf(stderr, "[hitch] a blank taken %.1f ms late\n", (now - due) / 1e6);
        }
        g_blank_due_ns.store(0, std::memory_order_relaxed);
    }
    u32 owed = s.vblank_owed.load();
    while (owed && !s.vblank_owed.compare_exchange_weak(owed, owed - 1)) {
    }
    if (owed) s.vblank_due = true;
    return true;
}

// Raises the vertical blank in real time: marks a frame due and spends the
// running thread's budget, so its next loop head delivers it. Windows sleeps
// to its timer's resolution (15.6 ms unless raised; the scheduler raises it
// to 1 ms in real time), so the thread sleeps to just short of the moment
// and yields to it: a blank two milliseconds late was a blank the EE took
// with the next, and lost.
//
// A spend can itself be lost: the EE's own decrement of its budget (a loop
// head's, not atomic) or a loop head's new budget written over it. The
// blank then waited for the next one's spend - a whole period late, a
// picture held a frame longer (Burnout 3's race: one in ten frames, the EE
// spinning in its packet wait all the while). So while a blank or a timer
// interrupt waits to be taken, the budget is spent again every half
// millisecond.
std::atomic<unsigned> g_fast_forward{1};    // SetFastForward
std::atomic<u64> g_fast_until{0};           // SetFastUntil: blanks faster before this frame...
std::atomic<unsigned> g_fast_until_factor{8};   // ...this many times
std::atomic<int> g_interrupt_waits{0};      // InterruptWait
// Counted up as the timer marks a blank or a timer due (or looks at the EE's
// loop heads): what an idle loop's wait sleeps on (WaitOnAddress), woken at
// once - a sleep of 200 us was a millisecond or more, the frame late with it.
std::atomic<u32> g_timer_seq{0};
void TimerTick() {
    g_timer_seq.fetch_add(1, std::memory_order_release);
    ps2platform::WakeAll(g_timer_seq);
}

/* Whether a deadline may be waited for by spinning its last stretch (a
   sleep's wake-up can be late by a little): only with cores to spare - more
   than three for the process. With fewer, a time-critical thread spinning
   takes a core the game's threads need, the game falls behind, and the
   timer, retrying the blank it has not taken, spins the more: on two cores
   the race lost a third of its blanks and stopped for seconds at a time.
   There the high-resolution timer's sleep is the whole wait.
   PS2HOST_SPIN=0 or 1 decides instead. Looked at again now and then (the
   process's cores can change). */
bool SpareCores() {
    static const char* forced = std::getenv("PS2HOST_SPIN");
    if (forced) return forced[0] == '1';
    static std::atomic<int> looks{0};
    static std::atomic<bool> spare{true};
    if (looks.fetch_add(1, std::memory_order_relaxed) % 64 == 0)
        spare.store(ps2platform::ProcessCores() >= 4, std::memory_order_relaxed);
    return spare.load(std::memory_order_relaxed);
}

// FRAME PACING's DISPLAY source (FramePacingDisplaySource): the display's own blanks, watched by a thread of their
// own (ps2platform::WaitDisplayVblank) - the last one's time, its count, the refresh period measured. The timer
// below then puts each guest blank on every n-th of them (n = the display's rate / 59.94: 1 at 60 Hz, 2 at 120 Hz),
// predicted from the last one seen; the 59.94 Hz timer whenever they do not come (the app in the background) or the
// rate fits no n (a 75 or 144 Hz display).
struct DisplayClock {
    std::mutex mutex;
    u64 last_ns = 0;        // the last blank seen (steady clock)
    u64 seq = 0;            // blanks counted (missed ones too, by their time)
    double period_ns = 0;   // the refresh period, measured
    int samples = 0;        // blanks in a row at that period
};
DisplayClock g_display_clock;
std::thread& DisplayThread() {
    static std::thread thread;
    return thread;
}

void WatchDisplayBlanks() {
    if (!ps2platform::OpenDisplayVblank()) {
        std::fprintf(stderr, "[pacing] no display vblank here - the 59.94 Hz timer\n");
        return;
    }
    timeline::NameThread("display blanks");
    while (!StopRequested() && !g_timer_stop) {
        u64 t = 0;
        if (!ps2platform::WaitDisplayVblank(&t)) {
            std::lock_guard<std::mutex> lock(g_display_clock.mutex);
            g_display_clock.samples = 0;
            continue;
        }
        std::lock_guard<std::mutex> lock(g_display_clock.mutex);
        DisplayClock& d = g_display_clock;
        if (d.last_ns && t > d.last_ns) {
            const double dt = double(t - d.last_ns);
            if (d.period_ns <= 0) {
                if (dt > 2.5e6 && dt < 45e6) d.period_ns = dt;
            } else {
                const long long k = std::max(1LL, std::llround(dt / d.period_ns));
                const double one = dt / double(k);
                if (std::abs(one - d.period_ns) < d.period_ns * 0.25) {
                    d.period_ns += (one - d.period_ns) / 32.0;
                    ++d.samples;
                } else {
                    d.period_ns = dt;       // another rate: measured again
                    d.samples = 0;
                }
                d.seq += u64(k - 1);
            }
        }
        ++d.seq;
        d.last_ns = t;
    }
}

// The time of the guest blank after `prev_ns` (the one just raised) on the display's: true with it in *next_ns,
// false when the timer should go on (no display blanks, or a rate no whole n fits).
bool DisplayBlankAfter(u64 prev_ns, u64* next_ns) {
    static u64 target = 0;          // the display blank the last guest blank was put on
    static int locked_n = -1;       // for the log: the n in use, 0 the timer
    const u64 now = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count());
    int n = 0;
    u64 last = 0, seq = 0;
    double period = 0;
    {
        std::lock_guard<std::mutex> lock(g_display_clock.mutex);
        const DisplayClock& d = g_display_clock;
        if (d.samples >= 60 && d.period_ns > 0 && now < d.last_ns + u64(3 * d.period_ns)) {
            const double hz = 1e9 / d.period_ns, guest = GuestHz();     // (59.94, or the port's guest rate)
            const long long k = std::llround(hz / guest);
            if (k >= 1 && k <= 4 && std::abs(hz / double(k) - guest) < guest * 0.01) n = int(k);
        }
        last = d.last_ns;
        seq = d.seq;
        period = d.period_ns;
    }
    if (n != locked_n) {
        if (n) std::fprintf(stderr, "[pacing] the guest's blank on the display's: every %d of %.2f Hz\n", n, 1e9 / period);
        else if (locked_n > 0) std::fprintf(stderr, "[pacing] the display's blanks stopped or changed - the 59.94 Hz timer\n");
        if (locked_n != n) target = 0;
        locked_n = n;
    }
    if (!n) return false;
    // The display blank nearest the one just raised, unless we follow them already; then n on.
    const auto at = [&](u64 s) { return double(last) + (double(s) - double(seq)) * period; };
    if (!target || std::abs(at(target) - double(prev_ns)) > period / 2)
        target = u64(std::max(1.0, double(seq) + std::round((double(prev_ns) - double(last)) / period)));
    target += u64(n);
    // Behind (a stall): from the next display blank on.
    if (at(target) < double(now) - period) target = seq + u64(std::max(1.0, std::ceil((double(now) - double(last)) / period)));
    *next_ns = u64(std::max(0.0, at(target)));
    return true;
}

void VblankTimer() {
    using clock = std::chrono::steady_clock;
    // NTSC's 59.94 Hz, or the port's guest rate (GuestHz: God of War II's 120 Hz), read again each blank.
    const auto timer_period = [] {      // (NTSC's 16683 us as ever)
        const u64 ns = GuestBlankNs();
        return std::chrono::duration_cast<clock::duration>(std::chrono::nanoseconds(ns == 16683333u ? 16683000u : ns));
    };
    auto period = timer_period();
    const auto margin = std::chrono::microseconds(700);    // the precise sleep's (SleepUntil), then a spin
    auto next = clock::now() + period;
    const bool display_source = FramePacingDisplaySource();
    std::fprintf(stderr, "[pacing] frame pacing %s (%s source, %s pictures)\n", FramePacingSetting().c_str(),
                 display_source ? "display" : "timer", FramePacingPaced() ? "paced" : "immediate");
    if (display_source && !DisplayThread().joinable()) {
        DisplayThread() = std::thread(WatchDisplayBlanks);      // (joined by StopTimer)
    }
    while (!StopRequested() && !g_timer_stop) {
        // Sleep to the next vertical blank, or to an EE timer's interrupt if that
        // comes first.
        Scheduler& s = S();
        auto wake = next;
        s64 timer = NanosToNextTimerEvent();
        const s64 alarm = NanosToNextAlarm();
        if (alarm >= 0 && (timer < 0 || alarm < timer)) timer = alarm;
        // A timer interrupt marked due and not yet taken is due "now" until
        // the EE takes it: waking for it again at once was this thread - the
        // highest priority - spinning until the EE got to run. On two cores
        // that held one while the EE, the GS and VIF1 shared the other: the
        // race lost blanks by the thousand and stopped for seconds. It waits
        // as a blank not yet taken does, the half millisecond's retry.
        if (timer >= 0 && timer < 500000 && s.timer_due.load()) timer = 500000;
        const auto timer_at = timer >= 0 ? clock::now() + std::chrono::nanoseconds(timer) : clock::time_point::max();
        wake = std::min(wake, timer_at);
        const bool untaken = s.vblank_due.load() || s.timer_due.load();
        const auto retry_at = clock::now() + std::chrono::microseconds(500);
        const bool retrying = untaken && retry_at < wake;
        if (retrying) wake = retry_at;
        // Far from the next event, while the EE is in a function that waits
        // for an interrupt (InterruptWait): a look at its loop heads every
        // millisecond meanwhile (a plain sleep, not the precise wait below) -
        // its idle loop (AddIdleLoop) then waits there asleep, not spinning a
        // core through the rest of its frame (LoopHead). Not otherwise: a
        // look at the loop heads of busy code cost the race a fifth of a core.
        const auto poke_at = clock::now() + std::chrono::milliseconds(1);
        if (g_interrupt_waits.load(std::memory_order_relaxed) > 0 && poke_at + margin < wake) {
            std::this_thread::sleep_until(poke_at);
            if (lifted::Context* c = s.running.load()) SpendBudget(*c);
            TimerTick();
            continue;
        }
        // A retry for what the EE has not taken is a look again, not a
        // deadline: slept to (the precise sleep), not spun the last of -
        // spinning a retry's every 700 us was this thread spinning all the
        // time the EE could not take it (a third of a core in Burnout 3's
        // garage, the EE waiting there for VIF1's worker).
        // Only the blank itself is spun to (the frame's pace): an EE timer's
        // interrupt - many a frame - is slept to, the high-resolution timer's
        // half a millisecond close enough for it (spinning to each was 4% of
        // a core, the timer thread's every 700 us before them).
        const bool deadline = !(retrying && wake == retry_at) && wake == next;
        if (!SpareCores() || !deadline) {
            SleepUntil(wake);
        } else {
            if (wake - clock::now() > margin) SleepUntil(wake - margin);
            while (clock::now() < wake && !StopRequested() && !g_timer_stop) std::this_thread::yield();
        }
        if (clock::now() >= next) {
            const auto late = clock::now() - next;
            if (late > std::chrono::milliseconds(1) && timeline::On())
                timeline::Instant("blank late (us)", timeline::Now(),
                                  u64(std::chrono::duration_cast<std::chrono::microseconds>(late).count()));
            g_last_vblank_ns.store(u64(std::chrono::duration_cast<std::chrono::nanoseconds>(next.time_since_epoch()).count()),
                                   std::memory_order_relaxed);
            unsigned factor = g_fast_forward.load(std::memory_order_relaxed);
            if (S().frames < g_fast_until.load(std::memory_order_relaxed)) factor = std::max(factor, g_fast_until_factor.load(std::memory_order_relaxed));
            const auto raised = next;
            period = timer_period();
            next += factor > 1 ? period / factor : period;
            if (clock::now() >= next + period) next = clock::now() + period;   // a stall: start again from now
            // FRAME PACING DISPLAY: on the display's own blank instead (not while fast-forwarding).
            u64 display_ns = 0;
            if (display_source && factor <= 1 &&
                DisplayBlankAfter(u64(std::chrono::duration_cast<std::chrono::nanoseconds>(raised.time_since_epoch()).count()),
                                  &display_ns))
                next = clock::time_point(std::chrono::duration_cast<clock::duration>(std::chrono::nanoseconds(display_ns)));
            if (g_hitch_blanks && !s.vblank_due.load())
                g_blank_due_ns.store(ClockNs(), std::memory_order_relaxed);
            if (s.vblank_due.exchange(true)) {
                if (s.vblank_owed.load() < kOwedVblanks) s.vblank_owed.fetch_add(1);
                else {
                    g_lost_vblanks.fetch_add(1, std::memory_order_relaxed);
                    timeline::BlankLost();
                }
            }
        }
        if (timer >= 0 && (!retrying || clock::now() >= timer_at)) s.timer_due = true;
        if (lifted::Context* c = s.running.load())
            if (!retrying || s.vblank_due.load() || s.timer_due.load()) SpendBudget(*c);
        TimerTick();
    }
}

// --virtual-time: loop iterations a thread runs before the scheduler looks
// again, and the time they stand for (an iteration is some tens of
// instructions; the EE runs about 300 million a second).
constexpr s64 kSliceIterations = 20000;
constexpr u64 kNsPerIteration = 50;
// The slice under way (LoopHead): its context and the budget it began with - VirtualSliceNs's.
const lifted::Context* g_slice_context = nullptr;
s64 g_slice_budget = 0;
bool g_slice_to_blank = false;          // the slice under way was cut to end on the vertical blank
// Virtual time: whether the clock has reached the next vertical blank (GuestBlankNs apart: NTSC's, or the port's
// guest rate).
bool VblankReached() {
    Scheduler& s = S();
    const u64 now = ClockNs();
    if (now < s.next_vblank_ns) return false;
    const u64 frame_ns = GuestBlankNs();
    s.next_vblank_ns += frame_ns;
    if (s.next_vblank_ns <= now) s.next_vblank_ns = now + frame_ns;
    return true;
}

// AddIdleLoop: the loop heads a port names, and their short slice.
std::unordered_set<u32>& IdleLoops() {
    static std::unordered_set<u32> loops;
    return loops;
}
constexpr s64 kIdleSliceIterations = 256;
// DI ... EI: a thread with interrupts off is looked at again this soon, so what
// waited is delivered at the first loop head after its EI.
constexpr s64 kInterruptsOffIterations = 64;
bool g_short_slice = false;     // the running context was given that short slice

// lifted::loop_head_hook: a spent budget is either this host's request to
// deliver interrupts, or the end of the run.
void LoopHead(lifted::Context& c, u32 address) {
    Scheduler& s = S();
    c.attention = 0;                    // taken: what asked for it is looked at below
    if (StopRequested() || s.in_interrupt || !s.current || &c != &s.current->context) {
        // Which one (God of War II v0.4.0, L's Linux crashes 2026-12-06: a port's guest call on a copy of the
        // context, its budget spent by the blank timer - "a loop that did not finish within the budget").
        if (!StopRequested())
            std::fprintf(stderr, "[threads] loop head 0x%08X with its budget spent: %s\n", address,
                         s.in_interrupt ? "inside an interrupt handler"
                         : !s.current   ? "no thread current"
                                        : "a context that is not the current thread's (a port's copy?)");
        throw lifted::Abort{address, 2};
    }
    const bool idle = s.virtual_time && IdleLoops().count(address) != 0;
    // Real time in an idle loop (a game's wait for an interrupt - Burnout 3's
    // for its next picture's vertical blank, 60% of the EE's time in its
    // menus): wait for one asleep, and come back soon (a small budget). The
    // IOP runs as it did while the loop spun: at the interrupts.
    const bool realtime_idle = s.realtime && IdleLoops().count(address) != 0;
    if (realtime_idle) {
        const auto idle_from = std::chrono::steady_clock::now();
        // PS2HOST_IDLE_LOG=1: why the idle loops' waits end - entered, ended at once (no sleep), by the blank,
        // a timer, a delivery request, an IOP reply - every 600 entries (M3, 2026-11-12: ZOE's stream poll still
        // spun with its loop named).
        static const bool idle_log = std::getenv("PS2HOST_IDLE_LOG") != nullptr;
        static u64 entered = 0, at_once = 0, by[4] = {};
        bool slept = false;
        for (;;) {
            u32 seen = g_timer_seq.load(std::memory_order_acquire);
            // (a posted interrupt - the GS thread's FINISH, PostIntc - counts as a delivery: delivered below)
            const bool v = s.vblank_due, t = s.timer_due,
                       d = s.delivery_requested || g_posted_intc.load(std::memory_order_acquire) != 0,
                       i = !v && !t && !d && IopReplyPending();
            if (v || t || d || i || StopRequested()) {
                if (idle_log) {
                    ++entered;
                    if (!slept) ++at_once;
                    by[0] += v; by[1] += t; by[2] += d; by[3] += i;
                    if (entered % 600 == 0)
                        std::fprintf(stderr, "[idle] 0x%08X: %llu waits, %llu ended at once; by blank %llu, timer %llu, "
                                     "delivery %llu, IOP reply %llu\n", address, (unsigned long long)entered,
                                     (unsigned long long)at_once, (unsigned long long)by[0], (unsigned long long)by[1],
                                     (unsigned long long)by[2], (unsigned long long)by[3]);
                }
                break;
            }
            slept = true;
            ps2platform::WaitOnValue(g_timer_seq, seen, 2);
        }
        g_idle_ns.fetch_add(u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now() - idle_from).count()),
                            std::memory_order_relaxed);
        IdleSpan(idle_from);
    }
    // Virtual time: what the GS thread still has queued, done before the time passes and the posted interrupts
    // are delivered - its SIGNAL / FINISH (devices.cpp: on_event, PostIntc(0)) come from that thread, in host time.
    // A game that kicks its draw list and spins until its GS handler has seen FINISH (God of War II, 0x186C00 /
    // the DMA wait at 0x2B5870) otherwise spun - in virtual time - as long as the GS thread was behind in host
    // time: with VU1 compiled the EE got ahead, ~10 blanks a picture against 1 interpreted (P1's A/B, 2026-11-26).
    // Each slice's events now land at its end, the same in every run.
    if (s.virtual_time) SyncGs();
    if (s.virtual_time && !s.delivery_requested) {
        // A slice ran: its time passes; what that time brings is delivered. In
        // an idle loop, the time to the next event passes at once.
        u64 step = u64(g_short_slice ? kInterruptsOffIterations : kSliceIterations) * kNsPerIteration;
        // A slice cut short to end on the vertical blank (below, VirtualTimerFine): its own length.
        if (g_slice_to_blank && !g_short_slice) step = u64(g_slice_budget) * kNsPerIteration;
        g_slice_to_blank = false;
        if (idle) {
            u64 wait = s.next_vblank_ns > ClockNs() ? s.next_vblank_ns - ClockNs() : 0;
            const s64 timer = NanosToNextTimerEvent(), alarm = NanosToNextAlarm();
            if (timer >= 0) wait = std::min(wait, u64(timer));
            if (alarm >= 0) wait = std::min(wait, u64(alarm));
            step = std::max<u64>(wait, u64(kIdleSliceIterations) * kNsPerIteration);
        }
        AdvanceClock(step);
        if (VblankReached()) s.vblank_due = true;
        s.timer_due = true;                 // DeliverTimers raises only what is due
    }
    g_short_slice = false;
    // DI ... EI: no interrupt now. What is due stays due (the blank, the timers,
    // a host request) and the thread is looked at again soon; its first loop
    // head after EI delivers it. Delivered here, a vblank woke the main thread
    // inside a game's critical section and it ran first (ZOE PAL: a task freed
    // and its memory reused while a low-priority thread was walking the list).
    if (c.interrupts_off && !s.in_interrupt) {
        c.budget = StopRequested() ? -1 : kInterruptsOffIterations;
        g_short_slice = s.virtual_time;
        return;
    }
    const bool frame = TakeVblank(s);
    const bool timers = s.timer_due.exchange(false);
    const bool requested = s.delivery_requested;
    // With a real-time timer a budget can be spent for a frame another loop head
    // already took; without one, a spent budget that nobody asked for is the end.
    if (!frame && !timers && !requested && !s.realtime && !s.virtual_time) throw lifted::Abort{address, 2};
    s.delivery_requested = false;
    // A real-time idle loop gets the short slice even after a requested delivery: given the saved budget back,
    // it spun the rest of a frame before its next look at the loop head - with an event already due by then, so
    // its wait ended at once (ZOE's stream poll, PS2HOST_IDLE_LOG: 4789 of 4800 waits, ~1.6 a frame; M3
    // 2026-11-12). Virtual time unchanged.
    c.budget = realtime_idle ? kIdleSliceIterations
             : requested ? s.saved_budget
             : s.virtual_time ? (idle ? kIdleSliceIterations : kSliceIterations)
             : s.loop_budget;
    if (StopRequested()) c.budget = -1;         // the watchdog fired meanwhile
    // The slice begun (virtual time): where VirtualSliceNs counts from. A requested delivery goes on with the
    // slice it interrupted.
    if (s.virtual_time && !requested) {
        // VirtualTimerFine: a slice that would pass the next vertical blank ends on it - the blank delivered at its
        // own time, not up to a slice (1 ms) late. God of War II times its pictures with Timer0 in its blank
        // handler: in whole milliseconds, its blank clamp made game time 3.7 % fast at 120 Hz (P1, 2026-11-26).
        if (VirtualTimerFine() && !idle && c.budget == kSliceIterations && s.next_vblank_ns > ClockNs()) {
            const s64 to_blank = s64((s.next_vblank_ns - ClockNs()) / kNsPerIteration);
            if (to_blank >= 1 && to_blank < c.budget) {
                c.budget = to_blank;
                g_slice_to_blank = true;
            }
        }
        g_slice_context = &c;
        g_slice_budget = c.budget;
    }
    // In real time the timer may have spent the budget since the blank and
    // timers were looked at: its spend kept (VblankTimer).
    if (s.realtime && (s.vblank_due.load() || s.timer_due.load())) c.budget = 0;
    if (frame) DeliverFrame();
    if (timers) {
        DeliverTimers();
        DeliverAlarms();
    }
    while (DeliverIopReply()) {
    }
    DeliverPendingDmac();
    // PostIntc's causes (the GS's FINISH, the VIFs') at a loop head too, not only between threads: God of War II
    // sets a flag, kicks its draw list and spins (0x18ABC8, no call, no device read) until its GS handler sets
    // the flag again - between threads never came.
    DeliverPostedIntc();
    // Returning from the interrupt, a thread its handler woke may run first.
    Thread* best = PickReady();
    if (best && best->priority < s.current->priority) {
        MakeReady(*s.current);
        GiveWay();
    }
}

}  // namespace

void AddIdleLoop(u32 address) { IdleLoops().insert(address); }

void SleepUntilNextFrame() {
    Scheduler& s = S();
    if (s.in_interrupt || !s.current) return;
    // Asleep as a blocking wait would be: every other thread runs, and when all wait the clock goes on to the
    // blank (virtual time) or the host waits for it (real time); woken by DeliverFrame.
    s.current->state = State::FrameWait;
    GiveWay();
}

void SleepUntilNextInterrupt() {
    Scheduler& s = S();
    if (s.in_interrupt || !s.current) return;
    // Asleep as a library's wait on its interrupt's semaphore: every other thread runs; when all wait, the clock
    // goes on to the next event; ready again once any interrupt was delivered (PickReady).
    s.current->state = State::EventWait;
    s.current->interrupts_seen = g_interrupts_delivered;
    GiveWay();
}

void YieldToEveryThread() {
    Scheduler& s = S();
    if (s.in_interrupt || !s.current) return;
    // Behind every ready thread, whatever its priority, once: as a wait on an interrupt would let them run (no
    // time slicing here, so a waiting loop at a good priority otherwise starves them). The priority comes back
    // when it runs again; ReferThreadStatus meanwhile would see the worst one - only a host wait does this.
    Thread& t = *s.current;
    const s32 priority = t.priority;
    t.priority = 0x7FFFFFFF;
    MakeReady(t);
    GiveWay();
    t.priority = priority;
}

InterruptWait::InterruptWait() { g_interrupt_waits.fetch_add(1, std::memory_order_relaxed); }
InterruptWait::~InterruptWait() { g_interrupt_waits.fetch_sub(1, std::memory_order_relaxed); }

std::atomic<bool>& StopRequested() {
    static std::atomic<bool> stop{false};
    return stop;
}

void RaiseDmac(u32 channel) {
    Scheduler& s = S();
    // The notes' keys and texts, made once a channel (a movie raises
    // channels 3 and 4 thousands of times a second).
    struct Texts {
        std::string key, masked_key, masked, delivered, none_key, none;
    };
    static const std::vector<Texts> texts = [] {
        std::vector<Texts> all;
        for (u32 c = 0; c < 32; ++c) {
            const std::string n = std::to_string(c), key = "dmac " + n;
            all.push_back({key, key + " masked", "DMAC: channel " + n + " completed while its interrupt is disabled",
                           "DMAC: channel " + n + " interrupt delivered", key + " none",
                           "DMAC: channel " + n + " interrupt has no handler"});
        }
        return all;
    }();
    const Texts& t = texts[channel & 31];
    if (!(s.dmac_mask & (1u << channel))) {
        // The interrupt is status AND mask: the status stays set (D_STAT),
        // and enabling the channel raises it then (_EnableDmac).
        s.dmac_missed |= 1u << channel;
        Note(t.masked_key, t.masked);
        return;
    }
    if (RunHandlers(s.dmac_handlers, channel))
        Note(t.key, t.delivered);
    else
        Note(t.none_key, t.none);
}

void RaiseIntc(u32 cause) {
    Scheduler& s = S();
    g_intc_stat.fetch_or(1u << cause, std::memory_order_relaxed);
    if (s.intc_mask & (1u << cause)) RunHandlers(s.handlers, cause);
}

void PostIntc(u32 cause) {
    g_intc_stat.fetch_or(1u << cause, std::memory_order_relaxed);     // INTC_STAT at once, the handlers later
    g_posted_intc.fetch_or(1u << cause, std::memory_order_release);
    // In real time the running thread looks at its next loop head (as the timer thread pokes it), so a spin on
    // the handler's flag ends soon. In virtual time at its slice's end (LoopHead), so the clock goes as before.
    Scheduler& s = S();
    if (s.realtime) {
        if (lifted::Context* c = s.running.load()) SpendBudget(*c);
        // And what sleeps waiting for an event - an idle loop's head (LoopHead), every thread waiting (the
        // scheduler's host wait), a SleepUntilNextInterrupt - wakes for it now, not at the next blank or timer: a
        // game waiting on its GS handler's flag (God of War II's FINISH wait at 0x186C00, P1 2026-11-26) waited up
        // to a period for each.
        TimerTick();
    }
}

u32 IntcStat() { return g_intc_stat.load(std::memory_order_relaxed); }
void ClearIntcStat(u32 bits) { g_intc_stat.fetch_and(~bits, std::memory_order_relaxed); }

void PostDmac(u32 channel) {
    S().pending_dmac |= 1u << channel;
    RequestDelivery();
}

void DeliverIopPacketNow() {
    Scheduler& s = S();
    // RunHandlers has one interrupt context: never inside a handler. The IOP
    // answers in order: what is due before the packet goes first.
    if (s.in_interrupt) return;
    while (DeliverIopReply()) {
    }
}

void RequestDelivery() {
    Scheduler& s = S();
    if (s.in_interrupt || !s.current || s.delivery_requested) return;
    lifted::Context& c = s.current->context;
    s.saved_budget = c.budget;
    s.delivery_requested = true;
    c.budget = 0;
}

namespace {
// GuestCallsNow's read, apart: no C++ objects, so it can be guarded.
int ReadCalls(const u32* data, std::size_t size, u32* out, int max) {
    int n = 0;
#ifdef _MSC_VER
    __try {
        for (std::size_t i = size; i > 0 && n < max; --i) out[n++] = data[i - 1];
    } __except (1) {
        n = 0;
    }
#else
    // (No structured exceptions in a MinGW build - the release one, which the sampler is not for: no stacks.)
    (void)data, (void)size, (void)out, (void)max;
#endif
    return n;
}
}  // namespace

int GuestCallsNow(u32* out, int max) {
    // The EE's thread is suspended (the sampler's): its vector may be mid
    // change, so the read is a guarded one into the caller's array.
    Scheduler& s = S();
    Thread* current = s.current;
    if (!current) return 0;
    const std::vector<u32>& calls = s.in_interrupt ? s.interrupt_calls : current->calls;
    return ReadCalls(calls.data(), calls.size(), out, max);
}

std::vector<u32>& CurrentCalls() {
    Scheduler& s = S();
    if (s.in_interrupt || !s.current) return s.interrupt_calls;
    return s.current->calls;
}

namespace {

void CoroutineMain(void* parameter) {
    Coroutine& co = *static_cast<Coroutine*>(parameter);
    try {
        co.body();
    } catch (...) {
        S().stop = std::current_exception();
        SwitchFiber(S().host_fiber);            // never resumed
    }
    co.finished = true;
    SwitchCoroutine(nullptr);                   // never resumed
}

}  // namespace

Coroutine* CreateCoroutine(std::function<void()> body) {
    if (!S().current || S().in_interrupt) throw Unimplemented{"a guest coroutine outside a thread"};
    auto* co = new Coroutine;
    co->body = std::move(body);
    co->fiber = CreateFiber(1 << 20, CoroutineMain, co);
    return co;
}

void SwitchCoroutine(Coroutine* to) {
    Scheduler& s = S();
    Thread* t = s.current;
    if (!t || s.in_interrupt) throw Unimplemented{"a guest coroutine switch outside a thread"};
    Coroutine* from = t->coroutine;
    if (from == to) return;
    if (!from) t->home = t->fiber;
    // The call stack the report and the sampler show goes with the fiber.
    (from ? from->calls : t->home_calls) = std::move(t->calls);
    t->calls = std::move(to ? to->calls : t->home_calls);
    t->coroutine = to;
    t->fiber = to ? to->fiber : t->home;
    SwitchFiber(t->fiber);
}

Coroutine* CurrentCoroutine() {
    const Scheduler& s = S();
    return s.current && !s.in_interrupt ? s.current->coroutine : nullptr;
}

bool CoroutineFinished(const Coroutine* co) { return co->finished; }

void DeleteCoroutine(Coroutine* co) {
    if (!co) return;
    if (co == CurrentCoroutine()) throw Unimplemented{"a guest coroutine deleted while it runs"};
    DeleteFiber(co->fiber);
    delete co;
}

std::vector<u32> InterruptedCalls() {
    Scheduler& s = S();
    return s.in_interrupt && s.current ? s.current->calls : std::vector<u32>();
}

void ForEachContext(void (*visit)(lifted::Context&)) {
    for (auto& [id, t] : S().threads) visit(t->context);
    visit(S().interrupt_context);
}

namespace {

/* The run's real time (RunThreads, or StartRealTime): the blanks' timer,
   VIF1's worker. */
void StartRealTimeThreads() {
    // Sleeps to the millisecond, kept with the window hidden behind others, the process never throttled
    // (platform.h: Windows' timer resolution and power throttling).
    ps2platform::FineTimers();
    FastThread();
    // The EE above the threads it feeds (VIF1's worker, the GS thread): it
    // takes the blanks, and what they do waits for it - queued, at most two
    // frames ahead. At one priority, with fewer cores than busy threads, a
    // blank waited for the EE's turn behind them: on two cores (Resident
    // Evil Outbreak, J's Bar, 30 s) 200 blanks taken late and 82 pictures a
    // period late; above them, 14-23 and 1-6. No change with cores to spare.
    ps2platform::SetThreadPriority(ps2platform::Priority::kHighest);
    if (!TimerThread().joinable()) {
        TimerThread() = std::thread([] {
            timeline::NameThread("vertical blank timer");
            // Asleep almost always, it must wake on time with every core busy
            // (a blank 13 ms late was a frame shown late): the highest priority.
            FastThread();
            ps2platform::SetThreadPriority(ps2platform::Priority::kTimeCritical);
            VblankTimer();
        });
        std::atexit(StopTimer);
    }
    if (g_vif1_worker_wanted) StartVif1Worker();
}

/* --real-time-from: a virtual-time run in real time from here (a frame's
   delivery: VIF1 and the GS between frames), the clock going on from where
   it was. */
void StartRealTime() {
    Scheduler& s = S();
    LeaveVirtualClock();
    s.virtual_time = false;
    s.realtime = s.loop_budget == INT64_MAX;
    s.vblank_due = false;
    s.timer_due = false;
    for (auto& [id, t] : s.threads) t->context.budget = s.loop_budget;
    if (s.realtime) StartRealTimeThreads();
    std::fprintf(stderr, "[host] real time from frame %llu\n", (unsigned long long)s.frames);
}

}  // namespace

void RunThreads(const lifted::Context& initial, u32 entry, s64 loop_budget) {
    Scheduler& s = S();
    s.loop_budget = loop_budget;
    lifted::loop_head_hook = LoopHead;
    s.virtual_time = VirtualClock();
    s.realtime = loop_budget == INT64_MAX && !s.virtual_time;
    if (s.realtime) StartRealTimeThreads();
    s.next_vblank_ns = ClockNs() + GuestBlankNs();
    s.host_fiber = ps2platform::ThreadAsFiber();
    auto main = std::make_unique<Thread>();
    main->id = s.next_thread++;
    main->entry = entry;
    main->context = initial;
    main->context.budget = s.virtual_time ? kSliceIterations : loop_budget;
    main->fiber = CreateFiber(1 << 20, ThreadMain, main.get());
    Thread& first = *main;
    s.threads[first.id] = std::move(main);
    MakeReady(first);
    u64 idle = 0;
    for (;;) {
        if (s.stop) std::rethrow_exception(s.stop);
        if (StopRequested()) throw lifted::Abort{0, 2};     // the time limit, between threads
        // Answers from the IOP arrive between threads, as interrupts.
        while (DeliverIopReply()) {
        }
        DeliverPendingDmac();
        if (s.virtual_time) SyncGs();       // the GS thread's SIGNAL / FINISH first (LoopHead)
        DeliverPostedIntc();
        Thread* next = PickReady();
        if (!next) {
            if (first.state == State::Dormant)
                throw GuestExit{0};                 // the program's first thread returned
            if (s.virtual_time) {
                // Every thread waits: time skips to the next vertical blank or
                // timer or alarm interrupt, whichever comes first.
                u64 wait = s.next_vblank_ns > ClockNs() ? s.next_vblank_ns - ClockNs() : 0;
                const s64 timer = NanosToNextTimerEvent(), alarm = NanosToNextAlarm();
                if (timer >= 0) wait = std::min(wait, u64(timer));
                if (alarm >= 0) wait = std::min(wait, u64(alarm));
                AdvanceClock(wait);
                DeliverTimers();
                DeliverAlarms();
                if (!VblankReached()) continue;
            } else if (s.realtime) {
                // Every thread waits: so does the host, for the next vertical
                // blank or timer interrupt - the game runs at its own pace.
                // The IOP runs meanwhile, as the console's does beside the
                // EE: run only at each frame (DeliverFrame), a module's
                // thread that waited (a delay, a semaphore its own reader
                // signals) went on once a frame, and a loading screen that
                // asks it for a file piece by piece sat idle between pieces.
                // An answer it sends wakes the EE at once.
                const auto idle_from = std::chrono::steady_clock::now();
                // (a posted interrupt ends the wait too: delivered at the loop's top, DeliverPostedIntc)
                const auto posted = [] { return g_posted_intc.load(std::memory_order_acquire) != 0; };
                while (!s.vblank_due && !s.timer_due && !posted() && !StopRequested()) {
                    {
                        Timed timed(Section::Iop);
                        iop::Run(50'000);           // a short slice: the blank may come meanwhile
                    }
                    if (IopReplyPending()) break;
                    // Asleep until the timer marks a blank or an interrupt due
                    // (TimerTick wakes this at once), or a millisecond: the
                    // IOP's next slice. A fixed 200 us sleep was 5,000 wakes a
                    // second - half a core in the kernel through gameplay -
                    // and a longer one took the blanks late.
                    u32 seen = g_timer_seq.load(std::memory_order_acquire);
                    if (!s.vblank_due && !s.timer_due && !posted()) ps2platform::WaitOnValue(g_timer_seq, seen, 1);
                }
                g_idle_ns.fetch_add(u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                            std::chrono::steady_clock::now() - idle_from).count()),
                                    std::memory_order_relaxed);
                IdleSpan(idle_from);
                if (s.timer_due.exchange(false)) {
                    DeliverTimers();
                    DeliverAlarms();
                }
                if (!TakeVblank(s)) continue;
            }
            DeliverFrame();
            if (++idle > kIdleFrames) {
                std::string states;
                for (auto& [id, t] : s.threads)
                    states += "\n    thread " + std::to_string(id) + ": " + StateName(t->state);
                throw Unimplemented{"every thread is waiting, and " + std::to_string(kIdleFrames) +
                                    " frames of interrupts woke none:" + states};
            }
            continue;
        }
        idle = 0;
        s.current = next;
        ++next->runs;
        next->state = State::Running;
        next->suspended_running = false;
        s.running = &next->context;
        SwitchFiber(next->fiber);
        s.running = nullptr;
        s.current = nullptr;
        if (next->deleted) {                        // ExitDeleteThread: off its fiber now, freed
            if (next->home) next->fiber = next->home;
            if (next->fiber) DeleteFiber(next->fiber);
            s.threads.erase(next->id);
        }
        if (TakeVblank(s)) DeliverFrame();
        if (s.timer_due.exchange(false)) {
            DeliverTimers();
            DeliverAlarms();
        }
        if (s.stop) std::rethrow_exception(s.stop);
    }
}

std::string ThreadReport() {
    std::string out;
    for (auto& [id, t] : S().threads) {
        char line[160];
        std::snprintf(line, sizeof line, "  thread %u: %s%s, priority %d, entry 0x%08X, ran %llu times\n", id,
                      StateName(t->state), t->suspended ? " (suspended)" : "", t->priority, t->entry,
                      static_cast<unsigned long long>(t->runs));
        out += line;
        // Where it is: the innermost calls of its guest stack.
        const std::size_t from = t->calls.size() > 10 ? t->calls.size() - 10 : 0;
        for (std::size_t i = from; i < t->calls.size(); ++i) {
            const char* name = FunctionName(t->calls[i]);
            std::snprintf(line, sizeof line, "      0x%08X %s\n", t->calls[i], name ? name : "");
            out += line;
        }
    }
    return out;
}

void SignalSemaphore(u32 id) {
    Scheduler& s = S();
    auto found = s.semaphores.find(id);
    if (found == s.semaphores.end()) return;
    Thread* taker = nullptr;
    for (auto& [tid, t] : s.threads) {
        if (t->state == State::Waiting && t->waiting_on == id &&
            (!taker || t->priority < taker->priority ||
             (t->priority == taker->priority && t->queued < taker->queued)))
            taker = t.get();
    }
    if (taker) MakeReady(*taker);
    else found->second.count++;
}

// The thread, semaphore and interrupt services; false for any other.
bool ThreadSyscall(lifted::Context& c, s32 number, u64& result) {
    Scheduler& s = S();
    Memory& m = GuestMemory();
    const u32 a0 = u32(c.r[4]), a1 = u32(c.r[5]);
    switch (number) {
        // The kernel's numbers (libkernl's stubs): SetAlarm 0xFC, ReleaseAlarm
        // 0xFD, iSetAlarm -0xFE, iReleaseAlarm -0xFF. Burnout 3's network RPC
        // polls its replies with an alarm that re-arms itself (iSetAlarm): taken
        // for a release, it returned 0 as the new alarm and the polling stopped.
        case 0xFC: case -0xFC: case -0xFE: {         // SetAlarm / iSetAlarm(time, callback, common)
            // time is in horizontal blanks: 262.5 a field, NTSC.
            const u32 time = a0 & 0xFFFF;
            std::lock_guard<std::mutex> hold(s.alarms_lock);
            const s32 id = s.next_alarm++;
            s.alarms[id] = {a1, u32(c.r[6]), time, NowNs() + u64(double(time) * 1e9 / 15734.25)};
            result = u64(s64(id));
            if (!s.in_interrupt) RequestDelivery();   // one already due runs at once
            return true;
        }
        case 0xFD: case -0xFD: case -0xFF: {         // ReleaseAlarm / iReleaseAlarm(id)
            std::lock_guard<std::mutex> hold(s.alarms_lock);
            result = s.alarms.erase(s32(a0)) ? 0 : u64(s64(-1));
            return true;
        }
        case 0x20: {                                 // CreateThread(param*)
            auto t = std::make_unique<Thread>();
            t->id = s.next_thread++;
            // struct ThreadParam { status, func, stack, stackSize, gpReg, initPriority }
            t->entry = u32(m.Read(a0 + 4, 4));
            t->stack = u32(m.Read(a0 + 8, 4));
            t->stack_size = u32(m.Read(a0 + 12, 4));
            t->gp = u32(m.Read(a0 + 16, 4));
            t->priority = s32(m.Read(a0 + 20, 4));
            t->initial_priority = t->priority;
            result = t->id;
            s.threads[t->id] = std::move(t);
            return true;
        }
        case 0x22: {                                 // StartThread(id, arg)
            Thread* t = Find(a0);
            if (!t || t->state != State::Dormant) { result = u64(-1); return true; }
            t->context = NewContext();
            t->context.r[4] = a1;
            t->context.r[28] = t->gp;
            t->context.r[29] = t->stack + t->stack_size - 0x2A0;
            t->context.budget = s.virtual_time ? kSliceIterations : s.loop_budget;
            t->calls.clear();
            if (t->home) t->fiber = t->home;    // a coroutine's fiber stays its owner's
            t->home = nullptr;
            t->coroutine = nullptr;
            if (t->fiber) DeleteFiber(t->fiber);
            t->fiber = CreateFiber(1 << 20, ThreadMain, t);
            MakeReady(*t);
            result = a0;
            Preempt(*t);
            return true;
        }
        case 0x25: case -0x26: {                     // TerminateThread / iTerminateThread(id)
            // Ends another thread wherever it is - ready, waiting, sleeping - and
            // leaves it dormant: StartThread may run it again, DeleteThread frees
            // it. Never the thread on the processor (also not from an interrupt:
            // its fiber would carry on after the handler). Missing until 2026-11-06: ZOE
            // tears its stream threads down with Terminate + Delete; taken as
            // no-ops, the reader thread kept feeding a freed object (NEW GAME crash).
            Thread* t = Find(a0);
            if (!t || t == s.current || t->state == State::Dormant) {
                result = u64(s64(-1));
                return true;
            }
            t->state = State::Dormant;
            t->waiting_on = 0;
            t->wakeups = 0;
            t->suspended = false;
            t->priority = t->initial_priority;
            result = a0;
            return true;
        }
        case 0x21: {                                 // DeleteThread(id): a dormant thread, not the caller
            Thread* t = Find(a0);
            if (!t || t == s.current || t->state != State::Dormant) { result = u64(s64(-1)); return true; }
            // Its fiber stopped where it was ended and never runs again. A
            // coroutine's fiber belongs to the coroutine; the thread's own is home.
            if (t->home) t->fiber = t->home;
            if (t->fiber) DeleteFiber(t->fiber);
            s.threads.erase(a0);
            result = a0;
            return true;
        }
        case 0x23: case 0x24:                        // ExitThread / ExitDeleteThread
            if (s.current) {
                EndThread(*s.current);
                s.current->deleted = number == 0x24;    // start/delete of it then fail (-1)
                GiveWay();
            }
            result = 0;
            return true;
        case 0x2F: case -0x2F:                       // GetThreadId / iGetThreadId
            result = s.current ? s.current->id : 1;
            return true;
        case 0x37: case -0x38: {                     // SuspendThread / iSuspendThread(id)
            // A suspended thread keeps its state - ready, waiting, sleeping - but
            // is not run until ResumeThread; a wait that ends leaves it ready and
            // still suspended. The running thread suspending itself only shows as
            // suspended until it is next scheduled (ps2autotests suspend, M8).
            Thread* t = Find(a0);
            if (!t || t->state == State::Dormant || t->suspended || t->suspended_running) {
                result = u64(s64(-1));
                return true;
            }
            if (t == s.current && !s.in_interrupt) t->suspended_running = true;
            else t->suspended = true;
            result = a0;
            return true;
        }
        case 0x39: case -0x3A: {                     // ResumeThread / iResumeThread(id)
            Thread* t = Find(a0);
            if (!t || !t->suspended) { result = u64(s64(-1)); return true; }
            t->suspended = false;
            result = a0;
            if (t->state == State::Ready) Preempt(*t);
            return true;
        }
        case 0x29: case -0x29: {                     // ChangeThreadPriority(id, priority)
            Thread* t = a0 == 0 ? s.current : Find(a0);
            if (!t) { result = u64(-1); return true; }
            result = u32(t->priority);
            t->priority = s32(a1);
            // A thread that is no longer the best gives way.
            if (t == s.current) {
                if (Thread* better = PickReady(); better && better->priority < t->priority) {
                    MakeReady(*t);
                    GiveWay();
                }
            }
            return true;
        }
        case 0x2B: case -0x2B: {                     // RotateThreadReadyQueue(priority)
            if (s.current && s.current->priority == s32(a0) && !s.in_interrupt) {
                MakeReady(*s.current);
                GiveWay();
            }
            result = 0;
            return true;
        }
        case 0x32:                                   // SleepThread
            if (s.current) {
                if (s.current->wakeups > 0) {
                    s.current->wakeups--;
                } else {
                    s.current->state = State::Sleeping;
                    GiveWay();
                }
            }
            result = s.current ? s.current->id : 0;      // the console returns the thread's id
            return true;
        case 0x30: case -0x31: {                     // ReferThreadStatus / iReferThreadStatus(id, status*)
            // ee_thread_status: status, entry, stack, stack size, gp, initial
            // and current priority, attr, option, wait type, wait id, wakeups.
            // Status: running 0x01, ready 0x02, waiting 0x04, suspended 0x08
            // (with waiting: 0x0C), dormant 0x10. Games read their own priority
            // so, and wake the threads that wait.
            Thread* t = a0 == 0 ? s.current : Find(a0);
            if (!t) { result = u64(s64(-1)); return true; }
            u32 status = 0, wait_type = 0, wait_id = 0;
            switch (t->state) {
                case State::Running: status = t->suspended_running ? 0x08 : 0x01; break;
                case State::Ready: status = 0x02; break;
                case State::Waiting: status = 0x04; wait_type = 2; wait_id = t->waiting_on; break;
                case State::Sleeping: status = 0x04; wait_type = 1; break;
                case State::FrameWait: case State::EventWait: status = 0x04; wait_type = 2; break;     // as a library's wait on its semaphore
                case State::Dormant: status = 0x10; break;
            }
            if (t->suspended) status = status == 0x04 ? 0x0C : status == 0x10 ? 0x10 : 0x08;
            if (a1) {
                const u32 fields[12] = {status, t->entry, t->stack, t->stack_size, t->gp,
                                        u32(t->initial_priority), u32(t->priority), 0, 0,
                                        wait_type, wait_id, u32(t->wakeups)};
                for (int i = 0; i < 12; ++i) m.Write(a1 + 4 * i, fields[i], 4);
            }
            result = status;
            return true;
        }
        case 0x33: case 0x34: case -0x34: {          // WakeupThread / iWakeupThread
            // The console refuses the caller itself (id 0 too) and a dormant
            // thread, and returns the id (ps2autotests wakeup, M8 2026-11-14).
            Thread* t = Find(a0);
            if (!t || t->state == State::Dormant || (t == s.current && !s.in_interrupt)) {
                result = u64(s64(-1));
                return true;
            }
            result = a0;
            if (t->state == State::Sleeping) {
                MakeReady(*t);
                Preempt(*t);
            } else {
                t->wakeups++;
            }
            return true;
        }
        case 0x35: case 0x36: case -0x36: {          // CancelWakeupThread / iCancelWakeupThread(id)
            // The wakeups not yet consumed by a sleep are dropped; the result is
            // how many there were (id 0: the calling thread). Without it, a
            // thread that cancels its wakeups and then sleeps (ZOE's workers,
            // thousands of times) woke at once on a stale one and ran when its
            // game meant it asleep.
            Thread* t = a0 == 0 ? s.current : Find(a0);
            if (!t) { result = u64(s64(-1)); return true; }
            result = u64(s64(t->wakeups));
            t->wakeups = 0;
            return true;
        }
        case 0x40: {                                 // CreateSema(param*): count, max, init
            Semaphore sema;
            sema.count = s32(m.Read(a0 + 8, 4));     // struct SemaParam { count, max_count, init_count, ... }
            sema.max = s32(m.Read(a0 + 4, 4));
            const u32 id = s.next_semaphore++;
            s.semaphores[id] = sema;
            result = id;
            return true;
        }
        case 0x41:                                   // DeleteSema
            s.semaphores.erase(a0);
            result = a0;
            return true;
        case 0x42: case 0x43: case -0x42: case -0x43: {   // SignalSema / iSignalSema
            auto found = s.semaphores.find(a0);
            if (found == s.semaphores.end()) { result = u64(-1); return true; }
            // The best thread waiting on it takes the signal; else the count rises.
            Thread* taker = nullptr;
            for (auto& [id, t] : s.threads) {
                if (t->state == State::Waiting && t->waiting_on == a0 &&
                    (!taker || t->priority < taker->priority ||
                     (t->priority == taker->priority && t->queued < taker->queued)))
                    taker = t.get();
            }
            if (taker) {
                MakeReady(*taker);
                Preempt(*taker);
            } else {
                found->second.count++;
            }
            result = a0;
            return true;
        }
        case 0x44: {                                 // WaitSema(id)
            auto found = s.semaphores.find(a0);
            if (found == s.semaphores.end()) { result = u64(-1); return true; }
            if (found->second.count > 0) {
                found->second.count--;
            } else if (s.current && !s.in_interrupt) {
                s.current->state = State::Waiting;
                s.current->waiting_on = a0;
                s.current->queued = ++s.counter;
                GiveWay();
            }
            result = a0;
            return true;
        }
        case 0x45: case -0x45: {                     // PollSema / iPollSema
            auto found = s.semaphores.find(a0);
            if (found == s.semaphores.end() || found->second.count <= 0) {
                result = u64(-1);
                return true;
            }
            found->second.count--;
            result = a0;
            return true;
        }
        case 0x10: case -0x10: {                     // AddIntcHandler(cause, handler, next, arg)
            // Each cause a handler is first added for, told once (which interrupts a game counts on).
            static u32 told = 0;
            if (a0 < 32 && !(told & (1u << a0))) {
                told |= 1u << a0;
                std::fprintf(stderr, "[intc] a handler for cause %u at 0x%08X\n", unsigned(a0), unsigned(a1));
            }
            const u32 id = s.next_handler++;
            s.handlers.Add(id, Handler{a0, a1, u32(c.r[7])}, s32(c.r[6]));
            result = id;
            return true;
        }
        case 0x11: case -0x11:                       // RemoveIntcHandler(cause, id)
            s.handlers.Remove(a1);
            result = 0;
            return true;
        case 0x12: case -0x12: {                     // AddDmacHandler(channel, handler, next, arg)
            const u32 id = s.next_handler++;
            s.dmac_handlers.Add(id, Handler{a0, a1, u32(c.r[7])}, s32(c.r[6]));
            result = id;
            return true;
        }
        case 0x13: case -0x13:                       // RemoveDmacHandler(channel, id)
            s.dmac_handlers.Remove(a1);
            result = 0;
            return true;
        case 0x16: case -0x16: {                     // _EnableDmac(channel)
            const u32 bit = 1u << (a0 & 31);
            s.dmac_mask |= bit;
            // A channel that ended while its interrupt was off interrupts
            // now, as the DMAC's line is status AND mask - if its status
            // (D_STAT) is still set. RenderWare turns channels 1 and 2 off
            // and on around its packets; dropped, an end waited for the next
            // vertical blank, and the race lost a frame every second or so.
            const u32* stat = reinterpret_cast<const u32*>(GuestMemory().Translate(0x1000E010u, 4));
            if ((s.dmac_missed & bit) && stat && (*stat & bit)) PostDmac(a0 & 31);
            s.dmac_missed &= ~bit;
            result = 1;
            return true;
        }
        case 0x17: case -0x17:                       // _DisableDmac(channel)
            s.dmac_mask &= ~(1u << (a0 & 31));
            result = 1;
            return true;
        case 0x14: case -0x14:                       // _EnableIntc(cause)
            s.intc_mask |= 1u << (a0 & 31);
            result = 1;
            return true;
        case 0x15: case -0x15:                       // _DisableIntc(cause)
            s.intc_mask &= ~(1u << (a0 & 31));
            result = 1;
            return true;
        default:
            return false;
    }
}

u64 LostVblanks() { return g_lost_vblanks.load(std::memory_order_relaxed); }
u64 IdleNanoseconds() { return g_idle_ns.load(std::memory_order_relaxed); }
void SetVif1Worker(bool on) { g_vif1_worker_wanted = on; }
void SetRealTimeFrom(u64 frame) { g_real_time_from = frame; }
void SetPaced(bool on) { g_paced = on; }

void SetFastUntil(u64 frame, unsigned factor) {
    g_fast_until = frame;
    g_fast_until_factor = factor ? factor : 1;
}

void SetFastForward(unsigned factor) {
    factor = factor ? factor : 1;
    const unsigned before = g_fast_forward.exchange(factor);
    // Back to real time from fast-forwarding (a loading screen): VIF1's
    // worker and the GS thread fell behind the EE (a race's start: 0.3 s,
    // drained over its first 30 frames - a stutter at the green light);
    // they catch up here, on the loading screen's last picture.
    if (before > 1 && factor == 1 && !VirtualClock()) GsDrain();
}
unsigned FastForward() { return g_fast_forward.load(std::memory_order_relaxed); }

bool RunIopBetweenSteps() {
    Scheduler& s = S();
    if (!s.realtime || s.in_interrupt || !s.current) return false;
    {
        Timed timed(Section::Iop);
        iop::Run(50'000);
    }
    while (DeliverIopReply()) {
    }
    DeliverPendingDmac();
    if (s.timer_due.exchange(false)) {
        DeliverTimers();
        DeliverAlarms();
    }
    Thread* best = PickReady();
    if (best && best->priority < s.current->priority) {
        MakeReady(*s.current);
        GiveWay();
    }
    return true;
}

bool BlankDue() { return S().vblank_due.load(std::memory_order_relaxed); }
u64 LastVblankNs() { return g_last_vblank_ns.load(std::memory_order_relaxed); }
u64 GuestFrame() { return g_guest_frame.load(std::memory_order_relaxed); }

namespace {
// 59.94 Hz: the virtual clock's grid as ever (VblankReached) - a recorded session replays on exactly it.
constexpr u64 kNtscBlankNs = 16683333;
std::atomic<u64> g_guest_blank_ns{0};           // 0: not yet read from the setting
}  // namespace

u64 GuestBlankNs() {
    u64 ns = g_guest_blank_ns.load(std::memory_order_relaxed);
    if (ns) return ns;
    const char* env = std::getenv("PS2HOST_GUEST_HZ");
    const std::string text = env && env[0] ? std::string(env) : Setting("guest_hz", "");
    const double hz = text.empty() ? 0.0 : std::atof(text.c_str());
    ns = hz >= 30.0 && hz <= 240.0 ? u64(std::llround(1e9 / hz)) : kNtscBlankNs;
    // (59.94 written so: NTSC's own period exactly, as before.)
    if (hz > 59.9 && hz < 59.95) ns = kNtscBlankNs;
    u64 expected = 0;
    if (!g_guest_blank_ns.compare_exchange_strong(expected, ns)) return expected;
    if (ns != kNtscBlankNs) std::fprintf(stderr, "[pacing] the guest's blank at %.3f Hz\n", 1e9 / double(ns));
    return ns;
}

double GuestHz() { return 1e9 / double(GuestBlankNs()); }

u64 VirtualSliceNs() {
    if (!S().virtual_time || !g_slice_context || g_slice_budget <= 0) return 0;
    const s64 used = std::clamp<s64>(g_slice_budget - g_slice_context->budget, 0, g_slice_budget);
    return u64(used) * kNsPerIteration;
}

void SetGuestHz(double hz) {
    if (!(hz >= 30.0 && hz <= 240.0)) return;
    const u64 ns = hz > 59.9 && hz < 59.95 ? kNtscBlankNs : u64(std::llround(1e9 / hz));
    if (g_guest_blank_ns.exchange(ns) != ns) std::fprintf(stderr, "[pacing] the guest's blank now at %.3f Hz\n", hz);
}

namespace {
std::atomic<u64> g_last_movie_ns{0};        // NoteMoviePicture's
}  // namespace
void NoteMoviePicture() { g_last_movie_ns.store(LastVblankNs(), std::memory_order_relaxed); }
u64 LastMoviePictureNs() { return g_last_movie_ns.load(std::memory_order_relaxed); }

void FastThread() {
    ps2platform::NoPowerThrottling();
    // Above the rest only with cores to spare (SpareCores): on a machine
    // with few, the EE, the GS thread and VIF1's worker together keep every
    // core busy, and at a higher priority the threads they depend on - the
    // GPU driver's, the window's - waited seconds for one (until Windows
    // lifts a starved thread, after about four).
    if (SpareCores()) ps2platform::SetThreadPriority(ps2platform::Priority::kAboveNormal);
}

void HintCore(int slot) {
    // The "core_hints" setting (RECOMP OPTIONS > PERFORMANCE > CORE HINTS, off by default: the maintainer
    // 2026-12-02, "ein Schalter wäre sinnvoll"), read once - the threads take it at their start; PS2HOST_CORE_HINTS
    // (1 or 0) over it for a measurement.
    static const bool on = [] {
        if (const char* e = std::getenv("PS2HOST_CORE_PIN"); e && *e == '1') return true;   // (platform: pinned)
        if (const char* e = std::getenv("PS2HOST_CORE_HINTS"); e && *e) return *e != '0';
        return SettingOn("core_hints", false);
    }();
    if (!on) return;
    int core = slot;
    const bool done = ps2platform::PreferPhysicalCore(slot, &core);
    static const char* const kNames[5] = {"EE", "GS", "VIF1 worker", "renderer", "VIF1 stage 2"};
    std::fprintf(stderr, "[cores] %s: physical core %d of the process's%s\n", slot >= 0 && slot < 5 ? kNames[slot] : "?",
                 core, done ? "" : " - not done (no hint here)");
}

}  // namespace ps2host
