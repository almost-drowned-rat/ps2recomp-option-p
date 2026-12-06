/* Timed sections for the report (profile.h). */

#include "ps2host/profile.h"
#include "ps2host/timeline.h"
#include "ps2host/run.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// The sampler (--sample) and the crash report walk x64 Windows' stacks (CONTEXT's Rip/Rsp, dbghelp): there only.
// Another system or processor builds without them (their calls do nothing); the hand-off document says how
// they would be done there (docs/option_p/portability_handoff.md).
#if defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))
#define PS2HOST_PROFILE_WIN64 1
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002    // (Windows 10 1803; older SDKs and MinGW lack the name)
#endif
#include <dbghelp.h>
#include <intrin.h>
#include <timeapi.h>
#elif defined(__linux__)
#include <dlfcn.h>
#ifdef __ANDROID__
#include <unwind.h>                 // (bionic has backtrace() only from API 33: the unwinder directly)
#else
#include <execinfo.h>
#endif
#include <signal.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace ps2host {

namespace {

using Clock = std::chrono::steady_clock;

// Sections are timed in the processor's timestamp counter - a clock read on
// every entry and exit, hundreds of thousands a frame, which the system clock
// made a tenth of the run - and turned into seconds against the steady clock
// when reported.
std::uint64_t Ticks() {
#if defined(_MSC_VER)
    return __rdtsc();
#elif defined(__aarch64__)
    // ARM's generic timer, read from user space in one instruction (the vDSO's clock_gettime around it was ~12 %
    // of the EE, VIF1 and GS threads on the Odin 2: two reads a section, millions of sections)
    std::uint64_t ticks;
    asm volatile("mrs %0, cntvct_el0" : "=r"(ticks));
    return ticks;
#elif defined(__x86_64__) || defined(__i386__)
    return __builtin_ia32_rdtsc();
#else
    return std::uint64_t(Clock::now().time_since_epoch().count());
#endif
}

const Clock::time_point g_start = Clock::now();
const std::uint64_t g_start_ticks = Ticks();
// Each thread times its own sections (the GS has one: gs_thread.cpp): the
// sections open now, innermost last, when the innermost resumed, and the
// ticks spent in each. A thread's ticks are added up when it ends.
struct ThreadTicks;
std::mutex g_threads_mutex;
std::vector<ThreadTicks*> g_threads;
std::uint64_t g_ended[int(Section::Count)] = {};
std::uint64_t g_ended_cycles[int(Section::Count)] = {};

// PS2HOST_SECTION_CPU=1 (Windows, with PS2HOST_TIMED / PS2HOST_PROFILE): each section's time on a processor too
// (QueryThreadCycleTime, the same TSC cycles as Ticks), so the "time:" line tells a section's waits (driver, fence,
// lock: off the processor) from its work. God of War II 1080p, early GS events: the GS thread busy ~100 % but on a
// processor 67-80 % (P1 2026-12-05) - which section waits?
const bool g_section_cpu = std::getenv("PS2HOST_SECTION_CPU") != nullptr;

std::uint64_t ThreadCycles() {
#if defined(PS2HOST_PROFILE_WIN64)
    ULONG64 cycles = 0;
    QueryThreadCycleTime(GetCurrentThread(), &cycles);
    return cycles;
#else
    return 0;
#endif
}

struct ThreadTicks {
    std::uint64_t ticks[int(Section::Count)] = {};
    std::uint64_t cycles[int(Section::Count)] = {};     // PS2HOST_SECTION_CPU: on a processor
    std::uint64_t since_cycles = 0;
    std::uint64_t began_ns[16] = {};        // the timeline's (PS2HOST_PROFILE): when each open section began
    Section stack[16];
    int depth = 0;
    std::uint64_t since = 0;
    ThreadTicks() {
        std::lock_guard<std::mutex> lock(g_threads_mutex);
        g_threads.push_back(this);
    }
    ~ThreadTicks() {
        std::lock_guard<std::mutex> lock(g_threads_mutex);
        for (int i = 0; i < int(Section::Count); ++i) g_ended[i] += ticks[i], g_ended_cycles[i] += cycles[i];
        g_threads.erase(std::find(g_threads.begin(), g_threads.end(), this));
    }
};

thread_local ThreadTicks t_ticks;

std::uint64_t SectionTicks(int section) {
    std::lock_guard<std::mutex> lock(g_threads_mutex);
    std::uint64_t total = g_ended[section];
    for (const ThreadTicks* t : g_threads) total += t->ticks[section];
    return total;
}

std::uint64_t SectionCycles(int section) {
    std::lock_guard<std::mutex> lock(g_threads_mutex);
    std::uint64_t total = g_ended_cycles[section];
    for (const ThreadTicks* t : g_threads) total += t->cycles[section];
    return total;
}

double Elapsed(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

}  // namespace

const char* const kSectionNames[] = {"GS drawing", "GS image transfers", "VU1", "VU0",
                                     "GPU bookkeeping", "GPU drawing", "GPU and memory in step",
                                     "DMA and VIF", "IOP", "SPU2", "waiting for the GS thread"};

// The sections' times (the run's "time:" line) only when measured - PS2HOST_TIMED=1 or PS2HOST_PROFILE - on every
// platform since 2026-11-23 (Android's way): kept always, their clock reads were 2.9 % of VIF1's worker in ZOE's
// boss fight (--sample-vif1), and nothing but the line reads them.
extern const bool g_timed = std::getenv("PS2HOST_PROFILE") != nullptr || std::getenv("PS2HOST_TIMED") != nullptr;

void Timed::Enter() {
    const Section section = section_;
    ThreadTicks& t = t_ticks;
    const std::uint64_t now = Ticks();
    if (g_section_cpu) {
        const std::uint64_t c = ThreadCycles();
        if (t.depth > 0) t.cycles[int(t.stack[t.depth - 1])] += c - t.since_cycles;
        t.since_cycles = c;
    }
    if (t.depth > 0) t.ticks[int(t.stack[t.depth - 1])] += now - t.since;
    if (t.depth < 16) t.stack[t.depth] = section;
    if (t.depth < 16 && timeline::On()) t.began_ns[t.depth] = timeline::Now();
    ++t.depth;
    t.since = now;
}

void Timed::Leave() {
    ThreadTicks& t = t_ticks;
    const std::uint64_t now = Ticks();
    if (g_section_cpu) {
        const std::uint64_t c = ThreadCycles();
        t.cycles[int(section_)] += c - t.since_cycles;
        t.since_cycles = c;
    }
    t.ticks[int(section_)] += now - t.since;
    --t.depth;
    if (t.depth < 16 && t.began_ns[t.depth] && timeline::On())
        timeline::Span(kSectionNames[int(section_)], t.began_ns[t.depth], timeline::Now());
    if (t.depth < 16) t.began_ns[t.depth] = 0;
    t.since = now;
}

std::string ProfileSummary() {
    const char* const* kNames = kSectionNames;
    const double total = Elapsed(g_start, Clock::now());
    const double seconds_per_tick = total / double(std::max<std::uint64_t>(1, Ticks() - g_start_ticks));
    std::string out = "time:";
    char text[64];
    std::snprintf(text, sizeof text, " %.1f s;", total);
    out += text;
    for (int i = 0; i < int(Section::Count); ++i) {
        const std::uint64_t ticks = SectionTicks(i);
        if (i >= int(Section::GpuBridge) && ticks == 0) continue;   // the GPU's, when it ran
        const double seconds = double(ticks) * seconds_per_tick;
        std::snprintf(text, sizeof text, "%s %s %.1f%%", i ? "," : "", kNames[i],
                      total > 0 ? 100.0 * seconds / total : 0.0);
        out += text;
        // PS2HOST_SECTION_CPU: of it on a processor (cycles and ticks both the TSC's).
        if (g_section_cpu && ticks) {
            std::snprintf(text, sizeof text, " (on a CPU %.0f%%)", 100.0 * double(SectionCycles(i)) / double(ticks));
            out += text;
        }
    }
    return out;
}

// ------------------------------------------------------------------ --sample

namespace {

constexpr int kFrames = 8;              // the function running, and seven callers
constexpr int kGuest = 16;              // the guest functions running, innermost first

struct Sampler {
    std::atomic<bool> stop{false};
    std::thread thread;
    std::mutex mutex;
    std::vector<std::uint64_t> stacks;  // kFrames addresses a sample
    std::vector<std::uint64_t> times;   // when each was taken (steady clock ns)
    std::vector<std::uint32_t> guest;   // kGuest guest addresses a sample (0: none)
    // SampleOnly: the spans of time the report counts (none: all of it).
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;
};

std::uint64_t SteadyNs() {
    return std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                             Clock::now().time_since_epoch()).count());
}

Sampler& TheSampler() {
    static Sampler sampler;
    return sampler;
}

std::atomic<unsigned long long> g_sample_from{0};
std::atomic<bool> g_sampling{true};

}  // namespace

void SampleOnly(unsigned long long from_ns, unsigned long long to_ns) {
    Sampler& s = TheSampler();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.spans.push_back({from_ns, to_ns});
}

void SetSampleFrom(unsigned long long frame) {
    g_sample_from = frame;
    g_sampling = frame == 0;
}

namespace {
std::atomic<bool> g_sample_gs{false};
}  // namespace
void SetSampleGsThread(bool on) { g_sample_gs = on; }
bool SampleGsThread() { return g_sample_gs; }
namespace {
std::atomic<bool> g_sample_vif1{false};
}  // namespace
void SetSampleVif1Thread(bool on) { g_sample_vif1 = on; }
bool SampleVif1Thread() { return g_sample_vif1; }
namespace {
std::atomic<bool> g_sample_render{false};
}  // namespace
void SetSampleRenderThread(bool on) { g_sample_render = on; }
bool SampleRenderThread() { return g_sample_render; }

void SampleFrame(unsigned long long frame) {
    if (!g_sampling.load(std::memory_order_relaxed) && frame >= g_sample_from.load(std::memory_order_relaxed))
        g_sampling = true;
}

#if defined(PS2HOST_PROFILE_WIN64)

/* The suspended thread's call stack from its context, into a fixed array
   (nothing here may allocate or lock). A walk that faults - a sample caught
   where the unwind tables do not describe the stack, as clang-cl's code was
   - keeps the frames found so far. */
void WalkStack(CONTEXT ctx, std::uint64_t* frames) {
    frames[0] = ctx.Rip;
#ifndef _MSC_VER
    (void)frames;                   // a MinGW build (the release one): the running function alone
    return;
#else
    __try {
        for (int n = 1; n < kFrames; ++n) {
            DWORD64 base = 0;
            PRUNTIME_FUNCTION entry = RtlLookupFunctionEntry(ctx.Rip, &base, nullptr);
            if (entry) {
                void* handler = nullptr;
                DWORD64 frame = 0;
                RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, ctx.Rip, entry, &ctx, &handler, &frame, nullptr);
            } else {                // a leaf: its return address is on top of the stack
                ctx.Rip = *reinterpret_cast<const DWORD64*>(ctx.Rsp);
                ctx.Rsp += 8;
            }
            if (!ctx.Rip) break;
            frames[n] = ctx.Rip;
        }
    } __except (EXCEPTION_EXECUTE_HANDLER) {
    }
#endif
}

void StartSampler() {
    Sampler& s = TheSampler();
    HANDLE target = nullptr;
    DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &target,
                    THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, FALSE, 0);
    if (!target) return;
    timeBeginPeriod(1);
    // The guest's call stack too, on the EE's thread only (the others run no
    // guest thread of their own).
    const bool sample_guest = !SampleGsThread() && !SampleVif1Thread() && !SampleRenderThread();
    // PS2HOST_SAMPLE_US: microseconds between samples (1000 by default, a
    // Sleep each; under that the sampler spins on the clock - a core of its
    // own - for the samples a compiled VU block's lines need).
    const char* us_text = std::getenv("PS2HOST_SAMPLE_US");
    const long long every_us = us_text ? std::max(10, std::atoi(us_text)) : 1000;
    s.thread = std::thread([&s, target, sample_guest, every_us] {
        std::vector<std::uint64_t> local, local_times;
        std::vector<std::uint32_t> local_guest;
        local.reserve(1 << 20);
        local_times.reserve(1 << 17);
        LARGE_INTEGER frequency, next;
        QueryPerformanceFrequency(&frequency);
        QueryPerformanceCounter(&next);
        const long long step = frequency.QuadPart * every_us / 1000000;
        // Each wait a random length around the interval (half to one and a half), on a high-resolution timer: a
        // Sleep(1) woke on the scheduler's tick, the one the EE's timer-driven work wakes on too, and the samples
        // fell in step with it - 20 % of the EE's samples in the SPU2 that took 2.5 % of its time (P1's
        // PS2HOST_SPU_STATS against --sample, God of War II, 2026-12-02).
        HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        std::uint64_t jitter = 0x9E3779B97F4A7C15ull ^ std::uint64_t(next.QuadPart);
        while (!s.stop.load()) {
            if (every_us >= 1000) {
                jitter ^= jitter << 13, jitter ^= jitter >> 7, jitter ^= jitter << 17;
                const long long wait_us = every_us / 2 + (long long)(jitter % std::uint64_t(every_us));
                LARGE_INTEGER due;
                due.QuadPart = -wait_us * 10;           // relative, 100 ns units
                if (timer && SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE))
                    WaitForSingleObject(timer, INFINITE);
                else
                    Sleep(DWORD(every_us / 1000));
            } else {
                next.QuadPart += step;
                LARGE_INTEGER now;
                do {
                    _mm_pause();
                    QueryPerformanceCounter(&now);
                } while (now.QuadPart < next.QuadPart && !s.stop.load(std::memory_order_relaxed));
                if (now.QuadPart > next.QuadPart + 16 * step) next = now;   // fell behind: no burst
            }
            if (!g_sampling.load(std::memory_order_relaxed)) continue;
            // While the thread is suspended nothing here may allocate or take a
            // lock it could hold: the walk goes into a fixed array, through
            // the executable's unwind tables.
            std::uint64_t frames[kFrames] = {};
            std::uint32_t guest[kGuest] = {};
            CONTEXT ctx{};
            ctx.ContextFlags = CONTEXT_FULL;
            if (SuspendThread(target) == DWORD(-1)) break;
            if (GetThreadContext(target, &ctx)) WalkStack(ctx, frames);
            if (sample_guest) GuestCallsNow(guest, kGuest);
            ResumeThread(target);
            local.insert(local.end(), frames, frames + kFrames);
            local_times.push_back(SteadyNs());
            local_guest.insert(local_guest.end(), guest, guest + kGuest);
            if (local.size() >= (1u << 16)) {
                std::lock_guard<std::mutex> lock(s.mutex);
                s.stacks.insert(s.stacks.end(), local.begin(), local.end());
                s.times.insert(s.times.end(), local_times.begin(), local_times.end());
                s.guest.insert(s.guest.end(), local_guest.begin(), local_guest.end());
                local.clear();
                local_times.clear();
                local_guest.clear();
            }
        }
        std::lock_guard<std::mutex> lock(s.mutex);
        s.stacks.insert(s.stacks.end(), local.begin(), local.end());
        s.times.insert(s.times.end(), local_times.begin(), local_times.end());
        s.guest.insert(s.guest.end(), local_guest.begin(), local_guest.end());
        if (timer) CloseHandle(timer);
        CloseHandle(target);
    });
}

std::string SampleReport(int top) {
    Sampler& s = TheSampler();
    if (!s.thread.joinable()) return "";
    s.stop = true;
    s.thread.join();
    timeEndPeriod(1);
    HANDLE process = GetCurrentProcess();
    // PS2HOST_SAMPLE_RAW=file: the samples' stacks as they are, for
    // engine/tools/hotspots.py (llvm-symbolizer: thousands of addresses in a
    // second, where DbgHelp here took minutes) - addresses in the executable
    // as offsets from where it was loaded (its header's ImageBase is that
    // place by now, not the file's), 0 for any outside it. No report here.
    if (const char* raw_path = std::getenv("PS2HOST_SAMPLE_RAW")) {
        const auto* module = reinterpret_cast<const unsigned char*>(GetModuleHandleA(nullptr));
        const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(module);
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(module + dos->e_lfanew);
        const std::uint64_t base = reinterpret_cast<std::uint64_t>(module), size = nt->OptionalHeader.SizeOfImage;
        std::FILE* out = std::fopen(raw_path, "w");
        if (!out) return "sample: cannot write PS2HOST_SAMPLE_RAW\n";
        std::size_t written = 0;
        const std::size_t count = s.stacks.size() / kFrames;
        std::vector<bool> in(count, true);
        {
            std::lock_guard<std::mutex> lock(s.mutex);
            if (!s.spans.empty())
                for (std::size_t i = 0; i < count; ++i) {
                    const std::uint64_t t = i < s.times.size() ? s.times[i] : 0;
                    bool inside = false;
                    for (const auto& [from, to] : s.spans) inside = inside || (t >= from && t <= to);
                    in[i] = inside;
                }
        }
        for (std::size_t i = 0; i < count; ++i) {
            if (!in[i]) continue;
            const std::uint64_t* f = &s.stacks[i * kFrames];
            for (int n = 0; n < kFrames; ++n) {
                const std::uint64_t a = f[n] >= base && f[n] < base + size ? f[n] - base : 0;
                std::fprintf(out, n ? " %llx" : "%llx", static_cast<unsigned long long>(a));
            }
            std::fputc('\n', out);
            ++written;
        }
        std::fclose(out);
        char text[160];
        std::snprintf(text, sizeof text, "sample: %zu samples into %s\n", written, raw_path);
        return text;
    }
    SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_LOAD_LINES);
    // Symbols beside the executable (it names its PDB without a folder,
    // /PDBALTPATH), wherever the run was started from.
    char exe_dir[MAX_PATH] = "";
    GetModuleFileNameA(nullptr, exe_dir, MAX_PATH);
    if (char* slash = std::strrchr(exe_dir, '\\')) *slash = 0;
    if (!SymInitialize(process, exe_dir, TRUE)) return "sample: no symbols";
    std::unordered_map<std::uint64_t, std::string> names;
    auto name = [&](std::uint64_t address) -> const std::string& {
        auto found = names.find(address);
        if (found != names.end()) return found->second;
        alignas(SYMBOL_INFO) char buffer[sizeof(SYMBOL_INFO) + 256];
        SYMBOL_INFO* symbol = reinterpret_cast<SYMBOL_INFO*>(buffer);
        symbol->SizeOfStruct = sizeof(SYMBOL_INFO);
        symbol->MaxNameLen = 255;
        DWORD64 displacement = 0;
        std::string text;
        if (SymFromAddr(process, address, &displacement, symbol)) {
            text = symbol->Name;
            // Past the symbol's end: code with no symbol of its own after it - SymFromAddr gives the nearest one
            // before an address, however far. Named so, not taken for the function (God of War II's EE: ~20 % of
            // the samples on the SPU2's Advance, which took 2.5 % by its own clock, 2026-12-02).
            if (symbol->Size && displacement >= symbol->Size) text = "? after " + text;
        } else {
            char hex[32];
            std::snprintf(hex, sizeof hex, "0x%llX", static_cast<unsigned long long>(address));
            text = hex;
        }
        return names.emplace(address, text).first->second;
    };
    // The source line an address is on - for inlined code, the line of what
    // was inlined (a VU step in vu_core.h, not the block that called it).
    std::unordered_map<std::uint64_t, std::string> lines;
    auto line_of = [&](std::uint64_t address) -> const std::string& {
        auto found = lines.find(address);
        if (found != lines.end()) return found->second;
        IMAGEHLP_LINE64 info{};
        info.SizeOfStruct = sizeof info;
        DWORD displacement = 0;
        std::string text = "?";
        if (SymGetLineFromAddr64(process, address, &displacement, &info) && info.FileName) {
            std::string file = info.FileName;
            const std::size_t slash = file.find_last_of("/\\");
            if (slash != std::string::npos) file = file.substr(slash + 1);
            text = file + ":" + std::to_string(info.LineNumber);
        }
        return lines.emplace(address, text).first->second;
    };
    std::map<std::string, std::uint64_t> self, total, by_line, by_file;
    std::map<std::string, std::map<std::string, std::uint64_t>> callers;
    std::size_t samples = s.stacks.size() / kFrames;
    std::vector<bool> counted(samples, true);
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        if (!s.spans.empty()) {
            std::size_t kept = 0;
            for (std::size_t i = 0; i < samples; ++i) {
                const std::uint64_t t = i < s.times.size() ? s.times[i] : 0;
                bool in = false;
                for (const auto& [from, to] : s.spans) in = in || (t >= from && t <= to);
                counted[i] = in;
                kept += in;
            }
            std::fprintf(stderr, "sample: %zu of %zu samples in %zu spans\n", kept, samples, s.spans.size());
        }
    }
    for (std::size_t i = 0; i < samples; ++i) {
        const std::uint64_t* f = &s.stacks[i * kFrames];
        if (!f[0] || !counted[i]) continue;
        const std::string& leaf = name(f[0]);
        ++self[leaf];
        const std::string& where = line_of(f[0]);
        ++by_line[where];
        ++by_file[where.substr(0, where.find(':'))];
        std::string seen[kFrames];
        for (int n = 0; n < kFrames && f[n]; ++n) {
            const std::string& fn = name(f[n]);
            if (std::find(seen, seen + n, fn) == seen + n) ++total[fn];
            seen[n] = fn;
        }
        if (f[1]) ++callers[leaf][name(f[1])];
    }
    // PS2HOST_SAMPLE_STACKS=text: the whole stacks (function and line) of the
    // samples whose innermost function's name holds the text, most taken first.
    std::map<std::string, std::uint64_t> wanted_stacks;
    static const char* const wanted = std::getenv("PS2HOST_SAMPLE_STACKS");
    if (wanted)
        for (std::size_t i = 0; i < samples; ++i) {
            const std::uint64_t* f = &s.stacks[i * kFrames];
            if (!f[0] || !counted[i] || name(f[0]).find(wanted) == std::string::npos) continue;
            std::string stack;
            for (int n = 0; n < kFrames && f[n]; ++n)
                stack += (n ? "\n        <- " : "") + name(f[n]).substr(0, 80) + " (" + line_of(f[n]) + ")";
            ++wanted_stacks[stack];
        }
    SymCleanup(process);
    std::map<std::string, std::uint64_t> guest_total, guest_self, guest_stacks;
    std::size_t guest_samples = 0;
    for (std::size_t i = 0; i < samples && (i + 1) * kGuest <= s.guest.size(); ++i) {
        if (!counted[i]) continue;
        const std::uint32_t* g = &s.guest[i * kGuest];
        if (!g[0]) continue;
        ++guest_samples;
        char hex[16];
        std::snprintf(hex, sizeof hex, "0x%08X", unsigned(g[0]));
        ++guest_self[hex];
        std::string stack;
        for (int n = 0; n < 6 && g[n]; ++n) {
            std::snprintf(hex, sizeof hex, n ? " < %08X" : "%08X", unsigned(g[n]));
            stack += hex;
        }
        ++guest_stacks[stack];
        std::uint32_t seen[kGuest];
        int n_seen = 0;
        for (int n = 0; n < kGuest && g[n]; ++n) {
            if (std::find(seen, seen + n_seen, g[n]) != seen + n_seen) continue;
            seen[n_seen++] = g[n];
            std::snprintf(hex, sizeof hex, "0x%08X", unsigned(g[n]));
            ++guest_total[hex];
        }
    }
    auto ranked = [](const std::map<std::string, std::uint64_t>& counts) {
        std::vector<std::pair<std::uint64_t, std::string>> list;
        for (const auto& [fn, n] : counts) list.push_back({n, fn});
        std::sort(list.rbegin(), list.rend());
        return list;
    };
    std::string out;
    char line[512];
    if (guest_samples) {
        std::snprintf(line, sizeof line, "sample: %zu with a guest call stack\n  guest, anywhere on the stack:\n",
                      guest_samples);
        out += line;
        const auto by_guest = ranked(guest_total);
        for (int i = 0; i < top && i < int(by_guest.size()); ++i) {
            std::snprintf(line, sizeof line, "    %5.1f%%  %s\n", 100.0 * double(by_guest[i].first) / double(guest_samples),
                          by_guest[i].second.c_str());
            out += line;
        }
        out += "  guest stacks (innermost first):\n";
        const auto by_stack = ranked(guest_stacks);
        for (int i = 0; i < top && i < int(by_stack.size()); ++i) {
            std::snprintf(line, sizeof line, "    %5.1f%%  %s\n", 100.0 * double(by_stack[i].first) / double(guest_samples),
                          by_stack[i].second.c_str());
            out += line;
        }
        out += "  guest, innermost:\n";
        const auto by_guest_self = ranked(guest_self);
        for (int i = 0; i < top && i < int(by_guest_self.size()); ++i) {
            std::snprintf(line, sizeof line, "    %5.1f%%  %s\n",
                          100.0 * double(by_guest_self[i].first) / double(guest_samples), by_guest_self[i].second.c_str());
            out += line;
        }
    }
    std::snprintf(line, sizeof line, "sample: %zu samples (1 ms apart)\n  self:\n", samples);
    out += line;
    const auto by_self = ranked(self);
    for (int i = 0; i < top && i < int(by_self.size()); ++i) {
        const auto& [n, fn] = by_self[i];
        std::string from;
        const auto by_caller = ranked(callers[fn]);
        for (int k = 0; k < 2 && k < int(by_caller.size()); ++k)
            from += (k ? ", " : "  <- ") + by_caller[k].second;
        std::snprintf(line, sizeof line, "  %5.1f%%  %s%s\n", 100.0 * double(n) / double(samples ? samples : 1),
                      fn.substr(0, 90).c_str(), from.substr(0, 160).c_str());
        out += line;
    }
    out += "  by source file (where it was running):\n";
    const auto files = ranked(by_file);
    for (int i = 0; i < top && i < int(files.size()); ++i) {
        std::snprintf(line, sizeof line, "  %5.1f%%  %s\n",
                      100.0 * double(files[i].first) / double(samples ? samples : 1), files[i].second.c_str());
        out += line;
    }
    out += "  by source line (where it was running):\n";
    const auto by_source = ranked(by_line);
    for (int i = 0; i < top && i < int(by_source.size()); ++i) {
        std::snprintf(line, sizeof line, "  %5.1f%%  %s\n",
                      100.0 * double(by_source[i].first) / double(samples ? samples : 1),
                      by_source[i].second.substr(0, 120).c_str());
        out += line;
    }
    out += "  total (anywhere in the eight frames):\n";
    const auto by_total = ranked(total);
    for (int i = 0; i < top && i < int(by_total.size()); ++i) {
        std::snprintf(line, sizeof line, "  %5.1f%%  %s\n",
                      100.0 * double(by_total[i].first) / double(samples ? samples : 1),
                      by_total[i].second.substr(0, 120).c_str());
        out += line;
    }
    if (wanted) {
        out += std::string("  stacks of ") + wanted + ":\n";
        const auto by_stack = ranked(wanted_stacks);
        for (int i = 0; i < 8 && i < int(by_stack.size()); ++i) {
            std::snprintf(line, sizeof line, "  %5.1f%%  ", 100.0 * double(by_stack[i].first) / double(samples ? samples : 1));
            out += line + by_stack[i].second + "\n";
        }
    }
    return out;
}

namespace {

wchar_t g_crash_command[4096] = L"";    // (made before: nothing allocated in a crash) - SetCrashCommand

LONG WINAPI CrashFilter(EXCEPTION_POINTERS* info) {
    static std::atomic<bool> reported{false};
    if (reported.exchange(true)) return EXCEPTION_CONTINUE_SEARCH;
    const EXCEPTION_RECORD* r = info->ExceptionRecord;
    std::fprintf(stderr, "[crash] exception 0x%08lX at %p on thread %lu", r->ExceptionCode, r->ExceptionAddress,
                 GetCurrentThreadId());
    if (r->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && r->NumberParameters >= 2)
        std::fprintf(stderr, " (%s 0x%llX)", r->ExceptionInformation[0] ? "write" : "read",
                     static_cast<unsigned long long>(r->ExceptionInformation[1]));
    std::fprintf(stderr, "\n");
    HANDLE process = GetCurrentProcess();
    SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_LOAD_LINES);
    // Symbols beside the executable, wherever the run was started from.
    char exe_dir[MAX_PATH] = "";
    GetModuleFileNameA(nullptr, exe_dir, MAX_PATH);
    if (char* slash = std::strrchr(exe_dir, '\\')) *slash = 0;
    SymInitialize(process, exe_dir, TRUE);
    CONTEXT context = *info->ContextRecord;
    STACKFRAME64 frame{};
    frame.AddrPC.Offset = context.Rip;
    frame.AddrPC.Mode = AddrModeFlat;
    frame.AddrStack.Offset = context.Rsp;
    frame.AddrStack.Mode = AddrModeFlat;
    frame.AddrFrame.Offset = context.Rbp;
    frame.AddrFrame.Mode = AddrModeFlat;
    for (int i = 0; i < 24; ++i) {
        if (!StackWalk64(IMAGE_FILE_MACHINE_AMD64, process, GetCurrentThread(), &frame, &context, nullptr,
                         SymFunctionTableAccess64, SymGetModuleBase64, nullptr) || !frame.AddrPC.Offset)
            break;
        alignas(SYMBOL_INFO) char buffer[sizeof(SYMBOL_INFO) + 256];
        SYMBOL_INFO* symbol = reinterpret_cast<SYMBOL_INFO*>(buffer);
        symbol->SizeOfStruct = sizeof(SYMBOL_INFO);
        symbol->MaxNameLen = 255;
        DWORD64 displacement = 0;
        IMAGEHLP_LINE64 line{};
        line.SizeOfStruct = sizeof line;
        DWORD line_displacement = 0;
        const bool named = SymFromAddr(process, frame.AddrPC.Offset, &displacement, symbol);
        const bool lined = SymGetLineFromAddr64(process, frame.AddrPC.Offset, &line_displacement, &line);
        // The module and the offset in it, for a frame no symbol names.
        const DWORD64 base = SymGetModuleBase64(process, frame.AddrPC.Offset);
        char module[MAX_PATH] = "?";
        if (base) {
            GetModuleFileNameA(reinterpret_cast<HMODULE>(base), module, MAX_PATH);
            if (const char* slash = std::strrchr(module, '\\')) std::memmove(module, slash + 1, std::strlen(slash));
        }
        std::fprintf(stderr, "[crash]   %s+0x%llX %s%s%s:%lu\n", module,
                     static_cast<unsigned long long>(frame.AddrPC.Offset - base), named ? symbol->Name : "?",
                     lined ? "  " : "", lined ? line.FileName : "", lined ? line.LineNumber : 0ul);
    }
    std::fflush(stderr);
    // The crash report's helper (crash_report.cpp): this program again, the report made once this one is gone.
    if (g_crash_command[0]) {
        static wchar_t command[4096];
        std::memcpy(command, g_crash_command, sizeof command);
        STARTUPINFOW startup{};
        startup.cb = sizeof startup;
        PROCESS_INFORMATION started{};
        if (CreateProcessW(nullptr, command, nullptr, nullptr, FALSE, 0, nullptr, nullptr, &startup, &started)) {
            CloseHandle(started.hThread);
            CloseHandle(started.hProcess);
        }
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

}  // namespace

void InstallCrashReport() { SetUnhandledExceptionFilter(CrashFilter); }

void SetCrashCommand(const wchar_t* command) {
    std::size_t n = 0;
    for (; command && command[n] && n + 1 < sizeof g_crash_command / sizeof g_crash_command[0]; ++n)
        g_crash_command[n] = command[n];
    g_crash_command[n] = 0;
}

void SetCrashHelper(const std::vector<std::string>&) {}

#elif defined(__linux__)

// Linux (agent L, 2026-11-21): the crash report's half of the Windows filter above - a signal handler on its own
// stack writes the signal, the address and the stack (glibc's backtrace: the executable's exported names, else its
// offsets) to the log, starts the report's helper (crash_report.cpp: this program again, SetCrashHelper) and lets
// the signal end the process. The sampler (--sample) is the Windows build's (on Linux: perf).

namespace {

#ifdef __ANDROID__
struct Frames { void** out; int max, n; };
_Unwind_Reason_Code Frame(_Unwind_Context* context, void* arg) {
    Frames* f = static_cast<Frames*>(arg);
    if (const std::uintptr_t pc = _Unwind_GetIP(context)) {
        if (f->n >= f->max) return _URC_END_OF_STACK;
        f->out[f->n++] = reinterpret_cast<void*>(pc);
    }
    return _URC_NO_REASON;
}
int backtrace(void** out, int max) {          // (bionic's own backtrace() needs API 33)
    Frames f{out, max, 0};
    _Unwind_Backtrace(Frame, &f);
    return f.n;
}
#endif

char g_crash_exe[4096] = "";                 // (made before: nothing allocated in a crash) - SetCrashHelper
char g_crash_args[8][4096] = {};
int g_crash_argc = 0;

void CrashHandler(int signal, siginfo_t* info, void*) {
    static std::atomic<bool> reported{false};
    if (!reported.exchange(true)) {
        const char* name = signal == SIGSEGV ? "SIGSEGV" : signal == SIGBUS ? "SIGBUS" : signal == SIGILL ? "SIGILL"
                           : signal == SIGFPE ? "SIGFPE" : signal == SIGABRT ? "SIGABRT" : "signal";
        std::fprintf(stderr, "[crash] %s (%d, code %d) at %p on thread %ld\n", name, signal, info ? info->si_code : 0,
                     info ? info->si_addr : nullptr, static_cast<long>(syscall(SYS_gettid)));
        void* frames[32];
        const int n = backtrace(frames, 32);
        Dl_info where{};
        for (int i = 0; i < n; ++i) {
            if (dladdr(frames[i], &where) && where.dli_fname) {
                const char* file = std::strrchr(where.dli_fname, '/');
                file = file ? file + 1 : where.dli_fname;
                const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(where.dli_fbase);
                std::fprintf(stderr, "[crash]   %s+0x%llX %s\n", file,
                             static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(frames[i]) - base),
                             where.dli_sname ? where.dli_sname : "?");
            } else {
                std::fprintf(stderr, "[crash]   %p\n", frames[i]);
            }
        }
        std::fflush(stderr);
        // The crash report's helper (crash_report.cpp): this program again, the report made once this one is gone.
        if (g_crash_exe[0]) {
            char* argv[10] = {};
            argv[0] = g_crash_exe;
            for (int i = 0; i < g_crash_argc; ++i) argv[i + 1] = g_crash_args[i];
            const pid_t child = fork();
            if (child == 0) {
                setsid();
                execv(g_crash_exe, argv);
                _exit(127);
            }
        }
    }
    // The default action now (SA_RESETHAND): the process ends as the signal says, a core where the system keeps one.
    raise(signal);
}

}  // namespace

void InstallCrashReport() {
    static std::vector<char> alternate(std::size_t(256) * 1024);    // a stack overflow still reports
    stack_t stack{};
    stack.ss_sp = alternate.data();
    stack.ss_size = alternate.size();
    sigaltstack(&stack, nullptr);
    struct sigaction action{};
    action.sa_sigaction = CrashHandler;
    action.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_RESETHAND;
    sigemptyset(&action.sa_mask);
    for (int signal : {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT}) sigaction(signal, &action, nullptr);
    void* warm[1];
    backtrace(warm, 1);                       // (glibc loads its unwinder on the first call: not in the crash)
}

void SetCrashCommand(const wchar_t*) {}

void SetCrashHelper(const std::vector<std::string>& argv) {
    g_crash_exe[0] = 0;
    g_crash_argc = 0;
    if (argv.empty()) return;
    std::snprintf(g_crash_exe, sizeof g_crash_exe, "%s", argv[0].c_str());
    for (std::size_t i = 1; i < argv.size() && g_crash_argc < 8; ++i)
        std::snprintf(g_crash_args[g_crash_argc++], sizeof g_crash_args[0], "%s", argv[i].c_str());
}

void StartSampler() {}
std::string SampleReport(int) { return ""; }

#else

void InstallCrashReport() {}
void SetCrashCommand(const wchar_t*) {}
void SetCrashHelper(const std::vector<std::string>&) {}
void StartSampler() {}
std::string SampleReport(int) { return ""; }

#endif

}  // namespace ps2host
