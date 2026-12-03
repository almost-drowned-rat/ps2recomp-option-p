/*
 * The host's floating-point mode as the VUs' arithmetic needs it: rounded
 * toward zero, denormals flushed (inputs and results). Set for a VU
 * microprogram's run (host/src/vu.cpp's VuRounding) and for a macro-mode COP2
 * instruction (vu0.cpp's MacroRounding), the mode before put back after.
 *
 * x86-64: the SSE control word (MXCSR: RC = toward zero, FTZ, DAZ) - what the
 * two did in place before 2026-11-17, unchanged.
 * AArch64 (the NEON builds: Linux on ARM, Android): FPCR - RMode = toward zero
 * (bits 23:22 = 11) and FZ (bit 24), which on AArch64 flushes single-precision
 * denormal inputs and results alike (x86's FTZ and DAZ together).
 */

#ifndef PS2RT_FP_MODE_H
#define PS2RT_FP_MODE_H

#include <chrono>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <xmmintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#define PS2RT_FP_MODE_X86 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif
#define PS2RT_FP_MODE_ARM64 1
#else
#error "ps2rt/fp_mode.h: the VU's rounding mode on this processor (x86-64 and AArch64 so far)"
#endif

namespace ps2rt {

#if defined(PS2RT_FP_MODE_X86)
using FpMode = unsigned;
inline FpMode GetFpMode() { return _mm_getcsr(); }
inline void SetFpMode(FpMode mode) { _mm_setcsr(mode); }
// Toward zero (RC = 11), flush to zero (FTZ, 0x8000), denormals are zero (DAZ, 0x0040).
inline FpMode VuFpMode(FpMode from) { return (from & ~0x6000u) | 0x6000u | 0x8000u | 0x0040u; }
#else
using FpMode = std::uint64_t;
inline FpMode GetFpMode() {
#if defined(_MSC_VER) && !defined(__clang__)
    return FpMode(_ReadStatusReg(ARM64_FPCR));
#else
    FpMode fpcr;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
    return fpcr;
#endif
}
inline void SetFpMode(FpMode mode) {
#if defined(_MSC_VER) && !defined(__clang__)
    _WriteStatusReg(ARM64_FPCR, __int64(mode));
#else
    __asm__ __volatile__("msr fpcr, %0" : : "r"(mode));
#endif
}
// RMode toward zero (bits 23:22 = 11), FZ (bit 24).
inline FpMode VuFpMode(FpMode from) { return from | (FpMode(3) << 22) | (FpMode(1) << 24); }
#endif

/* The calling thread's own mode, as it was the first time it asked (thread start: to nearest), and the VU's made
   from it: for switching to the VU's and back without reading the control register each time - reading it
   (STMXCSR) before setting it was most of a macro-mode FMAC's cost, ~5 of its ~11 ns (P, 2026-12-02: God of War
   II's MacroFmac was a fifth of the EE thread). The status flags the register also holds are not carried back:
   nothing reads them. */
struct ThreadFpModes {
    FpMode own, vu;
};
inline const ThreadFpModes& OwnFpModes() {
    static thread_local const ThreadFpModes modes = [] {
        const FpMode own = GetFpMode();
        return ThreadFpModes{own, VuFpMode(own)};
    }();
    return modes;
}
/* Now and then (every 65536th switch, a thread's own count), whether the thread is still in its own mode as taken -
   rounding and the denormal handling: if something set another since, the switches back restore a stale one. Said
   once on stderr (vu0.cpp). */
void CheckOwnFpMode(const ThreadFpModes& modes);
/* PS2RT_MACRO_STATS=1 (or =sites: the same, and by call site - MacroTimed): every 256th macro-mode FMAC timed (MacroTimed, vu0.cpp: calls and time a second on
   stderr) - the profiler's samples put a share on timer-driven work far above its own clock's (God of War II's
   SPU2, 2026-12-02), so a function's cost is taken by its own clock. */
extern const bool kMacroStats;
/* The count's step for the check above, and whether this switch's FMAC is one of those timed. */
inline bool SampleOwnFpMode(const ThreadFpModes& modes) {
    static thread_local unsigned switches = 0;
    ++switches;
    if ((switches & 0xFFFFu) == 0) CheckOwnFpMode(modes);
    return kMacroStats && (switches & 0xFFu) == 0;
}
/* A clock for short spans: the time-stamp counter where there is one (MacroTimed turns it into nanoseconds). */
inline std::uint64_t Ticks() {
#if defined(PS2RT_FP_MODE_X86)
    return __rdtsc();
#else
    return std::uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}
/* `word` the FMAC's, `site` where it was called from (the return address of the function it runs in: the lifted
   function itself, or its line, where MacroFmac stays out of line) - PS2RT_MACRO_STATS=sites: the timed ones
   tallied by (site, word), the 40 most every 10 s, for the lifter's chain work (P, 2026-12-02). */
void MacroTimed(std::uint64_t ticks, std::uint32_t word = 0, const void* site = nullptr);
#if defined(__GNUC__) || defined(__clang__)
#define PS2RT_CALL_SITE() __builtin_return_address(0)
#elif defined(_MSC_VER)
#define PS2RT_CALL_SITE() _ReturnAddress()
#else
#define PS2RT_CALL_SITE() nullptr
#endif

}  // namespace ps2rt

#endif
