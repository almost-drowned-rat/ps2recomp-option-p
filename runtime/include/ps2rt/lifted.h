/*
 * Support for lifted functions: machine code translated instruction by instruction.
 *
 * A derived function (generated.h) is an expression over its arguments and reads
 * like source. A lifted function is a mechanical translation over an explicit
 * register context: every instruction becomes one statement that does exactly
 * what the R5900 does, branches become gotos, and calls pass the whole context.
 * It is less readable, but every function the interpreter can run can be lifted,
 * whatever its size or control flow, and each one is verified the same way: run
 * against the original machine code, comparing the entire register file and every
 * byte of memory written.
 *
 * The semantics follow engine/ps2decomp/emu.py exactly - the interpreter is the
 * reference both are tested against.
 */

#ifndef PS2RT_LIFTED_H
#define PS2RT_LIFTED_H

#include "ps2rt/generated.h"
#include "ps2rt/types.h"

namespace lifted {

/* The register state a function runs on, and the only state it has. */
struct Context {
    u64 r[32];      /* general registers, low 64 bits */
    u64 rh[32];     /* their upper 64 bits, for lq/sq and the 128-bit MMI ops */
    u64 hi, lo;     /* multiply/divide results */
    u64 hi1, lo1;   /* the second pipeline's, as mult1/div1 use */
    u32 f[32];      /* FPU registers, as raw bit patterns */
    u32 acc;        /* the FPU accumulator, as a bit pattern */
    u32 fcc;        /* the FPU condition flag */
    s64 budget;     /* loop iterations left before the run is abandoned */
    u32 vf[32][4];  /* VU0 vector registers, x y z w, as bit patterns */
    u32 vc[32];     /* VU0 control registers: VI0-VI15, then R (20), I (21), Q (22) */
    u32 vacc[4];    /* VU0 accumulator */
    u32 sa;         /* the shift amount qfsrv uses, in bytes (0-15), as mfsa reads it */
    /* Set by another thread to get control at this context's next loop head
       (Tick), whatever its budget: the host's blank timer, in real time. */
    u32 attention;
    /* DI ... EI: the thread runs with interrupts off (COP0 Status.EIE clear).
       The host delivers no interrupt at its loop heads meanwhile - a game's
       critical section stays one, as on the console. */
    u32 interrupts_off;
    /* FCR31's writable bits besides the condition (fcc): rounding mode, flag enables and sticky flags
       (0x0003C078), kept as ctc1 wrote them and read back by cfc1 - nothing here sets or acts on them
       (ps2autotests cpu/ee_fpu/transfer, fcr). */
    u32 fcr31;
};

/* Thrown, and caught at the entry point, when a run cannot go on: a trap
   instruction, an exhausted loop budget, or a callee that failed. */
struct Abort {
    u32 address;
    u32 reason;     /* 1 trap, 2 budget, 3 callee failed, 4 memory fault, 5 COP2 */
};

/* Calls `target` with the whole context, as a jal or jalr does; returns when the
   callee returns. Defined by whatever hosts the lifted code. */
void Call(Context& c, u32 target);

/* The same, with the link register set first: a jal written as one call. */
inline void Call(Context& c, u32 target, u32 return_address) {
    c.r[31] = return_address;
    Call(c, target);
}

/* Transfers control to `target` for good, as a jump out of the function does:
   it runs until control comes back to `return_address` with the stack pointer at
   or above `entry_sp`, which is when the lifted function itself has returned. */
void TailCall(Context& c, u32 target, u32 return_address, u32 entry_sp);

/* A syscall: the host decides what the service does. */
void Syscall(Context& c);

/* A word result, sign-extended into its 64-bit register as the EE does. */
inline u64 Sx32(u64 value) { return (u64)(s64)(s32)(u32)value; }

/* A game's "immediates" (game.json, ps2decomp/lift.py use_immediates): instructions whose constant a port changes
   at run time - God of War II's 50 Hz constants, 60 with the player's setting. The lifted code reads number k's
   operand here; unset, it is the original's, so the translation verifies as it is. The value is the operand as
   the instruction uses it: lui's the register's (imm << 16, sign-extended), addiu's the sign-extended 32-bit
   immediate, ori's the zero-extended 16 bits. */
inline u64 g_immediate_value[64] = {};
inline u64 g_immediate_set = 0;
inline u64 Immediate(int k, u64 original) { return (g_immediate_set >> k) & 1 ? g_immediate_value[k] : original; }
inline void SetImmediate(int k, u64 value) {
    g_immediate_value[k] = value;
    g_immediate_set |= 1ull << k;
}
inline void ResetImmediate(int k) { g_immediate_set &= ~(1ull << k); }

inline u64 Read64(u32 address) { return generated::ReadU64(address); }

/* A loop head reached with the budget spent. Without a hook the run is
   abandoned. A host that sets `loop_head_hook` is called instead: it can zero a
   context's budget to get control at that context's next loop head - to deliver
   an interrupt, say - and throws Abort itself when the run must stop. */
extern void (*loop_head_hook)(Context& c, u32 address);
void BudgetSpent(Context& c, u32 address);

/* COP0's condition (bc0t/bc0f): the DMAC's CPCOND0 - every channel PCR.CPC names has its STAT.CIS set. The host
   computes it (cop0_condition_hook, devices.cpp); without one it reads as done, as emu.py's model does (the
   verification's runs have no DMAC). */
extern bool (*cop0_condition_hook)();
inline bool Cop0Condition() { return !cop0_condition_hook || cop0_condition_hook(); }

/* COP0 Count (mfc0 $9): the EE's cycle counter, at its clock of 294.912 MHz - from the host's clock
   (cop0_count_hook, devices.cpp), sign-extended as mfc0 leaves it; without one 0, as emu.py's model has it (a
   verification run's busy-wait on it runs out of budget rather than finishing on a made-up time). It read 0 in
   every port until 2026-12-01: God of War II times a per-frame work budget with it (0x18CDF4, 0x18D150), which
   then never ran out (P). Every other COP0 register still reads 0. */
extern u32 (*cop0_count_hook)();
inline u64 Cop0Count() { return cop0_count_hook ? u64(std::int64_t(std::int32_t(cop0_count_hook()))) : 0; }

/* At every loop head, so a loop that never ends cannot hang the host - and
   where another thread gets control of it (`attention`). Not by zeroing the
   budget from there: a loop stores its budget every few cycles, and the store
   still in its core's buffer lands after the other thread's zero - Resident
   Evil Outbreak's spin on a flag (0x0018D650) lost nearly every one, and its
   menus' frames waited 20-80 ms for a blank the timer had long delivered.
   The flag is only read here, never written, so it is never lost. */
inline void Tick(Context& c, u32 address) {
    if (--c.budget < 0 || *static_cast<volatile u32*>(&c.attention)) BudgetSpent(c, address);
}

inline void Trap(u32 address) { throw Abort{address, 1}; }

/* 32x32 multiply into HI/LO, as mult/multu/madd do; the caller copies LO to rd. */
void Multiply(u64& hi, u64& lo, u64 a, u64 b, bool is_signed, bool accumulate);
void Divide(u64& hi, u64& lo, u64 a, u64 b, bool is_signed);

/* Single-precision arithmetic is generated.h's (FloatAdd, IntFromFloat, ...),
   shared with the derived code; comparisons use FloatValue. This is the one the
   accumulator needs besides: acc + a * b (or acc - a * b), rounded once. */
u32 FloatMulAdd(u32 acc, u32 a, u32 b, bool subtract);

/* Per-byte 128-bit add and subtract (paddb, psubb). */
void AddBytes(u64& lo, u64& hi, u64 alo, u64 ahi, u64 blo, u64 bhi, bool subtract);

/* Lane-wise 128-bit MMI operations: each lane of rs (a) and rt (b). */
enum LaneOp { kPmaxw = 1, kPminw, kPsubw, kPadduw, kPaddub, kPabsw, kPaddw, kPaddh,
              /* all ones where rs > rt (signed) or rs == rt; signed halfword max/min */
              kPcgtb, kPcgth, kPcgtw, kPceqb, kPceqh, kPceqw, kPmaxh, kPminh };
void Lanes(int op, u64& lo, u64& hi, u64 alo, u64 ahi, u64 blo, u64 bhi);
/* Lanes and Interleave lane by lane: the model their SSE2 forms are checked against. */
void LanesScalar(int op, u64& lo, u64& hi, u64 alo, u64 ahi, u64 blo, u64 bhi);
void InterleaveScalar(u64& lo, u64& hi, u64 a, u64 b, u32 width);
void ShiftHalfwordsRight(u64& lo, u64& hi, u64 blo, u64 bhi, u32 amount);   /* psrlh */

/* More 128-bit MMI: lane shifts (kind 0 sll, 1 srl, 2 sra), the low-doubleword
   interleave (pextlb/pextlh), ppach, and qfsrv's funnel shift by `sa` bits. */
void ShiftLanes(u64& lo, u64& hi, u64 blo, u64 bhi, u32 width, u32 kind, u32 amount);
/* ShiftLanes lane by lane: the model its SSE2 form is checked against. */
void ShiftLanesScalar(u64& lo, u64& hi, u64 blo, u64 bhi, u32 width, u32 kind, u32 amount);
void Interleave(u64& lo, u64& hi, u64 a, u64 b, u32 width);
void PackHalfwords(u64& lo, u64& hi, u64 alo, u64 ahi, u64 blo, u64 bhi);
void PackBytes(u64& lo, u64& hi, u64 alo, u64 ahi, u64 blo, u64 bhi);     /* ppacb */
void FunnelShift(u64& lo, u64& hi, u64 alo, u64 ahi, u64 blo, u64 bhi, u32 sa);

/* rsqrt.s: fs / sqrt(|ft|), the largest magnitude with fs's sign for a zero root. */
u32 FloatRsqrt(u32 fs, u32 ft);

/* The rarer MMI operations (emu.py MMI_REST: saturating adds, pmadd/pmsub/pdiv, pmfhl, plzcw, ...)
   and mfsa/mtsa, decoded from the instruction word and run on the context. */
void Mmi(Context& c, u32 word);

/* Unaligned loads (they merge into the register's old value) and stores. */
u64 LoadWordLeft(u32 address, u64 old);
u64 LoadWordRight(u32 address, u64 old);
u64 LoadDoubleLeft(u32 address, u64 old);
u64 LoadDoubleRight(u32 address, u64 old);
void StoreLeft(u32 address, u64 value, u32 size);
void StoreRight(u32 address, u64 value, u32 size);

/* VU0 in macro mode (runtime/src/vu0.cpp, mirroring engine/ps2decomp/vu0.py):
   an arithmetic COP2 instruction, and the moves between it and the core.
   Cop2 (below, inline) runs the FMAC operations itself; Cop2Slow every one,
   decoded as it runs. */
void Cop2Slow(Context& c, u32 word);
/* PS2RT_COP2_STATS=1: Cop2Slow's operations by kind, said once (vu0.cpp; the host at a run's end). */
void SayCop2SlowStats();
/* VU0's 4 KB of data memory as macro mode's vlqi/vsqi/vlqd/vsqd/vilwr/viswr reach it: the host points it at the
   guest's 0x11004000 (devices.cpp); otherwise a buffer of its own, zero at the start - emu.py's (vu0.py's
   Machine.vu0_data), so the verification's two sides start the same. */
extern u8* vu0_data;
/* PS2RT_EE_ROUND_NEAREST: macro mode left rounding to nearest (vu0.cpp). */
extern const bool kMacroNearest;
/* COP2's FMAC operations (ADD, SUB, MUL, MADD, MSUB, MAX, MINI, with their
   broadcast, Q, I and accumulator forms), decoded once and run as often as
   needed - the VU interpreter keeps them per instruction. Cop2 runs them the
   same way. */
struct FmacOp {
    int op = 0;                     /* the arithmetic (vu0.cpp's Op) */
    int operand = 0;                /* the second operand: 0-3 a lane of ft, 4 Q, 5 I, 6 ft */
    bool to_acc = false;            /* into ACC rather than fd */
    u32 fd = 0, fs = 0, ft = 0, dest = 0;
};
bool DecodeFmac(u32 word, FmacOp* out);
void RunFmac(Context& c, const FmacOp& op);
/* Its result alone, the fields dest names (the rest 0), written nowhere: for
   an operation into VF0, which keeps 0, 0, 0, 1 but whose flags are this
   result's. */
void FmacResult(const Context& c, const FmacOp& op, u32 out[4]);
/* The same, a lane at a time through the arithmetic model (vu_math.h):
   what RunFmac's four lanes at once must equal. */
void RunFmacScalar(Context& c, const FmacOp& op);
void Cop2Move(Context& c, u32 word, u32 rt);
/* vcallms / vcallmsr: VU0 runs the microprogram at `address` (bytes in its
   instruction memory) on the registers macro mode shares with it. Defined by
   whatever hosts the lifted code. */
void Vcallms(Context& c, u32 address);
/* ctc2 to CMSAR1 (vi31): VU1 runs the microprogram at `address` (bytes in its instruction memory) - the EE's
   way to start VU1 without VIF1. Defined by whatever hosts the lifted code. */
void StartVu1(Context& c, u32 address);

}  // namespace lifted

#include "ps2rt/vu_math.h"
#include "ps2rt/fp_mode.h"

#include <cstddef>
#include <initializer_list>
#include <utility>

namespace lifted {

/* An FMAC's form from its word (vu0.cpp's Special1 and AccumulatorForm, the
   same tables): foldable where the word is a constant - the lifted code's
   34,000 COP2 instructions each are - so each compiles to its arithmetic
   alone, not a decode and a call each time it runs (5% of the EE's time in
   a race). */
struct FmacForm {
    int op = 0, operand = 0;
    bool to_acc = false, valid = false;
};

constexpr PS2RT_VU_INLINE FmacForm MakeForm(int op, int operand, bool to_acc) { return FmacForm{op, operand, to_acc, true}; }

constexpr PS2RT_VU_INLINE FmacForm Special1Form(u32 funct) {
    constexpr int kBroadcast[7] = {kAdd, kSub, kMadd, kMsub, kMax_, kMini, kMul};
    if (funct <= 0x1B) return MakeForm(kBroadcast[funct >> 2], int(funct & 3), false);
    switch (funct) {
        case 0x1C: return MakeForm(kMul, 4, false);
        case 0x1D: return MakeForm(kMax_, 5, false);
        case 0x1E: return MakeForm(kMul, 5, false);
        case 0x1F: return MakeForm(kMini, 5, false);
        case 0x20: return MakeForm(kAdd, 4, false);
        case 0x21: return MakeForm(kMadd, 4, false);
        case 0x22: return MakeForm(kAdd, 5, false);
        case 0x23: return MakeForm(kMadd, 5, false);
        case 0x24: return MakeForm(kSub, 4, false);
        case 0x25: return MakeForm(kMsub, 4, false);
        case 0x26: return MakeForm(kSub, 5, false);
        case 0x27: return MakeForm(kMsub, 5, false);
        case 0x28: return MakeForm(kAdd, 6, false);
        case 0x29: return MakeForm(kMadd, 6, false);
        case 0x2A: return MakeForm(kMul, 6, false);
        case 0x2B: return MakeForm(kMax_, 6, false);
        case 0x2C: return MakeForm(kSub, 6, false);
        case 0x2D: return MakeForm(kMsub, 6, false);
        case 0x2F: return MakeForm(kMini, 6, false);
        default: return FmacForm{};
    }
}

constexpr PS2RT_VU_INLINE FmacForm AccumulatorFormOf(u32 index) {
    constexpr int kBroadcast[4] = {kAdd, kSub, kMadd, kMsub};
    if (index <= 0x0F) return MakeForm(kBroadcast[index >> 2], int(index & 3), true);
    if (index >= 0x18 && index <= 0x1B) return MakeForm(kMul, int(index & 3), true);
    switch (index) {
        case 0x1C: return MakeForm(kMul, 4, true);
        case 0x1E: return MakeForm(kMul, 5, true);
        case 0x20: return MakeForm(kAdd, 4, true);
        case 0x21: return MakeForm(kMadd, 4, true);
        case 0x22: return MakeForm(kAdd, 5, true);
        case 0x23: return MakeForm(kMadd, 5, true);
        case 0x24: return MakeForm(kSub, 4, true);
        case 0x25: return MakeForm(kMsub, 4, true);
        case 0x26: return MakeForm(kSub, 5, true);
        case 0x27: return MakeForm(kMsub, 5, true);
        case 0x28: return MakeForm(kAdd, 6, true);
        case 0x29: return MakeForm(kMadd, 6, true);
        case 0x2A: return MakeForm(kMul, 6, true);
        case 0x2C: return MakeForm(kSub, 6, true);
        case 0x2D: return MakeForm(kMsub, 6, true);
        default: return FmacForm{};
    }
}

constexpr PS2RT_VU_INLINE FmacForm FmacFormOf(u32 word) {
    const u32 funct = word & 0x3F;
    return funct < 0x3C ? Special1Form(funct) : AccumulatorFormOf((word & 3) | ((word >> 4) & 0x7C));
}

/* MAC and STATUS after a macro-mode FMAC (vu0.py _set_flags, ps2host's
   Vu::Upper): MAC the zero (bits 3-0) and sign (7-4) of each field dest
   names, x highest, of the result as Clean leaves it; STATUS Z and S from
   them, and their sticky copies (bits 6-7). cfc2 reads them (ZOE's
   0x00446CA8: the sign of a cross product, 2026-11-07). */
PS2RT_VU_INLINE void MacroFlags(Context& c, const u32 values[4], u32 dest) {
    u32 mac = 0;
    for (int lane = 0; lane < 4; ++lane) {
        if (!(dest & (8u >> lane))) continue;
        const u32 bits = Clean(values[lane]);
        if ((bits & 0x7FFFFFFFu) == 0) mac |= 8u >> lane;
        if (bits & kSign) mac |= 0x80u >> lane;
    }
    c.vc[17] = mac;
    u32 status = (c.vc[16] & ~0x3u) | ((mac & 0xF) ? 1u : 0u) | ((mac & 0xF0) ? 2u : 0u);
    status |= (status & 3u) << 6;
    c.vc[16] = status;
}

#if PS2RT_VU_SSE
/* An FMAC as Cop2Slow runs it (RunFmac's Lanes: LanesSse<Op>, every lane
   read before any is written; dest's lanes stored), in the same rounding. `Known`: LanesSse's - operands the
   caller knows clean (a chain's, chain::KnownAt). */
template <int Op, int Known = 0>
inline __m128i MacroLanes(__m128i a, __m128i b, __m128i acc) { return LanesSse<Op, Known, false, true>(a, b, acc); }

/* Left to the compiler to place (P, 2026-12-02): always inlined, God of War II's ~8 M a second took ~7 % less time
   (26 against 28 ns, PS2RT_MACRO_STATS) for 6.3 MB more executable - not worth it. */
/* kFlags false (Cop2NoFlags): MAC and STATUS written only while STATUS's two sticky bits are not both set - the
   next FMAC overwrites MAC and Z/S before anyone reads them (structure.py macro_flags_unread), so the sticky bits
   are all a reader could still see of these, and set they stay set (only ctc2 clears them, a barrier there). */
extern const bool kMacroFlagsAlways;    // PS2RT_MACRO_FLAGS=always: Cop2NoFlags as Cop2 (A/B, vu0.cpp)
template <bool kFlags = true>
inline void MacroFmac(Context& c, u32 word, FmacForm f) {
    const u32 fd = (word >> 6) & 0x1F, fs = (word >> 11) & 0x1F, ft = (word >> 16) & 0x1F;
    const u32 dest = (word >> 21) & 0xF;
    // (x86: MXCSR; AArch64: FPCR - fp_mode.h: the thread's own mode known, not read each time.)
    const ps2rt::ThreadFpModes& modes = ps2rt::OwnFpModes();
    const bool timed = ps2rt::SampleOwnFpMode(modes);       // (PS2RT_MACRO_STATS: one in 256 timed)
    const std::uint64_t began = timed ? ps2rt::Ticks() : 0;
    if (!kMacroNearest) ps2rt::SetFpMode(modes.vu);
    const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c.vf[fs]));
    __m128i b;
    if (f.operand == 6) b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c.vf[ft]));
    else b = _mm_set1_epi32(int(f.operand < 4 ? c.vf[ft][f.operand] : f.operand == 4 ? c.vc[kRegQ] : c.vc[kRegI]));
    const __m128i acc = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c.vacc));
    __m128i r;
    switch (f.op) {
        case kAdd: r = MacroLanes<kAdd>(a, b, acc); break;
        case kSub: r = MacroLanes<kSub>(a, b, acc); break;
        case kMul: r = MacroLanes<kMul>(a, b, acc); break;
        case kMadd: r = MacroLanes<kMadd>(a, b, acc); break;
        case kMsub: r = MacroLanes<kMsub>(a, b, acc); break;
        case kMax_: r = MacroLanes<kMax_>(a, b, acc); break;
        default: r = MacroLanes<kMini>(a, b, acc); break;
    }
    // dest's fields stored, the others kept: one blend (x is dest's bit 3, lane 0).
    const __m128i keep = _mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi32(int(dest)), _mm_setr_epi32(8, 4, 2, 1)),
                                         _mm_setzero_si128());
    u32* to = f.to_acc ? c.vacc : fd ? c.vf[fd] : nullptr;
    if (to) {
        const __m128i old = _mm_loadu_si128(reinterpret_cast<const __m128i*>(to));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(to), _mm_or_si128(_mm_and_si128(keep, old), _mm_andnot_si128(keep, r)));
    }
    // MAX and MINI leave the flags. The others' results are clean (LanesSse's CleanLanes): MacroFlags' Clean leaves
    // them, so its zero and sign bits come straight from the lanes - four bits each, x highest.
    if (f.op != kMax_ && f.op != kMini && (kFlags || (c.vc[16] & 0xC0u) != 0xC0u || kMacroFlagsAlways)) {
        static constexpr u8 kReverse[16] = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
        const u32 zero = kReverse[_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(
                             _mm_and_si128(r, _mm_set1_epi32(0x7FFFFFFF)), _mm_setzero_si128())))];
        const u32 sign = kReverse[_mm_movemask_ps(_mm_castsi128_ps(r))];
        const u32 mac = ((zero | sign << 4) & (dest | dest << 4));
        c.vc[17] = mac;
        u32 status = (c.vc[16] & ~0x3u) | ((mac & 0xF) ? 1u : 0u) | ((mac & 0xF0) ? 2u : 0u);
        status |= (status & 3u) << 6;
        c.vc[16] = status;
    }
    if (!kMacroNearest) ps2rt::SetFpMode(modes.own);
    if (timed) ps2rt::MacroTimed(ps2rt::Ticks() - began, word, PS2RT_CALL_SITE());
}
#endif

/* Always inlined, with the decode above: at a lifted call site the word is a
   constant, and only there does the decode fold away (a profile-guided build
   left Cop2 out of line - the decode run every time, 2-3% of the EE). What it
   calls is the compiler's to place. */
/* Macro-mode moves and the like without Cop2Slow (P 2026-12-06, PS2RT_COP2_STATS on God of War II to frame 8400:
   VMOVE 33.8 M, VFTOI0 18.3 M, VNOP 6.4 M, VABS 6.1 M, VMR32 4.4 M, VWAITQ 3.2 M of its ~85 M slow calls - each
   paying Cop2Slow's decode and its rounding mode set and set back, none of which they use): the same results,
   as Cop2Slow's own cases (vu0.cpp). With the word a constant at a lifted call site, the decode folds away. */
PS2RT_VU_INLINE bool Cop2Quick(Context& c, u32 word) {
    if ((word & 0x3F) < 0x3C) return false;
    const u32 index = (word & 3) | ((word >> 4) & 0x7C);
    const u32 fs = (word >> 11) & 0x1F, ft = (word >> 16) & 0x1F, dest = (word >> 21) & 0xF;
    if (index == 0x2F || index == 0x3B) return true;               // vnop, vwaitq
    if (index != 0x30 && index != 0x31 && index != 0x1D && index != 0x14) return false;
    if (ft == 0) return true;                                       // (VF0 never written)
    const u32* a = c.vf[fs];
    u32 v[4];
    for (int lane = 0; lane < 4; ++lane) {
        if (index == 0x30) v[lane] = a[lane];                       // vmove
        else if (index == 0x31) v[lane] = a[(lane + 1) & 3];        // vmr32
        else if (index == 0x1D) v[lane] = Clean(a[lane]) & ~kSign; // vabs
        else v[lane] = FloatToInt(Value(a[lane]));                  // vftoi0 (the scale 1.0: exact)
    }
    for (int lane = 0; lane < 4; ++lane)
        if (dest & (8u >> lane)) c.vf[ft][lane] = v[lane];
    return true;
}

PS2RT_VU_INLINE void Cop2(Context& c, u32 word) {
#if PS2RT_VU_SSE
    const FmacForm f = FmacFormOf(word);
    if (f.valid) {
        MacroFmac(c, word, f);
        return;
    }
#endif
    if (Cop2Quick(c, word)) return;
    Cop2Slow(c, word);
}

#if PS2RT_VU_SSE
/* A chain of macro FMACs (structure.py macro_chains: consecutive in a straight run, the EE statements between them -
   which touch no VU state - moved before them): the registers it reads loaded once, kept in host registers through
   it, those it writes stored once at its end; the rounding mode set once. Each op exactly as MacroFmac does it (the
   same lanes, in order; dest's fields; MAC and STATUS - or, bit 32 of its op, as Cop2NoFlags). God of War II: ~8 M
   macro FMACs a second, each loading and storing its registers and switching the mode twice (P, 2026-12-02). */
namespace chain {
constexpr u32 Fd(u32 w) { return (w >> 6) & 0x1F; }
constexpr u32 Fs(u32 w) { return (w >> 11) & 0x1F; }
constexpr u32 Ft(u32 w) { return (w >> 16) & 0x1F; }
constexpr u32 Dest(u32 w) { return (w >> 21) & 0xF; }
constexpr u64 kAcc = u64(1) << 32;
// The registers an op reads (bit n VF n, bit 32 ACC) - its destination too where it keeps fields - and writes.
constexpr u64 OpReads(u64 op) {
    const u32 w = u32(op);
    const FmacForm f = FmacFormOf(w);
    u64 r = u64(1) << Fs(w);
    if (f.operand < 4 || f.operand == 6) r |= u64(1) << Ft(w);
    if (f.op == kMadd || f.op == kMsub) r |= kAcc;
    if (Dest(w) != 15) r |= f.to_acc ? kAcc : Fd(w) ? u64(1) << Fd(w) : 0;
    return r;
}
constexpr u64 OpWrites(u64 op) {
    const u32 w = u32(op);
    const FmacForm f = FmacFormOf(w);
    return f.to_acc ? kAcc : Fd(w) ? u64(1) << Fd(w) : 0;
}
template <u64... Ops>
constexpr u64 Reads() {
    u64 reads = 0, written = 0;
    for (u64 op : {Ops...}) {
        reads |= OpReads(op) & ~written;
        written |= OpWrites(op);
    }
    return reads;
}
template <u64... Ops>
constexpr u64 Writes() { return (OpWrites(Ops) | ...); }
template <u64 Mask, std::size_t... I>
PS2RT_VU_INLINE void Load(const Context& c, __m128i* vf, std::index_sequence<I...>) {
    ((((Mask >> I) & 1) ? (void)(vf[I] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c.vf[I]))) : (void)0), ...);
}
template <u64 Mask, std::size_t... I>
PS2RT_VU_INLINE void Store(Context& c, const __m128i* vf, std::index_sequence<I...>) {
    ((((Mask >> I) & 1) ? (void)_mm_storeu_si128(reinterpret_cast<__m128i*>(c.vf[I]), vf[I]) : (void)0), ...);
}
/* Which of op K's operands are clean already in the lanes it keeps (LanesSse's Known: bit 0 fs, 1 ft, 2 ACC): those
   an op of the chain before it wrote. An FMAC's result is clean (LanesSse cleans it), so cleaning it again where the
   next one reads it changes nothing; registers loaded at the chain's start may hold anything. MAX and MINI pass an
   operand's lanes on as they are: what they write is not known clean. Per register (32: ACC) its clean lanes, in
   dest's bits (8 x .. 1 w). */
template <std::size_t K, u64... Ops>
constexpr int KnownAt() {
    constexpr u64 ops[] = {Ops...};
    u32 clean[33] = {};
    for (std::size_t i = 0; i < K; ++i) {
        const u32 w = u32(ops[i]);
        const FmacForm f = FmacFormOf(w);
        if (!f.to_acc && Fd(w) == 0) continue;              // (VF0 never written)
        u32& lanes = clean[f.to_acc ? 32 : Fd(w)];
        if (f.op == kMax_ || f.op == kMini) lanes &= ~Dest(w);
        else lanes |= Dest(w);
    }
    const u32 w = u32(ops[K]);
    const FmacForm f = FmacFormOf(w);
    const u32 dest = Dest(w);
    int known = 0;
    if ((clean[Fs(w)] & dest) == dest) known |= 1;
    if (f.operand == 6 ? (clean[Ft(w)] & dest) == dest : f.operand < 4 && (clean[Ft(w)] & (8u >> f.operand)) != 0)
        known |= 2;
    if ((clean[32] & dest) == dest) known |= 4;
    return known;
}
template <u64 Op, int Known = 0>
PS2RT_VU_INLINE void Step(Context& c, __m128i* vf, __m128i& acc) {
    constexpr u32 w = u32(Op);
    constexpr FmacForm f = FmacFormOf(w);
    static_assert(f.valid, "a chained COP2 word is an FMAC");
    constexpr u32 fd = Fd(w), fs = Fs(w), ft = Ft(w), dest = Dest(w);
    const __m128i a = vf[fs];
    __m128i b;
    if constexpr (f.operand == 6) b = vf[ft];
    else if constexpr (f.operand < 4) b = _mm_shuffle_epi32(vf[ft], f.operand * 0x55);
    else b = _mm_set1_epi32(int(f.operand == 4 ? c.vc[kRegQ] : c.vc[kRegI]));
    const __m128i r = MacroLanes<f.op, Known>(a, b, acc);
    constexpr bool all = dest == 15;
    const __m128i keep = _mm_setr_epi32((dest & 8) ? 0 : -1, (dest & 4) ? 0 : -1, (dest & 2) ? 0 : -1, (dest & 1) ? 0 : -1);
    if constexpr (f.to_acc) acc = all ? r : _mm_or_si128(_mm_and_si128(keep, acc), _mm_andnot_si128(keep, r));
    else if constexpr (fd != 0) vf[fd] = all ? r : _mm_or_si128(_mm_and_si128(keep, vf[fd]), _mm_andnot_si128(keep, r));
    // MAC and STATUS as MacroFmac sets them (MAX and MINI leave them; bit 32: Cop2NoFlags's rule).
    if constexpr (f.op != kMax_ && f.op != kMini) {
        constexpr bool flags = ((Op >> 32) & 1) == 0;
        if (flags || (c.vc[16] & 0xC0u) != 0xC0u || kMacroFlagsAlways) {
            static constexpr u8 kReverse[16] = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
            const u32 zero = kReverse[_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(
                                 _mm_and_si128(r, _mm_set1_epi32(0x7FFFFFFF)), _mm_setzero_si128())))];
            const u32 sign = kReverse[_mm_movemask_ps(_mm_castsi128_ps(r))];
            const u32 mac = ((zero | sign << 4) & (dest | dest << 4));
            c.vc[17] = mac;
            u32 status = (c.vc[16] & ~0x3u) | ((mac & 0xF) ? 1u : 0u) | ((mac & 0xF0) ? 2u : 0u);
            status |= (status & 3u) << 6;
            c.vc[16] = status;
        }
    }
}
template <u64... Ops>
struct Steps {
    template <std::size_t... K>
    static PS2RT_VU_INLINE void Run(Context& c, __m128i* vf, __m128i& acc, std::index_sequence<K...>) {
        (Step<Ops, KnownAt<K, Ops...>()>(c, vf, acc), ...);
    }
};
}  // namespace chain

template <u64... Ops>
PS2RT_VU_INLINE void MacroChain(Context& c) {
    constexpr u64 reads = chain::Reads<Ops...>(), writes = chain::Writes<Ops...>();
    const ps2rt::ThreadFpModes& modes = ps2rt::OwnFpModes();
    if (!kMacroNearest) ps2rt::SetFpMode(modes.vu);
    __m128i vf[32];
    __m128i acc = (reads & chain::kAcc) ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(c.vacc)) : _mm_setzero_si128();
    chain::Load<reads & 0xFFFFFFFFu>(c, vf, std::make_index_sequence<32>());
    chain::Steps<Ops...>::Run(c, vf, acc, std::make_index_sequence<sizeof...(Ops)>());
    chain::Store<writes & 0xFFFFFFFEu>(c, vf, std::make_index_sequence<32>());     // (VF0 never written)
    if constexpr ((writes & chain::kAcc) != 0) _mm_storeu_si128(reinterpret_cast<__m128i*>(c.vacc), acc);
    if (!kMacroNearest) ps2rt::SetFpMode(modes.own);
}
#else
template <u64... Ops>
inline void MacroChain(Context& c) {
    ((((Ops >> 32) & 1) ? Cop2NoFlags(c, u32(Ops)) : Cop2(c, u32(Ops))), ...);
}
#endif

/* An FMAC whose MAC and STATUS the next FMAC overwrites unread (structure.py macro_flags_unread): the same result,
   the flags only while the sticky bits could still change (MacroFmac<false>). */
PS2RT_VU_INLINE void Cop2NoFlags(Context& c, u32 word) {
#if PS2RT_VU_SSE
    const FmacForm f = FmacFormOf(word);
    if (f.valid) {
        MacroFmac<false>(c, word, f);
        return;
    }
#endif
    if (Cop2Quick(c, word)) return;
    Cop2Slow(c, word);
}

}  // namespace lifted

#endif  /* PS2RT_LIFTED_H */
