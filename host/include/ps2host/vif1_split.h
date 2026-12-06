#pragma once
/*
 * VIF1's split (2026-12-05, on by default; PS2HOST_VIF1_SPLIT=0 off): VIF1's worker (vif1_worker.cpp) in two stages, as
 * two threads. Stage 1 (the worker) takes VIF1's commands and UNPACKs their data - into a shadow of VU1's data
 * memory (g_vif1_shadow), each quadword's written fields marked; stage 2 runs VU1 and everything that reaches the
 * GS. What stage 1 does that touches VU1 or the GS goes to stage 2 in order (Vif1Forward and the ones below),
 * after the shadow's fields marked so far (stage 2 writes them into VU1's memory first): VU1 sees at each start
 * exactly the memory it saw with one stage, and the GS gets the same words in the same order. JoinVif1 /
 * Vif1Busy wait for / see both. God of War II at 1080p/120: VIF1's worker the wall, its UNPACK and VIFcode
 * decoding ~16 % of it (P1's sample, 2026-12-05).
 */

#include <cstdint>
#include <functional>

namespace ps2host {

class Vu;

/* The calling thread is stage 1 with the split on: its VU1 data writes go to the shadow. */
bool Vif1Shadowing();

struct Vif1ShadowMemory {
    alignas(16) std::uint32_t quads[1024][4];
    std::uint8_t marks[1024];       // fields written since the last forward (bit f: field f, x = bit 0)
    std::uint16_t dirty[1024];      // the quadwords marked, in the order first marked
    std::uint32_t count = 0;
};
extern Vif1ShadowMemory g_vif1_shadow;

/* `count` consecutive quadwords from `address` (not past data memory's end), the fields `lanes` marked: where
   stage 1 writes them. */
inline std::uint32_t* Vif1ShadowQuads(std::uint32_t address, std::uint32_t count = 1, std::uint32_t lanes = 0xF) {
    Vif1ShadowMemory& s = g_vif1_shadow;
    const std::uint32_t first = address & 0x3FF;
    for (std::uint32_t i = first; i < first + count; ++i) {
        if (!s.marks[i]) s.dirty[s.count++] = std::uint16_t(i);
        s.marks[i] = std::uint8_t(s.marks[i] | lanes);
    }
    return s.quads[first];
}

/* PS2HOST_VIF1_PREFETCH (a test, 2026-12-05; 0 by default): bit 1 = stage 2 fetches the ring's next records
   toward its cache at each VU1 start, bit 2 = the GS feed's next words fetched for writing after each run of
   words (GsWords: XGKICK's copy) - stage 2's copies were ~13 % of it (memmove, P1's sample on b53abae). */
int Vif1Prefetch();

/* PS2HOST_VIF1_PACKED (2026-12-06): UNPACK runs of the usual case (unmasked, STMOD 0/1, WL <= CL, whole elements;
   V4-32/16/8, V2-32/16, S-32) go to stage 2 as their packed words and are unpacked there straight into VU1's memory,
   not into the shadow and copied again - God of War II's UNPACK data is 2.8x smaller packed (P1's VIF_STATS leg,
   15.2 vs 42.9 GB), and stage 2's copies of the shadow were its biggest step. */
bool Vif1PackedUnpacks();
struct Vif1PlainUnpack {
    std::uint32_t format = 0, address = 0, k = 0, wl = 1, cl = 1;   // k: the elements written before this run's
    bool zero_extend = false, offset = false;                       // USN; STMOD 1 (ROW added)
    std::uint32_t row[4] = {};
};
/* Stage 1: `elements` whole elements of `p`'s UNPACK from `words`, unpacked on stage 2 in order. */
void Vif1ForwardUnpack(const Vif1PlainUnpack& p, const std::uint32_t* words, std::uint32_t elements);
/* Stage 2: those elements into `vu`'s data memory (vif.cpp). */
void UnpackPlain(Vu& vu, const Vif1PlainUnpack& p, const std::uint32_t* words, std::uint32_t elements);

/* Stage 1: `command` runs on stage 2 in order (at once anywhere else). */
void Vif1Forward(std::function<void()> command);
/* Stage 1: VU1 started at `pc` (`resume`: where its last program ended - MSCNT) with TOP / ITOP as given. */
void Vif1ForwardStart(std::uint32_t pc, bool resume, std::uint32_t top, std::uint32_t itop);
/* Stage 1: an MPG word for VU1's micro memory at byte `at`. */
void Vif1ForwardMicro(std::uint32_t at, std::uint32_t word);
/* Stage 1: DIRECT's data handed to `sink` (VIF1's on_direct_block) on stage 2, the words copied. */
void Vif1ForwardDirect(const std::function<void(const std::uint32_t*, std::uint32_t, std::uint32_t)>* sink,
                       const std::uint32_t* words, std::uint32_t count, std::uint32_t from);

}  // namespace ps2host
