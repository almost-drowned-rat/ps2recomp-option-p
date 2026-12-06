/*
 * VIFcode decoding (EE User's Manual, chapter 6). A VIFcode is
 *   bits  0-15 IMMEDIATE, 16-23 NUM, 24-30 CMD, 31 interrupt.
 * Data lengths, in 32-bit words:
 *   STMASK 1; STROW, STCOL 4; MPG NUM*2 (NUM 0 = 256);
 *   DIRECT, DIRECTHL IMMEDIATE*4 (0 = 65536 quadwords);
 *   UNPACK (0x60-0x7F) by its element format, NUM and STCYCL's CL and WL;
 *   every other command none.
 *
 * UNPACK's CMD is 0x60 | m << 4 | vn << 2 | vl: m masks, vn + 1 components of
 * 32 >> vl bits (vn 3, vl 3 is V4-5, 16 bits of RGBA 5-5-5-1). IMMEDIATE holds
 * the address in quadwords (bits 0-9), USN (14: zero-extend, not sign-extend)
 * and FLG (15: relative to TOPS). With CL >= WL each CL quadwords take WL
 * elements and skip the rest; with WL > CL each WL take CL elements and the
 * rest are filled from the row and column registers by the mask.
 */

#include "ps2host/vif.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "ps2host/dma.h"
#include "ps2host/memory.h"
#include "ps2host/vif1_split.h"
#include "ps2host/vu.h"

namespace ps2host {
bool OnVif1Worker();            // run.h's (not included here: its Stats would meet this file's)
u64 GuestFrame();               // (run.h's too)
}

namespace ps2host {

namespace {
/* PS2HOST_VIF_WATCH=<hex VU1 quadword>[,...] (diagnosis): each UNPACK into VU1 data memory whose destination covers
   one of them - its VIFcode and where the DMA read it, the range it writes, STCYCL, TOPS / BASE / OFFSET and, for
   V4-32, the quadwords it brings - from frame PS2HOST_VIF_WATCH_FROM, PS2HOST_VIF_WATCH_MAX lines (default 200).
   Where a VU1 program's matrix came from (God of War II's stretched objects, 2026-11-25). */
struct VifWatch {
    bool on = false;
    std::vector<std::uint32_t> quads;
    unsigned long long from = 0;
    std::atomic<int> left{200};
    VifWatch() {
        const char* list = std::getenv("PS2HOST_VIF_WATCH");
        if (!list) return;
        for (const char* p = list; *p;) {
            char* end = nullptr;
            const unsigned long q = std::strtoul(p, &end, 16);
            if (end == p) break;
            quads.push_back(std::uint32_t(q) & 0x3FF);
            p = *end == ',' ? end + 1 : end;
        }
        if (const char* f = std::getenv("PS2HOST_VIF_WATCH_FROM")) from = std::strtoull(f, nullptr, 10);
        if (const char* m = std::getenv("PS2HOST_VIF_WATCH_MAX")) left = std::atoi(m);
        on = !quads.empty();
    }
    // The UNPACK being watched, dumped from VU1 memory when its data is all in (WatchDone): the worker has the
    // words copied at the transfer's start, and the guest's buffer may hold the next frame's by then.
    bool armed = false;
    std::uint32_t first = 0, last = 0;
    std::uint32_t source = 0;       // where the DMA read its first data word (a REF tag's ADDR: the data itself)
};
VifWatch g_vif_watch;

void WatchDone(Vu* vu) {
    if (!g_vif_watch.armed || !vu) return;
    g_vif_watch.armed = false;
    std::fprintf(stderr, "[vifwatch]   data from %08X\n", unsigned(g_vif_watch.source));
    for (std::uint32_t a = g_vif_watch.first, j = 0; j < 8 && a <= g_vif_watch.last; ++a, ++j) {
        const std::uint32_t* q = vu->Quad(a & 0x3FF);
        float f[4];
        std::memcpy(f, q, 16);
        std::fprintf(stderr, "[vifwatch]   %03X %08X %08X %08X %08X  (%g %g %g %g)\n", unsigned(a & 0x3FF),
                     unsigned(q[0]), unsigned(q[1]), unsigned(q[2]), unsigned(q[3]), f[0], f[1], f[2], f[3]);
    }
}

// Words of data an UNPACK of `num` elements in `format` reads, with STCYCL's CL and WL as UNPACK takes them.
std::uint32_t UnpackDataWords(std::uint32_t format, std::uint32_t num, std::uint32_t cl, std::uint32_t wl) {
    const std::uint32_t vl = format & 3, vn = (format >> 2) & 3;
    // Bits per element: components (vn + 1) of 32 >> vl bits; V4-5 packs 16.
    const std::uint32_t bits = (vn == 3 && vl == 3) ? 16 : (vn + 1) * (32u >> vl);
    // With WL > CL (filling writes) only CL of every WL elements come from data.
    std::uint32_t elements = num;
    if (wl > cl) {
        const std::uint32_t partial = num % wl;
        elements = cl * (num / wl) + (partial < cl ? partial : cl);
    }
    return (elements * bits + 31) / 32;
}
}  // namespace

std::uint32_t VifStream::UnpackWords(std::uint32_t format, std::uint32_t num) const {
    return UnpackDataWords(format, num, Cl(), Wl());
}

void VifWalker::Words(const std::uint32_t* words, std::uint32_t count, std::vector<bool>* masks) {
    for (std::uint32_t i = 0; i < count;) {
        if (pending_) {
            const std::uint32_t skip = std::min(pending_, count - i);
            pending_ -= skip;
            i += skip;
            continue;
        }
        const std::uint32_t word = words[i++];
        const std::uint32_t command = (word >> 24) & 0x7F, num = (word >> 16) & 0xFF, immediate = word & 0xFFFF;
        if (command >= 0x60) {
            pending_ = UnpackDataWords(command & 0xF, num ? num : 256, cl_, wl_ ? wl_ : 256);
            continue;
        }
        switch (command) {
            case 0x01: cl_ = immediate & 0xFF; wl_ = immediate >> 8; break;      // STCYCL
            case 0x06: masks->push_back((immediate & 0x8000) != 0); break;      // MSKPATH3
            case 0x20: pending_ = 1; break;                                      // STMASK
            case 0x30: case 0x31: pending_ = 4; break;                           // STROW, STCOL
            case 0x4A: pending_ = (num ? num : 256) * 2; break;                  // MPG
            case 0x50: case 0x51: pending_ = (immediate ? immediate : 0x10000) * 4; break;     // DIRECT(HL)
            default: break;
        }
    }
}

void VifStream::WriteElement(const std::uint32_t value[4], bool from_data) {
    Unpack& u = unpack_;
    if (u.written >= u.num) return;
    const std::uint32_t cl = Cl(), wl = Wl();
    const std::uint32_t k = u.written++;
    const std::uint32_t address = wl <= cl ? u.address + (k / wl) * cl + (k % wl) : u.address + k;
    u.last_address = address;
    if (!vu) return;
    const bool shadow = Vif1Shadowing();
    // V3 writes w too: the stream's next component (ps2autotests dma/vif/unpack - the hardware reads on).
    if (from_data && !u.masked && mode == 0) {      // the usual case: the element as it is
        std::memcpy(shadow ? Vif1ShadowQuads(address) : vu->Quad(address), value, 16);
        return;
    }
    const std::uint32_t position = std::min(k % wl, 3u);
    // The fields written (a write-protected one keeps what VU1's memory holds: with the split, not marked).
    std::uint32_t lanes = 0;
    for (std::uint32_t f = 0; f < 4; ++f) {
        const std::uint32_t m = u.masked ? (mask >> (position * 8 + f * 2)) & 3 : 0;
        if (m != 3) lanes |= 1u << f;               // (a filling write's 0 becomes 1 below: written too)
    }
    std::uint32_t* q = shadow ? Vif1ShadowQuads(address, 1, lanes) : vu->Quad(address);
    for (std::uint32_t f = 0; f < 4; ++f) {
        std::uint32_t m = u.masked ? (mask >> (position * 8 + f * 2)) & 3 : 0;
        if (!from_data && m == 0) m = 1;            // a filling write: the row
        switch (m) {
            case 0: {
                std::uint32_t v = value[f];
                if (mode == 1) v += row[f];
                else if (mode == 2) row[f] = v = v + row[f];
                else if (mode == 3) row[f] = v;     // undocumented: the data as it is, and kept in ROW (dma/vif/stmod)
                q[f] = v;
                break;
            }
            case 1: q[f] = row[f]; break;
            case 2: q[f] = col[position]; break;
            default: break;                         // write-protected
        }
    }
}

void VifStream::UnpackFill() {
    Unpack& u = unpack_;
    const std::uint32_t cl = Cl(), wl = Wl();
    if (wl <= cl) return;
    const std::uint32_t zero[4] = {};
    while (u.written < u.num && (u.written % wl) >= cl) WriteElement(zero, false);
}

void VifStream::V3Pending(std::uint32_t address, bool w_missing) {
    Unpack& u = unpack_;
    u.w_pending = w_missing && !u.masked && mode == 0 && vu;
    u.w_address = address;
}

void VifStream::V3Resolve(std::uint32_t first) {
    Unpack& u = unpack_;
    if (!u.w_pending) return;
    u.w_pending = false;
    if (vu) (Vif1Shadowing() ? Vif1ShadowQuads(u.w_address, 1, 8u) : vu->Quad(u.w_address))[3] = first;
}

void VifStream::Element(const std::uint8_t* b, std::uint32_t c[4], std::size_t avail, bool* w_missing) const {
    const Unpack& u = unpack_;
    const std::uint32_t vl = u.format & 3, vn = (u.format >> 2) & 3;
    c[0] = c[1] = c[2] = c[3] = 0;
    if (w_missing) *w_missing = false;
    if (vn == 3 && vl == 3) {                       // V4-5
        const std::uint32_t v = std::uint32_t(b[0]) | std::uint32_t(b[1]) << 8;
        c[0] = (v & 0x1F) << 3;
        c[1] = ((v >> 5) & 0x1F) << 3;
        c[2] = ((v >> 10) & 0x1F) << 3;
        c[3] = ((v >> 15) & 1) << 7;
        return;
    }
    const std::uint32_t width = 4u >> vl;           // bytes per component
    for (std::uint32_t i = 0; i <= vn; ++i) {
        const std::uint8_t* e = b + i * width;
        if (width == 4) std::memcpy(&c[i], e, 4);
        else if (width == 2) {
            const std::uint16_t h = std::uint16_t(e[0] | e[1] << 8);
            c[i] = u.unsigned_ ? h : std::uint32_t(std::int32_t(std::int16_t(h)));
        } else {
            c[i] = u.unsigned_ ? e[0] : std::uint32_t(std::int32_t(std::int8_t(e[0])));
        }
    }
    if (vn == 0) c[1] = c[2] = c[3] = c[0];             // S: every field
    else if (vn == 1) { c[2] = c[0]; c[3] = c[1]; }     // V2: x y x y
    else if (vn == 2) {                                 // V3: w is the component after the element
        const std::uint8_t* e = b + 3 * width;
        if (avail >= 4 * width) {
            if (width == 4) std::memcpy(&c[3], e, 4);
            else if (width == 2) {
                const std::uint16_t h = std::uint16_t(e[0] | e[1] << 8);
                c[3] = u.unsigned_ ? h : std::uint32_t(std::int32_t(std::int16_t(h)));
            } else {
                c[3] = u.unsigned_ ? e[0] : std::uint32_t(std::int32_t(std::int8_t(e[0])));
            }
        } else if (w_missing) {
            *w_missing = true;                          // not here yet: the next element's x, when it comes
        }
    }
}

void VifStream::UnpackData(std::uint32_t word) {
    Unpack& u = unpack_;
    for (int i = 0; i < 4; ++i) u.bytes.push_back(std::uint8_t(word >> (8 * i)));
    const std::uint32_t vl = u.format & 3, vn = (u.format >> 2) & 3;
    const bool v45 = vn == 3 && vl == 3;
    const std::uint32_t size = v45 ? 2 : (vn + 1) * (4u >> vl);
    std::size_t at = 0;
    while (u.bytes.size() - at >= size && u.written < u.num) {
        std::uint32_t c[4];
        bool missing = false;
        Element(u.bytes.data() + at, c, u.bytes.size() - at, &missing);
        at += size;
        V3Resolve(c[0]);
        WriteElement(c, true);
        V3Pending(u.last_address, missing && u.written < u.num);
        UnpackFill();
    }
    u.bytes.erase(u.bytes.begin(), u.bytes.begin() + std::ptrdiff_t(at));
}

namespace {
/* PS2HOST_VIF_STATS=1: the words UNPACK took, by format, mask, STMOD, CL/WL and whether a part-read element was
   pending - printed at the end (which paths a game's data takes; diagnosis only, one relaxed check when off). */
struct VifStats {
    bool on = std::getenv("PS2HOST_VIF_STATS") != nullptr;
    std::atomic<unsigned long long> words[16][2][4][2][2] = {};
    // UnpackRun's calls, the elements its widened runs stored (V4-16 / V4-8 / V2-16), and by WL against CL
    std::atomic<unsigned long long> calls{0}, widened{0}, wl_less{0}, wl_equal{0};
    void Print() {
        if (!on) return;
        std::fprintf(stderr, "[vif stats] UnpackRun calls %llu (WL < CL %llu, WL = CL %llu), elements widened in runs %llu\n",
                     calls.load(), wl_less.load(), wl_equal.load(), widened.load());
        std::fprintf(stderr, "[vif stats] UNPACK words by format (vn<<2|vl), masked, STMOD, WL>CL, part-read pending:\n");
        for (int f = 0; f < 16; ++f)
            for (int m = 0; m < 2; ++m)
                for (int s = 0; s < 4; ++s)
                    for (int w = 0; w < 2; ++w)
                        for (int p = 0; p < 2; ++p)
                            if (unsigned long long n = words[f][m][s][w][p].load())
                                std::fprintf(stderr, "[vif stats] format 0x%X masked %d stmod %d wl>cl %d pending %d: %llu words\n",
                                             f, m, s, w, p, n);
    }
};
VifStats& Stats() {
    static VifStats stats;
    return stats;
}
}  // namespace

// at the end of a run (main.cpp, before the process is taken down - no destructors run)
void PrintVifStats() { Stats().Print(); }

/* Stage 2's half of a forwarded UNPACK run (Vif1ForwardUnpack): `elements` whole elements from `words` into VU1's
   data memory as UnpackRun's usual case stores them - element k + i at address + (k / WL) * CL + k % WL (WL <= CL),
   past data memory's end wrapping as Vu::Quad does, ROW added under STMOD 1. */
void UnpackPlain(Vu& vu, const Vif1PlainUnpack& p, const std::uint32_t* words, std::uint32_t elements) {
    const std::uint32_t wl = p.wl, cl = p.cl;
    std::uint32_t in_cycle = p.k % wl, base = p.address + (p.k / wl) * cl;
    const auto next = [&] {
        if (++in_cycle == wl) {
            in_cycle = 0;
            base += cl;
        }
    };
    const bool zero_extend = p.zero_extend;
#if PS2RT_VU_SSE41
    const __m128i add = p.offset ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(p.row)) : _mm_setzero_si128();
    // The elements in spans of consecutive quadwords - to the cycle's end (WL < CL) or data memory's - a pointer
    // stepped inside each (an address masked and a cycle test an element were UnpackPlain's own 6 %, P1's stage-2
    // sample on 629815e).
    const auto spans = [&](auto element) {
        // WL < CL (God of War II: 58 % of its UNPACK runs, a cycle's WL often one or two) with every element landing
        // before data memory's end: one loop stepping over the skipped quadwords, as UnpackRun's - spans of a cycle
        // each made UnpackPlain dearer (13.1 % of stage 2 against 8.8 % element by element, P1's sample on 5057914).
        if (wl < cl && elements) {
            const std::uint32_t last = in_cycle + elements - 1;
            if ((last / wl) * cl + last % wl + 1 <= vu.QuadsToEnd(base)) {
                __m128i* q = reinterpret_cast<__m128i*>(vu.Quad(base));
                std::uint32_t at = in_cycle, slot = in_cycle;
                for (std::uint32_t i = 0; i < elements; ++i) {
                    _mm_storeu_si128(q + at, _mm_add_epi32(element(i), add));
                    ++at;
                    if (++slot == wl) {
                        slot = 0;
                        at += cl - wl;
                    }
                }
                return;
            }
        }
        std::uint32_t i = 0;
        while (i < elements) {
            const std::uint32_t at = base + in_cycle;
            const std::uint32_t cycle_left = wl == cl ? ~0u : wl - in_cycle;
            const std::uint32_t n = std::min(std::min(elements - i, cycle_left), vu.QuadsToEnd(at));
            __m128i* q = reinterpret_cast<__m128i*>(vu.Quad(at));
            for (std::uint32_t j = 0; j < n; ++j) _mm_storeu_si128(q + j, _mm_add_epi32(element(i + j), add));
            i += n;
            in_cycle += n;
            if (wl == cl) {
                base += in_cycle;
                in_cycle = 0;
            } else if (in_cycle == wl) {
                in_cycle = 0;
                base += cl;
            }
        }
    };
    switch (p.format) {
        case 0xC:                                                   // V4-32
            if (wl == cl && !p.offset) {                            // consecutive quadwords: a run to memory's end
                std::uint32_t at = p.address + p.k, i = 0;
                while (i < elements) {
                    const std::uint32_t n = std::min(elements - i, vu.QuadsToEnd(at));
                    std::memcpy(vu.Quad(at), words + 4 * i, std::size_t(n) * 16);
                    i += n;
                    at += n;
                }
                return;
            }
            spans([&](std::uint32_t i) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(words + 4 * i)); });
            return;
        case 0xD:                                                   // V4-16
            if (zero_extend)
                spans([&](std::uint32_t i) {
                    return _mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(words + 2 * i)));
                });
            else
                spans([&](std::uint32_t i) {
                    return _mm_cvtepi16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(words + 2 * i)));
                });
            return;
        case 0xE:                                                   // V4-8
            if (zero_extend)
                spans([&](std::uint32_t i) { return _mm_cvtepu8_epi32(_mm_cvtsi32_si128(int(words[i]))); });
            else
                spans([&](std::uint32_t i) { return _mm_cvtepi8_epi32(_mm_cvtsi32_si128(int(words[i]))); });
            return;
        case 0x5:                                                   // V2-16: x y x y
            if (zero_extend)
                spans([&](std::uint32_t i) {
                    return _mm_shuffle_epi32(_mm_cvtepu16_epi32(_mm_cvtsi32_si128(int(words[i]))), _MM_SHUFFLE(1, 0, 1, 0));
                });
            else
                spans([&](std::uint32_t i) {
                    return _mm_shuffle_epi32(_mm_cvtepi16_epi32(_mm_cvtsi32_si128(int(words[i]))), _MM_SHUFFLE(1, 0, 1, 0));
                });
            return;
        default: break;
    }
#endif
    auto half = [zero_extend](std::uint32_t h) {
        return zero_extend ? (h & 0xFFFF) : std::uint32_t(std::int32_t(std::int16_t(std::uint16_t(h))));
    };
    auto byte = [zero_extend](std::uint32_t b) {
        return zero_extend ? (b & 0xFF) : std::uint32_t(std::int32_t(std::int8_t(std::uint8_t(b))));
    };
    const std::uint32_t per = p.format == 0xC ? 4 : p.format == 0xD || p.format == 0x4 ? 2 : 1;
    for (std::uint32_t i = 0; i < elements; ++i) {
        std::uint32_t* q = vu.Quad(base + in_cycle);
        const std::uint32_t* w = words + per * i;
        switch (p.format) {
            case 0xC: std::memcpy(q, w, 16); break;                                 // V4-32
            case 0x4: q[0] = w[0]; q[1] = w[1]; q[2] = w[0]; q[3] = w[1]; break;    // V2-32
            case 0x0: q[0] = q[1] = q[2] = q[3] = w[0]; break;                      // S-32
            case 0xD: q[0] = half(w[0]); q[1] = half(w[0] >> 16); q[2] = half(w[1]); q[3] = half(w[1] >> 16); break;
            case 0x5: {                                                             // V2-16
                const std::uint32_t x = half(w[0]), y = half(w[0] >> 16);
                q[0] = x; q[1] = y; q[2] = x; q[3] = y;
                break;
            }
            default: q[0] = byte(w[0]); q[1] = byte(w[0] >> 8); q[2] = byte(w[0] >> 16); q[3] = byte(w[0] >> 24); break;
        }
        if (p.offset)
            for (int f = 0; f < 4; ++f) q[f] += p.row[f];
        next();
    }
}

void VifStream::UnpackRun(const std::uint32_t* words, std::uint32_t count) {
    Unpack& u = unpack_;
    const std::uint32_t vl = u.format & 3, vn = (u.format >> 2) & 3;
    const std::uint32_t size = (vn == 3 && vl == 3) ? 2 : (vn + 1) * (4u >> vl);
    // Where `n` consecutive quadwords from `at` are written: VU1's memory, or with the split stage 1's shadow
    // (vif1_split.h), all four fields marked.
    const bool shadow = Vif1Shadowing();
    const auto dst = [this, shadow](std::uint32_t at, std::uint32_t n = 1) {
        return shadow ? Vif1ShadowQuads(at, n) : vu->Quad(at);
    };
    if (VifStats& st = Stats(); st.on) {
        st.words[u.format & 15][u.masked ? 1 : 0][mode & 3][Wl() > Cl() ? 1 : 0][u.bytes.empty() ? 0 : 1].fetch_add(
            count, std::memory_order_relaxed);
        st.calls.fetch_add(1, std::memory_order_relaxed);
        (Wl() < Cl() ? st.wl_less : st.wl_equal).fetch_add(Wl() <= Cl() ? 1 : 0, std::memory_order_relaxed);
    }
    // A V3-32 quadword from the last run waiting for its w: this run's first word (the next element's x).
    if (u.w_pending && u.format == 0x8 && u.bytes.empty() && count) V3Resolve(words[0]);
    // The usual case, in one loop: unmasked, no addition (STMOD 0), CL >= WL
    // (no filling writes), elements of whole words, none part-read - each
    // stored as WriteElement would, its address kept by counting rather than
    // dividing.
    // PS2HOST_VIF_SLOW=1: every element the general way (Element, WriteElement) - the fast paths below checked
    // against it on a game's own data (diagnosis only).
    static const bool slow = std::getenv("PS2HOST_VIF_SLOW") != nullptr;
    // STMOD 1 (offset: ROW added to every field) too, but for V3-32 (its w may come later, unadded as WriteElement
    // has it) - God of War II's V4-16 / V2-16 / V2-32 with it, 68 M words to its first fight (PS2HOST_VIF_STATS,
    // P1 2026-11-26), went an element at a time.
    const bool offset = mode == 1 && u.format != 0x8;
    if (!slow && u.bytes.empty() && size % 4 == 0 && !u.masked && (mode == 0 || offset) && vu &&
        Wl() <= Cl() && (u.format == 0xC || u.format == 0x8 || u.format == 0x4 ||
                                           u.format == 0x0 || u.format == 0xD || u.format == 0x5 ||
                                           u.format == 0xE)) {
        const std::uint32_t per = size / 4, wl = Wl(), cl = Cl();
        std::uint32_t k = u.written, in_cycle = k % wl, base = u.address + (k / wl) * cl, used = 0;
        const bool zero_extend = u.unsigned_;
        auto half = [zero_extend](std::uint32_t h) {
            return zero_extend ? (h & 0xFFFF) : std::uint32_t(std::int32_t(std::int16_t(std::uint16_t(h))));
        };
        auto byte = [zero_extend](std::uint32_t b) {
            return zero_extend ? (b & 0xFF) : std::uint32_t(std::int32_t(std::int8_t(std::uint8_t(b))));
        };
        // With the split and PS2HOST_VIF1_PACKED: the whole elements of this run handed to stage 2 as they came
        // (Vif1ForwardUnpack), unpacked there straight into VU1's memory (UnpackPlain) - no shadow, no second copy
        // of the widened quadwords (PCSX2's MTVU shape). Not V3-32: its w may come with the next run.
        if (shadow && u.format != 0x8 && Vif1PackedUnpacks()) {
            const std::uint32_t m = std::min((count - used) / per, u.num - k);
            if (m) {
                Vif1PlainUnpack p;
                p.format = u.format;
                p.address = u.address;
                p.k = k;
                p.wl = wl;
                p.cl = cl;
                p.zero_extend = zero_extend;
                p.offset = offset;
                for (int f = 0; f < 4; ++f) p.row[f] = row[f];
                Vif1ForwardUnpack(p, words + used, m);
                used += per * m;
                k += m;
            }
        }
        // V4-32 writing every quadword it passes (WL = CL): the words as they
        // are into consecutive quadwords - a run at a time, up to the end of
        // data memory (the vertices the game sends, most of an UNPACK's data).
        if (u.format == 0xC && wl == cl && !offset) {
            while (count - used >= 4 && k < u.num) {
                const std::uint32_t at = u.address + k;
                // (nested std::min: the initializer-list form went out of line to the STL's vectorised minmax_element
                //  dispatch every run - 11 % of God of War II's VIF1 worker, P1's --sample-vif1 2026-11-27)
                const std::uint32_t n = std::min(std::min((count - used) / 4, u.num - k), vu->QuadsToEnd(at));
                std::memcpy(dst(at, n), words + used, std::size_t(n) * 16);
                used += 4 * n;
                k += n;
            }
            in_cycle = k % wl;
            base = u.address + (k / wl) * cl;
        }
#if PS2RT_VU_SSE41
        // V4-16, V4-8, V2-16 writing every quadword (WL = CL): a run of elements into consecutive quadwords, each
        // widened in one instruction (pmovsx / pmovzx) and ROW added under STMOD 1 - V4-16 alone is a third of God
        // of War II's UNPACK words, and UnpackRun's element loop 6.5 % of its VIF1 worker (P1, 2026-11-26).
        // WL < CL too (skipping): the WL elements of a cycle are consecutive quadwords, then CL - WL skipped.
        if (u.format == 0xD || u.format == 0xE || u.format == 0x5) {
            const __m128i add = offset ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(row)) : _mm_setzero_si128();
            const std::uint32_t k0 = k;
            // The elements the words hold, worked out once (a division a cycle under WL < CL was the loop's
            // hottest line: P1's 120-Hz --sample-vif1, 2026-11-27).
            std::uint32_t avail = (count - used) / per;
            const auto element = [&](const std::uint32_t* w, std::uint32_t i) {
                __m128i v;
                if (u.format == 0xD) {                                              // V4-16
                    const __m128i h = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + 2 * i));
                    v = zero_extend ? _mm_cvtepu16_epi32(h) : _mm_cvtepi16_epi32(h);
                } else if (u.format == 0xE) {                                       // V4-8
                    const __m128i b8 = _mm_cvtsi32_si128(int(w[i]));
                    v = zero_extend ? _mm_cvtepu8_epi32(b8) : _mm_cvtepi8_epi32(b8);
                } else {                                                            // V2-16: x y x y
                    const __m128i h = _mm_cvtsi32_si128(int(w[i]));
                    v = zero_extend ? _mm_cvtepu16_epi32(h) : _mm_cvtepi16_epi32(h);
                    v = _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 1, 0));
                }
                return _mm_add_epi32(v, add);
            };
            // WL < CL with all the elements left landing before data memory's end: one loop over them, stepping
            // over the skipped quadwords - the run-at-a-time loop below took a run per cycle (WL elements, often
            // one or two) with its bounds worked out each time, ~40 % of UnpackRun's time (P1's 120-Hz
            // --sample-vif1 on fdca409, 2026-12-01).
            if (wl < cl && avail && k < u.num) {
                const std::uint32_t m = std::min(avail, u.num - k);
                const std::uint32_t last = in_cycle + m - 1;
                if ((last / wl) * cl + last % wl + 1 <= vu->QuadsToEnd(base)) {
                    __m128i* q = reinterpret_cast<__m128i*>(shadow ? g_vif1_shadow.quads[base & 0x3FF] : vu->Quad(base));
                    const std::uint32_t* w = words + used;
                    std::uint32_t at = in_cycle, slot = in_cycle;
                    for (std::uint32_t i = 0; i < m; ++i) {
                        if (shadow) Vif1ShadowQuads(base + at);         // (marked: the quadwords stepped over not)
                        _mm_storeu_si128(q + at, element(w, i));
                        ++at;
                        if (++slot == wl) {
                            slot = 0;
                            at += cl - wl;
                        }
                    }
                    used += per * m;
                    k += m;
                    avail -= m;
                    base += ((in_cycle + m) / wl) * cl;
                    in_cycle = (in_cycle + m) % wl;
                }
            }
            while (avail && k < u.num) {
                const std::uint32_t at = base + in_cycle;
                const std::uint32_t cycle_left = wl == cl ? ~0u : wl - in_cycle;
                const std::uint32_t n = std::min(std::min(avail, u.num - k),
                                                 std::min(cycle_left, vu->QuadsToEnd(at)));
                avail -= n;
                __m128i* q = reinterpret_cast<__m128i*>(dst(at, n));
                const std::uint32_t* w = words + used;
                for (std::uint32_t i = 0; i < n; ++i) _mm_storeu_si128(q + i, element(w, i));
                used += per * n;
                k += n;
                in_cycle += n;
                if (wl == cl) {
                    in_cycle = k % wl;
                    base = u.address + (k / wl) * cl;
                } else if (in_cycle == wl) {
                    in_cycle = 0;
                    base += cl;
                }
            }
            if (VifStats& st = Stats(); st.on) st.widened.fetch_add(k - k0, std::memory_order_relaxed);
        }
#endif
        while (count - used >= per && k < u.num) {
            std::uint32_t* q = dst(base + in_cycle);
            const std::uint32_t* w = words + used;
            switch (u.format) {
                case 0xC: std::memcpy(q, w, 16); break;                             // V4-32
                case 0x8: {                                                         // V3-32: w the next word
                    std::memcpy(q, w, 12);
                    if (count - used > per) {
                        q[3] = w[3];
                    } else {
                        q[3] = 0;                       // not here yet: the next run's first word, or 0 at the end
                        if (k + 1 < u.num) { u.w_pending = true; u.w_address = base + in_cycle; }
                    }
                    break;
                }
                case 0x4: q[0] = w[0]; q[1] = w[1]; q[2] = w[0]; q[3] = w[1]; break; // V2-32: x y x y
                case 0x0: q[0] = q[1] = q[2] = q[3] = w[0]; break;                  // S-32
                case 0xD:                                                           // V4-16
                    q[0] = half(w[0]); q[1] = half(w[0] >> 16); q[2] = half(w[1]); q[3] = half(w[1] >> 16);
                    break;
                case 0x5: {                                                         // V2-16
                    const std::uint32_t x = half(w[0]), y = half(w[0] >> 16);
                    q[0] = x; q[1] = y; q[2] = x; q[3] = y;
                    break;
                }
                default:                                                            // V4-8
                    q[0] = byte(w[0]); q[1] = byte(w[0] >> 8); q[2] = byte(w[0] >> 16); q[3] = byte(w[0] >> 24);
                    break;
            }
            if (offset)
                for (int f = 0; f < 4; ++f) q[f] += row[f];
            used += per;
            ++k;
            if (++in_cycle == wl) {
                in_cycle = 0;
                base += cl;
            }
        }
        u.written = k;
        words += used;
        count -= used;
    }
    // V3-16 (6 bytes an element) in the usual case - unmasked, STMOD 0, CL >= WL:
    // two elements at a time (three words), so a run stays on whole words;
    // what is left (fewer than three words, or one element) goes the byte way
    // below. w is the stream's next component, as Element reads it: the next
    // element's x, or - past this run - the next run's first (w_pending), or
    // 0 at the unpack's end. A third of ZOE's UNPACK words in its fight
    // (PS2HOST_VIF_STATS, 2026-11-18) - the byte path was ~8 % of a core.
    if (!slow && u.format == 0x9 && !u.masked && mode == 0 && vu && Wl() <= Cl()) {
        // leftover bytes of a part-read element first (at most two words make it whole again)
        while (!u.bytes.empty() && count) {
            UnpackData(*words++);
            --count;
        }
        if (u.bytes.empty()) {
            const std::uint32_t wl = Wl(), cl = Cl();
            std::uint32_t k = u.written, in_cycle = k % wl, base = u.address + (k / wl) * cl, used = 0;
            const bool zero_extend = u.unsigned_;
            auto half = [zero_extend](std::uint32_t h) {
                return zero_extend ? (h & 0xFFFF) : std::uint32_t(std::int32_t(std::int16_t(std::uint16_t(h))));
            };
            auto store = [&](std::uint32_t x, std::uint32_t y, std::uint32_t z, std::uint32_t w) {
                std::uint32_t* q = dst(base + in_cycle);
                q[0] = x; q[1] = y; q[2] = z; q[3] = w;
                u.last_address = base + in_cycle;
                ++k;
                if (++in_cycle == wl) {
                    in_cycle = 0;
                    base += cl;
                }
            };
            if (count >= 3 && k + 2 <= u.num && u.w_pending) V3Resolve(half(words[0]));
            while (count - used >= 3 && k + 2 <= u.num) {
                const std::uint32_t* w = words + used;
                const std::uint32_t x0 = half(w[0]), y0 = half(w[0] >> 16), z0 = half(w[1]);
                const std::uint32_t x1 = half(w[1] >> 16), y1 = half(w[2]), z1 = half(w[2] >> 16);
                store(x0, y0, z0, x1);
                used += 3;
                if (count - used >= 1) {
                    store(x1, y1, z1, half(w[3]));
                } else {
                    store(x1, y1, z1, 0);   // the next component not here yet: the next run's first, or 0 at the end
                    if (k < u.num) { u.w_pending = true; u.w_address = u.last_address; }
                }
            }
            u.written = k;
            words += used;
            count -= used;
        }
    }
    // V3-8 (3 bytes an element) in the usual case - unmasked, STMOD 0, CL >= WL: four elements a time (three
    // words), w the next element's x as with V3-16 (past this run the next run's first byte, w_pending, or 0 at the
    // unpack's end); the rest the byte way below. 7 % of God of War II's UNPACK words to its first fight, every one
    // a byte at a time through the byte buffer (PS2HOST_VIF_STATS, P1 2026-11-26).
    if (!slow && u.format == 0xA && !u.masked && mode == 0 && vu && Wl() <= Cl()) {
        while (!u.bytes.empty() && count) {         // a part-read element's bytes first
            UnpackData(*words++);
            --count;
        }
        if (u.bytes.empty()) {
            const std::uint32_t wl = Wl(), cl = Cl();
            std::uint32_t k = u.written, in_cycle = k % wl, base = u.address + (k / wl) * cl, used = 0;
            const bool zero_extend = u.unsigned_;
            auto byte = [zero_extend](std::uint32_t b) {
                return zero_extend ? (b & 0xFF) : std::uint32_t(std::int32_t(std::int8_t(std::uint8_t(b))));
            };
            auto store = [&](std::uint32_t x, std::uint32_t y, std::uint32_t z, std::uint32_t w) {
                std::uint32_t* q = dst(base + in_cycle);
                q[0] = x; q[1] = y; q[2] = z; q[3] = w;
                u.last_address = base + in_cycle;
                ++k;
                if (++in_cycle == wl) {
                    in_cycle = 0;
                    base += cl;
                }
            };
            if (count >= 3 && k + 4 <= u.num && u.w_pending) V3Resolve(byte(words[0]));
            while (count - used >= 3 && k + 4 <= u.num) {
                const std::uint32_t* w = words + used;
                std::uint32_t b[12];
                for (int i = 0; i < 12; ++i) b[i] = byte(w[i / 4] >> (8 * (i % 4)));
                store(b[0], b[1], b[2], b[3]);
                store(b[3], b[4], b[5], b[6]);
                store(b[6], b[7], b[8], b[9]);
                used += 3;
                if (count - used >= 1) {
                    store(b[9], b[10], b[11], byte(w[3]));
                } else {
                    store(b[9], b[10], b[11], 0);   // the next component not here yet: the next run's first, or 0
                    if (k < u.num) { u.w_pending = true; u.w_address = u.last_address; }
                }
            }
            u.written = k;
            words += used;
            count -= used;
        }
    }
    // Elements of whole words, none part-read: straight from the words (the
    // bytes are the same; the byte buffer would hold just these).
    if (u.bytes.empty() && size % 4 == 0) {
        const std::uint32_t per = size / 4;
        const std::uint8_t* bytes = reinterpret_cast<const std::uint8_t*>(words);
        std::uint32_t used = 0;
        while (count - used >= per && u.written < u.num) {
            std::uint32_t c[4];
            bool missing = false;
            Element(bytes + std::size_t(used) * 4, c, std::size_t(count - used) * 4, &missing);
            used += per;
            V3Resolve(c[0]);
            WriteElement(c, true);
            V3Pending(u.last_address, missing && u.written < u.num);
            UnpackFill();
        }
        words += used;
        count -= used;
    }
    for (std::uint32_t i = 0; i < count; ++i) UnpackData(words[i]);
}

void VifStream::Start(std::uint32_t pc, bool resume) {
    if (double_buffered) {
        top = tops;
        dbf ^= 1;
        tops = base + (dbf ? offset : 0);
    }
    itop = itops;
    if (!vu) return;
    if (Vif1Shadowing()) {          // stage 2 runs it, after the UNPACKs before it (MSCNT: from where VU1 ended)
        Vif1ForwardStart(pc, resume, top, itop);
        return;
    }
    if (g_vif_watch.on && vu->data.size() == 16384 && GuestFrame() >= g_vif_watch.from &&
        g_vif_watch.left.fetch_sub(1) > 0)
        std::fprintf(stderr, "[vifwatch] start pc %04X top %03X itop %03X tops %03X dbf %u\n", unsigned(pc),
                     unsigned(top & 0x3FF), unsigned(itop & 0x3FF), unsigned(tops & 0x3FF), unsigned(dbf));
    vu->top = top;
    vu->itop = itop;
    vu->Run(pc);
    end_pc_ = vu->resume;
}

void VifStream::Words(const std::uint32_t* words, std::uint32_t count, std::uint32_t from) {
    for (std::uint32_t i = 0; i < count;) {
        if (stalled_) {                         // the rest waits behind the interrupt's stall (Stall)
            held_.insert(held_.end(), words + i, words + count);
            break;
        }
        if (pending_ && data_ == Data::Unpack) {
            const std::uint32_t run = std::min(pending_, count - i);
            pending_ -= run;
            data_words_ += run;
            data_index_ += run;
            g_dma_source = from + 4 * i;
            if (g_vif_watch.armed && !g_vif_watch.source) g_vif_watch.source = g_dma_source;
            UnpackRun(words + i, run);
            i += run;
            if (!pending_ && g_vif_watch.armed) WatchDone(vu);
            if (!pending_ && interrupt_after_) Stall();
            continue;
        }
        if (pending_ && data_ == Data::Direct && on_direct_block) {
            const std::uint32_t run = std::min(pending_, count - i);
            pending_ -= run;
            data_words_ += run;
            data_index_ += run;
            if (Vif1Shadowing()) Vif1ForwardDirect(&on_direct_block, words + i, run, from + 4 * i);
            else on_direct_block(words + i, run, from + 4 * i);
            i += run;
            if (!pending_ && interrupt_after_) Stall();
            continue;
        }
        g_dma_source = from + 4 * i;
        Word(words[i++]);
    }
    mirror_due_ = true;             // mirrored when the registers are read (MirrorIfDue)
}

void VifStream::Reset() {
    pending_ = 0;
    data_ = Data::None;
    data_index_ = 0;
    unpack_.bytes.clear();
    unpack_.w_pending = false;
    unpack_.written = unpack_.num;
    stalled_ = interrupt_after_ = false;
    held_.clear();
    stat_flags_ = 0;
    Mirror();
}

namespace {
bool NoStall() {
    static const bool off = std::getenv("PS2HOST_VIF_NO_STALL") != nullptr;
    return off;
}
}  // namespace

void VifStream::Stall() {
    interrupt_after_ = false;
    stat_flags_ |= kStatVis | kStatInt;
    // (PS2HOST_VIF_NO_STALL: told all the same, the first time - what a stall would have waited at.)
    if (NoStall()) stat_flags_ &= ~kStatVis;
    else stalled_ = true;
    {
        if (stalls_++ == 0) {
            std::fprintf(stderr, "[vif] VIF%d %s by a VIFcode's interrupt bit (0x%08X)%s\n",
                         register_base == 0x10003C00u ? 1 : 0, NoStall() ? "would stall (PS2HOST_VIF_NO_STALL)" : "stalled",
                         unsigned(code_), NoStall() ? "" : " - goes on at FBRST.STC");
            // The codes before it, oldest first, with where they came from: a code read out of data (a stream
            // out of step) shows as an unknown command after an UNPACK / DIRECT whose size was wrong.
            std::string recent;
            for (std::uint32_t k = 0; k < 8; ++k) {
                const std::uint32_t at = (recent_at_ + k) & 7;
                if (!recent_codes_[at] && !recent_from_[at]) continue;
                char one[40];
                std::snprintf(one, sizeof one, " %08X@%08X", unsigned(recent_codes_[at]), unsigned(recent_from_[at]));
                recent += one;
            }
            std::fprintf(stderr, "[vif]   the VIFcodes before it (code@memory):%s; worker %s\n", recent.c_str(),
                         OnVif1Worker() ? "yes" : "no");
            // (The tags as of now on the EE's thread: with the worker, the chains walked since this data was copied.)
            const std::uint32_t last_from = recent_from_[(recent_at_ - 1) & 7];
            std::fprintf(stderr, "[vif]   DMA tags walked lately at or towards %08X +-1 KB (#n tag@TADR):%s\n",
                         unsigned(last_from), RecentDmaTags(last_from, 0x400).c_str());
            std::fprintf(stderr, "[dma trace] the last tags walked in PS2HOST_DMA_TRACE's range:%s\n",
                         RangedDmaTags(40).c_str());
            // Guest memory around the code as it is now (God of War II's one stall, 2026-11-27: a NOP with the
            // bit at 0x01F7FFF8, a REF of 0xCC3 quadwords from 0x01F7FE40 - what lies before and after it).
            // The DMAC as it is now: D_CTRL (MFD in bits 2-3), the MFIFO ring (D_RBOR, D_RBSR), the scratchpad's
            // channels' (fromSPR 0x1000D000, toSPR 0x1000D400) MADR / QWC - is the 64 KB below 0x01F80000 a ring?
            {
                auto reg = [](std::uint32_t a) {
                    const std::uint32_t* w = reinterpret_cast<const std::uint32_t*>(GuestMemory().Translate(a, 4));
                    return w ? *w : 0u;
                };
                std::fprintf(stderr, "[vif]   DMAC now: D_CTRL %08X D_RBOR %08X D_RBSR %08X; fromSPR CHCR %08X MADR %08X "
                             "QWC %08X; toSPR CHCR %08X MADR %08X QWC %08X; VIF1 CHCR %08X MADR %08X TADR %08X\n",
                             unsigned(reg(0x1000E000u)), unsigned(reg(0x1000E040u)), unsigned(reg(0x1000E050u)),
                             unsigned(reg(0x1000D000u)), unsigned(reg(0x1000D010u)), unsigned(reg(0x1000D020u)),
                             unsigned(reg(0x1000D400u)), unsigned(reg(0x1000D410u)), unsigned(reg(0x1000D420u)),
                             unsigned(reg(0x10009000u)), unsigned(reg(0x10009010u)), unsigned(reg(0x10009030u)));
            }
            // ...and where the codes before it began (the oldest of them, a few quadwords back: the tag that sent
            // them, as memory has it now - against the tag as the chain was walked, above: written after the
            // transfer started?).
            const std::uint32_t first_from = recent_from_[recent_at_ & 7] ? recent_from_[recent_at_ & 7] : last_from;
            for (std::uint32_t row = (first_from & ~0xFu) - 0x40u; row < (first_from & ~0xFu) + 0x20u; row += 0x10u) {
                const std::uint32_t* w =
                    reinterpret_cast<const std::uint32_t*>(GuestMemory().Translate(row, 16));
                if (!w) break;
                std::fprintf(stderr, "[vif]   %08X: %08X %08X %08X %08X (where its codes began)\n", unsigned(row),
                             unsigned(w[0]), unsigned(w[1]), unsigned(w[2]), unsigned(w[3]));
            }
            for (std::uint32_t row = (last_from & ~0xFu) - 0x40u; row < (last_from & ~0xFu) + 0x50u; row += 0x10u) {
                const std::uint32_t* w =
                    reinterpret_cast<const std::uint32_t*>(GuestMemory().Translate(row, 16));
                if (!w) break;
                std::fprintf(stderr, "[vif]   %08X: %08X %08X %08X %08X\n", unsigned(row), unsigned(w[0]),
                             unsigned(w[1]), unsigned(w[2]), unsigned(w[3]));
            }
        }
    }
    if (on_interrupt) {        // (with the split: after the VU1 and GS work before it, as with one stage)
                    if (Vif1Shadowing()) Vif1Forward([this] { on_interrupt(); });
                    else on_interrupt();
                }
}

void VifStream::SetErr(std::uint32_t err) {
    static int told = 0;
    if (told++ < 4)
        std::fprintf(stderr, "[vif] VIF%d_ERR = 0x%X (MII %s)\n", register_base == 0x10003C00u ? 1 : 0, unsigned(err),
                     (err & 1) ? "on: interrupt bits ignored" : "off");
    mask_interrupt_ = (err & 1) != 0;
}

void VifStream::Continue() {
    stat_flags_ &= ~(kStatVis | kStatInt);
    if (!stalled_) {
        Mirror();
        return;
    }
    stalled_ = false;
    std::vector<std::uint32_t> words;
    words.swap(held_);
    std::size_t i = 0;
    for (; i < words.size() && !stalled_; ++i) Word(words[i]);
    // Stalled again: what is left waits again, ahead of anything newer.
    if (i < words.size()) held_.insert(held_.begin(), words.begin() + std::ptrdiff_t(i), words.end());
    Mirror();
}

void VifStream::Mirror() {
    mirror_due_ = false;
    if (!register_base) return;
    // The register block (0x180 bytes, one window) translated once, and a register written only when it changes:
    // this runs after every DMA chunk (~8,000 a second in ZOE's fight) and the EE's thread reads the same cache
    // lines - rewriting all 22 every time was 7.8 % of a core on VIF1's worker (P-Gate 3 profile, 2026-11-17).
    // (Guest memory's blocks stay where they are for the run: translated once.)
    if (!mirror_bytes_) mirror_bytes_ = GuestMemory().Translate(register_base, 0x180);
    std::uint8_t* const regs = mirror_bytes_;
    if (!regs) return;
    auto put = [regs](std::uint32_t offset_in, std::uint32_t value) {
        std::uint32_t old;
        std::memcpy(&old, regs + offset_in, 4);
        if (old != value) std::memcpy(regs + offset_in, &value, 4);
    };
    // STAT: VPS (bits 0-1) 1 while a command waits for its data; the rest as they are.
    std::uint32_t stat = 0;
    std::memcpy(&stat, regs, 4);
    // MRK, VIS, INT as this model keeps them (stat_flags_); VPS 2 with a VIFcode waiting behind a stall.
    const std::uint32_t vps = stalled_ ? (held_.empty() ? 0u : 2u) : (pending_ && data_ != Data::None ? 1u : 0u);
    put(0x00, (stat & ~(3u | kStatMrk | kStatVis | kStatInt)) | stat_flags_ | vps);
    put(0x40, cycle_length_ | write_length_ << 8);                      // CYCLE
    put(0x50, mode);                                                    // MODE
    // NUM: what is left to write - an UNPACK of NUM 0 (256) that has written nothing reads 256 on VIF1 but 0 on
    // VIF0 (its register is 8 bits wide; ps2autotests dma/vif/unpack, the console's readings, lines 27 and 54).
    put(0x60, data_ == Data::Unpack && pending_
                  ? (unpack_.num - unpack_.written) & (double_buffered ? 0x1FFu : 0xFFu) : 0);   // NUM
    put(0x70, mask);                                                    // MASK
    put(0x80, code_);                                                   // CODE
    put(0x90, itops);                                                   // ITOPS
    if (double_buffered) {
        put(0xA0, base);                                                // BASE
        put(0xB0, offset);                                              // OFST
        put(0xC0, tops);                                                // TOPS
        put(0xE0, top);                                                 // TOP
    }
    put(0xD0, itop);                                                    // ITOP
    for (int i = 0; i < 4; ++i) {
        put(0x100 + 0x10 * i, row[i]);                                  // R0-R3
        put(0x140 + 0x10 * i, col[i]);                                  // C0-C3
    }
}

void VifStream::Word(std::uint32_t word) {
    if (stalled_) {                             // behind the interrupt's stall until FBRST.STC (Stall)
        held_.push_back(word);
        return;
    }
    if (pending_) {
        --pending_;
        ++data_words_;
        const std::uint32_t index = data_index_++;
        switch (data_) {
            case Data::Direct:
                if (on_direct) {
                    if (Vif1Shadowing()) Vif1Forward([this, word] { on_direct(word); });
                    else on_direct(word);
                }
                break;
            case Data::Mpg:
                if (vu && Vif1Shadowing()) {
                    Vif1ForwardMicro(mpg_address_ + 4 * index, word);
                } else if (vu) {
                    const std::size_t at = (mpg_address_ + 4 * index) & (vu->micro.size() - 1);
                    // Games upload the same microcode again and again (Burnout 3
                    // every frame): only a word that changes makes the compiled
                    // programs be compared again.
                    if (std::memcmp(vu->micro.data() + at, &word, 4) != 0) {
                        std::memcpy(vu->micro.data() + at, &word, 4);
                        vu->MicroWritten();
                    }
                }
                break;
            case Data::Unpack:
                if (g_vif_watch.armed && !g_vif_watch.source) g_vif_watch.source = g_dma_source;
                UnpackData(word);
                if (!pending_ && g_vif_watch.armed) WatchDone(vu);
                break;
            case Data::Mask: mask = word; break;
            case Data::Row: row[index & 3] = word; break;
            case Data::Col: col[index & 3] = word; break;
            default: break;
        }
        if (!pending_ && interrupt_after_) Stall();     // the command's data done: its interrupt bit now
        return;
    }
    data_ = Data::None;
    data_index_ = 0;
    ++commands_;
    code_ = word;
    recent_codes_[recent_at_ & 7] = word;
    recent_from_[recent_at_ & 7] = g_dma_source;
    ++recent_at_;
    {
        // PS2HOST_VIF_TRACE_AT=<hex address> (diagnosis): a VIFcode read from there, and the 6 after it, said with
        // where each came from and the stream's STCYCL (the first 4 times).
        static const std::uint32_t trace_at = [] {
            const char* e = std::getenv("PS2HOST_VIF_TRACE_AT");
            return e ? std::uint32_t(std::strtoul(e, nullptr, 16)) : 0u;
        }();
        static int tracing = 0, traces = 0;
        if (trace_at && g_dma_source == trace_at && traces < 4) {
            ++traces;
            tracing = 7;
        }
        if (tracing > 0) {
            --tracing;
            std::fprintf(stderr, "[vif trace] %08X@%08X CL %u WL %u%s\n", unsigned(word), unsigned(g_dma_source),
                         unsigned(cycle_length_), unsigned(write_length_), tracing == 0 ? " (end)" : "");
        }
    }
    const std::uint32_t command = (word >> 24) & 0x7F;
    ++by_command_[command];
    const std::uint32_t num = (word >> 16) & 0xFF;
    const std::uint32_t immediate = word & 0xFFFF;
    // The interrupt bit: once the command (and its data) is done (Stall). MARK's raises INT without a stall.
    interrupt_after_ = (word & 0x80000000u) != 0 && command != 0x07 && !mask_interrupt_;
    if (command >= 0x60) {
        Unpack& u = unpack_;
        u.format = command & 0xF;
        u.masked = (command & 0x10) != 0;
        u.unsigned_ = (immediate & 0x4000) != 0;
        u.address = immediate & 0x3FF;
        if (double_buffered && (immediate & 0x8000)) u.address += tops;
        u.num = num ? num : 256;
        u.written = 0;
        u.bytes.clear();
        u.w_pending = false;
        pending_ = UnpackWords(command & 0xF, u.num);
        if (g_vif_watch.on && vu && vu->data.size() == 16384) {
            // PS2HOST_VIF_WATCH: an UNPACK into VU1 data memory covering a watched quadword.
            const std::uint32_t cl = Cl(), wl = Wl() ? Wl() : 1;
            const std::uint32_t last = wl <= cl ? u.address + ((u.num - 1) / wl) * cl + (u.num - 1) % wl
                                                : u.address + u.num - 1;
            const u64 frame = GuestFrame();
            bool hit = false;
            for (std::uint32_t q : g_vif_watch.quads)
                for (std::uint32_t a = u.address; a <= last && !hit; ++a) hit = (a & 0x3FF) == q;
            if (hit && frame >= g_vif_watch.from && g_vif_watch.left.fetch_sub(1) > 0) {
                std::fprintf(stderr, "[vifwatch] frame %llu code %08X@%08X fmt %X%s num %u -> %03X..%03X CL %u WL %u "
                             "tops %03X base %03X offset %03X dbf %u\n", (unsigned long long)frame, unsigned(word),
                             unsigned(g_dma_source), unsigned(u.format), u.masked ? " masked" : "", unsigned(u.num),
                             unsigned(u.address & 0x3FF), unsigned(last & 0x3FF), unsigned(cl), unsigned(Wl()),
                             unsigned(tops), unsigned(base), unsigned(offset), unsigned(dbf));
                g_vif_watch.armed = true;           // what it wrote, once its data is in (WatchDone)
                g_vif_watch.first = u.address;
                g_vif_watch.last = last;
                g_vif_watch.source = 0;
            }
        }
        data_ = Data::Unpack;
        UnpackFill();
        if (!pending_ && interrupt_after_) Stall();
        return;
    }
    switch (command) {
        case 0x01:                                          // STCYCL
            cycle_length_ = immediate & 0xFF;
            write_length_ = immediate >> 8;
            break;
        case 0x02:                                          // OFFSET
            offset = immediate & 0x3FF;
            dbf = 0;
            tops = base;
            break;
        case 0x03: base = immediate & 0x3FF; break;         // BASE
        case 0x04: itops = immediate & 0x3FF; break;        // ITOP
        case 0x05: mode = immediate & 3; break;             // STMOD
        case 0x06:                                          // MSKPATH3
            if (on_mask_path3) {
                const bool masked = (immediate & 0x8000) != 0;
                if (Vif1Shadowing()) Vif1Forward([this, masked] { on_mask_path3(masked); });
                else on_mask_path3(masked);
            }
            break;
        case 0x14: case 0x15: Start(immediate * 8); break;  // MSCAL, MSCALF
        case 0x17: Start(end_pc_, true); break;             // MSCNT
        case 0x20: pending_ = 1; data_ = Data::Mask; break; // STMASK
        case 0x30: pending_ = 4; data_ = Data::Row; break;  // STROW
        case 0x31: pending_ = 4; data_ = Data::Col; break;  // STCOL
        case 0x4A:                                          // MPG
            pending_ = (num ? num : 256) * 2;
            mpg_address_ = immediate * 8;
            data_ = Data::Mpg;
            break;
        case 0x50: case 0x51:                               // DIRECT, DIRECTHL
            pending_ = (immediate ? immediate : 0x10000) * 4;
            data_ = Data::Direct;
            break;
        case 0x13:                                          // FLUSHA: nothing waits here either
            if (on_trace) on_trace("FLUSHA");
            break;
        case 0x07:                                          // MARK: STAT.MRK; its interrupt bit no stall
            stat_flags_ |= kStatMrk;
            if (word & 0x80000000u) {
                stat_flags_ |= kStatInt;
                if (on_interrupt) {        // (with the split: after the VU1 and GS work before it, as with one stage)
                    if (Vif1Shadowing()) Vif1Forward([this] { on_interrupt(); });
                    else on_interrupt();
                }
            }
            break;
        default: break;                                     // NOP, FLUSH*: nothing waits
    }
    if (!pending_ && interrupt_after_) Stall();
}

std::string VifStream::Summary() const {
    static const std::pair<std::uint32_t, const char*> kNames[] = {
        {0x00, "NOP"}, {0x01, "STCYCL"}, {0x02, "OFFSET"}, {0x03, "BASE"}, {0x04, "ITOP"},
        {0x05, "STMOD"}, {0x06, "MSKPATH3"}, {0x07, "MARK"}, {0x10, "FLUSHE"}, {0x11, "FLUSH"},
        {0x13, "FLUSHA"}, {0x14, "MSCAL"}, {0x15, "MSCALF"}, {0x17, "MSCNT"}, {0x20, "STMASK"},
        {0x30, "STROW"}, {0x31, "STCOL"}, {0x4A, "MPG"}, {0x50, "DIRECT"}, {0x51, "DIRECTHL"}};
    std::string out;
    std::uint64_t unpacks = 0;
    for (std::uint32_t c = 0x60; c < 0x80; ++c) unpacks += by_command_[c];
    for (const auto& [code, name] : kNames)
        if (by_command_[code]) out += std::string(" ") + name + " " + std::to_string(by_command_[code]);
    if (unpacks) out += " UNPACK " + std::to_string(unpacks);
    if (stalls_) out += "; " + std::to_string(stalls_) + " interrupt-bit stalls";
    if (vu) out += "; VU: " + std::to_string(vu->pairs()) + " instruction pairs (" +
                   std::to_string(vu->compiled_pairs()) + " compiled: " + std::to_string(vu->compiled_entries()) +
                   " entered, " + std::to_string(vu->compiled_stale()) + " stale, " +
                   std::to_string(vu->compiled_checked() >> 20) + " MB checked), " + std::to_string(vu->kicks()) +
                   " XGKICKs";
    if (vu) {
        out += "; started at";
        for (const auto& [pc, n] : vu->starts()) {
            char text[32];
            std::snprintf(text, sizeof text, " 0x%X x%llu", unsigned(pc), static_cast<unsigned long long>(n));
            out += text;
        }
        // Where the interpreter took over, the 8 that ran the most pairs.
        const std::vector<std::uint64_t>& from = vu->interpreted_from();
        std::vector<std::pair<std::uint64_t, std::uint32_t>> top;
        for (std::size_t i = 0; i < from.size(); ++i)
            if (from[i]) top.push_back({from[i], std::uint32_t(i * 8)});
        std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        if (!top.empty()) out += "; interpreted from";
        for (std::size_t i = 0; i < top.size() && i < 8; ++i) {
            char text[48];
            std::snprintf(text, sizeof text, " 0x%X x%llu", unsigned(top[i].second),
                          static_cast<unsigned long long>(top[i].first));
            out += text;
        }
    }
    return out;
}

VifStream& Vif1() {
    static VifStream stream = [] {
        VifStream s;
        s.register_base = 0x10003C00u;
        return s;
    }();
    return stream;
}

VifStream& Vif0() {
    static VifStream stream = [] {
        VifStream s;
        s.register_base = 0x10003800u;
        return s;
    }();
    return stream;
}

}  // namespace ps2host
