/*
 * The GS (gs.h): GIF packets, registers, image transfers, the display.
 * Drawing is in gs_draw.cpp, local memory's layout in gs_memory.cpp.
 *
 * A GIF tag (GS User's Manual, chapter 7) is a quadword:
 *   bits 0-14 NLOOP, 15 EOP, 46 PRE, 47-57 PRIM, 58-59 FLG, 60-63 NREG,
 *   64-127 REGS (NREG 4-bit register descriptors)
 * FLG 0 PACKED: a quadword per register, in the descriptor's packed format;
 * 1 REGLIST: a 64-bit register value per descriptor, two per quadword;
 * 2 IMAGE (and 3): NLOOP quadwords of image data for HWREG.
 */

#include "ps2host/gs.h"
#include "ps2host/profile.h"
#include "ps2host/dma.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ps2host {
namespace gs {

namespace {

float AsFloat(u32 bits) {
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

u32 Bits(u64 value, int low, int count) { return u32((value >> low) & ((1ull << count) - 1)); }

}  // namespace

std::string Gs::Summary() const {
    char text[160];
    std::snprintf(text, sizeof text, "GIF tags: PATH1 %llu, PATH2 %llu, PATH3 %llu; image %llu quadwords;",
                  static_cast<unsigned long long>(tags_[1]), static_cast<unsigned long long>(tags_[2]),
                  static_cast<unsigned long long>(tags_[3]), static_cast<unsigned long long>(image_qwords_));
    std::string out = text;
    out += " register writes:";
    for (u32 r = 0; r < 256; ++r)
        if (register_writes_[r]) {
            std::snprintf(text, sizeof text, " %02X:%llu", unsigned(r),
                          static_cast<unsigned long long>(register_writes_[r]));
            out += text;
        }
    return out;
}

namespace detail {
Gs* g_the_gs = nullptr;
Gs& MakeGs() {
    static Gs gs;
    g_the_gs = &gs;
    return gs;
}
}  // namespace detail

// ---------------------------------------------------------------- GIF

void Gs::Word(int path, u32 word) {
    Path& p = paths_[path];
    p.pending[p.pending_count++] = word;
    if (p.pending_count < 4) return;
    p.pending_count = 0;
    Qword(path, u64(p.pending[0]) | u64(p.pending[1]) << 32, u64(p.pending[2]) | u64(p.pending[3]) << 32);
}

void Gs::BeginRecord(std::FILE* out) {
    record_ = nullptr;
    if (!out) return;
    std::fwrite("GSRP1", 1, 5, out);
    std::fwrite(memory.data(), 1, 4u << 20, out);
    auto reg = [&](u32 address, u64 value) {
        std::fputc('R', out);
        std::fwrite(&address, 4, 1, out);
        std::fwrite(&value, 8, 1, out);
    };
    for (u32 c = 0; c < 2; ++c) {
        const Context& x = ctx_[c];
        // TEX0 with CLD 1: the CLUT loaded again from where it was.
        reg(0x06 + c, (x.tex0 & ~(7ull << 61)) | 1ull << 61);
        reg(0x08 + c, x.clamp);
        reg(0x14 + c, x.tex1);
        reg(0x18 + c, x.xyoffset);
        reg(0x34 + c, x.miptbp1);
        reg(0x36 + c, x.miptbp2);
        reg(0x40 + c, x.scissor);
        reg(0x42 + c, x.alpha);
        reg(0x47 + c, x.test);
        reg(0x4A + c, x.fba);
        reg(0x4C + c, x.frame);
        reg(0x4E + c, x.zbuf);
    }
    reg(0x1A, prmodecont_);
    reg(0x1B, prmode_);
    reg(0x1C, texclut_);
    reg(0x3B, texa_);
    reg(0x3D, fogcol_);
    reg(0x45, dthe_);
    reg(0x46, colclamp_);
    reg(0x49, pabe_);
    reg(0x50, bitbltbuf_);
    reg(0x51, trxpos_);
    reg(0x52, trxreg_);
    reg(0x0A, u64(fog_) << 56);
    reg(0x00, prim_);                                   // PRIM last: it starts no primitive
    reg(0x01, rgbaq_);
    reg(0x02, st_);
    reg(0x03, uv_);
    auto privileged = [&](u32 offset, u64 value) {
        std::fputc('P', out);
        const u32 address = 0x12000000u + offset;
        std::fwrite(&address, 4, 1, out);
        std::fwrite(&value, 8, 1, out);
    };
    privileged(0x0000, pmode_);
    privileged(0x0070, dispfb_[0]);
    privileged(0x0080, display_[0]);
    privileged(0x0090, dispfb_[1]);
    privileged(0x00A0, display_[1]);
    privileged(0x00E0, bgcolor_);
    record_ = out;
}

void Gs::RecordBlank() {
    if (record_) std::fputc('V', record_);
}

void Gs::RecordFrameEnd() {
    if (record_) std::fputc('F', record_);
}

void Gs::EndRecord() {
    if (!record_) return;
    std::fputc('V', record_);
    std::fclose(record_);
    record_ = nullptr;
}

void Gs::Words(int path, const u32* words, u32 count, u32 from) {
    if (record_ && count) {
        std::fputc('W', record_);
        std::fputc(path, record_);
        const u32 bytes = count * 4;
        std::fwrite(&bytes, 4, 1, record_);
        std::fwrite(words, 4, count, record_);
    }
    Path& p = paths_[path];
    for (u32 i = 0; i < count;) {
        if (p.pending_count == 0 && p.loops && p.format >= 2 && count - i >= 4) {     // IMAGE
            const u32 qwords = std::min(p.loops, (count - i) / 4);
            image_qwords_ += qwords;
            TransferBlock(reinterpret_cast<const u8*>(words + i), qwords);
            p.loops -= qwords;
            i += 4 * qwords;
            continue;
        }
        // A tag of vertices alone, at a loop's start, in one loop (BulkVertices) - whole loops only.
        if (p.bulk && p.reg == 0 && p.pending_count == 0 && p.loops && count - i >= 4 * p.nregs && BulkReady()) {
            i += BulkVertices(p, words + i, count - i, from == kNoSource ? kNoSource : from + 4 * i);
            continue;
        }
        // PACKED vertices fused (Path::fused, at a loop's start): ST, (NOP,) RGBA, XYZ2 a loop - Packed's cases 2, 1
        // and 5 inline, no descriptor switch each; the vertex through WriteRegister as Packed's. Not traced (the
        // trace's sources).
        if (p.fused && p.reg == 0 && p.pending_count == 0 && p.loops && !trace) {
            const u32 n = p.fused == 1 ? 16 : 12;           // words a loop
            const u32 rgba_at = p.fused == 1 ? 8 : 4, xyz_at = n - 4;
            if (count - i >= n) {
                while (p.loops && count - i >= n) {
                    const u32* q = words + i;
                    st_ = u64(q[0]) | u64(q[1]) << 32;      // ST, Q waiting for the RGBA
                    q_ = AsFloat(q[2]);
                    const u32* c = q + rgba_at;
                    rgbaq_ = u64(c[0] & 0xFF) | u64(c[1] & 0xFF) << 8 | u64(c[2] & 0xFF) << 16 | u64(c[3] & 0xFF) << 24 |
                             u64(q[2]) << 32;
                    const u32* x = q + xyz_at;
                    const u64 value = u64(x[0] & 0xFFFF) | u64(x[1] & 0xFFFF) << 16 | u64(x[2]) << 32;
                    WriteRegister((x[3] >> 15) & 1 ? 0x0D : 0x05, value);   // XYZ2, XYZ3 with ADC
                    --p.loops;
                    i += n;
                }
                if (from != kNoSource) dma_source_ = from + 4 * (i - 1);
                continue;
            }
        }
        // PACKED: the tag's quadwords in one loop, each straight to its register (Qword's case 0 without a call
        // and a tag check each - 2026-11-19: the GIF's parse was ~6 % of the GS thread in the hangar).
        if (p.pending_count == 0 && p.loops && p.format == 0 && count - i >= 4) {
            while (p.loops && count - i >= 4) {
                if (from != kNoSource) dma_source_ = from + 4 * (i + 3);
                Packed(u32(p.tag_high >> (4 * p.reg)) & 15, u64(words[i]) | u64(words[i + 1]) << 32,
                       u64(words[i + 2]) | u64(words[i + 3]) << 32);
                if (++p.reg == p.nregs) { p.reg = 0; --p.loops; }
                i += 4;
            }
            continue;
        }
        // DMA already supplies complete quadwords. Avoid assembling those
        // through four Word calls; retain that path for fragmented packets.
        // Word's fourth write supplies the diagnostic source address.
        if (p.pending_count == 0 && count - i >= 4) {
            if (from != kNoSource) dma_source_ = from + 4 * (i + 3);
            Qword(path, u64(words[i]) | u64(words[i + 1]) << 32,
                  u64(words[i + 2]) | u64(words[i + 3]) << 32);
            i += 4;
            continue;
        }
        if (from != kNoSource) dma_source_ = from + 4 * i;
        Word(path, words[i++]);
    }
}

void Gs::Qword(int path, u64 low, u64 high) {
    Path& p = paths_[path];
    if (!p.loops) {
        // A tag.
        p.tag_low = low;
        p.tag_high = high;
        p.loops = Bits(low, 0, 15);
        p.format = Bits(low, 58, 2);
        p.nregs = Bits(low, 60, 4);
        if (!p.nregs) p.nregs = 16;
        p.reg = 0;
        // God of War II's strips (a PCSX2 dump of the 1080p fight: 73 % of all GIF data): ST NOP RGBA XYZ2 and
        // ST RGBA XYZ2 - Words runs them fused (PCSX2's STQ/RGBA/XYZ packed handlers). PS2HOST_GS_FUSED=0: off.
        // OFF by default (PS2HOST_GS_FUSED=1 on): exact, but P1's A/B on 4ef6fb3 found GS "at work" +0.7 ms and pics/s
        // flat (the VIF1 worker the limit).
        static const bool fused_on = [] {
            const char* e = std::getenv("PS2HOST_GS_FUSED");
            return e && *e == '1';
        }();
        p.fused = !fused_on || p.format != 0 ? 0
                  : p.nregs == 4 && (high & 0xFFFF) == 0x51F2 ? 1
                  : p.nregs == 3 && (high & 0xFFF) == 0x512 ? 2 : 0;
        // Bulk (BulkVertices; PS2HOST_GS_BULK=0 off): a PACKED tag whose loop is latches then one vertex - its last
        // descriptor XYZ2 or XYZF2, the others RGBA, ST, UV, FOG or NOP. Any game's layout; anything else (A+D,
        // XYZ3, PRIM, a vertex mid-loop) goes register by register.
        static const bool bulk_on = [] {
            const char* e = std::getenv("PS2HOST_GS_BULK");
            return !(e && *e == '0');
        }();
        p.bulk = false;
        if (bulk_on && p.format == 0) {
            const u32 last = u32(high >> (4 * (p.nregs - 1))) & 15;
            bool ok = last == 0x4 || last == 0x5;
            for (u32 r = 0; ok && r + 1 < p.nregs; ++r) {
                const u32 d = u32(high >> (4 * r)) & 15;
                ok = d == 0x1 || d == 0x2 || d == 0x3 || d == 0xA || d == 0xF;
            }
            p.bulk = ok;
        }
        q_ = 1.0f;
        ++tags_[path];
        if (trace)
            std::fprintf(trace_out, "[gs] tag path %d nloop %u eop %u pre %u prim %X flg %u nreg %u regs %016llX\n",
                         path, p.loops, Bits(low, 15, 1), Bits(low, 46, 1), Bits(low, 47, 11), p.format,
                         p.nregs, (unsigned long long)high);
        if (Bits(low, 46, 1) && p.format == 0) WriteRegister(0x00, Bits(low, 47, 11));
        return;
    }
    switch (p.format) {
        case 0:                                         // PACKED
            Packed(u32(p.tag_high >> (4 * p.reg)) & 15, low, high);
            if (++p.reg == p.nregs) { p.reg = 0; --p.loops; }
            break;
        case 1:                                         // REGLIST
            for (u64 value : {low, high}) {
                if (!p.loops) break;
                const u32 descriptor = u32(p.tag_high >> (4 * p.reg)) & 15;
                if (descriptor != 0xE && descriptor != 0xF) WriteRegister(descriptor, value);
                if (++p.reg == p.nregs) { p.reg = 0; --p.loops; }
            }
            break;
        default:                                        // IMAGE
            ++image_qwords_;
            Transfer(low, high);
            --p.loops;
            break;
    }
}

// PACKED vertices through WriteRegister, as before 1ff5a21 - the default again: P1's A/B on 62f099e at 1080p, RUNS=0,
// straight to PushVertex together with value generations ran 14 % slower (either alone: as fast; cause not found
// yet). PS2HOST_GS_PACKED_DIRECT=1: straight, to try.
const bool kPackedViaWrite = std::getenv("PS2HOST_GS_PACKED_DIRECT") == nullptr;

void Gs::Packed(u32 descriptor, u64 low, u64 high) {
    switch (descriptor) {
        case 0x0: WriteRegister(0x00, low & 0x7FF); break;
        case 0x1: {                                     // RGBA, Q from ST
            rgba_source_ = dma_source_;
            u32 qbits;
            std::memcpy(&qbits, &q_, 4);
            rgbaq_ = Bits(low, 0, 8) | Bits(low, 32, 8) << 8 | u64(Bits(high, 0, 8)) << 16 |
                     u64(Bits(high, 32, 8)) << 24 | u64(qbits) << 32;
            break;
        }
        case 0x2: st_ = low; q_ = AsFloat(u32(high)); break;   // Q waits for the next RGBA
        case 0x3: uv_ = Bits(low, 0, 14) | u64(Bits(low, 32, 14)) << 16; break;
        case 0x4: case 0xC: {                           // XYZF2 / XYZF3
            const u64 value = Bits(low, 0, 16) | u64(Bits(low, 32, 16)) << 16 |
                              u64(Bits(high, 4, 24)) << 32 | u64(Bits(high, 36, 8)) << 56;
            const bool adc = descriptor == 0xC || Bits(high, 47, 1);
            const u32 address = adc ? 0x0C : 0x04;      // (a vertex register: straight, as WriteRegister would)
            if (kPackedViaWrite) {
                WriteRegister(address, value);
                break;
            }
            ++register_writes_[address];
            PushVertex(address, value);
            break;
        }
        case 0x5: case 0xD: {                           // XYZ2 / XYZ3
            const u64 value = Bits(low, 0, 16) | u64(Bits(low, 32, 16)) << 16 | u64(u32(high)) << 32;
            const bool adc = descriptor == 0xD || Bits(high, 47, 1);
            const u32 address = adc ? 0x0D : 0x05;      // (a vertex register: straight, as WriteRegister would)
            if (kPackedViaWrite) {
                WriteRegister(address, value);
                break;
            }
            ++register_writes_[address];
            PushVertex(address, value);
            break;
        }
        case 0xA: WriteRegister(0x0A, u64(Bits(high, 36, 8)) << 56); break;  // FOG
        case 0xE: WriteRegister(u32(high & 0xFF), low); break;               // A+D
        case 0xF: break;                                                    // NOP
        default: WriteRegister(descriptor, low); break; // TEX0, CLAMP
    }
}

// ---------------------------------------------------------------- registers

void Gs::WriteRegister(u32 address, u64 value) {
    ++register_writes_[address & 0xFF];
    // Anything but a vertex's registers (RGBAQ, ST, UV, XYZ2/3, XYZF2/3, FOG): another generation (DrawCall) - for
    // the draw-state registers only where the value changes (P1's front-end note, 2026-12-03: as PCSX2 marks a draw
    // changed only by a different value; God of War II writes PRIM, with a GIF tag's PRE, for every strip, the same
    // each time). The rest - transfers, TEXFLUSH, SIGNAL / FINISH / LABEL, unknown ones - always.
    if (address > 0x0D || !((1u << address) & 0x343Eu)) {
        // PRIM, TEX0/CLAMP/TEX1/XYOFFSET x2, PRMODECONT, PRMODE, TEXCLUT, SCANMSK, MIPTBP1/2 x2, TEXA, FOGCOL,
        // SCISSOR/ALPHA x2, DIMX, DTHE, COLCLAMP, TEST x2, PABE, FBA/FRAME/ZBUF x2. (Not TEX2: it writes into TEX0,
        // whose value may have changed since - always a new generation.)
        static constexpr u64 kCompared[2] = {
            (1ull << 0x00) | (3ull << 0x06) | (3ull << 0x08) | (3ull << 0x14) | (0x1Full << 0x18) |
                (1ull << 0x22) | (0xFull << 0x34) | (1ull << 0x3B) | (1ull << 0x3D),
            (0xFull << (0x40 - 64)) | (0xFull << (0x44 - 64)) | (0xFFull << (0x48 - 64))};
        const u32 a = address & 0x7F;
        // PS2HOST_GS_GEN_ALWAYS=1 (A/B, 2026-12-03): every write another generation, as before 1382d86.
        static const bool always = std::getenv("PS2HOST_GS_GEN_ALWAYS") != nullptr;
        const bool compared = !always && address < 0x80 && ((kCompared[a >> 6] >> (a & 63)) & 1);
        if (!compared || reg_value_[a] != value || !reg_value_known_[a]) {
            FlushDraws();                           // (draws kept back see the registers as they were: on_draw_batch)
            ++generation_;
        }
        if (compared) reg_value_[a] = value, reg_value_known_[a] = true;
    }
    switch (address) {
        case 0x00: prim_ = value; queued_ = 0; strip_ = 0; break;
        case 0x01: rgbaq_ = value; rgba_source_ = g_dma_source; break;
        case 0x02: st_ = value; break;
        case 0x03: uv_ = value; break;
        case 0x04: case 0x05: case 0x0C: case 0x0D: PushVertex(address, value); break;
        default: WriteOther(address, value); break;
    }
}

// PS2HOST_HALF_OFFSET=1: a field's half-pixel offset kept (PushVertex).
const bool kHalfOffset = std::getenv("PS2HOST_HALF_OFFSET") != nullptr;

/* A vertex: position from XYZ(F)2/3, the rest latched (WriteRegister's, and Packed's straight - no generation step,
   no second dispatch: 2026-12-03, the GS front end ~3 ms of God of War II's 1080p frame). */
void Gs::PushVertex(u32 address, u64 value) {
            if (trace) xyz_source_ = dma_source_ ? dma_source_ : g_dma_source;
            const Context& c = Ctx();
            // Shared vertices (gs.h): written in place in the batch, the queue its indices.
            const bool shared = Batching();
            if (shared && batch_vertices_.size() >= 8192) {
                if (!batch_calls_.empty()) FlushDraws();    // (carries the queue over)
                else CarryQueue();
            }
            // In place (not shared): the queue shifted first, the vertex written straight into its slot - built on the
            // stack with narrow stores and copied with wide loads it stalled every vertex (store forwarding: 7 % of
            // the GS thread on that one copy, P1's --sample-gs on 4ef6fb3). PS2HOST_GS_VERTEX_SCRATCH=1: as before.
            static const bool via_scratch = [] {
                const char* e = std::getenv("PS2HOST_GS_VERTEX_SCRATCH");
                return e && *e == '1';
            }();
            Vertex scratch;
            u32 at = 0;
            if (shared) {
                at = u32(batch_vertices_.size());
                batch_vertices_.emplace_back();
            } else if (!via_scratch && queued_ == 3) {  // keep the newest two
                queue_[0] = queue_[1];
                queue_[1] = queue_[2];
                queued_ = 2;
            }
            Vertex& v = shared ? batch_vertices_.back() : via_scratch ? scratch : queue_[queued_];
            const bool f = address == 0x04 || address == 0x0C;
            v.x = (float(Bits(value, 0, 16)) - float(Bits(c.xyoffset, 0, 16))) / 16.0f;
            // Field mode: a game draws one field half a pixel lower than the
            // other (sceGsSetHalfOffset), for a television to scan between
            // the lines. Shown a field at a time on a progressive screen that
            // shook the picture up and down; drawn on the whole pixel, both
            // fields stand still (PS2HOST_HALF_OFFSET=1 keeps the console's).
            const u32 ofy = FieldMode() && !kHalfOffset ? Bits(c.xyoffset, 32, 16) & ~15u : Bits(c.xyoffset, 32, 16);
            v.y = (float(Bits(value, 16, 16)) - float(ofy)) / 16.0f;
            v.z = f ? Bits(value, 32, 24) : u32(value >> 32);
            v.fog = f ? u8(value >> 56) : fog_;
            v.r = u8(rgbaq_); v.g = u8(rgbaq_ >> 8); v.b = u8(rgbaq_ >> 16); v.a = u8(rgbaq_ >> 24);
            v.q = AsFloat(u32(rgbaq_ >> 32));
            v.s = AsFloat(u32(st_));
            v.t = AsFloat(u32(st_ >> 32));
            v.u = Bits(uv_, 0, 14);
            v.v = Bits(uv_, 16, 14);
            if (shared) {
                if (queued_ == 3) {                     // keep the newest two
                    queue_at_[0] = queue_at_[1];
                    queue_at_[1] = queue_at_[2];
                    queued_ = 2;
                }
                queue_at_[queued_++] = at;
            } else if (via_scratch) {
                if (queued_ == 3) {                     // keep the newest two
                    queue_[0] = queue_[1];
                    queue_[1] = queue_[2];
                    queued_ = 2;
                }
                queue_[queued_++] = v;
            } else {
                ++queued_;                              // (written in place above)
            }
            Kick(address == 0x04 || address == 0x05);
}

/* BulkVertices' conditions: draws batched (on_draw_batch, Draw's batch way, not shared vertices), no rasteriser,
   no trace, and PRIM a triangle list, strip or fan (the kicks BulkVertices does itself). */
bool Gs::BulkReady() const {
    if (!batch_draws || !on_draw_batch || rasterize || trace || Batching()) return false;
    const u32 type = u32(Prim() & 7);
    return type >= 3 && type <= 5;
}

/* A PACKED tag of vertices alone (Path::bulk): whole loops, each its latches as Packed takes them (RGBA with Q from
   ST, ST, UV, FOG through its register), then its vertex as WriteRegister / PushVertex / Kick / Draw take it - the
   same registers, queue, draws and batch - with what stays the same through the tag worked out once: PRIM, the
   context and its XYOFFSET (only vertex registers are written in it: no generation, no PRIM, no context change; a
   flush of the batch changes none of them). Big lever R2 (gow2 docs/gs_raw_vertex_design_2026-12-03.md): the
   front end was ~40 % of God of War II's GS thread, five calls a vertex. */
u32 Gs::BulkVertices(Path& p, const u32* words, u32 count, u32 from) {
    const u32 n = p.nregs, per = 4 * n;
    const u64 prim = Prim();
    const u32 type = u32(prim & 7);
    const Context& c = Ctx();
    const float ox = float(Bits(c.xyoffset, 0, 16));
    const float oy = float(FieldMode() && !kHalfOffset ? Bits(c.xyoffset, 32, 16) & ~15u : Bits(c.xyoffset, 32, 16));
    const u64 tag_high = p.tag_high;
    const bool xyzf = ((tag_high >> (4 * (n - 1))) & 15) == 0x4;
    u32 used = 0;
    while (p.loops && count - used >= per) {
        const u32* q = words + used;
        for (u32 r = 0; r + 1 < n; ++r) {
            const u32* w = q + 4 * r;
            switch (u32(tag_high >> (4 * r)) & 15) {
                case 0x1: {                             // RGBA, Q from ST
                    if (from != kNoSource) rgba_source_ = from + 4 * (used + 4 * r + 3);
                    u32 qbits;
                    std::memcpy(&qbits, &q_, 4);
                    rgbaq_ = u64(w[0] & 0xFF) | u64(w[1] & 0xFF) << 8 | u64(w[2] & 0xFF) << 16 |
                             u64(w[3] & 0xFF) << 24 | u64(qbits) << 32;
                    break;
                }
                case 0x2:                               // ST, Q waiting for the next RGBA
                    st_ = u64(w[0]) | u64(w[1]) << 32;
                    q_ = AsFloat(w[2]);
                    break;
                case 0x3: uv_ = u64(w[0] & 0x3FFF) | u64(w[1] & 0x3FFF) << 16; break;
                case 0xA:                               // FOG: its register (a vertex one - no generation)
                    ++register_writes_[0x0A];
                    fog_ = u8(w[3] >> 4);
                    break;
                default: break;                         // NOP
            }
        }
        // The vertex: XYZF2 / XYZ2 (XYZF3 / XYZ3 with ADC: queued, not drawn), as Packed's value and PushVertex.
        const u32* x = q + 4 * (n - 1);
        const bool adc = (x[3] >> 15) & 1;
        const u32 address = xyzf ? (adc ? 0x0C : 0x04) : (adc ? 0x0D : 0x05);
        ++register_writes_[address];
        if (queued_ == 3) {                             // keep the newest two (PushVertex)
            queue_[0] = queue_[1];
            queue_[1] = queue_[2];
            queued_ = 2;
        }
        Vertex& v = queue_[queued_];
        v.x = (float(x[0] & 0xFFFF) - ox) / 16.0f;
        v.y = (float(x[1] & 0xFFFF) - oy) / 16.0f;
        if (xyzf) {
            v.z = (x[2] >> 4) & 0xFFFFFF;
            v.fog = u8(x[3] >> 4);
        } else {
            v.z = x[2];
            v.fog = fog_;
        }
        v.r = u8(rgbaq_); v.g = u8(rgbaq_ >> 8); v.b = u8(rgbaq_ >> 16); v.a = u8(rgbaq_ >> 24);
        v.q = AsFloat(u32(rgbaq_ >> 32));
        v.s = AsFloat(u32(st_));
        v.t = AsFloat(u32(st_ >> 32));
        v.u = Bits(uv_, 0, 14);
        v.v = Bits(uv_, 16, 14);
        ++queued_;
        // Kick (types 3-5 only: BulkReady), then Draw's batch way.
        if (queued_ == 3) {
            if (!adc) {
                ++primitives_;
                setup_stale_ = true;
                BatchDraw(prim, &c);
            }
            if (type == 3) {
                queued_ = 0;
            } else if (type == 4) {
                queue_[0] = queue_[1]; queue_[1] = queue_[2]; queued_ = 2;
            } else {
                queue_[1] = queue_[2]; queued_ = 2;
            }
        }
        --p.loops;
        used += per;
    }
    if (from != kNoSource) dma_source_ = from + 4 * (used - 1);
    return used;
}

/* WriteRegister's other registers (all but PRIM, RGBAQ, ST, UV and the vertices'). */
void Gs::WriteOther(u32 address, u64 value) {
    switch (address) {
        case 0x06: case 0x07:
            ctx_[address - 0x06].tex0 = value;
            LoadClut(value);
            break;
        case 0x08: case 0x09: ctx_[address - 0x08].clamp = value; break;
        case 0x14: case 0x15: ctx_[address - 0x14].tex1 = value; break;
        case 0x34: case 0x35: ctx_[address - 0x34].miptbp1 = value; break;
        case 0x36: case 0x37: ctx_[address - 0x36].miptbp2 = value; break;
        case 0x16: case 0x17: {
            // TEX2: TEX0's format and CLUT fields only.
            u64& tex0 = ctx_[address - 0x16].tex0;
            const u64 mask = (0x3Full << 20) | (0x7FFFFFFull << 37);
            tex0 = (tex0 & ~mask) | (value & mask);
            LoadClut(tex0);
            break;
        }
        case 0x18: case 0x19:
            if (trace && value != ctx_[address - 0x18].xyoffset)
                std::fprintf(trace_out, "[gs] xyoffset_%u (%u, %u)\n", unsigned(address - 0x17),
                             unsigned(value & 0xFFFF) / 16, unsigned((value >> 32) & 0xFFFF) / 16);
            ctx_[address - 0x18].xyoffset = value;
            break;
        case 0x1A: prmodecont_ = value; break;
        case 0x1B: prmode_ = value; break;
        case 0x1C: texclut_ = value; break;
        case 0x3B: texa_ = value; break;
        case 0x3D: fogcol_ = value; break;
        case 0x0A: fog_ = u8(value >> 56); break;
        case 0x40: case 0x41: ctx_[address - 0x40].scissor = value; break;
        case 0x42: case 0x43: ctx_[address - 0x42].alpha = value; break;
        case 0x45: dthe_ = value; break;
        case 0x46: colclamp_ = value; break;
        case 0x47: case 0x48: ctx_[address - 0x47].test = value; break;
        case 0x49: pabe_ = value; break;
        case 0x4A: case 0x4B: ctx_[address - 0x4A].fba = value; break;
        case 0x4C: case 0x4D: ctx_[address - 0x4C].frame = value; break;
        case 0x4E: case 0x4F: ctx_[address - 0x4E].zbuf = value; break;
        case 0x50: bitbltbuf_ = value; break;
        case 0x51: trxpos_ = value; break;
        case 0x52: trxreg_ = value; break;
        case 0x53:
            trxdir_ = value & 3;
            trx_x_ = 0;
            trx_y_ = 0;
            trx_active_ = trxdir_ == 0;
            if (trace)
                std::fprintf(trace_out, "[gs] transfer dir %u: src %X/%u psm %02X (%u,%u) -> dst %X/%u psm %02X (%u,%u), %ux%u\n",
                             unsigned(trxdir_), Bits(bitbltbuf_, 0, 14), Bits(bitbltbuf_, 16, 6), Bits(bitbltbuf_, 24, 6),
                             Bits(trxpos_, 0, 11), Bits(trxpos_, 16, 11), Bits(bitbltbuf_, 32, 14), Bits(bitbltbuf_, 48, 6),
                             Bits(bitbltbuf_, 56, 6), Bits(trxpos_, 32, 11), Bits(trxpos_, 48, 11), Bits(trxreg_, 0, 12),
                             Bits(trxreg_, 32, 12));
            if (on_memory) {
                const u32 w = Bits(trxreg_, 0, 12), h = Bits(trxreg_, 32, 12);
                if (trxdir_ == 0 || trxdir_ == 2)       // into local memory
                    Touch(Bits(bitbltbuf_, 32, 14), Bits(bitbltbuf_, 48, 6), Bits(bitbltbuf_, 56, 6),
                          Bits(trxpos_, 32, 11), Bits(trxpos_, 48, 11), w, h, true);
                if (trxdir_ == 1 || trxdir_ == 2)       // out of it
                    Touch(Bits(bitbltbuf_, 0, 14), Bits(bitbltbuf_, 16, 6), Bits(bitbltbuf_, 24, 6),
                          Bits(trxpos_, 0, 11), Bits(trxpos_, 16, 11), w, h, false);
            }
            if (trxdir_ == 2) {
                LocalToLocal();
                if (on_transfer_done) on_transfer_done();
            }
            break;
        case 0x54: Transfer(value, 0); break;          // HWREG: 64 bits
        case 0x60: case 0x61: case 0x62:               // SIGNAL, FINISH, LABEL
            Flush(kFlushEvent);                     // (FINISH: the guest takes the drawing as done)
            if (on_event) on_event(address, value);
            break;
        default: break;
    }
}

// ---------------------------------------------------------------- transfers

void Gs::Transfer(u64 low, u64 high) {
    u8 bytes[16];
    std::memcpy(bytes, &low, 8);
    std::memcpy(bytes + 8, &high, 8);
    TransferBlock(bytes, 1);
}

void Gs::TransferBlock(const u8* data, u32 qwords) {
    if (!trx_active_) return;
    Finish();                                   // the draws before it land first
    uploads_ += qwords;
    const u32 dbp = Bits(bitbltbuf_, 32, 14), dbw = Bits(bitbltbuf_, 48, 6), psm = Bits(bitbltbuf_, 56, 6);
    const u32 dx = Bits(trxpos_, 32, 11), dy = Bits(trxpos_, 48, 11);
    const u32 w = Bits(trxreg_, 0, 12), h = Bits(trxreg_, 32, 12);
    if (!w || !h) { trx_active_ = false; return; }
    // Up to 16 quadwords' pixels at a time, then written a row's run at a
    // time (WriteRun: one call, not one a pixel).
    constexpr u32 kChunk = 16;
    u32 pixels[32 * kChunk];
    for (u32 q = 0; q < qwords && trx_active_; q += kChunk) {
        const u8* bytes = data + 16 * std::size_t(q);
        const u32 size = 16 * std::min(kChunk, qwords - q);
        u32 n = 0;
        switch (psm) {
            case PSMCT32: case PSMZ32:
                std::memcpy(pixels, bytes, size);       // little-endian words, as the GS takes them
                n = size / 4;
                break;
            case PSMCT24: case PSMZ24:
                // 24-bit pixels run across quadwords: gather bytes.
                for (u32 i = 0; i < size; ++i) {
                    trx_partial_ |= u32(bytes[i]) << (8 * trx_partial_bytes_);
                    if (++trx_partial_bytes_ == 3) { pixels[n++] = trx_partial_; trx_partial_ = 0; trx_partial_bytes_ = 0; }
                }
                break;
            case PSMCT16: case PSMCT16S: case PSMZ16: case PSMZ16S:
                for (u32 i = 0; i < size; i += 2) {
                    std::uint16_t half;
                    std::memcpy(&half, bytes + i, 2);
                    pixels[n++] = half;
                }
                break;
            case PSMT8: case PSMT8H:
                for (u32 i = 0; i < size; ++i) pixels[n++] = bytes[i];
                break;
            case PSMT4: case PSMT4HL: case PSMT4HH:
                for (u32 i = 0; i < size; ++i) { pixels[n++] = bytes[i] & 15; pixels[n++] = bytes[i] >> 4; }
                break;
            default:
                trx_active_ = false;
                break;
        }
        for (u32 i = 0; i < n && trx_active_;) {
            const u32 x = (dx + trx_x_) % 2048, y = (dy + trx_y_) % 2048;
            const u32 run = std::min(std::min(n - i, w - trx_x_), 2048 - x);   // (not the initializer-list form: vif.cpp)
            memory.WriteRun(dbp, dbw, x, y, psm, pixels + i, run);
            i += run;
            trx_x_ += run;
            if (trx_x_ == w) {
                trx_x_ = 0;
                if (++trx_y_ == h) {
                    trx_active_ = false;
                    FlushDraws();                   // (draws kept back first: on_draw_batch)
                    if (on_transfer_done) on_transfer_done();
                }
            }
        }
    }
}

void Gs::LocalToLocal() {
    Finish();
    Timed timed(Section::GsUpload);
    ++uploads_;
    const u32 sbp = Bits(bitbltbuf_, 0, 14), sbw = Bits(bitbltbuf_, 16, 6), spsm = Bits(bitbltbuf_, 24, 6);
    const u32 dbp = Bits(bitbltbuf_, 32, 14), dbw = Bits(bitbltbuf_, 48, 6), dpsm = Bits(bitbltbuf_, 56, 6);
    const u32 sx = Bits(trxpos_, 0, 11), sy = Bits(trxpos_, 16, 11);
    const u32 dx = Bits(trxpos_, 32, 11), dy = Bits(trxpos_, 48, 11);
    const u32 w = Bits(trxreg_, 0, 12), h = Bits(trxreg_, 32, 12);
    std::vector<u32> copy(std::size_t(w) * h);
    for (u32 y = 0; y < h; ++y)
        for (u32 x = 0; x < w; ++x) copy[y * w + x] = memory.Read(sbp, sbw, (sx + x) % 2048, (sy + y) % 2048, spsm);
    for (u32 y = 0; y < h; ++y)
        for (u32 x = 0; x < w; ++x) memory.Write(dbp, dbw, (dx + x) % 2048, (dy + y) % 2048, dpsm, copy[y * w + x]);
}

// ---------------------------------------------------------------- CLUT

namespace {

u32 From16(u32 c, u64 texa) {
    const u32 r = (c & 31) << 3, g = ((c >> 5) & 31) << 3, b = ((c >> 10) & 31) << 3;
    const u32 a = (c & 0x8000) ? Bits(texa, 32, 8) : ((Bits(texa, 15, 1) && !(c & 0x7FFF)) ? 0 : Bits(texa, 0, 8));
    return r | g << 8 | b << 16 | a << 24;
}

}  // namespace

u32 Gs::ClutSourceBlocks(u64 tex0) {
    if (Bits(tex0, 55, 1)) return 8;                    // CSM2: a row of a CT16 buffer, anywhere CBW and COU say
    const u32 psm = Bits(tex0, 20, 6), cpsm = Bits(tex0, 51, 4);
    if (psm != PSMT8 && psm != PSMT8H) return 1;        // 8x2 entries: the first 64 (CT32) / 32 (CT16) bytes
    return cpsm == PSMCT16 || cpsm == PSMCT16S ? 2 : 4;
}

void Gs::LoadClut(u64 tex0) {
    const u32 psm = Bits(tex0, 20, 6), cld = Bits(tex0, 61, 3);
    if (psm != PSMT8 && psm != PSMT4 && psm != PSMT8H && psm != PSMT4HL && psm != PSMT4HH) return;
    const u32 cbp = Bits(tex0, 37, 14), cpsm = Bits(tex0, 51, 4), csa = Bits(tex0, 56, 5);
    bool load = cld == 1 || cld == 2 || cld == 3;
    if (cld == 4) load = cbp != cbp0_;
    if (cld == 5) load = cbp != cbp1_;
    // PS2HOST_GS_CLUT_LOG=<first primitive> (diagnosis): every TEX0 with a CLD, loaded or not (CLD 4/5 against
    // CBP0/1 before this one), PS2HOST_GS_CLUT_LOG_MAX lines (2000) - God of War II's brown HUD under --gpu, a CLUT
    // order the bridge's bookkeeping gets wrong? (2026-11-26; prim numbers as the bridge's [clutload] lines).
    static const char* const gs_clut_log = std::getenv("PS2HOST_GS_CLUT_LOG");
    if (gs_clut_log && cld) {
        static const unsigned long long from = std::strtoull(gs_clut_log, nullptr, 10);
        static const char* const max_text = std::getenv("PS2HOST_GS_CLUT_LOG_MAX");
        static const long long max = max_text ? std::atoll(max_text) : 2000;
        static long long lines = 0;
        if (primitives() >= from && lines < max) {
            ++lines;
            std::fprintf(stderr, "[gsclut] prim %llu: psm %02X cbp %X cpsm %02X csa %u cld %u (cbp0 %X cbp1 %X) -> %s\n",
                         (unsigned long long)primitives(), unsigned(psm), unsigned(cbp), unsigned(Bits(tex0, 51, 4)),
                         unsigned(Bits(tex0, 56, 5)), unsigned(cld), unsigned(cbp0_), unsigned(cbp1_),
                         load ? "load" : "kept");
        }
    }
    if (cld == 2 || cld == 4) cbp0_ = cbp;
    if (cld == 3 || cld == 5) cbp1_ = cbp;
    if (!load) return;
    Finish();                                   // the CLUT may have been drawn
    ++clut_loads_;
    FlushDraws();                                   // (draws kept back first: on_draw_batch)
    if (on_clut_load && on_clut_load(tex0, texa_)) return;
    // Only the blocks the load reads brought up to date (ClutSourceBlocks), not all 8: God of War II's glow CLUT at
    // 3100 reads 0-3 (the EE's), 4-7 are a GPU target's - with 8 a wait for the GPU every picture, 5.6 ms in a fight
    // (2026-11-26; the bridge ends the GPU's recording there instead: gpu_bridge.cpp LoadClut).
    // PS2HOST_GPU_CLUT_ALL_BLOCKS=1: all 8, as before.
    static const bool all_blocks = std::getenv("PS2HOST_GPU_CLUT_ALL_BLOCKS") != nullptr;
    if (on_memory) on_memory(cbp, cbp + (all_blocks ? 8u : ClutSourceBlocks(tex0)), false);
    const bool eight = psm == PSMT8 || psm == PSMT8H;
    const u32 count = eight ? 256 : 16;
    // CSM2 (TEX0 bit 55): the CLUT is one row of a CT16 buffer, entry i at
    // (TEXCLUT COU * 16 + i, COV) in a buffer CBW wide - no swizzle, no CSA.
    const bool csm2 = Bits(tex0, 55, 1);
    // A CSM1 load reads only the 8 blocks from CBP (16x16 or 8x2 entries of a CT32/CT24/CT16(S) buffer one page
    // wide: blocks 0-3 at most). The same bytes, read the same way (CPSM, CSA, 4 or 8 bits, TEXA for the 16/24-bit
    // colours) onto the CLUT the last such load made, make that CLUT again: skipped. ZOE reloads its CLUTs for
    // every draw - 19 % of the GS thread in a fight, 256 address calculations each (2026-11-13).
    MadeClut* made = nullptr;      // where this load's CLUT is remembered (CSM1)
    if (!csm2) {
        const u64 key[3] = {u64(cbp) | u64(cpsm) << 16 | u64(csa) << 24 | u64(eight) << 32, texa_, 1};
        // Only the bytes the load reads (2026-11-19): 16x16 entries of CT32/24 = blocks 0-3 (1 KB), of CT16(S) =
        // blocks 0-1 (512 B); 8x2 entries (4-bit) = the first 64 bytes of block 0 (the column's first two rows) -
        // not all 8 blocks (ZOE's 4-bit CLUTs: 64 bytes compared instead of 2 KB, millions of loads a minute).
        const bool c16 = cpsm == PSMCT16 || cpsm == PSMCT16S;
        const u32 source_bytes = eight ? (c16 ? 512u : 1024u) : 64u;
        const auto same_source = [&](const MadeClut& m) {
            for (u32 i = 0; i * 256 < source_bytes; ++i)
                if (std::memcmp(m.source + 256 * i, memory.data() + std::size_t((cbp + i) & 0x3FFF) * 256,
                                std::min(256u, source_bytes - 256 * i)) != 0)
                    return false;
            return true;
        };
        for (MadeClut& m : made_cluts_) {
            if (!m.clut || (m.id != clut_id_ && m.from != clut_id_)) continue;
            if (std::memcmp(key, m.key, sizeof key) != 0 || !same_source(m)) continue;
            if (m.id == clut_id_) {             // the CLUT there already
                ++clut_loads_skipped_;
                return;
            }
            clut_ = m.clut;                     // made from this CLUT before: the same again
            clut_id_ = m.id;
            ++clut_changes_;
            ++clut_loads_reused_;
            return;
        }
        made = &made_cluts_[made_clut_next_];
        made_clut_next_ = (made_clut_next_ + 1) % kMadeCluts;
        std::memcpy(made->key, key, sizeof key);
        for (u32 i = 0; i * 256 < source_bytes; ++i)
            std::memcpy(made->source + 256 * i, memory.data() + std::size_t((cbp + i) & 0x3FFF) * 256,
                        std::min(256u, source_bytes - 256 * i));
        made->from = clut_id_;
    }
    const unsigned char* const source = made ? made->source : nullptr;
    auto clut = std::make_shared<std::array<u32, 256>>(*clut_);
    // The CLUT made, now the current one (remembered for a CSM1 load).
    const auto take = [&] {
        clut_ = clut;
        clut_id_ = ++clut_ids_;
        ++clut_changes_;
        if (made) {
            made->clut = clut;
            made->id = clut_id_;
        }
    };
    // CSM1 in the usual formats: the entries straight from the 8 blocks copied above, at offsets worked out once
    // per layout by the GS's own addressing from CBP 0 (an address is linear in CBP: entry i of a CLUT at CBP is
    // the byte at CBP * 256 + offset, wrapped at 4 MB - as the copy is). The same bytes Memory::Read gives,
    // without 256 address calculations a load (ZOE alternates its CLUTs, so a load rarely repeats the last one).
    const u32 read_psm = cpsm == 0 ? PSMCT32 : cpsm;
    if (!csm2 && (read_psm == PSMCT32 || read_psm == PSMCT24 || read_psm == PSMCT16 || read_psm == PSMCT16S)) {
        static std::array<std::array<u16, 256>, 8> offsets;
        static std::array<bool, 8> made{};
        const u32 layout = (eight ? 4 : 0) | (read_psm == PSMCT16 ? 1 : read_psm == PSMCT16S ? 2 : 0);
        if (!made[layout]) {
            for (u32 i = 0; i < count; ++i) {
                u32 x, y;
                if (eight) {
                    const u32 p = (i & 0xE7) | ((i & 0x08) << 1) | ((i & 0x10) >> 1);
                    x = p % 16;
                    y = p / 16;
                } else {
                    x = i % 8;
                    y = i / 8;
                }
                u32 nibble = 0;
                offsets[layout][i] = u16(Memory::Address(0, 1, x, y, read_psm, &nibble));
            }
            made[layout] = true;
        }
        const bool sixteen = read_psm == PSMCT16 || read_psm == PSMCT16S;
        for (u32 i = 0; i < count; ++i) {
            const unsigned char* p = source + offsets[layout][i];
            u32 color;
            if (read_psm == PSMCT32) {
                color = u32(p[0]) | u32(p[1]) << 8 | u32(p[2]) << 16 | u32(p[3]) << 24;
            } else if (!sixteen) {
                const u32 rgb = u32(p[0]) | u32(p[1]) << 8 | u32(p[2]) << 16;
                color = rgb | ((Bits(texa_, 15, 1) && !rgb) ? 0 : Bits(texa_, 0, 8)) << 24;
            } else {
                color = From16(u32(p[0]) | u32(p[1]) << 8, texa_);
            }
            (*clut)[eight ? i : (csa * 16 + i) % 256] = color;
        }
        take();
        return;
    }
    const u32 cbw = csm2 ? std::max<u32>(1, Bits(texclut_, 0, 6)) : 1;
    for (u32 i = 0; i < count; ++i) {
        // CSM1: an 8-bit CLUT is a 16x16 image with index bits 3 and 4 swapped;
        // a 4-bit one an 8x2 image.
        u32 x, y;
        if (csm2) {
            x = Bits(texclut_, 6, 6) * 16 + i;
            y = Bits(texclut_, 12, 10);
        } else if (eight) {
            const u32 p = (i & 0xE7) | ((i & 0x08) << 1) | ((i & 0x10) >> 1);
            x = p % 16;
            y = p / 16;
        } else {
            x = i % 8;
            y = i / 8;
        }
        const u32 raw = memory.Read(cbp, cbw, x, y, cpsm == 0 ? PSMCT32 : cpsm);
        u32 color;
        if (cpsm == PSMCT32) {
            color = raw;
        } else if (cpsm == PSMCT24) {
            // A 24-bit CLUT (Mister Mosquito's 8-bit textures): its colour,
            // and TEXA's alpha as for a 24-bit texel - as the GPU's load does.
            const u32 rgb = raw & 0xFFFFFF;
            color = rgb | ((Bits(texa_, 15, 1) && !rgb) ? 0 : Bits(texa_, 0, 8)) << 24;
        } else {
            color = From16(raw, texa_);
        }
        (*clut)[eight || csm2 ? i : (csa * 16 + i) % 256] = color;
    }
    take();
}

// ---------------------------------------------------------------- display

namespace {
// The pictures the game finished: DISPFB's frame buffer (FBP) changing, as a double-buffered game flips
// once a finished frame. The real frame rate - vertical blanks go on at 50/60 Hz when the game falls behind
// (ZOE US 2026-11-12: "59.9 frames a second" while it ran visibly slow, GS thread at 100 %).
std::atomic<u64> g_display_flips{0};
// A game that never flips (God of War II: DISPFB 0x9088 for good, each picture drawn into it - P1's capture 2026-11-24
// ended only by its 120-blank limit, the game's pictures a second read 0): a vertical blank with a draw into the
// buffer shown since the one before, and no flip, is a picture too (NoteBlankForPictures). A double-buffered game draws
// into the other buffer: nothing counted twice.
std::atomic<bool> g_display_drawn{false};
}  // namespace

u64 DisplayFlips() { return g_display_flips.load(std::memory_order_relaxed); }

void NoteBlankForPictures() {
    static u64 seen = 0;
    const bool drawn = g_display_drawn.exchange(false, std::memory_order_relaxed);
    if (g_display_flips.load(std::memory_order_relaxed) == seen && drawn)
        g_display_flips.fetch_add(1, std::memory_order_relaxed);
    seen = g_display_flips.load(std::memory_order_relaxed);
}

void Gs::NoteDisplayDraw() const {
    const u32 fbp = u32(Bits(Ctx().frame, 0, 9));
    // Stored only when not yet set: a store a primitive kept the flag's cache line moving between the GS thread
    // and the one that reads it (1.9 % of God of War II's GS thread, P1's --sample-gs, 2026-12-02).
    if ((((pmode_ & 1) && fbp == (dispfb_[0] & 0x1FF)) || ((pmode_ & 2) && fbp == (dispfb_[1] & 0x1FF))) &&
        !g_display_drawn.load(std::memory_order_relaxed))
        g_display_drawn.store(true, std::memory_order_relaxed);
}

void Gs::SetPrivileged(u32 address, u64 value) {
    if ((address & 0xFFFF) == 0x0070 || (address & 0xFFFF) == 0x0090) {
        const u64 before = dispfb_[(address & 0xFFFF) == 0x0090 ? 1 : 0];
        if ((before & 0x1FF) != (value & 0x1FF)) g_display_flips.fetch_add(1, std::memory_order_relaxed);
    }
    if (record_) {
        std::fputc('P', record_);
        std::fwrite(&address, 4, 1, record_);
        std::fwrite(&value, 8, 1, record_);
    }
    switch (address & 0xFFFF) {
        case 0x0000: pmode_ = value; break;
        case 0x0020: smode2_ = value; break;
        case 0x0070: dispfb_[0] = value; break;
        case 0x0080: display_[0] = value; break;
        case 0x0090: dispfb_[1] = value; break;
        case 0x00A0: display_[1] = value; break;
        case 0x00E0: bgcolor_ = value; break;
        default: break;
    }
}

void Gs::Touch(u32 bp, u32 bw, u32 psm, u32 x, u32 y, u32 w, u32 h, bool write) const {
    if (!on_memory) return;
    const_cast<Gs*>(this)->FlushDraws();            // (draws kept back first: on_draw_batch)
    last_transfer = TouchSeen{bp, bw, psm, x, y, w, h, write};
    (void)x;
    // Whole rows of pages: buffers are laid out a page (8 KB, 32 blocks) at a
    // time, rows of FBW pages, 32 to 128 pixels tall by format. 8H, 4HL and
    // 4HH are CT32's pages (64x32): taken for 64 rows, a God of War II HUD
    // texture (PSMT8H 256x128 at 0xD1C, in the Z buffer's top bytes) was
    // reported as half its blocks, and under --gpu the GPU kept its rows
    // 64-127 as they were - a black bar (P1/P, 2026-11-25).
    const u32 page_rows = (psm == PSMCT32 || psm == PSMCT24 || psm == PSMZ32 || psm == PSMZ24 || psm == PSMT8H ||
                           psm == PSMT4HL || psm == PSMT4HH) ? 32
                        : (psm == PSMT4) ? 128 : 64;
    const u32 pages_wide = std::max(1u, (psm == PSMT8 || psm == PSMT4) ? bw / 2 : bw);
    const u32 rows = (y + h + page_rows - 1) / page_rows;
    // A rectangle wider than the buffer (x + w > BW * 64) goes on into the
    // next page columns - pages of the next row, as the GS addresses them -
    // and one past the end of local memory wraps to its start. ZOE's title
    // logo (PSMT4, 512 wide at DBW 6, from block 0x3FA9) does both: under
    // --gpu its wrapped blocks were never marked written, the GPU kept what
    // it had there (M3, 2026-11-12). Reported as two ranges when it wraps.
    const u32 page_cols = (psm == PSMT8 || psm == PSMT4) ? 128 : 64;
    const u32 cols = std::max(1u, (x + w + page_cols - 1) / page_cols);
    const u32 last_page = (rows - 1) * pages_wide + std::max(pages_wide, cols) - 1;
    const u32 begin = bp, end = bp + std::max(rows * pages_wide, last_page + 1) * 32;
    // The coarse report: everything the rectangle can reach, in two ranges where it wraps.
    const auto coarse = [&] {
        if (end > 16384) {
            on_memory(begin, 16384, write);
            on_memory(0, std::min(16384u, end - 16384), write);
        } else {
            on_memory(begin, end, write);
        }
    };
    // Written, which blocks the rectangle covers, whole or in part, a block's
    // pixels at a time (8x8 32-bit, 16x8 16-bit, 16x16 8-bit, 32x16 4-bit):
    // only those in part need what was there (with --gpu, brought back from
    // the GPU, which waits for it). Formats that write part of a pixel
    // (8H, 4HL, 4HH), and a rectangle past the buffer's width, as before. Past
    // the end of local memory too, now (the GS addresses wrap; Memory::Address
    // does): the cover of block i at i - begin, of a wrapped block j at
    // j + 16384 - begin, on_write told `end` past 16384 (SyncWrite splits it).
    u32 cw = 0, ch = 0;
    switch (psm) {
        case PSMCT32: case PSMCT24: case PSMZ32: case PSMZ24: cw = 8; ch = 8; break;
        case PSMCT16: case PSMCT16S: case PSMZ16: case PSMZ16S: cw = 16; ch = 8; break;
        case PSMT8: cw = 16; ch = 16; break;
        case PSMT4: cw = 32; ch = 16; break;
        default: break;
    }
    if (!write || !on_write || !cw || !bw || x + w > bw * 64 || end <= begin || end - begin > 16384) {
        coarse();
        return;
    }
    std::vector<u8> cover(end - begin, 0);
    for (u32 cy = y / ch * ch; cy < y + h; cy += ch)
        for (u32 cx = x / cw * cw; cx < x + w; cx += cw) {
            u32 nibble = 0;
            const u32 block = Memory::Address(bp, bw, cx, cy, psm, &nibble) / 256;
            const u32 at = block >= begin ? block - begin : block + 16384 - begin;
            if (at >= end - begin) {        // (not expected: as before)
                coarse();
                return;
            }
            const bool whole = cx >= x && cx + cw <= x + w && cy >= y && cy + ch <= y + h;
            u8& c = cover[at];
            c = std::max<u8>(c, whole ? 2 : 1);
        }
    on_write(begin, end, cover.data());
}

bool Gs::Picture(std::vector<u32>* pixels, u32* width, u32* height) const {
    Finish();
    // The read circuit shown: 2 if enabled, else 1.
    int circuit = Bits(pmode_, 1, 1) ? 1 : Bits(pmode_, 0, 1) ? 0 : -1;
    if (circuit < 0) {
        if (!dispfb_[1] && !dispfb_[0]) return false;
        circuit = dispfb_[1] ? 1 : 0;
    }
    const u64 fb = dispfb_[circuit], disp = display_[circuit];
    const u32 fbp = Bits(fb, 0, 9) * 32, fbw = Bits(fb, 9, 6), psm = Bits(fb, 15, 5);
    const u32 dbx = Bits(fb, 32, 11), dby = Bits(fb, 43, 11);
    const u32 magh = Bits(disp, 23, 4) + 1, magv = Bits(disp, 27, 2) + 1;
    u32 w = (Bits(disp, 32, 12) + 1) / magh, h = (Bits(disp, 44, 11) + 1) / magv;
    if (!w || w > 1024) w = 640;
    if (!h || h > 1024) h = 448;
    if (!fbw) return false;
    const u32 lines = ShownLines(), repeat = h / std::max(lines, 1u);
    Touch(fbp, fbw, psm, dbx, dby, w, lines, false);
    pixels->assign(std::size_t(w) * h, 0);
    for (u32 y = 0; y < h; ++y)
        for (u32 x = 0; x < w; ++x) {
            u32 c = memory.Read(fbp, fbw, dbx + x, dby + y / std::max(repeat, 1u), psm);
            if (psm == PSMCT16 || psm == PSMCT16S) c = From16(c, 0);
            // RGBA in memory, BGRA in the picture.
            (*pixels)[std::size_t(y) * w + x] = (c & 0xFF00FF00u) | ((c & 0xFF) << 16) | ((c >> 16) & 0xFF);
        }
    *width = w;
    *height = h;
    return true;
}

u32 Gs::ShownLines() const {
    const int circuit = Bits(pmode_, 1, 1) || (!Bits(pmode_, 0, 1) && dispfb_[1]) ? 1 : 0;
    const u64 disp = display_[circuit];
    u32 h = (Bits(disp, 44, 11) + 1) / (Bits(disp, 27, 2) + 1);
    if (!h || h > 1024) h = 448;
    const bool field = Bits(smode2_, 0, 1) && Bits(smode2_, 1, 1);    // interlaced, FFMD
    return field ? h / 2 : h;
}

void Gs::ShownSize(u32* width, u32* height) const {
    const int circuit = Bits(pmode_, 1, 1) || (!Bits(pmode_, 0, 1) && dispfb_[1]) ? 1 : 0;
    const u64 disp = display_[circuit];
    u32 w = (Bits(disp, 32, 12) + 1) / (Bits(disp, 23, 4) + 1), h = (Bits(disp, 44, 11) + 1) / (Bits(disp, 27, 2) + 1);
    if (!w || w > 1024) w = 640;
    if (!h || h > 1024) h = 448;
    *width = w;
    *height = h;
}


bool Gs::WriteBmp(const std::string& path) const {
    std::vector<u32> pixels;
    u32 w = 0, h = 0;
    if (!Picture(&pixels, &w, &h)) return false;
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const u32 data = w * h * 4, file = 54 + data;
    u8 header[54] = {'B', 'M'};
    auto put32 = [&](int at, u32 v) { std::memcpy(header + at, &v, 4); };
    put32(2, file);
    put32(10, 54);
    put32(14, 40);
    put32(18, w);
    put32(22, u32(-s32(h)));                   // negative: top-down rows
    header[26] = 1;
    header[28] = 32;
    put32(34, data);
    std::fwrite(header, 1, 54, f);
    std::fwrite(pixels.data(), 4, pixels.size(), f);
    std::fclose(f);
    return true;
}

}  // namespace gs
}  // namespace ps2host
