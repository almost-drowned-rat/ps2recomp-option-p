/*
 * The host's own tests, independent of any game: built with every port and run
 * by engine/tools/port.py before the port itself.
 */

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "ps2platform/platform.h"
#include "ps2host/disc.h"
#include "ps2host/dma.h"
#include "ps2host/gs.h"
#include "ps2host/host.h"
#include "ps2host/input_bind.h"
#include "ps2host/recomp_options.h"
#include "ps2host/run.h"
#include "ps2host/settings.h"
#include "ps2host/ipu.h"
#include "game_text.h"
#include "iop_vm_internal.h"
#include "spu2.h"
#include "ps2host/mc2.h"
#include "ps2host/prompts.h"
#include "ps2host/memory.h"
#include "ps2host/vif.h"
#include "ps2host/path3.h"
#include "ps2host/surround.h"
#include "ps2host/texture_pack.h"
#include "ps2host/vu.h"
#include "ps2host/vu_core.h"
#include "ps2rt/generated.h"

#if PS2HOST_VULKAN
#include "ps2gpu/gs_renderer.h"
#endif

/* vu_corpus.cpp (vurecomp.py --corpus, as the build goes): the random programs, compiled. */
const ps2host::VuCompiled* VuGeneratedPrograms(std::size_t* count);
/* iop_corpus.cpp (ioprecomp.py --corpus): random IOP programs, compiled, and their code. */
const ps2host::iop::CompiledModule* IopGeneratedModules(std::size_t* count);
const std::uint32_t* IopGeneratedImage(std::size_t i, std::size_t* words);

namespace {

int g_failures = 0;

void Check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

void MirrorsReachTheSameRam() {
    ps2host::Memory& m = ps2host::GuestMemory();
    m.Write(0x00100000u, 0x11223344u, 4);
    Check(m.Read(0x20100000u, 4) == 0x11223344u, "uncached mirror");
    Check(m.Read(0x30100000u, 4) == 0x11223344u, "uncached-accelerated mirror");
    Check(m.Read(0x80100000u, 4) == 0x11223344u, "kseg0");
    Check(m.Read(0xA0100000u, 4) == 0x11223344u, "kseg1");
}

void LoadsExtendAsTheEeDoes() {
    generated::Write32(0x00100010u, 0x80000001u);
    Check(generated::ReadS32(0x00100010u) == 0xFFFFFFFF80000001ull, "lw sign-extends");
    Check(generated::ReadU32(0x00100010u) == 0x80000001ull, "lwu zero-extends");
    generated::Write8(0x00100014u, 0xF0);
    Check(generated::ReadS8(0x00100014u) == 0xFFFFFFFFFFFFFFF0ull, "lb sign-extends");
}

void OutsideMemoryFaults() {
    bool faulted = false;
    try {
        ps2host::GuestMemory().Read(0x40000000u, 4);
    } catch (const ps2host::MemoryFault& fault) {
        faulted = fault.address == 0x40000000u && !fault.write;
    }
    Check(faulted, "an unmapped read faults");
}

void ScratchpadAndHooks() {
    ps2host::Memory& m = ps2host::GuestMemory();
    m.Write(ps2host::kScratchpadBase + 8, 0x55u, 1);
    Check(m.Read(ps2host::kScratchpadBase + 8, 1) == 0x55u, "scratchpad");
    int writes = 0;
    m.OnWrite(0x10003000u, [&](u32, u64 value) { writes += value == 7; });
    m.OnRead(0x10003000u, [](u32, u64 stored) { return stored + 1; });
    m.Write(0x10003000u, 7, 4);
    Check(writes == 1, "a write hook sees the value");
    Check(m.Read(0x10003000u, 4) == 8, "a read hook shapes the value");
}

void Kseg1ReachesDeviceRegisters() {
    ps2host::Memory& m = ps2host::GuestMemory();
    m.Write(0xB0001010u, 0x1234u, 4);                 // T1_MODE through kseg1
    Check(m.Read(0x10001010u, 4) == 0x1234u, "kseg1 reaches the EE registers");
    Check(m.Read(0x80100000u, 4) == m.Read(0x00100000u, 4), "kseg0 reaches RDRAM");
}

// A directory record: its length, extent, size, flags and name.
void Record(std::vector<u8>& image, u32 at, u32 lsn, u32 size, u8 flags, const std::string& name) {
    const u8 length = u8(33 + name.size() + (name.size() % 2 == 0 ? 1 : 0));
    image[at] = length;
    for (int i = 0; i < 4; ++i) {
        image[at + 2 + i] = u8(lsn >> (8 * i));
        image[at + 10 + i] = u8(size >> (8 * i));
    }
    image[at + 25] = flags;
    image[at + 32] = u8(name.size());
    std::memcpy(&image[at + 33], name.data(), name.size());
}

void DiscFindsFilesByPath() {
    using ps2host::kSectorSize;
    std::vector<u8> image(24 * kSectorSize, 0);
    u8* pvd = &image[16 * kSectorSize];
    pvd[0] = 1;
    std::memcpy(pvd + 1, "CD001", 5);
    Record(image, 16 * kSectorSize + 156, 20, kSectorSize, 2, std::string(1, '\0'));
    u32 at = 20 * kSectorSize;
    Record(image, at, 20, kSectorSize, 2, std::string(1, '\0')); at += 34;
    Record(image, at, 20, kSectorSize, 2, std::string(1, '\1')); at += 34;
    Record(image, at, 21, 5, 0, "FILE.BIN;1"); at += image[at];
    Record(image, at, 22, kSectorSize, 2, "DIR");
    Record(image, 22 * kSectorSize, 23, 3, 0, "INNER.DAT;1");
    std::memcpy(&image[21 * kSectorSize], "hello", 5);
    ps2host::Disc disc;
    disc.Use(image);
    ps2host::Disc::File file;
    Check(disc.Find("\\FILE.BIN;1", &file) && file.lsn == 21 && file.size == 5, "a file in the root");
    Check(disc.Find("/dir/inner.dat", &file) && file.lsn == 23 && file.size == 3,
          "a file in a directory, any case, no version");
    Check(!disc.Find("\\MISSING.BIN", &file), "a missing file");
    u8 sector[ps2host::kSectorSize];
    Check(disc.Read(21, 1, sector) && std::memcmp(sector, "hello", 5) == 0, "reading a sector");
    Check(!disc.Read(30, 1, sector), "reading past the end");
    Check(disc.IsCd(), "a small .iso counts as a CD");

    // Unpacked into a folder (disc.h Unpack, 2026-11-21): every sector read back as the image's; only some.
    {
        image[18 * kSectorSize + 5] = 0x5A;             // a sector in no file, not zero: kept too
        disc.Use(image);
        const std::filesystem::path folder = std::filesystem::temp_directory_path() / "ps2host_unpacked";
        std::error_code error;
        std::filesystem::remove_all(folder, error);
        Check(disc.Unpack(folder.string(), nullptr), "unpack: the whole disc written");
        Check(std::filesystem::exists(folder / "FILE.BIN") && std::filesystem::exists(folder / "DIR" / "INNER.DAT"),
              "unpack: the files under their paths");
        ps2host::Disc folder_disc;
        Check(folder_disc.Open(folder.string()) && folder_disc.IsUnpacked() && folder_disc.Sectors() == 24,
              "unpack: the folder opens as the disc");
        std::vector<u8> all(image.size());
        Check(folder_disc.Read(0, 24, all.data()) && all == image, "unpack: every sector as the image's");
        Check(folder_disc.Find("/dir/inner.dat", &file) && file.lsn == 23, "unpack: its files found");
        Check(folder_disc.IsCd(), "unpack: a CD stays a CD");
        // only what was read: the file system and FILE.BIN
        ps2host::Disc rec;
        rec.Use(image);
        rec.Record(true);
        rec.Find("\\FILE.BIN;1", &file);
        rec.Read(21, 1, sector);
        rec.Record(false);
        const std::filesystem::path part = folder.string() + "_part";
        std::filesystem::remove_all(part, error);
        Check(rec.Unpack(part.string(), &rec.Recorded()), "unpack: only the recorded sectors");
        ps2host::Disc part_disc;
        Check(part_disc.Open((part / "disc.idx").string()) && part_disc.Find("\\FILE.BIN;1", &file) &&
                  part_disc.Read(21, 1, sector) && std::memcmp(sector, "hello", 5) == 0,
              "unpack: the recorded file read from the part");
        Check(part_disc.Read(23, 1, sector) && sector[0] == 0 && !std::filesystem::exists(part / "DIR" / "INNER.DAT"),
              "unpack: what was not read is not there (zeros)");
        folder_disc.Open("?");                          // (the folders' files closed before removing them)
        part_disc.Open("?");
        std::filesystem::remove_all(folder, error);
        std::filesystem::remove_all(part, error);
        image[18 * kSectorSize + 5] = 0;
        disc.Use(image);
    }

    // The same disc as a raw CD image: Mode 2 sectors, data after the subheader.
    std::vector<u8> raw(image.size() / kSectorSize * ps2host::kRawSectorSize, 0);
    for (std::size_t i = 0; i < image.size() / kSectorSize; ++i) {
        u8* s = &raw[i * ps2host::kRawSectorSize];
        std::memset(s + 1, 0xFF, 10);
        s[15] = 2;
        s[16] = 0xAB;                                   // a subheader byte to see in 2340/2328 reads
        std::memcpy(s + 24, &image[i * kSectorSize], kSectorSize);
    }
    ps2host::Disc cd;
    cd.Use(raw);
    Check(cd.IsCd(), "a raw image is a CD");
    Check(cd.Find("/dir/inner.dat", &file) && file.lsn == 23 && file.size == 3, "a raw image's files");
    Check(cd.Read(21, 1, sector) && std::memcmp(sector, "hello", 5) == 0, "a raw sector's data");
    std::vector<u8> big(2340);
    Check(cd.ReadPattern(21, 1, 2, big.data()) && big[3] == 2 && big[4] == 0xAB &&
              std::memcmp(&big[12], "hello", 5) == 0,
          "a 2340-byte read: header, subheader, data");
    Check(cd.ReadPattern(21, 1, 1, big.data()) && std::memcmp(&big[0], "hello", 5) == 0,
          "a 2328-byte read starts at the data");
    Check(disc.ReadPattern(21, 1, 2, big.data()) && big[3] == 2 && std::memcmp(&big[12], "hello", 5) == 0,
          "an .iso's 2340-byte read has a made header");
    Check(!cd.Read(24, 1, sector), "reading past a raw image's end");

    // Sectors served from elsewhere (MapSectors / MapBytes: a multi-version port's other disc, a rewritten table).
    std::vector<u8> other(8 * kSectorSize, 0);
    std::memcpy(&other[3 * kSectorSize], "other", 5);
    std::memcpy(&other[4 * kSectorSize], "again", 5);
    ps2host::Disc second;
    second.Use(other);
    disc.MapSectors(21, 1, &second, 3);                 // FILE.BIN's sector from the other image
    disc.MapSectors(30, 2, &second, 3);                 // past this image's end (24 sectors)
    disc.MapBytes(22, std::vector<u8>{'t', 'a', 'b'});  // a sector rewritten in memory
    std::vector<u8> run(4 * kSectorSize);
    Check(disc.Read(20, 4, run.data()) && std::memcmp(&run[1 * kSectorSize], "other", 5) == 0 &&
              std::memcmp(&run[2 * kSectorSize], "tab", 3) == 0 && run[2 * kSectorSize + 3] == 0 &&
              std::memcmp(&run[3 * kSectorSize], &image[23 * kSectorSize], kSectorSize) == 0,
          "mapped sectors among the image's own in one read");
    Check(disc.Sectors() == 32 && disc.Read(30, 2, run.data()) && std::memcmp(&run[0], "other", 5) == 0 &&
              std::memcmp(&run[kSectorSize], "again", 5) == 0,
          "mapped sectors past the image's end");
    Check(!disc.Read(32, 1, sector), "reading past the last map");
    disc.ClearMaps();
    Check(disc.Read(21, 1, sector) && std::memcmp(sector, "hello", 5) == 0 && disc.Sectors() == 24,
          "the image's own sector again after ClearMaps");
}

// The DUB line (M9): only when the port has a second voice to play now (ZOE: the Japanese disc set), only its voices.
void DubLineOnlyWithASecondVoice() {
    auto at = [] {
        const auto lines = ps2host::PcSettings();
        for (std::size_t i = 0; i < lines.size(); ++i)
            if (lines[i].label == "DUB") return int(i);
        return -1;
    };
    Check(at() < 0, "no DUB line before a port names its voices");
    ps2host::SetDubs({"en", "ja"}, [] { return !ps2host::Setting("disc_ja").empty(); });
    ps2host::RunSetting("disc_ja", "");
    Check(at() < 0, "no DUB line without the second disc");
    ps2host::RunSetting("disc_ja", "jp.iso");
    const int row = at();
    Check(row >= 0, "the DUB line with the second disc");
    ps2host::RunSetting("dub", "en");
    ps2host::StepPcSetting(row, 1);
    Check(ps2host::Setting("dub") == "ja", "DUB steps to Japanese");
    ps2host::StepPcSetting(row, 1);
    Check(ps2host::Setting("dub") == "en", "and back to English, past the voices the port has not");
    // A game page's Triangle: the line back to its default; the pages and RESTART NEEDED said per line.
    ps2host::RunSetting("dub", "ja");
    ps2host::ResetPcSetting(at());
    Check(ps2host::Setting("dub") == "en", "DUB back to its default");
    Check(ps2host::PcSettings()[std::size_t(at())].restart, "DUB needs a restart");
    int aa = -1, n = 0;
    for (const auto& s : ps2host::PcSettings()) {
        if (s.label == "ANTIALIASING") {
            aa = n;
            Check(s.page == "POST PROCESSING", "ANTIALIASING on the POST PROCESSING page");
        }
        ++n;
    }
    ps2host::RunSetting("antialiasing", "smaa");
    if (aa >= 0) ps2host::ResetPcSetting(aa);
    Check(aa >= 0 && ps2host::Setting("antialiasing", "off") == "off", "ANTIALIASING back to off");
    // CORE HINTS (the maintainer 2026-12-02: a switch, off by default): PERFORMANCE, at the next start; Windows only.
    int hints = 0;
    for (const auto& s : ps2host::PcSettings())
        if (s.label == "CORE HINTS") {
            ++hints;
            Check(s.page == "PERFORMANCE" && s.restart && s.value == "OFF", "CORE HINTS: PERFORMANCE, restart, OFF");
        }
#if defined(_WIN32)
    Check(hints == 1, "a CORE HINTS line on Windows");
#else
    Check(hints == 0, "no CORE HINTS line without a hint");
#endif
    ps2host::SetDubs({}, nullptr);
    ps2host::RunSetting("disc_ja", "");
    ps2host::RunSetting("dub", "");
    ps2host::RunSetting("antialiasing", "");
}

// A port's menu lines in the game's look (game_text.cpp): letters where asked, in their colour, a right-aligned
// one ending at its x, nothing elsewhere; UTF-8 (FRANÇAIS) drawn.
void GameTextsDrawWhereAsked() {
    const std::uint32_t w = 400, h = 300;
    std::vector<std::uint32_t> px;
    std::vector<ps2host::GameText> texts = {{"EXIT", 0.1f, 0.1f, 0.05f, 0xFF0000u, false},
                                            {"FRAN\xC3\x87" "AIS", 0.9f, 0.6f, 0.05f, 0x00FF00u, true}};
    Check(ps2host::DrawGameTexts(texts, w, h, &px) && px.size() == std::size_t(w) * h, "the texts drawn");
    auto box = [&](std::uint32_t x0, std::uint32_t y0, std::uint32_t x1, std::uint32_t y1, std::uint32_t rgb) {
        int n = 0;
        for (std::uint32_t y = y0; y < y1; ++y)
            for (std::uint32_t x = x0; x < x1; ++x) {
                const std::uint32_t p = px[std::size_t(y) * w + x];
                if ((p >> 24) == 0xFF && (p & 0xFFFFFFu) == rgb) ++n;
            }
        return n;
    };
    Check(box(40, 30, 120, 45, 0xFF0000u) > 50, "EXIT in red at its place");
    Check(box(200, 180, 360, 195, 0x00FF00u) > 50, "FRANCAIS in green, ending at 90 %");
    Check(box(364, 170, 400, 200, 0x00FF00u) == 0, "nothing of it right of its end");
    int stray = 0;
    for (std::uint32_t y = 0; y < 20; ++y)
        for (std::uint32_t x = 0; x < w; ++x) stray += px[std::size_t(y) * w + x] != 0;
    Check(stray == 0, "nothing above the lines");
    const float wide = ps2host::GameTextWidth("EXIT", 0.05f, w, h), narrow = ps2host::GameTextWidth("I", 0.05f, w, h);
    Check(wide > 0.1f && wide < 0.25f && narrow < wide / 2, "the widths measured");
    // A port's mask (the game's own letters): its rectangle in its colour, nothing beside it.
    ps2host::GameText m;
    m.mask = std::vector<std::uint8_t>(8 * 4, 255);
    m.mask_w = 8;
    m.mask_h = 4;
    m.x = 0.5f;
    m.y = 0.5f;
    m.width = 0.2f;
    m.height = 0.1f;
    m.colour = 0x0000FFu;
    Check(ps2host::DrawGameTexts({m}, w, h, &px), "a mask drawn");
    Check(box(205, 155, 275, 175, 0x0000FFu) > 1000 && box(0, 0, 190, 140, 0x0000FFu) == 0,
          "the mask in its rectangle, in its colour");
    // A port's picture (a keyboard & mouse prompt's icon): its own colours (RGBA as a PNG's: R the low byte).
    ps2host::GameText icon;
    icon.image = std::vector<std::uint32_t>(4 * 4, 0xFF0000FFu);      // opaque red
    icon.image_w = 4;
    icon.image_h = 4;
    icon.x = 0.5f;
    icon.y = 0.5f;
    icon.width = 0.2f;
    icon.height = 0.1f;
    Check(ps2host::DrawGameTexts({icon}, w, h, &px), "a picture drawn");
    Check(box(205, 155, 275, 175, 0xFF0000u) > 1000 && box(0, 0, 190, 140, 0xFF0000u) == 0,
          "the picture in its rectangle, in its colours");
    // Drawn again over the last drawing, cleared only within its box (a pulsing icon, ShowGameTexts): the same
    // picture as drawn fresh - each step, texts and a picture moving and growing.
    std::vector<std::uint32_t> kept;
    int kept_box[4] = {0, 0, 0, 0};
    bool same = true;
    for (int step = 0; step < 6; ++step) {
        ps2host::GameText pulse = icon;
        pulse.width = 0.1f + 0.03f * step;
        pulse.height = 0.05f + 0.02f * step;
        pulse.x = 0.6f - 0.05f * step;
        std::vector<ps2host::GameText> list = step % 3 == 2 ? std::vector<ps2host::GameText>{pulse}
                                                            : std::vector<ps2host::GameText>{texts[step % 2], pulse};
        if (step == 4) list = {texts[0]};
        std::vector<std::uint32_t> fresh;
        same = same && ps2host::DrawGameTexts(list, w, h, &fresh) &&
               ps2host::DrawGameTexts(list, w, h, &kept, kept_box) && kept == fresh;
        int outside = 0;        // nothing drawn outside the box it gave
        for (std::uint32_t y = 0; y < h; ++y)
            for (std::uint32_t x = 0; x < w; ++x)
                if (fresh[std::size_t(y) * w + x] && (int(x) < kept_box[0] || int(x) >= kept_box[2] ||
                                                      int(y) < kept_box[1] || int(y) >= kept_box[3]))
                    ++outside;
        same = same && outside == 0;
    }
    Check(same, "drawn again cleared only within the last box: the same as drawn fresh");
}

void BiosIsReadOnly() {
    ps2host::Memory& m = ps2host::GuestMemory();
    m.Write(ps2host::kBiosBase, 0xFFu, 1);
    Check(m.Read(ps2host::kBiosBase, 1) == 0, "the BIOS window ignores writes");
}

void WideWritesReachEveryWordsHook() {
    ps2host::Memory& m = ps2host::GuestMemory();
    u32 seen[2] = {0, 0};
    m.OnWrite(0x10006000u, [&seen](u32, u64 value) { seen[0] = u32(value); });
    m.OnWrite(0x10006004u, [&seen](u32, u64 value) { seen[1] = u32(value); });
    m.Write(0x10006000u, 0x2222222211111111ull, 8);
    Check(seen[0] == 0x11111111u && seen[1] == 0x22222222u, "a 64-bit write reaches both words");
    m.OnWrite(0x10006000u, nullptr);
    m.OnWrite(0x10006004u, nullptr);
}

void VifSkipsDataAndAppliesMaskPath3() {
    ps2host::VifStream vif;
    int masks = 0;
    bool masked = false;
    vif.on_mask_path3 = [&](bool on) { ++masks; masked = on; };
    // DIRECT of one quadword whose data looks like MSKPATH3: it must be skipped.
    vif.Word(0x50000001u);
    for (int i = 0; i < 4; ++i) vif.Word(0x06008000u);
    Check(masks == 0, "DIRECT data is not decoded");
    vif.Word(0x06008000u);
    Check(masks == 1 && masked, "MSKPATH3 masks");
    vif.Word(0x06000000u);
    Check(masks == 2 && !masked, "MSKPATH3 unmasks");
    // UNPACK V4-32 of 2 elements: 8 words. V2-16 of 3: 3 words. (STCYCL 1 1 first: CYCLE never set is CL 0,
    // WL 0 - WL 256, CL 0: every write a filling one, no data read, as the console does; dma/vif/stcycl.)
    vif.Word(0x01000101u);
    vif.Word(0x6C020000u);
    for (int i = 0; i < 8; ++i) vif.Word(0x06008000u);
    vif.Word(0x65030000u);
    for (int i = 0; i < 3; ++i) vif.Word(0x06008000u);
    Check(masks == 2 && vif.data_words() == 4 + 8 + 3, "UNPACK lengths");
    // STCYCL CL=1 WL=2: an UNPACK V4-32 of 4 reads 2 elements (filling writes).
    vif.Word(0x01000201u);
    vif.Word(0x6C040000u);
    for (int i = 0; i < 8; ++i) vif.Word(0);
    vif.Word(0x06008000u);
    Check(masks == 3, "UNPACK with WL > CL reads CL of every WL");
    // MPG of 1 instruction pair: 2 words.
    vif.Word(0x4A010000u);
    vif.Word(0x06000000u);
    vif.Word(0x06000000u);
    Check(masks == 3, "MPG data is not decoded");
}

void PutTag(u32 at, u32 qwc, u32 id, u32 address, u32 upper0, u32 upper1) {
    ps2host::Memory& m = ps2host::GuestMemory();
    m.Write(at, qwc | (id << 28), 4);
    m.Write(at + 4, address, 4);
    m.Write(at + 8, upper0, 4);
    m.Write(at + 12, upper1, 4);
}

void DmaChainsAreWalked() {
    ps2host::Memory& m = ps2host::GuestMemory();
    const u32 chain = 0x00200000u, table = 0x00210000u, sub = 0x00220000u;
    // cnt (1 qword after it) -> ref (1 qword at table) -> call sub -> end
    PutTag(chain, 1, 1, 0, 0xA0000001u, 0xA0000002u);
    for (u32 i = 0; i < 4; ++i) m.Write(chain + 16 + 4 * i, 0xD0 + i, 4);
    PutTag(chain + 32, 1, 3, table, 0, 0);
    for (u32 i = 0; i < 4; ++i) m.Write(table + 4 * i, 0xE0 + i, 4);
    PutTag(chain + 48, 0, 5, sub, 0, 0);
    PutTag(sub, 0, 6, 0, 0, 0);                     // ret: back to chain + 64
    PutTag(chain + 64, 0, 7, 0, 0, 0);              // end
    ps2host::DmaChannelState ch{0x145u, 0, 0, chain, 0, 0};    // chain, TTE, STR
    std::vector<u32> words;
    const ps2host::DmaOutcome out = ps2host::SendDma(ch, [&words](u32 w) { words.push_back(w); });
    Check(out.ended && out.tags == 5 && out.quadwords == 2, "a chain is walked to its end tag");
    Check(words.size() == 2 * 5 + 8 && words[0] == 0xA0000001u && words[2] == 0xD0u &&
          words[8] == 0xE0u, "tags' upper halves, then each tag's data, in order");
    Check(((ch.chcr >> 28) & 7) == 7 && ((ch.chcr >> 4) & 3) == 0,
          "the TAG field and the call depth are left as at the end");
    // The GIF takes no tags: with TTE set, only the data reaches it (Resident
    // Evil Outbreak's PATH3 after a door, its register packet misaligned).
    PutTag(chain, 1, 7, 0, 0, 0);                   // end, its one qword after it
    for (u32 i = 0; i < 4; ++i) m.Write(chain + 16 + 4 * i, 0xF0 + i, 4);
    ps2host::DmaChannelState gif{0x145u, 0, 0, chain, 0, 0};
    std::vector<u32> gif_words;
    ps2host::SendDma(gif, [&gif_words](u32 w) { gif_words.push_back(w); }, 1u << 16, false);
    Check(gif_words.size() == 4 && gif_words[0] == 0xF0u, "a channel taking no tags ignores TTE");
    // A chain that never ends is stopped, not followed forever.
    PutTag(chain, 0, 2, chain, 0, 0);               // next -> itself
    ps2host::DmaChannelState loop{0x105u, 0, 0, chain, 0, 0};
    Check(!ps2host::SendDma(loop, [](u32) {}, 100).ended, "a looping chain is cut off");
}

// Every format's layout maps a page's pixels onto distinct bytes (nibbles).
void GsLayoutsArePermutations() {
    using namespace ps2host::gs;
    struct Case { u32 psm, w, h, bw; };
    const Case cases[] = {{PSMCT32, 64, 32, 1}, {PSMZ32, 64, 32, 1}, {PSMCT16, 64, 64, 1},
                          {PSMCT16S, 64, 64, 1}, {PSMZ16, 64, 64, 1}, {PSMZ16S, 64, 64, 1},
                          {PSMT8, 128, 64, 2}, {PSMT4, 128, 128, 2}};
    for (const Case& c : cases) {
        std::vector<int> seen(8192 * 2, 0);
        bool ok = true;
        const u32 bytes = c.psm == PSMT4 ? 0 : c.psm == PSMT8 ? 1 : (c.psm & 2) ? 2 : 4;
        for (u32 y = 0; y < c.h; ++y)
            for (u32 x = 0; x < c.w; ++x) {
                u32 nibble = 0;
                const u32 a = Memory::Address(0, c.bw, x, y, c.psm, &nibble);
                if (a >= 8192) { ok = false; continue; }
                const u32 slot = bytes ? a / bytes : a * 2 + nibble;
                if (seen[slot]++) ok = false;
            }
        char what[64];
        std::snprintf(what, sizeof what, "GS layout 0x%02X covers one page exactly", unsigned(c.psm));
        Check(ok, what);
    }
    // The precomputed pages give what the manual's tables give, anywhere.
    const u32 psms[] = {PSMCT32, PSMCT24, PSMCT16, PSMCT16S, PSMT8, PSMT4, PSMT8H, PSMT4HL, PSMT4HH,
                        PSMZ32, PSMZ24, PSMZ16, PSMZ16S};
    u32 seed = 99, wrong = 0;
    for (u32 psm : psms)
        for (int i = 0; i < 20000; ++i) {
            seed = seed * 1664525u + 1013904223u;
            const u32 bp = seed >> 18, bw = 1 + ((seed >> 8) & 15);
            seed = seed * 1664525u + 1013904223u;
            const u32 x = (seed >> 5) & 2047, y = (seed >> 17) & 2047;
            u32 n1 = 0, n2 = 0;
            if (Memory::Address(bp, bw, x, y, psm, &n1) != Memory::AddressReference(bp, bw, x, y, psm, &n2) ||
                n1 != n2)
                ++wrong;
        }
    Check(wrong == 0, "GS addresses from precomputed pages match the step-by-step layout");
    // A row's run (image transfers) stores what one pixel at a time stores.
    auto one = std::make_unique<Memory>(), run = std::make_unique<Memory>();
    for (u32 psm : psms)
        for (int i = 0; i < 300; ++i) {
            seed = seed * 1664525u + 1013904223u;
            const u32 bp = seed >> 18, bw = 1 + ((seed >> 8) & 15);
            seed = seed * 1664525u + 1013904223u;
            const u32 x = (seed >> 5) & 2047, y = (seed >> 17) & 2047, count = std::min(1 + (seed & 255), 2048 - x);
            std::vector<u32> values(count);
            for (u32& v : values) v = seed = seed * 1664525u + 1013904223u;
            for (u32 k = 0; k < count; ++k) one->Write(bp, bw, x + k, y, psm, values[k]);
            run->WriteRun(bp, bw, x, y, psm, values.data(), count);
        }
    Check(std::memcmp(one->data(), run->data(), 4u << 20) == 0, "GS row runs store as single pixels do");
}

void GsTakesRegisterPacketsInBlocks() {
    using namespace ps2host::gs;
    std::vector<u32> words;
    auto quad = [&](u64 low, u64 high) {
        words.insert(words.end(), {u32(low), u32(low >> 32), u32(high), u32(high >> 32)});
    };
    quad(3ull | 1ull << 60, 0xE); // PACKED A+D: configure a 64-pixel target.
    quad(1ull << 16, 0x4C);
    quad(63ull << 16 | 63ull << 48, 0x40);
    quad(6, 0x00);
    quad(1ull | 1ull << 58 | 3ull << 60, 0x551); // odd REGLIST, with padding.
    quad(0x80402010, 4ull << 4 | (4ull << 4) << 16);
    quad(8ull << 4 | (6ull << 4) << 16, ~0ull);
    quad(0, 0); // empty tag, then another PACKED sprite.
    quad(2ull | 2ull << 60, 0x51);
    quad(0x10ull | 0x20ull << 32, 0x40ull | 0x80ull << 32);
    quad(10ull << 4 | (10ull << 4) << 32, 0);
    quad(0x10ull | 0x20ull << 32, 0x40ull | 0x80ull << 32);
    quad(14ull << 4 | (12ull << 4) << 32, 0);
    auto reference = std::make_unique<Gs>();
    for (u32 word : words) reference->Word(3, word);
    reference->Finish();
    Check(reference->primitives() == 2, "mixed GIF fixture draws two sprites");
    for (u32 chunk = 1; chunk <= 19; ++chunk) {
        auto blocks = std::make_unique<Gs>();
        for (u32 i = 0; i < words.size();) {
            const u32 n = std::min(chunk, u32(words.size()) - i);
            blocks->Words(3, words.data() + i, n);
            i += n;
        }
        blocks->Finish();
        Check(blocks->Summary() == reference->Summary() &&
              blocks->primitives() == reference->primitives() &&
              std::memcmp(blocks->memory.data(), reference->memory.data(), 4u << 20) == 0,
              "batched and fragmented register packets match single words");
    }
}

// SIGNAL, FINISH and LABEL reach on_event in the order the GS takes them (CSR's events, the GS interrupt -
// God of War II waits on FINISH); other registers do not.
void GsReportsItsEvents() {
    using namespace ps2host::gs;
    Gs gs;
    std::vector<std::pair<u32, u64>> events;
    gs.on_event = [&](u32 address, u64 value) { events.push_back({address, value}); };
    gs.WriteRegister(0x00, 6);                                 // PRIM
    gs.WriteRegister(0x61, 0);                                 // FINISH
    gs.WriteRegister(0x60, (u64(0xFF) << 32) | 0x12);          // SIGNAL id 0x12, mask 0xFF
    gs.WriteRegister(0x62, (u64(0xF) << 32) | 0x3);            // LABEL
    Check(events.size() == 3 && events[0].first == 0x61 && events[1].first == 0x60 &&
              events[1].second == ((u64(0xFF) << 32) | 0x12) && events[2].first == 0x62,
          "the GS reports FINISH, SIGNAL and LABEL in order");
}

void GsDrawsASprite() {
    using namespace ps2host::gs;
    Gs gs;
    gs.WriteRegister(0x4C, (u64(0) << 0) | (u64(1) << 16) | (u64(PSMCT32) << 24));   // FRAME: fbp 0, 64 wide
    gs.WriteRegister(0x40, u64(63) << 16 | u64(63) << 48);                          // SCISSOR 0..63
    gs.WriteRegister(0x00, 6);                                                      // PRIM: sprite
    gs.WriteRegister(0x01, 0x80402010ull);                                          // RGBAQ
    gs.WriteRegister(0x05, (u64(4) << 4) | (u64(4) << 4) << 16);                    // XYZ2 (4,4)
    gs.WriteRegister(0x05, (u64(8) << 4) | (u64(6) << 4) << 16);                    // XYZ2 (8,6)
    gs.Finish();                                                                    // the queued draws
    Check(gs.memory.Read(0, 1, 5, 5, PSMCT32) == 0x80402010u, "a sprite's pixels take its colour");
    Check(gs.memory.Read(0, 1, 8, 5, PSMCT32) == 0 && gs.memory.Read(0, 1, 5, 6, PSMCT32) == 0,
          "a sprite stops short of its far edges");
    Check(gs.primitives() == 1 && gs.pixels_drawn() == 8, "one sprite of 4x2 pixels");
}

// PATH3 held by MSKPATH3: an unmask lets one EOP-ended group of packets go,
// as Burnout 3's texture uploads need (one group per window, five a picture).
void GsLoadsACsm2Clut() {
    using namespace ps2host::gs;
    Gs gs;
    // CSM2: 16 CT16 entries in a row, at (32..47, 3) of a 64-wide buffer at
    // block 0x40 - TEXCLUT CBW 1, COU 2, COV 3 - loaded in order, CSA aside.
    for (u32 i = 0; i < 16; ++i) gs.memory.Write(0x40, 1, 32 + i, 3, PSMCT16, 0x8000u | (i * 0x0421u));
    gs.WriteRegister(0x1C, 1 | (2u << 6) | (3u << 12));
    gs.WriteRegister(0x06, (u64(PSMT4) << 20) | (u64(0x40) << 37) | (u64(PSMCT16) << 51) | (u64(1) << 55) |
                               (u64(5) << 56) | (u64(1) << 61));
    bool ok = true;
    for (u32 i = 0; i < 16; ++i) ok = ok && (gs.Clut()[i] & 0xFFFFFF) == (i << 3) * 0x010101u;
    Check(ok, "a CSM2 CLUT loads from TEXCLUT's row, in order");
}

// CSM1 loads remembered (Gs::LoadClut's made CLUTs): two 4-bit CT32 CLUTs loaded in turn into CSA 0 and 1, as
// ZOE does draw by draw - each time the CLUT the loads make (entries from memory as Memory::Read gives them), a
// load that leaves the CLUT as it is no change (clut_changes), and memory written since read again, not reused.
void GsReusesCsm1Cluts() {
    using namespace ps2host::gs;
    Gs gs;
    const u32 cbp_a = 0x100, cbp_b = 0x108;
    const auto fill = [&](u32 cbp, u32 base) {
        for (u32 i = 0; i < 16; ++i) gs.memory.Write(cbp, 1, i % 8, i / 8, PSMCT32, base + i);
    };
    fill(cbp_a, 0x11000000u);
    fill(cbp_b, 0x22000000u);
    const auto load = [&](u32 cbp, u32 csa) {
        gs.WriteRegister(0x06, (u64(PSMT4) << 20) | (u64(cbp) << 37) | (u64(csa) << 56) | (u64(1) << 61));
    };
    u32 expected[256] = {};
    const auto expect = [&](u32 cbp, u32 csa) {
        for (u32 i = 0; i < 16; ++i) expected[csa * 16 + i] = gs.memory.Read(cbp, 1, i % 8, i / 8, PSMCT32);
    };
    const auto same = [&] { return std::memcmp(gs.Clut().data(), expected, sizeof expected) == 0; };
    bool ok = true;
    for (int round = 0; round < 4; ++round) {
        load(cbp_a, 0);
        expect(cbp_a, 0);
        ok = ok && same();
        load(cbp_b, 1);
        expect(cbp_b, 1);
        ok = ok && same();
    }
    Check(ok, "CLUTs loaded in turn: each load's entries, the other rows kept");
    const u64 changes = gs.clut_changes();
    load(cbp_b, 1);
    Check(gs.clut_changes() == changes && same(), "a load that makes the CLUT there already changes nothing");
    load(cbp_a, 0);
    Check(gs.clut_changes() == changes + 1 && same(), "a load that makes another CLUT is a change");
    fill(cbp_a, 0x33000000u);
    load(cbp_b, 1);
    load(cbp_a, 0);
    expect(cbp_b, 1);
    expect(cbp_a, 0);
    Check(same() && gs.Clut()[0] == 0x33000000u, "a CLUT's memory written since is read again, not reused");
    load(cbp_a, 2);
    expect(cbp_a, 2);
    Check(same(), "the same memory into another CSA is another CLUT");
}

// UNPACKs given at once (UnpackRun's runs: V4-32 a block at a time, the
// rest an element at a time) store what the same words a word at a time do
// (the byte buffer): wrapping past data memory's end, skipping (WL < CL),
// and the other formats of whole words.
void VifUnpacksInRunsAsWordByWord() {
    std::vector<u32> words;
    u32 seed = 7;
    auto unpack = [&](u32 cl, u32 wl, u32 format, u32 num, u32 address, u32 per) {
        words.push_back(0x01000000u | wl << 8 | cl);                    // STCYCL
        words.push_back((0x60u | format) << 24 | num << 16 | address);  // UNPACK
        for (u32 i = 0; i < num * per; ++i) words.push_back(seed = seed * 1664525u + 1013904223u);
    };
    unpack(4, 4, 0xC, 8, 0x3FC, 4);         // V4-32 over the end of data memory
    unpack(4, 4, 0xC, 37, 0x010, 4);
    unpack(4, 2, 0xC, 6, 0x100, 4);         // V4-32 skipping
    unpack(1, 1, 0x8, 5, 0x200, 3);         // V3-32
    unpack(1, 1, 0xD, 9, 0x240, 2);         // V4-16
    unpack(1, 1, 0xE, 4, 0x260, 1);         // V4-8
    // the widened block runs (WL = CL, 2026-11-26): V4-16 / V4-8 / V2-16 longer runs, one over data memory's end
    unpack(4, 4, 0xD, 30, 0x0A0, 2);
    unpack(4, 4, 0xE, 10, 0x3FA, 1);
    unpack(4, 4, 0x5, 12, 0x0C0, 1);
    unpack(4, 3, 0xD, 14, 0x0D0, 2);        // skipping (WL < CL): runs of WL
    unpack(4, 1, 0xE, 9, 0x0F0, 1);
    // V3-16 (6 bytes an element, its own two-at-a-time path): even and odd counts (the odd one's last word half
    // padding - its w), skipping, USN (bit 14), and long enough to cross run boundaries mid-element below
    auto unpack_words = [&](u32 cl, u32 wl, u32 imm, u32 num, u32 count) {
        words.push_back(0x01000000u | wl << 8 | cl);
        words.push_back((0x60u | 0x9u) << 24 | num << 16 | imm);
        for (u32 i = 0; i < count; ++i) words.push_back(seed = seed * 1664525u + 1013904223u);
    };
    unpack_words(1, 1, 0x280, 40, 60);           // even: 240 bytes
    unpack_words(1, 1, 0x2B0, 13, 20);           // odd: 78 bytes + 2 of padding
    unpack_words(4, 2, 0x2D0, 10, 15);           // skipping
    unpack_words(1, 1, 0x4000 | 0x300, 21, 32);  // USN, odd
    unpack_words(1, 1, 0x340, 2, 3);             // one pair exactly
    // V3-8 (3 bytes an element, four a time - 2026-11-26): whole groups, a remainder, skipping, USN
    auto unpack_v38 = [&](u32 cl, u32 wl, u32 imm, u32 num) {
        words.push_back(0x01000000u | wl << 8 | cl);
        words.push_back((0x60u | 0xAu) << 24 | num << 16 | imm);
        for (u32 i = 0; i < (num * 3 + 3) / 4; ++i) words.push_back(seed = seed * 1664525u + 1013904223u);
    };
    unpack_v38(1, 1, 0x350, 40);                 // ten groups exactly
    unpack_v38(1, 1, 0x380, 13);                 // three groups and one
    unpack_v38(4, 2, 0x3A0, 22);                 // skipping
    unpack_v38(1, 1, 0x4000 | 0x3C0, 7);         // USN
    // STMOD 1 (ROW added) on the formats of whole words, then STMOD 0 again
    words.push_back(0x30000000u);                // STROW
    for (int i = 0; i < 4; ++i) words.push_back(seed = seed * 1664525u + 1013904223u);
    words.push_back(0x05000001u);                // STMOD 1
    unpack(1, 1, 0xD, 9, 0x3D0, 2);              // V4-16
    unpack(1, 1, 0x5, 5, 0x3E0, 1);              // V2-16
    unpack(1, 1, 0x4, 3, 0x3E8, 2);              // V2-32
    unpack(1, 1, 0xC, 3, 0x3F0, 4);              // V4-32
    // (not V3-32: under STMOD 1 its w, read on from the next word, differs word by word - the byte way neither
    //  waits for it nor adds ROW; an older difference, no game's seen)
    words.push_back(0x05000000u);                // STMOD 0
    ps2host::Vu bulk(1), single(1);
    ps2host::VifStream a, b;
    a.vu = &bulk;
    b.vu = &single;
    a.Words(words.data(), u32(words.size()), 0);
    for (u32 w : words) b.Words(&w, 1, 0);
    Check(std::memcmp(bulk.Quad(0), single.Quad(0), 1024 * 16) == 0,
          "UNPACKs in runs store what they do a word at a time");
    // the same words in runs of random lengths (1-9 words): every run boundary, mid-element and mid-pair
    for (u32 trial = 0; trial < 20; ++trial) {
        ps2host::Vu split(1);
        ps2host::VifStream c;
        c.vu = &split;
        u32 r = 99 + trial;
        for (std::size_t at = 0; at < words.size();) {
            r = r * 1103515245u + 12345u;
            const u32 n = std::min<u32>(1 + (r >> 16) % 9, u32(words.size() - at));
            c.Words(words.data() + at, n, 0);
            at += n;
        }
        if (std::memcmp(split.Quad(0), single.Quad(0), 1024 * 16) != 0) {
            Check(false, "UNPACKs in random runs store what they do a word at a time");
            return;
        }
    }
    Check(true, "UNPACKs in random runs store what they do a word at a time (V3-16, V3-8, STMOD 1 included)");
}

void Path3GoesOneGroupPerWindow() {
    ps2host::Path3Queue queue;
    auto tag = [&](u32 nloop, bool eop, u32 flg, u32 nreg) {
        const u64 low = u64(nloop) | u64(eop) << 15 | u64(flg) << 58 | u64(nreg) << 60;
        queue.Push(u32(low));
        queue.Push(u32(low >> 32));
        queue.Push(0);
        queue.Push(0);
    };
    auto data = [&](u32 qwords) { for (u32 i = 0; i < 4 * qwords; ++i) queue.Push(0xD0D0D0D0u); };
    tag(1, false, 0, 4); data(4);                   // PACKED: A+D setup, no EOP
    tag(3, true, 2, 0); data(3);                    // IMAGE, EOP: the first group ends here
    tag(2, true, 1, 3); data(3);                    // REGLIST 2 x 3 registers: 3 quadwords
    std::vector<u32> sent;
    queue.Release(false, [&](u32 word) { sent.push_back(word); });
    Check(sent.size() == 4 * (1 + 4 + 1 + 3), "an unmask lets the packets up to the first EOP go");
    sent.clear();
    queue.Release(false, [&](u32 word) { sent.push_back(word); });
    Check(sent.size() == 4 * (1 + 3) && queue.empty(), "the next unmask the next group (REGLIST sized by halves)");
    tag(1, false, 2, 0); data(1);
    queue.Release(false, [&](u32 word) { sent.push_back(word); });
    Check(queue.empty(), "a group without its EOP yet goes whole");
    // Borrowed words (an owner keeps them), a tag split between two runs.
    auto words = std::make_shared<std::vector<u32>>();
    auto push_tag = [&](u32 nloop, bool eop) {
        const u64 low = u64(nloop) | u64(eop) << 15 | u64(2) << 58;
        for (u32 w : {u32(low), u32(low >> 32), 0u, 0u}) words->push_back(w);
        for (u32 i = 0; i < 4 * nloop; ++i) words->push_back(0x1000u + i);
    };
    push_tag(2, true);
    push_tag(1, true);
    queue.Push(words->data(), 10, words);       // the second tag's first two words in this run
    queue.Push(words->data() + 10, 2);
    queue.Push(words->data() + 12, words->size() - 12, words);
    sent.clear();
    queue.Release(false, [&](u32 word) { sent.push_back(word); });
    const bool first = sent.size() == 12 && std::equal(sent.begin(), sent.end(), words->begin());
    sent.clear();
    queue.Release(false, [&](u32 word) { sent.push_back(word); });
    Check(first && sent.size() == 8 && std::equal(sent.begin(), sent.end(), words->begin() + 12) && queue.empty(),
          "held runs, borrowed or copied, go a group at a time with a tag split between them");
}

// Fog (PRIM.FGE): C = (F * C + (255 - F) * FOGCOL) >> 8, F from XYZF2 or the
// FOG register for XYZ2.
void GsFogsTowardsFogcol() {
    using namespace ps2host::gs;
    Gs gs;
    gs.WriteRegister(0x4C, (u64(0) << 0) | (u64(1) << 16) | (u64(PSMCT32) << 24));   // FRAME: fbp 0, 64 wide
    gs.WriteRegister(0x40, u64(63) << 16 | u64(63) << 48);                          // SCISSOR 0..63
    gs.WriteRegister(0x3D, 0x0000FFull);                                            // FOGCOL: red
    gs.WriteRegister(0x00, 6 | 1 << 5);                                             // PRIM: sprite, FGE
    gs.WriteRegister(0x01, 0x80FFFFFFull);                                          // RGBAQ: white
    gs.WriteRegister(0x04, (u64(0) << 4) | (u64(0) << 4) << 16 | u64(0x80) << 56);  // XYZF2 (0,0) F 0x80
    gs.WriteRegister(0x04, (u64(4) << 4) | (u64(4) << 4) << 16 | u64(0x80) << 56);  // XYZF2 (4,4)
    gs.Finish();
    Check(gs.memory.Read(0, 1, 1, 1, PSMCT32) == 0x807F7FFEu, "fog halfway to red: (128 * 255 + 127 * FOGCOL) >> 8");
    gs.WriteRegister(0x0A, u64(0) << 56);                                           // FOG: F 0 for XYZ2
    gs.WriteRegister(0x05, (u64(8) << 4) | (u64(0) << 4) << 16);                    // XYZ2 (8,0)
    gs.WriteRegister(0x05, (u64(12) << 4) | (u64(4) << 4) << 16);                   // XYZ2 (12,4)
    gs.Finish();
    Check(gs.memory.Read(0, 1, 9, 1, PSMCT32) == 0x800000FEu, "F 0 from the FOG register: FOGCOL (* 255 / 256)");
}

// A flat depth stays exact across a triangle: Burnout 3's loading bar is drawn at
// z 0xFFFFFF with GEQUAL over a buffer cleared to 0xFFFFFF, and float
// interpolation once lost the last bit and carved it into stripes.
void GsKeepsAFlatDepthExact() {
    using namespace ps2host::gs;
    Gs gs;
    gs.WriteRegister(0x4C, (u64(0) << 0) | (u64(1) << 16) | (u64(PSMCT32) << 24));   // FRAME: fbp 0, 64 wide
    gs.WriteRegister(0x4E, u64(8) | (u64(PSMZ24 & 0xF) << 24));                      // ZBUF: zbp 8 (blocks 256)
    gs.WriteRegister(0x40, u64(63) << 16 | u64(63) << 48);                          // SCISSOR 0..63
    for (u32 y = 0; y < 64; ++y)
        for (u32 x = 0; x < 64; ++x) gs.memory.Write(256, 1, x, y, PSMZ24, 0xFFFFFF);
    gs.WriteRegister(0x47, 1ull << 16 | 2ull << 17);                                // TEST: Z GEQUAL
    gs.WriteRegister(0x00, 3);                                                      // PRIM: triangle
    gs.WriteRegister(0x01, 0x80FFFFFFull);
    const u64 z = u64(0xFFFFFF) << 32;
    gs.WriteRegister(0x05, (u64(3) << 4) | (u64(1) << 4) << 16 | z);
    gs.WriteRegister(0x05, (u64(61) << 4) | (u64(1) << 4) << 16 | z);
    gs.WriteRegister(0x05, (u64(3) << 4) | (u64(37) << 4) << 16 | z);
    gs.Finish();
    u32 missing = 0;
    for (u32 y = 2; y < 18; ++y)
        for (u32 x = 4; x < 20; ++x)
            if (gs.memory.Read(0, 1, x, y, PSMCT32) != 0x80FFFFFFu) ++missing;
    Check(missing == 0, "a flat depth passes GEQUAL against itself everywhere");
}

// RECOMP OPTIONS' pages (recomp_options.h): the top page's groups, LANGUAGE and BUTTON MAPPING; a group opened by
// Confirm and left by Back onto its own row; a port line changed by Left / Right and reset by Default; Down wraps.
void RecompOptionsPagesNavigate() {
    namespace options = ps2host::options;
    int value = 0, resets = 0;
    options::AddPortLine({options::kLanguage, "TEST LINE", [&] { return std::to_string(value); }, {},
                          [&](int step) { value += step; }, [&] { value = 0, ++resets; }});
    // A start-only port line (God of War II's FRAME RATE): RESTART NEEDED while it differs from the pages' first open.
    static int hz = 60;
    options::PortLine rate{options::kRate, "TEST RATE", [] { return std::to_string(hz); }, {"60", "120"},
                           [](int) { hz = hz == 60 ? 120 : 60; }, [] { hz = 60; }};
    rate.restart = true;
    options::AddPortLine(rate);
    options::SetButtons(0x2000u, 0x4000u, 0x1000u);
    // LANGUAGE's one line right on the top page, no page of its own (God of War II, the maintainer 2026-11-26).
    if (options::Lines(options::kLanguage).size() == 1) {
        const auto one = options::Lines(options::kTop);
        bool group = false, line = false;
        for (const auto& l : one) {
            group = group || (l.kind == options::Kind::kGroup && l.arg == options::kLanguage);
            line = line || (l.kind == options::Kind::kPort && l.label == "TEST LINE");
        }
        Check(line && !group, "LANGUAGE's one line on the top page, no LANGUAGE page");
    }
    // A second line there: LANGUAGE a page again (ZOE: DUB, LANGUAGE).
    options::AddPortLine({options::kLanguage, "TEST LINE 2", [] { return std::string("X"); }, {}, nullptr, nullptr});
    // The repeat in real time: a clock that moves a 60-Hz frame a look (as a port calling once a frame), or `step`.
    static unsigned long long clock_ns = 0, step_ns = 16'683'334ull;
    options::SetClockForTests([] { return clock_ns += step_ns; });
    options::Open();
    const auto top = options::Lines(options::kTop);
    Check(!top.empty() && top.back().kind == options::Kind::kButtonMapping, "the top page ends with BUTTON MAPPING");
    int language = -1;
    for (int i = 0; i < int(top.size()); ++i)
        if (top[std::size_t(i)].kind == options::Kind::kGroup && top[std::size_t(i)].arg == options::kLanguage) language = i;
    Check(language >= 0, "the top page has LANGUAGE");
    for (int i = 0; i < language; ++i) {
        for (int f = 0; f < 12; ++f) options::Input(0, 0);         // the repeat's wait
        options::Input(0x40u, 0);                                   // Down
    }
    Check(options::CurrentRow() == language, "Down moves to LANGUAGE");
    for (int f = 0; f < 12; ++f) options::Input(0, 0);
    options::Input(0, 0x2000u);                                     // Confirm
    Check(options::CurrentPage() == options::kLanguage, "Confirm opens LANGUAGE");
    const auto lines = options::Lines(options::kLanguage);
    Check(!lines.empty() && lines[0].label == "TEST LINE", "a port's line first on its page");
    for (int f = 0; f < 12; ++f) options::Input(0, 0);
    options::Input(0x20u, 0);                                       // Right
    Check(value == 1, "Right steps a port's line");
    options::Input(0, 0x1000u);                                     // Default
    Check(value == 0 && resets == 1, "Default resets a port's line");
    options::Input(0, 0x4000u);                                     // Back
    Check(options::CurrentPage() == options::kTop && options::CurrentRow() == language,
          "Back goes to the top page, on the group's own row");
    // Looked at far more often than once a frame (God of War II calls the pad from its timing core): Down held for
    // 100 looks in 50 ms moves one row, not ten - and after 167 ms one more.
    {
        for (int f = 0; f < 12; ++f) options::Input(0, 0);
        const int from = options::CurrentRow();
        step_ns = 500'000ull;                                       // half a millisecond a look
        for (int f = 0; f < 100; ++f) options::Input(0x40u, 0);
        const int once = options::CurrentRow();
        for (int f = 0; f < 300; ++f) options::Input(0x40u, 0);   // 150 ms more: 200 in all
        Check(once == (from + 1) % int(top.size()) && options::CurrentRow() == (from + 2) % int(top.size()),
              "a held direction repeats in real time, however often the pad is looked at");
        step_ns = 16'683'334ull;
        for (int f = 0; f < 12; ++f) options::Input(0, 0);
        options::Input(0x10u, 0);                                   // Up, Up: back to the group's row
        for (int f = 0; f < 12; ++f) options::Input(0, 0);
        options::Input(0x10u, 0);
    }
    options::Close();
    options::SetClockForTests(nullptr);
    Check(!options::IsOpen(), "closed");
    hz = 120;                                                       // the start-only port line changed
    options::Open();
    options::Input(0, 0x4000u);                                     // Back on the top page
    Check(options::CurrentPage() == options::kRestart, "a start-only port line changed: RESTART NEEDED");
    options::Input(0, 0x4000u);
    Check(!options::IsOpen(), "Back on RESTART NEEDED closes");
    hz = 60;                                                        // back to how the pages first opened
    options::Open();
    options::Input(0, 0x4000u);
    Check(!options::IsOpen(), "the start-only port line as it began: no RESTART NEEDED");
    // A start-only value set in the game's own menu (God of War II's LANGUAGE in its OPTIONS, P1 2026-12-06).
    {
        static std::string game_language = "en";
        options::AddRestartKey("game_language", [] { return game_language; });
        Check(!options::RestartNeeded(), "a restart key as it was added: no restart needed");
        Check(!options::OpenRestartIfNeeded() && !options::IsOpen(), "nothing changed: the game's menu just closes");
        game_language = "de";
        Check(options::RestartNeeded(), "the game's LANGUAGE changed: restart needed");
        Check(options::OpenRestartIfNeeded() && options::CurrentPage() == options::kRestart &&
                  options::CurrentRow() == 1,
              "leaving the game's menu: RESTART NEEDED up, on LATER");
        options::Input(0, 0x4000u);                                 // Back (as LATER)
        Check(!options::IsOpen(), "Back closes RESTART NEEDED");
        Check(options::OpenRestartIfNeeded(), "every leave while it differs, after LATER too");
        options::Close();
        game_language = "en";
        Check(!options::RestartNeeded(), "back as the run began: no restart needed");
    }
    // Reset on the face button the game's menus leave free (the maintainer 2026-11-26).
    options::SetButtons(0x4000u, 0x1000u);
    Check(options::ResetButton() == 0x8000u, "back on Triangle (God of War II): reset on Square");
    options::SetButtons(0x2000u, 0x4000u);
    Check(options::ResetButton() == 0x1000u, "back on Cross (ZOE): reset on Triangle");
    options::SetButtons(0x4000u, 0x1000u, 0x8000u);
    Check(options::ConfirmButton() == 0x4000u && options::BackButton() == 0x1000u && options::ResetButton() == 0x8000u,
          "all three given: as given");
    options::SetButtons(0x2000u, 0x4000u, 0x1000u);
    // LANGUAGE and BUTTON MAPPING left to the game's menu (God of War II, the maintainer 2026-11-26).
    options::SetTopLines(false, false);
    bool left = true;
    for (const auto& l : options::Lines(options::kTop))
        left = left && l.kind != options::Kind::kButtonMapping &&
               !(l.kind == options::Kind::kGroup && l.arg == options::kLanguage) &&
               l.label.rfind("TEST LINE", 0) != 0;
    Check(left, "SetTopLines(false, false): no LANGUAGE, no BUTTON MAPPING on the top page");
    options::SetTopLines(true, true);
    Check(options::Lines(options::kTop).back().kind == options::Kind::kButtonMapping, "SetTopLines(true, true): as before");
    // OPTION-P (the maintainer 2026-12-10): BUTTON ICONS on its page, the group on the top page - only
    // where the port replaces the game's symbols.
    auto has_group = [](int page) {
        for (const auto& l : options::Lines(options::kTop))
            if (l.kind == options::Kind::kGroup && l.arg == page) return true;
        return false;
    };
    auto on_page = [](int page, const std::string& label) {
        for (const auto& l : options::Lines(page))
            if (l.label == label) return true;
        return false;
    };
    Check(has_group(options::kOptionP) && !has_group(options::kRender), "OPTION-P on the top page, RENDERING gone");
    Check(on_page(options::kOptionP, "SHADER COMPILE") && on_page(options::kOptionP, "TEXTURE FILTERING") &&
              !on_page(options::kRate, "CORE HINTS"),
          "OPTION-P: RENDERING's lines; CORE HINTS off PERFORMANCE");
    Check(!on_page(options::kOptionP, "BUTTON ICONS"), "no symbols replaced: no BUTTON ICONS");
    ps2host::prompts::SetSymbolColours({{0x9999FFu, 14}});
    const auto own = options::Lines(options::kOptionP);
    const bool icons = !own.empty() && own[0].label == "BUTTON ICONS" && own[0].value == "AUTO";
    Check(icons &&
              std::string(options::PageName(options::kOptionP)) == "OPTION-P",
          "symbols replaced: OPTION-P with BUTTON ICONS (AUTO)");
    ps2host::prompts::SetSymbolColours({});
}

// The guest's blank rate (GuestHz): NTSC's virtual-clock grid exactly by default and for 59.94, a port's 120 Hz
// half of it, nonsense refused (God of War II's 120 Hz mode, 2026-11-26).
void GuestBlankRateIsTheSettings() {
    using namespace ps2host;
    Check(GuestBlankNs() == 16683333u, "the guest's blank: NTSC's 16683333 ns by default");
    SetGuestHz(119.88);
    Check(GuestBlankNs() == 8341675u, "the guest's blank at 119.88 Hz: 8341675 ns");
    SetGuestHz(1000.0);
    Check(GuestBlankNs() == 8341675u, "a guest rate past 240 Hz refused");
    SetGuestHz(59.94);
    Check(GuestBlankNs() == 16683333u, "59.94 Hz: NTSC's grid exactly again");
}

// The blocks a CLUT load reads (Gs::ClutSourceBlocks): CT32 8-bit 4, CT16 8-bit 2, 4-bit 1, CSM2 8.
void ClutLoadReadsOnlyItsBlocks() {
    using ps2host::gs::Gs;
    const auto tex0 = [](u64 psm, u64 cpsm, u64 csm) { return psm << 20 | cpsm << 51 | csm << 55; };
    Check(Gs::ClutSourceBlocks(tex0(0x13, 0x00, 0)) == 4, "CLUT: PSMT8 from CT32 reads blocks 0-3");
    Check(Gs::ClutSourceBlocks(tex0(0x1B, 0x00, 0)) == 4, "CLUT: PSMT8H from CT32 reads blocks 0-3");
    Check(Gs::ClutSourceBlocks(tex0(0x13, 0x02, 0)) == 2, "CLUT: PSMT8 from CT16 reads blocks 0-1");
    Check(Gs::ClutSourceBlocks(tex0(0x14, 0x00, 0)) == 1, "CLUT: PSMT4 reads block 0");
    Check(Gs::ClutSourceBlocks(tex0(0x13, 0x00, 1)) == 8, "CLUT: CSM2 as before (8)");
}

// ClampLanes (two minimums, 2026-11-26): the sign kept, the magnitude at most the largest finite - the same bits
// as the masks it was, at every edge and for a spread of others.
void VuClampLanesKeepsTheSign() {
#if PS2RT_VU_SSE41
    std::vector<u32> values = {0u, 0x80000000u, 1u, 0x80000001u, 0x007FFFFFu, 0x807FFFFFu, 0x3F800000u,
                               0xBF800000u, 0x7F7FFFFEu, 0x7F7FFFFFu, 0x7F800000u, 0x7F800001u, 0x7FC00000u,
                               0x7FFFFFFFu, 0xFF7FFFFFu, 0xFF800000u, 0xFFC00000u, 0xFFFFFFFFu};
    u32 x = 0x12345678u;
    for (int i = 0; i < 4000; ++i) values.push_back(x = x * 1664525u + 1013904223u);
    u32 wrong = 0;
    for (std::size_t i = 0; i + 4 <= values.size(); i += 4) {
        const __m128i in = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&values[i]));
        u32 out[4];
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out), lifted::ClampLanes(in));
        for (int lane = 0; lane < 4; ++lane) {
            const u32 v = values[i + std::size_t(lane)];
            const u32 want = (v & 0x80000000u) | std::min(v & 0x7FFFFFFFu, 0x7F7FFFFFu);
            if (out[lane] != want) ++wrong;
        }
    }
    Check(wrong == 0, "ClampLanes: the sign kept, the magnitude clamped to the largest finite");
#endif
}

// The game's matrix surround out as 5.1 (surround.h): five sources encoded as a Pro Logic II encoder does (the
// centre -3 dB in both, the surrounds a quarter period back, 0.8718 / 0.4899), each decoded onto its own speaker -
// at least 10 dB above every other (2026-11-26).
void SurroundDecodesEachSourceToItsSpeaker() {
    using ps2host::surround::Decoder;
    using ps2host::surround::QuarterPair;
    const char* names[5] = {"left", "right", "centre", "left surround", "right surround"};
    const int speaker[5] = {0, 1, 2, 4, 5};
    for (int src = 0; src < 5; ++src) {
        QuarterPair pl, pr, pc, p1, p2;
        Decoder decoder;
        u32 seed = 12345u;
        double energy[6] = {};
        std::vector<float> stereo(2), six(6);
        for (int n = 0; n < 48000; ++n) {
            seed = seed * 1664525u + 1013904223u;
            const float noise = (float(seed >> 8) / 16777216.0f - 0.5f) * 0.6f;
            const float l = src == 0 ? noise : 0.0f, r = src == 1 ? noise : 0.0f, c = src == 2 ? noise : 0.0f;
            const float ls = src == 3 ? noise : 0.0f, rs = src == 4 ? noise : 0.0f;
            float il, ir, ic, q1, q2, unused;
            pl.Step(l, &il, &unused);
            pr.Step(r, &ir, &unused);
            pc.Step(c, &ic, &unused);
            p1.Step(0.8718f * ls + 0.4899f * rs, &unused, &q1);
            p2.Step(0.4899f * ls + 0.8718f * rs, &unused, &q2);
            stereo[0] = il + 0.70710678f * ic - q1;
            stereo[1] = ir + 0.70710678f * ic + q2;
            decoder.Process(stereo.data(), six.data(), 1);
            if (n > 4800)
                for (int ch = 0; ch < 6; ++ch) energy[ch] += double(six[std::size_t(ch)]) * six[std::size_t(ch)];
        }
        double worst = 0;
        for (int ch = 0; ch < 6; ++ch)
            if (ch != speaker[src]) worst = std::max(worst, energy[ch]);
        const bool ok = energy[speaker[src]] > 10.0 * worst;
        if (!ok) std::fprintf(stderr, "  surround: %s - own %.3g, worst other %.3g\n", names[src], energy[speaker[src]], worst);
        Check(ok, "surround: each source on its own speaker, 10 dB above the others");
    }
}

// AA1 (PRIM bit 7) on triangles: a sliver under a pixel wide, between two pixel centres, draws nothing
// without it and its edge pixels with it, the coverage their alpha (God of War II's button icons: square and
// ring outlines under a pixel wide, a red corner without AA1, 2026-11-26).
void GsAntialiasesTriangleEdges() {
    using namespace ps2host::gs;
    const auto draw = [](bool aa1, u32* drawn, u32* max_alpha) {
        Gs gs;
        gs.WriteRegister(0x4C, (u64(0) << 0) | (u64(1) << 16) | (u64(PSMCT32) << 24));   // FRAME: fbp 0, 64 wide
        gs.WriteRegister(0x40, u64(63) << 16 | u64(63) << 48);                          // SCISSOR 0..63
        gs.WriteRegister(0x47, 1ull << 16 | 1ull << 17);                                // TEST: Z ALWAYS
        gs.WriteRegister(0x00, 3 | (aa1 ? 1u << 7 : 0u));                               // PRIM: triangle (AA1)
        gs.WriteRegister(0x01, 0x80283CCCull);
        const auto xy = [&](u32 x16, u32 y) { gs.WriteRegister(0x05, u64(x16) | u64(y << 4) << 16); };
        xy(164, 2), xy(172, 2), xy(164, 20);        // x 10.25 .. 10.75, y 2 .. 20
        xy(172, 2), xy(172, 20), xy(164, 20);
        gs.Finish();
        *drawn = 0, *max_alpha = 0;
        for (u32 y = 0; y < 24; ++y)
            for (u32 x = 0; x < 24; ++x)
                if (const u32 p = gs.memory.Read(0, 1, x, y, PSMCT32)) {
                    ++*drawn;
                    *max_alpha = std::max(*max_alpha, p >> 24);
                }
    };
    u32 drawn = 0, alpha = 0;
    draw(false, &drawn, &alpha);
    Check(drawn == 0, "a sliver between pixel centres draws nothing without AA1");
    draw(true, &drawn, &alpha);
    Check(drawn >= 16, "AA1: a sliver's edge pixels drawn, its whole length");
    Check(alpha > 0 && alpha < 0x80, "AA1: an edge pixel's alpha its coverage (under 1.0)");
}

// Triangles fill top-left: a pixel on an edge is drawn only when the edge is a
// left or top one, so two triangles sharing an edge draw it once, and a right
// or bottom edge on a pixel leaves it alone. Burnout 3's text-entry keys are
// An IMAGE packet taken a run of words at a time (Gs::Words: its quadwords
// to the transfer together) stores what it stores a word at a time, for
// every format, 24-bit pixels across quadwords and a transfer that ends
// inside the packet included.
/* PCSX2's names for a texture pack: a 64x64 PSMT4 texture's blocks hashed as
   PCSX2 hashes them (the reference from xxhash's own XXH3 over the same
   blocks, in PCSX2's order), its CLUT's 16 entries from CSA's; and file
   names of every form read back. */
void TexturePackNamesAsPcsx2() {
    namespace texture_pack = ps2host::texture_pack;
    ps2host::gs::Memory memory;
    for (std::size_t i = 0; i < (4u << 20); ++i) memory.data()[i] = std::uint8_t((i * 7) % 251);
    std::uint32_t clut[256];
    for (std::uint32_t i = 0; i < 256; ++i) clut[i] = i * 0x01020304u + 5;
    const std::uint64_t tex0 = 0x100 | 2ull << 14 | 0x14ull << 20 | 6ull << 26 | 6ull << 30 | 3ull << 56;
    const texture_pack::Name name = texture_pack::NameOf(memory, tex0, 0, 0, clut);
    Check(name.Text() == "c7671cbbc91ae787-c31b5682050eba5e-00001994", "a 4-bit texture's PCSX2 name");
    // A pack's files by name, in a folder of their own: the forms PCSX2 reads.
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "ps2host_texture_pack_test";
    fs::remove_all(dir);
    fs::create_directories(dir / "sub");
    for (const char* file : {"c7671cbbc91ae787-c31b5682050eba5e-00005994.dds", "sub/1a2b-00001980.png",
                             "3c4d-r64x32-00001980.png", "5e6f-7a8b-r0x16-00001993.dds", "not-a-texture.png",
                             "1234-5678.txt"}) {
        std::FILE* f = std::fopen((dir / file).string().c_str(), "wb");
        if (f) std::fclose(f);
    }
    Check(texture_pack::Open(dir.string()) == 4, "a pack's files of every form, in folders too");
    bool pending = false;
    texture_pack::Find(name, &pending);
    Check(pending, "a texture the pack has (TCC's bit ignored): its file read in the background");
    // The background read done before the folder goes: a file it still had
    // open could not be removed (Windows), and remove_all threw - the tests
    // ended there, now and then.
    for (int i = 0; i < 200 && pending; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        texture_pack::Find(name, &pending);
    }
    texture_pack::Open("");
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

void GsTakesImagesInBlocks() {
    using namespace ps2host::gs;
    const u32 psms[] = {PSMCT32, PSMCT24, PSMCT16, PSMCT16S, PSMT8, PSMT4, PSMT8H, PSMT4HL, PSMT4HH,
                        PSMZ32, PSMZ24, PSMZ16, PSMZ16S};
    u32 seed = 7, wrong = 0;
    for (u32 psm : psms) {
        std::vector<u32> stream;
        auto qword = [&](u64 low, u64 high) {
            stream.insert(stream.end(), {u32(low), u32(low >> 32), u32(high), u32(high >> 32)});
        };
        const u32 w = 37, h = 9, qwords = 60;   // 60 quadwords: more than 37x9 pixels of most formats
        qword(4 | u64(1) << 60, 0xE);           // A+D, four registers
        qword(u64(0x40) << 32 | u64(2) << 48 | u64(psm) << 56, 0x50);  // BITBLTBUF: DBP 0x40, DBW 2
        qword(u64(5) << 32 | u64(3) << 48, 0x51);                      // TRXPOS: 5, 3
        qword(w | u64(h) << 32, 0x52);                                 // TRXREG
        qword(0, 0x53);                                                // TRXDIR: host to local
        qword(qwords | u64(2) << 58, 0);        // IMAGE
        for (u32 i = 0; i < 4 * qwords; ++i) stream.push_back(seed = seed * 1664525u + 1013904223u);
        auto one = std::make_unique<Gs>(), blocks = std::make_unique<Gs>();
        for (u32 word : stream) one->Word(3, word);
        for (std::size_t at = 0, step = 1; at < stream.size(); at += step, step = step * 3 % 23 + 1)
            blocks->Words(3, stream.data() + at, u32(std::min(step, stream.size() - at)));
        if (std::memcmp(one->memory.data(), blocks->memory.data(), 4u << 20) != 0 || !one->uploads() ||
            !blocks->uploads())
            ++wrong;
    }
    Check(wrong == 0, "GS image packets taken in blocks store as a word at a time");
}

// The console's clock is Japan's (UTC+9), the time zone the PC's: card times
// and sceCdReadClock as a PS2's, local time the game's sum of the two.
void ConsoleClockIsJapans() {
    const std::tm epoch = ps2platform::ConsoleTime(0);
    const int zone = ps2platform::UtcOffsetMinutes(std::time(nullptr));
    Check(epoch.tm_year == 70 && epoch.tm_mday == 1 && epoch.tm_hour == 9 && epoch.tm_min == 0 && zone >= -720 &&
              zone <= 840 && zone % 15 == 0,
          "console clock: Japan's time, the PC's zone a whole quarter hour");
}

// Every block an image transfer writes is one Touch reports (the GPU bridge's
// only word of it): PSMT8H 256x128 was told as half its blocks (God of War II's
// HUD, 2026-11-25).
void GsTouchCoversTheBlocksWritten() {
    using namespace ps2host::gs;
    const u32 psms[] = {PSMCT32, PSMCT24, PSMCT16, PSMCT16S, PSMT8, PSMT4, PSMT8H, PSMT4HL, PSMT4HH,
                        PSMZ32, PSMZ24, PSMZ16, PSMZ16S};
    u32 wrong = 0;
    for (u32 psm : psms) {
        auto gs = std::make_unique<Gs>();
        std::vector<std::pair<u32, u32>> told;
        gs->on_memory = [&](u32 begin, u32 end, bool) { told.emplace_back(begin, end); };
        const u32 bp = 0xD1C, bw = 4, w = 256, h = 128;
        // The transfer's registers through A+D, as a packet sets them; TRXDIR starts it (and tells on_memory).
        std::vector<u32> stream;
        auto qword = [&](u64 low, u64 high) {
            stream.insert(stream.end(), {u32(low), u32(low >> 32), u32(high), u32(high >> 32)});
        };
        qword(4 | u64(1) << 15 | u64(1) << 60, 0xE);                             // A+D, four registers, EOP
        qword(u64(bp) << 32 | u64(bw) << 48 | u64(psm) << 56, 0x50);             // BITBLTBUF
        qword(0, 0x51);                                                          // TRXPOS 0, 0
        qword(w | u64(h) << 32, 0x52);                                           // TRXREG
        qword(0, 0x53);                                                          // TRXDIR: host to local
        for (u32 word : stream) gs->Word(3, word);
        for (u32 y = 0; y < h; ++y)
            for (u32 x = 0; x < w; ++x) {
                u32 nibble = 0;
                const u32 block = Memory::Address(bp, bw, x, y, psm, &nibble) / 256;
                bool in = false;
                for (const auto& [b, e] : told) in = in || (block >= b && block < e);
                if (!in) {
                    ++wrong;
                    std::fprintf(stderr, "  psm %02X: block %X at (%u,%u) not reported\n", psm, block, x, y);
                    x = w;
                    y = h;
                }
            }
    }
    Check(wrong == 0, "GS Touch reports every block an image transfer writes");
}

// cells whose right edge lies on a whole pixel, translucent: drawn on both
// sides they doubled a column.
void GsFillsTopLeft() {
    using namespace ps2host::gs;
    Gs gs;
    gs.WriteRegister(0x4C, (u64(0) << 0) | (u64(1) << 16) | (u64(PSMCT32) << 24));   // FRAME: fbp 0, 64 wide
    gs.WriteRegister(0x40, u64(63) << 16 | u64(63) << 48);                          // SCISSOR 0..63
    gs.WriteRegister(0x42, 0ull | 2ull << 2 | 2ull << 4 | 1ull << 6 | 0x80ull << 32); // ALPHA: Cs * FIX 1.0 + Cd
    gs.WriteRegister(0x00, 3 | 1 << 6);                                             // PRIM: triangle, ABE
    gs.WriteRegister(0x01, 0x80101010ull);
    const auto xy = [](u32 x, u32 y) { return (u64(x) << 4) | (u64(y) << 4) << 16; };
    gs.WriteRegister(0x05, xy(2, 2));                                               // the square (2,2)-(10,10)
    gs.WriteRegister(0x05, xy(10, 2));                                              // in two halves on its diagonal
    gs.WriteRegister(0x05, xy(10, 10));
    gs.WriteRegister(0x05, xy(2, 2));
    gs.WriteRegister(0x05, xy(10, 10));
    gs.WriteRegister(0x05, xy(2, 10));
    gs.Finish();
    u32 once = 0, twice = 0, outside = 0;
    for (u32 y = 0; y < 12; ++y)
        for (u32 x = 0; x < 12; ++x) {
            const u32 rgb = gs.memory.Read(0, 1, x, y, PSMCT32) & 0xFFFFFF;
            const bool inside = x >= 2 && x < 10 && y >= 2 && y < 10;
            if (inside && rgb == 0x101010) ++once;
            if (rgb == 0x202020) ++twice;
            if (!inside && rgb != 0) ++outside;
        }
    Check(once == 64, "every pixel of the square drawn once");
    Check(twice == 0, "the shared diagonal drawn once, not by both halves");
    Check(outside == 0, "the right and bottom edges, on whole pixels, not drawn");
}

#if PS2HOST_VULKAN
// GS local memory on the GPU (--gpu): targets and depth buffers swizzled into it
// and out of it by a compute shader must land where the GS model puts them,
// byte for byte, in every format a target or depth buffer takes.
void GpuMemorySwizzlesAsTheGs() {
    using namespace ps2host::gs;
    std::string error;
    auto gpu = ps2gpu::CreateGpu(&error);
    if (!gpu) {
        std::printf("  (no Vulkan device, GPU local memory unchecked: %s)\n", error.c_str());
        return;
    }
    auto renderer = ps2gpu::CreateGsRenderer(*gpu, &error);
    Check(renderer != nullptr, "the GPU renderer starts");
    if (!renderer) return;
    const u32 w = 128, h = 64, fbw = 2;
    u32 seed = 12345;
    auto next = [&] { seed = seed * 1664525u + 1013904223u; return seed; };
    auto to16 = [](u32 c) {
        return ((c >> 3) & 31) | (((c >> 11) & 31) << 5) | (((c >> 19) & 31) << 10) | ((c >> 31) << 15);
    };
    auto from16 = [](u32 c) {
        return ((c & 31) << 3) | (((c >> 5) & 31) << 11) | (((c >> 10) & 31) << 19) | ((c & 0x8000) ? 0x80000000u : 0);
    };
    Memory reference;                               // what the GPU's copy must hold, all along
    std::vector<u8> gpu_bytes(4u << 20);
    auto same_memory = [&] {
        renderer->MemoryRead(0, 16384, gpu_bytes.data());
        return std::memcmp(gpu_bytes.data(), reference.data(), gpu_bytes.size()) == 0;
    };
    struct Format { u32 psm; bool depth; const char* name; };
    const Format formats[] = {{PSMCT32, false, "CT32"}, {PSMCT24, false, "CT24"}, {PSMCT16, false, "CT16"},
                              {PSMCT16S, false, "CT16S"}, {PSMZ32, true, "Z32"}, {PSMZ24, true, "Z24"},
                              {PSMZ16, true, "Z16"}, {PSMZ16S, true, "Z16S"}};
    u32 base = 0x40;                                // FBP, in 2048-word units; a new place each time
    for (const Format& f : formats) {
        const bool sixteen = f.psm == PSMCT16 || f.psm == PSMCT16S || f.psm == PSMZ16 || f.psm == PSMZ16S;
        // Image to memory.
        std::vector<u32> pixels(w * h);
        for (u32& p : pixels) p = f.depth ? next() & (sixteen ? 0xFFFFu : 0xFFFFFFu) : next();
        if (f.depth) {
            renderer->UploadDepth(base, w, h, pixels.data());
            Check(renderer->DepthToMemory(base, w, h, fbw, f.psm, w, h), "a depth buffer goes to GPU memory");
        } else {
            renderer->UploadTarget(base, fbw, f.psm, pixels.data(), w, h);
            Check(renderer->TargetToMemory(base, fbw, f.psm, w, h), "a target goes to GPU memory");
        }
        for (u32 y = 0; y < h; ++y)
            for (u32 x = 0; x < w; ++x) {
                const u32 c = pixels[y * w + x];
                reference.Write(base * 32, fbw, x, y, f.psm, !f.depth && sixteen ? to16(c) : c);
            }
        std::string what = std::string(f.name) + ": an image swizzled on the GPU as the GS lays it out";
        Check(same_memory(), what.c_str());
        // Memory to image: other bytes there, from the CPU.
        const u32 blocks = fbw * (sixteen ? 1 : 2) * 32;   // the 64 rows' pages
        for (u32 i = base * 32 * 256; i < (base * 32 + blocks) * 256; ++i) reference.data()[i] = u8(next() >> 24);
        renderer->MemoryWrite(base * 32, base * 32 + blocks, reference.data() + base * 32 * 256);
        std::vector<u32> back;
        u32 bw_ = 0, bh = 0;
        if (f.depth) {
            renderer->DepthFromMemory(base, w, h, fbw, f.psm);
            Check(renderer->ReadDepth(base, w, h, &back), "a depth buffer reads back");
        } else {
            renderer->TargetFromMemory(base, fbw, f.psm, w, h);
            Check(renderer->ReadTarget(base, fbw, f.psm, &back, &bw_, &bh) && bw_ == w, "a target reads back");
        }
        u32 wrong = 0;
        for (u32 y = 0; y < h && back.size() == w * h; ++y)
            for (u32 x = 0; x < w; ++x) {
                const u32 raw = reference.Read(base * 32, fbw, x, y, f.psm);
                // Depth goes through a float (Z / 2^32): exact up to 24 bits.
                const u32 want = f.depth ? (raw >= 0xFFFFFF80u ? 0xFFFFFFFFu : u32(float(raw)))
                                         : sixteen ? from16(raw) : raw;
                if (back[y * w + x] != want) ++wrong;
            }
        what = std::string(f.name) + ": memory unswizzled on the GPU as the GS reads it";
        Check(back.size() == w * h && wrong == 0, what.c_str());
        base += 8;
    }
}

// A target drawn at 2x-4x taken to memory and back (swizzle.comp, its
// specialised pipelines): GS memory and every pixel as the scalar GS has them.
void GpuScaledColourTransfersAsTheGs() {
    using namespace ps2host::gs;
    std::string error;
    auto gpu = ps2gpu::CreateGpu(&error);
    if (!gpu) return;
    auto renderer = ps2gpu::CreateGsRenderer(*gpu, &error);
    Check(renderer != nullptr, "scaled transfer renderer starts");
    if (!renderer) return;
    Memory reference;
    renderer->MemoryWrite(0, 16384, reference.data());
    const u32 w = 384, h = 64, fbw = 6;
    u32 base = 0x20, seed = 52413;
    auto next = [&] { return seed = seed * 1664525u + 1013904223u; };
    // Whole factors (their own pipelines), quarter steps, and a wide picture's columns (1.75 x 4/3 by 1.75).
    const ps2gpu::GsScale scales[] = {{2048, 2048}, {3072, 3072}, {4096, 4096}, {1280, 1280},
                                      {1792, 1792}, {2304, 2304}, {2389, 1792}};
    for (const ps2gpu::GsScale scale : scales) {
        renderer->SetScale(scale);
        for (u32 psm : {PSMCT32, PSMCT24, PSMCT16, PSMCT16S}) {
            const bool sixteen = psm == PSMCT16 || psm == PSMCT16S;
            renderer->TargetFromMemory(base, fbw, psm, w, h);
            ps2gpu::GsDrawState state;
            state.fbp = base; state.fbw = fbw; state.psm = psm;
            state.width = w; state.height = h;
            state.scissor_x1 = w - 1; state.scissor_y1 = h - 1;
            const ps2gpu::GsVertex vertices[] = {
                {0, 0, 0, 16, 32, 64, 128, 0, 0, 1},
                {float(w), 0, 0, 16, 32, 64, 128, 0, 0, 1},
                {0, float(h), 0, 16, 32, 64, 128, 0, 0, 1},
                {float(w), 0, 0, 16, 32, 64, 128, 0, 0, 1},
                {float(w), float(h), 0, 16, 32, 64, 128, 0, 0, 1},
                {0, float(h), 0, 16, 32, 64, 128, 0, 0, 1}};
            renderer->DrawTriangles(state, vertices, 6);
            Check(renderer->TargetToMemory(base, fbw, psm, w, h), "scaled target swizzles to memory");
            for (u32 y = 0; y < h; ++y)
                for (u32 x = 0; x < w; ++x) {
                    u32 c = 0x80402010u;
                    if (sixteen) c = ((c >> 3) & 31) | (((c >> 11) & 31) << 5) |
                        (((c >> 19) & 31) << 10) | ((c >> 31) << 15);
                    reference.Write(base * 32, fbw, x, y, psm, c);
                }
            std::vector<u8> bytes(4u << 20);
            renderer->MemoryRead(0, 16384, bytes.data());
            {
                const bool same = std::memcmp(bytes.data(), reference.data(), bytes.size()) == 0;
                if (!same) {
                    std::size_t first = 0, count = 0;
                    for (std::size_t i = 0; i < bytes.size(); ++i)
                        if (bytes[i] != reference.data()[i]) { if (!count) first = i; ++count; }
                    std::fprintf(stderr, "  scale %u x %u psm %02X: %zu bytes differ, first at %zX\n",
                                 unsigned(scale.x), unsigned(scale.y), unsigned(psm), count, first);
                }
                Check(same, "scaled (whole, quarter-step and wide) color transfer matches scalar GS memory");
            }
            const u32 begin = base * 32, end = begin + fbw * (sixteen ? 1 : 2) * 32;
            for (u32 i = begin * 256; i < end * 256; ++i) reference.data()[i] = u8(next() >> 24);
            renderer->MemoryWrite(begin, end, reference.data() + begin * 256);
            renderer->TargetFromMemory(base, fbw, psm, w, h);
            std::vector<u32> back;
            u32 width = 0, height = 0;
            Check(renderer->ReadTarget(base, fbw, psm, &back, &width, &height) && width == w && height == h,
                  "scaled reloaded image reads at native dimensions");
            u32 wrong = 0;
            if (back.size() == w * h)
                for (u32 y = 0; y < h; ++y)
                    for (u32 x = 0; x < w; ++x) {
                        const u32 raw = reference.Read(begin, fbw, x, y, psm);
                        const u32 want = sixteen ? ((raw & 31) << 3) | (((raw >> 5) & 31) << 11) |
                            (((raw >> 10) & 31) << 19) | ((raw & 0x8000) ? 0x80000000u : 0) : raw;
                        if (back[y * w + x] != want) ++wrong;
                    }
            Check(back.size() == w * h && wrong == 0, "scaled reload preserves every native color pixel");
            base += 16;
        }
    }
}

// RENDER RESOLUTION (gpu_bridge.cpp; porting guide 4): display sizes per shape, NATIVE first; the ends stop; each
// shape its own choice (render_size_4:3, _16:9, ...). Settings in memory only (no settings file in a test).
void RenderResolutionStepsAsTheXboxPorts() {
    using ps2host::Setting;
    using ps2host::SetSetting;
    // The shown picture's size as the earlier tests left DISPLAY (640 x 448 where it says less than 64 pixels).
    u32 w = 0, h = 0;
    ps2host::gs::TheGs().ShownSize(&w, &h);
    if (w < 64 || h < 64) {
        w = 640;
        h = 448;
    }
    SetSetting("aspect", "4:3");
    SetSetting("render_size_4:3", "native");
    Check(ps2host::RenderResolutionText() == "NATIVE " + std::to_string(w) + "X" + std::to_string(h),
          "RENDER RESOLUTION starts at NATIVE, the game's own size");
    Check(!ps2host::StepRenderScale(-1), "RENDER RESOLUTION stops at NATIVE");
    Check(ps2host::StepRenderScale(+1) && Setting("render_size_4:3") == "960x720" &&
              ps2host::RenderResolutionText() == "960X720",
          "RENDER RESOLUTION 4:3 steps to 960X720");
    Check(ps2host::StepRenderScale(+1) && ps2host::StepRenderScale(+1) && ps2host::StepRenderScale(+1) &&
              ps2host::RenderResolutionText() == "2880X2160" && !ps2host::StepRenderScale(+1),
          "RENDER RESOLUTION 4:3 ends at 2880X2160");
    // 16:9 only for a game with its own wide picture (SetWidescreen; porting guide 4: never stretched).
    ps2host::SetWidescreen([] { return true; });
    SetSetting("aspect", "16:9");
    SetSetting("render_size_16:9", "native");
    Check(ps2host::StepRenderScale(+1) && ps2host::RenderResolutionText() == "1280X720",
          "RENDER RESOLUTION 16:9 steps to 1280X720");
    Check(Setting("render_size_4:3") == "2880x2160", "RENDER RESOLUTION's 16:9 choice kept apart from 4:3's");
    SetSetting("aspect", "21:9");
    SetSetting("render_size_21:9", "native");
    Check(ps2host::StepRenderScale(+1) && ps2host::RenderResolutionText() == "2560X1080",
          "RENDER RESOLUTION 21:9 (64:27 without a screen) steps to 2560X1080");
    SetSetting("aspect", "4:3");
    SetSetting("render_size_4:3", "native");
    ps2host::SetWidescreen(nullptr);
    SetSetting("aspect", "16:9");
    Check(ps2host::PictureAspect() == 4.0f / 3.0f, "ASPECT RATIO: a game without a wide picture stays 4:3");
    SetSetting("aspect", "4:3");
}

// Textures decoded on the GPU from its copy of local memory (--gpu, when the
// GPU holds their blocks) must come out texel for texel as the GS model
// decodes them: every format, CLUTs (CSA for 4-bit ones), TEXA, region modes.
void GpuDecodesTexturesAsTheGs() {
    using namespace ps2host::gs;
    std::string error;
    auto gpu = ps2gpu::CreateGpu(&error);
    if (!gpu) return;                               // reported by GpuMemorySwizzlesAsTheGs
    auto renderer = ps2gpu::CreateGsRenderer(*gpu, &error);
    if (!renderer) return;
    Gs gs;
    gs.rasterize = false;
    u32 seed = 777;
    for (u32 i = 0; i < (4u << 20); ++i) {
        seed = seed * 1664525u + 1013904223u;
        gs.memory.data()[i] = u8(seed >> 24);
    }
    renderer->MemoryWrite(0, 16384, gs.memory.data());
    std::vector<u32> decoded;
    gs.on_draw = [&](const Gs::DrawCall&) {
        u32 w = 0, h = 0;
        gs.DecodeTexture(&decoded, &w, &h);
    };
    struct Case { u32 psm, cpsm, csa; u64 clamp; const char* name; };
    const u64 region_clamp = 2 | 2 << 2 | u64(5) << 4 | u64(40) << 14 | u64(3) << 24 | u64(20) << 34;
    const u64 region_repeat = 3 | 3 << 2 | u64(15) << 4 | u64(32) << 14 | u64(7) << 24 | u64(8) << 34;
    const Case cases[] = {
        {PSMCT32, 0, 0, 0, "CT32"}, {PSMCT24, 0, 0, 0, "CT24"}, {PSMCT16, 0, 0, 0, "CT16"},
        {PSMCT16S, 0, 0, region_clamp, "CT16S, region clamp"}, {PSMT8, 0, 0, 0, "T8, CT32 CLUT"},
        {PSMT8, PSMCT16, 0, region_repeat, "T8, CT16 CLUT, region repeat"}, {PSMT4, 0, 3, 0, "T4, CSA 3"},
        {PSMT8H, 0, 0, 0, "T8H"}, {PSMT4HL, 0, 5, 0, "T4HL"}, {PSMT4HH, 0, 1, 0, "T4HH"},
        {PSMZ32, 0, 0, 0, "Z32"}, {PSMZ24, 0, 0, 0, "Z24"}, {PSMZ16, 0, 0, 0, "Z16"}, {PSMZ16S, 0, 0, 0, "Z16S"}};
    u64 key = 1;
    for (const Case& k : cases) {
        const u32 tbp = 0x480, tbw = 2, lw = 6, lh = 6;             // 64 x 64
        const u64 texa = 0x40 | 1ull << 15 | 0x90ull << 32;           // TA0 0x40, AEM, TA1 0x90
        const u64 tex0 = u64(tbp) | u64(tbw) << 14 | u64(k.psm) << 20 | u64(lw) << 26 | u64(lh) << 30 |
                         u64(0x2400) << 37 | u64(k.cpsm) << 51 | u64(k.csa) << 56 | 1ull << 61;   // CLD 1
        gs.WriteRegister(0x3B, texa);
        gs.WriteRegister(0x08, k.clamp);
        gs.WriteRegister(0x06, tex0);
        gs.WriteRegister(0x00, 6 | 1 << 4);                           // a textured sprite
        gs.WriteRegister(0x05, 0);
        gs.WriteRegister(0x05, (u64(16) << 4) | (u64(16) << 4) << 16);
        ps2gpu::GsTextureDecode d;
        d.tbp = tbp;
        d.tbw = tbw;
        d.psm = k.psm;
        d.tw = 1u << lw;
        d.th = 1u << lh;
        d.wms = u32(k.clamp & 3);
        d.wmt = u32(k.clamp >> 2 & 3);
        d.minu = u32(k.clamp >> 4 & 1023);
        d.maxu = u32(k.clamp >> 14 & 1023);
        d.minv = u32(k.clamp >> 24 & 1023);
        d.maxv = u32(k.clamp >> 34 & 1023);
        d.texa_lo = u32(texa & 0x80FF);
        d.ta1 = u32(texa >> 32 & 0xFF);
        d.csa = k.csa;
        d.clut = gs.Clut().data();
        renderer->TextureFromMemory(key, d);
        std::vector<u32> back;
        u32 w = 0, h = 0;
        const bool read = renderer->ReadTexture(key, &back, &w, &h);
        u32 wrong = 0;
        for (std::size_t i = 0; i < back.size() && i < decoded.size(); ++i) wrong += back[i] != decoded[i];
        const std::string what = std::string(k.name) + ": decoded on the GPU as the GS model decodes it";
        Check(read && back.size() == decoded.size() && decoded.size() == 64 * 64 && wrong == 0, what.c_str());
        ++key;
        if (k.psm != PSMT8 && k.psm != PSMT4 && k.psm != PSMT8H && k.psm != PSMT4HL && k.psm != PSMT4HH) continue;
        // The same through a CLUT the GPU loads from its own copy of memory
        // (--gpu, a CLUT drawn on the GPU): its other rows garbage first, so
        // a texture reading any row the load did not set fails.
        std::vector<u32> garbage(256);
        for (u32 i = 0; i < 256; ++i) garbage[i] = i * 0x9E3779B9u;
        const bool eight = k.psm == PSMT8 || k.psm == PSMT8H;
        renderer->ClutRows(garbage.data(), 0xFFFF);
        if (!eight) renderer->ClutRows(gs.Clut().data(), ~(1u << (k.csa % 16)));
        ps2gpu::GsClutLoad load;
        load.cbp = 0x2400;
        load.cpsm = k.cpsm;
        load.csa = k.csa;
        load.eight = eight;
        load.texa_lo = d.texa_lo;
        load.ta1 = d.ta1;
        renderer->ClutFromMemory(load);
        d.clut = nullptr;
        renderer->TextureFromMemory(key, d);
        back.clear();
        const bool again = renderer->ReadTexture(key, &back, &w, &h);
        wrong = 0;
        for (std::size_t i = 0; i < back.size() && i < decoded.size(); ++i) wrong += back[i] != decoded[i];
        const std::string loaded = std::string(k.name) + ": through a CLUT loaded on the GPU";
        Check(again && back.size() == decoded.size() && wrong == 0, loaded.c_str());
        ++key;
    }
}
#endif

// VIF1 into a VU: a microprogram loaded with MPG and run with MSCAL, UNPACK's
// formats, mask and skipping writes, and XGKICK.
void VifRunsMicroprogramsOnAVu() {
    ps2host::Vu vu(1);
    ps2host::VifStream vif;
    vif.vu = &vu;
    vif.double_buffered = true;
    std::vector<std::uint64_t> kicked;
    vu.on_kick = [&](std::uint64_t low, std::uint64_t) { kicked.push_back(low); };
    auto f = [](float x) { std::uint32_t u; std::memcpy(&u, &x, 4); return u; };
    const std::uint32_t kNopU = 0x000002FF, kNopL = 0x8000033C, kEnd = 0x40000000;
    const std::uint32_t program[] = {
        // 0: lq.xyzw vf1, 0(vi0)              1: add.xyzw vf2, vf1, vf1
        0x01E10000, kNopU, kNopL, 0x01E108A8,
        // 2: sq.xyzw vf2, 1(vi0) [E]          3: (the pair after the end)
        0x03E01001, kNopU | kEnd, kNopL, kNopU,
        // 4: iaddiu vi1, vi0, 2               5: xgkick vi1 [E]          6: -
        0x10010002, kNopU, 0x80000EFC, kNopU | kEnd, kNopL, kNopU};
    vif.Word(0x4A000000u | (7u << 16));                     // MPG 7 pairs at 0
    for (std::uint32_t w : program) vif.Word(w);
    vif.Word(0x01000101u);                                  // STCYCL CL 1 WL 1
    vif.Word(0x6C010000u);                                  // UNPACK V4-32, 1 at 0
    for (float x : {1.0f, 2.0f, 3.0f, 4.0f}) vif.Word(f(x));
    vif.Word(0x14000000u);                                  // MSCAL 0
    const std::uint32_t* q = vu.Quad(1);
    Check(q[0] == f(2) && q[1] == f(4) && q[2] == f(6) && q[3] == f(8), "VU: lq, add, sq");
    Check(vu.resume == 4 * 8, "VU: a program ends after the pair following its E bit");
    {
        // A jump in the E-bit pair is taken: the program ends at its target, where MSCNT continues
        // (ZOE's VU1 dispatcher: "jr vi15" with E resumes at the renderer).
        ps2host::Vu vj(1);
        ps2host::VifStream vjf;
        vjf.vu = &vj;
        const std::uint32_t jump[] = {
            // 0: iaddiu vi1, vi0, 5     1: jr vi1 [E]     2: (delay slot)     3..5: -
            0x10010005, kNopU, 0x48000800, kNopU | kEnd, kNopL, kNopU,
            kNopL, kNopU, kNopL, kNopU, kNopL, kNopU};
        vjf.Word(0x4A000000u | (6u << 16));                 // MPG 6 pairs at 0
        for (std::uint32_t w : jump) vjf.Word(w);
        vjf.Word(0x14000000u);                              // MSCAL 0
        Check(vj.resume == 5 * 8, "VU: a jump in the E-bit pair sets where MSCNT continues");
    }

    // V3-16 masked: w from the row register.
    vif.Word(0x20000000u);                                  // STMASK
    vif.Word(0x40u);                                        // cycle 0, w: row
    vif.Word(0x30000000u);                                  // STROW
    for (std::uint32_t w : {0u, 0u, 0u, f(1)}) vif.Word(w);
    vif.Word(0x79010003u);                                  // UNPACK V3-16 masked, 1 at 3
    vif.Word(0x0002FFFFu);
    vif.Word(0x00000003u);
    q = vu.Quad(3);
    Check(q[0] == 0xFFFFFFFFu && q[1] == 2 && q[2] == 3 && q[3] == f(1), "UNPACK V3-16, sign-extended, masked");

    // CL 2, WL 1: every other quadword.
    vif.Word(0x01000102u);                                  // STCYCL CL 2 WL 1
    vif.Word(0x6002000Au);                                  // UNPACK S-32, 2 at 10
    vif.Word(5);
    vif.Word(6);
    Check(vu.Quad(10)[3] == 5 && vu.Quad(11)[0] == 0 && vu.Quad(12)[1] == 6, "UNPACK skipping writes");

    // A GIF packet at quadword 2: one A+D register write, then EOP.
    std::uint32_t* tag = vu.Quad(2);
    tag[0] = 1u | 1u << 15;                                 // NLOOP 1, EOP
    tag[1] = 1u << 28;                                      // FLG PACKED, NREG 1
    tag[2] = 0xE;                                           // A+D
    tag[3] = 0;
    vif.Word(0x01000101u);
    vif.Word(0x14000004u);                                  // MSCAL 4 (byte 32)
    Check(kicked.size() == 2 && (kicked[0] & 0x7FFF) == 1, "XGKICK sends the tag and its data");
}

// The VU's visible timing: the flags reach FMAND four cycles after the FMAC
// operation, Q seven after DIV (WAITQ waits for it), and an upper beside a LOI
// reads the I from before - as Burnout 3's microcode depends on.
// The FMAC's four lanes at once (single precision, SSE) give what the
// arithmetic model gives a lane at a time in double: every operation, operand
// form, dest mask and destination, on bit patterns rich in zeros, denormals,
// infinities, NaNs and values near overflow and underflow.
void VuLanesAreTheModel() {
    auto context = std::make_unique<lifted::Context>(), scalar = std::make_unique<lifted::Context>();
    u32 seed = 2024, wrong = 0, runs = 0;
    auto next = [&] { return seed = seed * 1664525u + 1013904223u; };
    auto value = [&]() -> u32 {
        const u32 r = next(), sign = r & 0x80000000u;
        switch ((r >> 8) % 8) {
            case 0: return sign;                                            // zero
            case 1: return sign | (r & 0x007FFFFFu);                        // denormal
            case 2: return sign | 0x7F800000u | ((r >> 4) & 1);             // infinity, NaN
            case 3: return sign | 0x7F000000u | (next() & 0x007FFFFFu);     // near the top
            case 4: return sign | 0x00800000u | (next() & 0x00FFFFFFu);     // near the bottom
            case 5: return sign | 0x3F800000u | (next() & 0x007FFFFFu);     // about one
            default: return next();
        }
    };
    for (int i = 0; i < 200000; ++i) {
        for (auto& v : context->vf) for (u32& lane : v) lane = value();
        for (u32& lane : context->vacc) lane = value();
        context->vc[20 + 1] = value();                                       // I
        context->vc[20 + 2] = value();                                       // Q
        lifted::FmacOp f;
        f.op = int(next() % 7);
        f.operand = int(next() % 7);
        f.to_acc = (next() & 3) == 0;
        f.fd = next() % 32;
        f.fs = next() % 32;
        f.ft = next() % 32;
        f.dest = next() % 16;
        *scalar = *context;
        lifted::RunFmac(*context, f);
        lifted::RunFmacScalar(*scalar, f);
        ++runs;
        if (std::memcmp(context->vf, scalar->vf, sizeof context->vf) != 0 ||
            std::memcmp(context->vacc, scalar->vacc, sizeof context->vacc) != 0)
            ++wrong;
    }
    char what[96];
    std::snprintf(what, sizeof what, "VU FMAC lanes at once match the model (%u of %u differ)", wrong, runs);
    Check(wrong == 0, what);
}

#if PS2RT_VU_SSE
// A chain of macro FMACs (MacroChain: an operand an op before it wrote taken as clean, chain::KnownAt) gives what
// the same ops one at a time (Cop2) give - registers, ACC, MAC and STATUS - on operands rich in denormals,
// infinities and NaNs: God of War II's chains, ACC through MULA / MADDA, MAX's result (not known clean), a field
// written alone then read whole and as a broadcast.
template <u64... Ops>
u32 ChainDiffers(u32& seed) {
    auto context = std::make_unique<lifted::Context>(), single = std::make_unique<lifted::Context>();
    auto next = [&] { return seed = seed * 1664525u + 1013904223u; };
    auto value = [&]() -> u32 {
        const u32 r = next(), sign = r & 0x80000000u;
        switch ((r >> 8) % 6) {
            case 0: return sign | (r & 0x007FFFFFu);                        // denormal
            case 1: return sign | 0x7F800000u | ((r >> 4) & 1);             // infinity, NaN
            case 2: return sign | 0x7F000000u | (next() & 0x007FFFFFu);     // near the top
            case 3: return sign | 0x3F800000u | (next() & 0x007FFFFFu);     // about one
            default: return next();
        }
    };
    u32 wrong = 0;
    for (int i = 0; i < 20000; ++i) {
        for (auto& v : context->vf) for (u32& lane : v) lane = value();
        for (u32 lane = 0; lane < 4; ++lane) context->vf[0][lane] = lane == 3 ? 0x3F800000u : 0;
        for (u32& lane : context->vacc) lane = value();
        context->vc[16] = next() & 0xFFFu;
        context->vc[17] = next() & 0xFFu;
        *single = *context;
        lifted::MacroChain<Ops...>(*context);
        for (u64 op : {Ops...}) (op >> 32) & 1 ? lifted::Cop2NoFlags(*single, u32(op)) : lifted::Cop2(*single, u32(op));
        if (std::memcmp(context->vf, single->vf, sizeof context->vf) != 0 ||
            std::memcmp(context->vacc, single->vacc, sizeof context->vacc) != 0 ||
            context->vc[16] != single->vc[16] || context->vc[17] != single->vc[17])
            ++wrong;
    }
    return wrong;
}

void MacroChainIsItsOpsOneAtATime() {
    u32 seed = 1210, wrong = 0;
    wrong += ChainDiffers<0x14BE11058ull, 0x4BE308A8ull>(seed);    // vmulx.xyzw; vadd.xyzw
    wrong += ChainDiffers<0x14A21086Cull, 0x14BE1106Cull, 0x14BE108EAull, 0x14B031881ull, 0x14B031082ull>(seed);
    wrong += ChainDiffers<0x14BE129BCull, 0x14BE120BDull, 0x14BE118BEull, 0x4BE1104Bull>(seed);    // MULA, MADDA ...
    wrong += ChainDiffers<0x14BE20858ull, 0x14BE1212Cull, 0x14BEA2128ull, 0x14BE9286Cull, 0x14BE918ACull,
                          0x4BE921ACull>(seed);
    wrong += ChainDiffers<0x4BE208EBull, 0x4BE31928ull>(seed);      // vmax.xyzw vf3, vf1, vf2; vadd.xyzw vf4, vf3, vf3
    wrong += ChainDiffers<0x4B012968ull, 0x4BE529AAull, 0x4A8531C0ull>(seed);   // vadd.x vf5; vmul vf6, vf5, vf5; vaddx.y
    char what[96];
    std::snprintf(what, sizeof what, "a macro FMAC chain is its ops one at a time (%u of 120000 differ)", wrong);
    Check(wrong == 0, what);
}
#endif

// The VU adder drops an operand 25 or more exponents below the other (ps2autotests vu/games/triace: ADDi of
// 0xB3E2A618 and 53.1 is 53.1, 0x42546666 - round toward zero of the exact sum gave 0x42546665), the scalar model
// and the lanes alike, in a VU run's rounding; an operand 24 exponents below still counts.
void VuAdderDropsAFarSmallerOperand() {
#if PS2RT_VU_SSE
    const unsigned saved = _mm_getcsr();
    _mm_setcsr((saved & ~0x6000u) | 0x6000u | 0x8000u | 0x0040u);
    auto lanes = [](u32 a, u32 b, int op) {
        const __m128i x = _mm_set1_epi32(int(a)), y = _mm_set1_epi32(int(b)), zero = _mm_setzero_si128();
        const __m128i r = op == lifted::kAdd ? lifted::LanesSse<lifted::kAdd>(x, y, zero)
                                             : lifted::LanesSse<lifted::kSub>(x, y, zero);
        return u32(_mm_cvtsi128_si32(r));
    };
    const u32 add = lifted::Binary(lifted::kAdd, 0xB3E2A618u, 0x42546666u, 0);
    const u32 sub = lifted::Binary(lifted::kSub, 0x42546666u, 0x33E2A618u, 0);
    const u32 near = lifted::Binary(lifted::kSub, 0x3F800000u, 0x33800000u, 0);    // 1 - 2^-24: 24 below, counts
    const bool ok = add == 0x42546666u && lanes(0xB3E2A618u, 0x42546666u, lifted::kAdd) == 0x42546666u &&
                    sub == 0x42546666u && lanes(0x42546666u, 0x33E2A618u, lifted::kSub) == 0x42546666u &&
                    near == 0x3F7FFFFFu && lanes(0x3F800000u, 0x33800000u, lifted::kSub) == 0x3F7FFFFFu;
    _mm_setcsr(saved);
    char what[128];
    std::snprintf(what, sizeof what, "VU adder drops a far smaller operand (add %08X, sub %08X, 24 below %08X)",
                  unsigned(add), unsigned(sub), unsigned(near));
    Check(ok, what);
#endif
}

// libmc2's handlers over a directory (mc2.h): a save made and read back, the
// listing the game's "open" reads sizes from, the answers it maps to errors.
// Keyboard & mouse prompts (prompts.h): the built-in icons decode, keys and mouse buttons have theirs - or,
// while no icon set is chosen, none at all and nothing fails.
void PromptIcons() {
    namespace prompts = ps2host::prompts;
    {
        // A texture's cells painted over (texture_pack::SetCells: God of War II's symbols in its shell atlas).
        namespace pack = ps2host::texture_pack;
        pack::Name name;
        name.texture = 0x1234ABCDull;
        name.bits = 0x2A0;
        pack::Cell cell;
        cell.x = 1, cell.y = 1, cell.w = 2, cell.h = 1;
        cell.rgba = {0x80FF0000u, 0x8000FF00u};
        std::vector<pack::Cell> got;
        Check(pack::SetCells(name.Text(), {cell}) && pack::CellsFor(name, &got) && got.size() == 1,
              "texture pack: cells kept by name");
        std::vector<u32> texels(4 * 2, 0x80FFFFFFu);
        pack::PaintCells(got, &texels, 4, 2);
        Check(texels[5] == 0x80FF0000u && texels[6] == 0x8000FF00u && texels[4] == 0x80FFFFFFu &&
                  texels[1] == 0x80FFFFFFu,
              "texture pack: cells painted into their rectangle alone");
        Check(pack::SetCells(name.Text(), {}) && !pack::CellsFor(name, &got), "texture pack: cells cleared");
        // Read back (P1 2026-12-11): an override's whole class, unless pinned to its TBPs.
        pack::Name mapped;
        mapped.texture = 0x5678ull;
        mapped.bits = 0x1994;                                   // T4 (0x14), 64x64
        Check(pack::SetOverride(mapped.Text(), pack::MakeImage({0xFFFFFFFFu}, 1, 1)) && pack::ReadBack(0x1994, 0x100) &&
                  !pack::ReadBack(0x1993, 0x3D0),
              "texture pack: an override's class read back anywhere");
        Check(pack::ReadBackOnlyAt(mapped.Text(), {0x3D0}) && pack::ReadBack(0x1994, 0x3D0) &&
                  !pack::ReadBack(0x1994, 0x100) && !pack::ReadBack(0x1994, 0x3E0),
              "texture pack: a pinned override read back only at its TBP");
        pack::ReadBackOnlyAt(mapped.Text(), {});
        pack::ClearOverrides();
        Check(!pack::ReadBack(0x1994, 0x3D0), "texture pack: no override, no read-back");
        // A tint (P1 2026-12-11: God of War II's Circle ring): kept by name, its class wanted, pinned as an override.
        pack::Name ring;
        ring.texture = 0x17988ull;
        ring.bits = 0x1993;                                     // T8 (0x13), 64x64
        u32 reference = 0;
        Check(pack::SetTint(ring.Text(), 0x808080, 0xED) && pack::TintFor(ring, &reference) == 0x808080 &&
                  reference == 0xED && pack::Wanted(0x1993) && pack::ReadBack(0x1993, 0x3A40),
              "texture pack: a tint kept by name, its class wanted");
        Check(pack::ReadBackOnlyAt(ring.Text(), {0x3A40}) && pack::ReadBack(0x1993, 0x3A40) &&
                  !pack::ReadBack(0x1993, 0x100),
              "texture pack: a pinned tint read back only at its TBP");
        pack::ReadBackOnlyAt(ring.Text(), {});
        Check(pack::SetTint(ring.Text(), -1) && pack::TintFor(ring, &reference) == -1 && !pack::Wanted(0x1993),
              "texture pack: a tint cleared");
    }
    const prompts::Icon* k = prompts::IconOfSource(0x25);              // K
    if (!k) {
        Check(!prompts::IconOfSource(ps2host::bind::kMouseSource + 1) && !prompts::IconFor(13),
              "prompts: no icon set, no icons");
        return;
    }
    Check(k->name == "keyboard_k" && k->width && k->height && k->rgba.size() == std::size_t(k->width) * k->height,
          "prompts: K's icon");
    const prompts::Icon* up = prompts::IconOfSource(0xE048);
    Check(up && up->name == "keyboard_arrow_up", "prompts: an extended key's icon");
    const prompts::Icon* left = prompts::IconOfSource(ps2host::bind::kMouseSource + 1);
    Check(left && left->name == "mouse_left", "prompts: the left mouse button's icon");
    // The side buttons: Option P's own two (mouse4 back: the lower marked, mouse5 forward: the upper).
    const prompts::Icon* back = prompts::IconOfSource(ps2host::bind::kMouseSource + 4);
    const prompts::Icon* forward = prompts::IconOfSource(ps2host::bind::kMouseSource + 5);
    Check(back && back->name == "mouse_side_back" && forward && forward->name == "mouse_side_forward" &&
              back->rgba != forward->rgba,
          "prompts: the side buttons' own icons");
    bool all = true;
    for (u16 code = 0x01; code <= 0x58; ++code)
        if (const prompts::Icon* icon = prompts::IconOfSource(code)) all = all && !icon->rgba.empty();
    Check(all && !prompts::IconOfSource(0x7F), "prompts: every mapped key decodes, an unknown one has none");
    // A template forced (PS2HOST_PROMPT_ICONS, "auf ansage"): each controller family's icon for Cross (14).
    auto forced = [](const char* value) {
#ifdef _WIN32
        _putenv_s("PS2HOST_PROMPT_ICONS", value);
#else
        setenv("PS2HOST_PROMPT_ICONS", value, 1);
#endif
        prompts::Update();
        return prompts::IconFor(14);
    };
    const prompts::Icon *xbox = forced("xbox"), *steam = forced("steam"), *nintendo = forced("switch2");
    const prompts::Icon* game = forced("playstation");
    Check(xbox && steam && nintendo && xbox->name == "cross" && xbox->rgba != nintendo->rgba && !game &&
              prompts::CurrentTemplate() == prompts::Template::kGame,
          "prompts: the forced templates' icons, the PlayStation's the game's own");
    // TintTexture's colour: the icon's own (not its dark fill), none in the game's template.
    {
        const std::int32_t in_game = prompts::TintOf(13);
        forced("switch2");
        const std::int32_t in_switch = prompts::TintOf(13);
        const std::int32_t behind = prompts::TintOf(13, prompts::TintSource::kBackground);
        Check(behind >= 0 && std::max({behind >> 16 & 0xFF, behind >> 8 & 0xFF, behind & 0xFF}) < 0x60,
              "prompts: a tint from the icon's background is its dark fill");
        std::printf("  (background tint for Circle: switch2 %06X)\n", unsigned(behind));
        // TintColour: an untextured colour takes the tint while the template has the icon, none in the game's.
        prompts::TintColour(0xC9530B, 13, prompts::TintSource::kBackground);
        prompts::Update();
        Check(prompts::ColourTintOf(0xC9, 0x53, 0x0B) == behind && prompts::ColourTintOf(0xC9, 0x53, 0x0C) == -1 &&
                  prompts::SymbolsWanted(),
              "prompts: a tinted colour in a controller's template");
        forced("playstation");
        Check(prompts::ColourTintOf(0xC9, 0x53, 0x0B) == -1, "prompts: no tinted colour in the game's template");
        prompts::TintColour(0xC9530B, -1);
        forced("switch2");
        Check(prompts::ColourTintOf(0xC9, 0x53, 0x0B) == -1, "prompts: a tinted colour cleared");
        forced("xbox");
        const std::int32_t in_xbox = prompts::TintOf(13);
        forced("playstation");
        const auto bright = [](std::int32_t c) {
            return std::max({c >> 16 & 0xFF, c >> 8 & 0xFF, c & 0xFF}) >= 0x60;
        };
        std::printf("  (tint for Circle: switch2 %06X, xbox %06X)\n", unsigned(in_switch), unsigned(in_xbox));
        Check(in_game == -1 && in_switch >= 0 && in_xbox >= 0 && bright(in_switch) && bright(in_xbox),
              "prompts: a tint's colour from the template's icon, none in the game's");
    }
    // A Steam grip bound (bind::PadExtraSource): it presses its input, it reads back from its text, and the Steam
    // template has its icon (the Xbox one none).
    {
        namespace bind = ps2host::bind;
        bind::Map grip;
        bind::Parse(bind::Kind::kPad, "cross: l4", bind::Map{}, &grip);
        u16 held = 0;
        u8 pressure[16] = {};
        bind::ApplyPad(grip, &held, pressure, u8(1u << bind::kExtraL4));
        Check(grip.src[14][0] == bind::PadExtraSource(bind::kExtraL4) && held == (1u << 14) && pressure[14] == 0xFF &&
                  bind::SourceName(bind::Kind::kPad, grip.src[14][0]) == "l4",
              "binding: a back grip presses Cross, named l4");
        // Dark (the maintainer 2026-12-09): most of an icon's shape near-black, its letter white; an Xbox face's
        // ring coloured (A green). PS2HOST_TEST_PROMPT_PREVIEW=<file.ppm>: a strip of them on grey, to look at.
        auto counts = [](const prompts::Icon* icon, int* dark, int* white, int* green) {
            *dark = *white = *green = 0;
            for (u32 c : icon->rgba) {
                if ((c >> 24) < 200) continue;
                const u32 r = c & 0xFF, g = c >> 8 & 0xFF, b = c >> 16 & 0xFF;
                *dark += r < 40 && g < 40 && b < 40, *white += r > 220 && g > 220 && b > 220;
                *green += g > 120 && r < 120 && b < 120;
            }
        };
        int kd = 0, kw = 0, kg = 0, ad = 0, aw = 0, ag = 0;
        const prompts::Icon* key_k = prompts::IconOfSource(0x25);
        counts(key_k, &kd, &kw, &kg);
        counts(prompts::IconOfInput(prompts::Template::kXbox, 14), &ad, &aw, &ag);
        Check(kd > kw && kw > 50 && ad > 50 && ag > 50, "prompts: dark icons, white letters, Xbox A's ring green");
        if (const char* preview = std::getenv("PS2HOST_TEST_PROMPT_PREVIEW")) {
            std::vector<const prompts::Icon*> row = {key_k, prompts::IconOfSource(0x39),
                                                     prompts::IconOfSource(bind::kMouseSource + 1),
                                                     prompts::IconOfSource(bind::kMouseSource + 4)};
            for (int i : {14, 13, 15, 12, 10, 8, 0, 1, 4}) row.push_back(prompts::IconOfInput(prompts::Template::kXbox, i));
            for (int i : {16, 20, 21}) row.push_back(prompts::IconOfInput(prompts::Template::kSteam, i));
            for (int i : {14, 13, 10, 1}) row.push_back(prompts::IconOfInput(prompts::Template::kSwitch2, i));
            const u32 cell = 64, width = cell * u32(row.size());
            std::FILE* f = std::fopen(preview, "wb");
            if (f) {
                std::fprintf(f, "P6 %u %u 255\n", unsigned(width), unsigned(cell));
                for (u32 y = 0; y < cell; ++y)
                    for (u32 x = 0; x < width; ++x) {
                        const prompts::Icon* icon = row[x / cell];
                        u32 c = 0;
                        if (icon) {
                            const u32 ix = (x % cell) * icon->width / cell, iy = y * icon->height / cell;
                            c = icon->rgba[std::size_t(iy) * icon->width + ix];
                        }
                        const float a = float(c >> 24) / 255.0f;
                        const unsigned char px[3] = {u8(0x48 * (1 - a) + float(c & 0xFF) * a),
                                                     u8(0x5A * (1 - a) + float(c >> 8 & 0xFF) * a),
                                                     u8(0x44 * (1 - a) + float(c >> 16 & 0xFF) * a)};
                        std::fwrite(px, 1, 3, f);
                    }
                std::fclose(f);
            }
        }
        // Untextured symbols by colour (SetSymbolColours): X's blue and a darker tint of it (a fade) are Cross, the
        // black edge -2, another colour none; nothing while the template is the game's own.
        prompts::SetSymbolColours({{0x9999FF, 14}, {0xCC4B00, 13}});
        forced("xbox");
        const bool wanted = prompts::SymbolsWanted();
        const int blue = prompts::SymbolInputOf(0x99, 0x99, 0xFF), faded = prompts::SymbolInputOf(0x89, 0x89, 0xE5);
        const int orange = prompts::SymbolInputOf(0xCC, 0x4B, 0x00), edge = prompts::SymbolInputOf(0, 0, 0);
        const int other = prompts::SymbolInputOf(0x20, 0xC0, 0x20);
        forced("playstation");
        Check(wanted && blue == 14 && faded == 14 && orange == 13 && edge == -2 && other == -1 &&
                  !prompts::SymbolsWanted() && prompts::SymbolInputOf(0x99, 0x99, 0xFF) == -1,
              "prompts: untextured symbols by colour, their fades and edges; none for the game's own");
        prompts::SetSymbolColours({});
        // Lettered plates (SetPlateRules): the plate's colour, its rim's texture, a letter by its cell; the label.
        {
            prompts::PlateRule rule;
            rule.plate_rgb = 0x161616;
            rule.rims = {{0x1502, 0x13, 64, 8}};
            rule.letters = {{{0x3800, 0x14, 256, 256}, 0, 0, 10, 10, 'L'}, {{0x3800, 0x14, 256, 256}, 10, 0, 10, 10, '1'}};
            rule.labels = {{"L1", 10}};
            rule.shadow_rgb = 0x080808;
            prompts::SetPlateRules({rule});
            forced("xbox");
            int which = -1;
            char letter = 0;
            const int plate = prompts::PlateKindOf(false, 0, 0, 0, 0, 0x16, 0x16, 0x16, 0, 0, 0, 0, &which, &letter);
            const int rim = prompts::PlateKindOf(true, 0x1502, 0x13, 64, 8, 0x53, 0x53, 0x53, 0, 0, 64, 8, &which, &letter);
            const int l = prompts::PlateKindOf(true, 0x3800, 0x14, 256, 256, 0x80, 0x80, 0x80, 2, 1, 8, 9, &which, &letter);
            const char got = letter;
            const int brown = prompts::PlateKindOf(true, 0x3800, 0x14, 256, 256, 0x32, 0x26, 0x14, 2, 1, 8, 9, &which, &letter);
            const int shade = prompts::PlateKindOf(true, 0x3800, 0x14, 256, 256, 8, 8, 8, 12, 1, 18, 9, &which, &letter);
            // An atlas known by its texels' hash: any TBP, the hash asked.
            {
                prompts::PlateRule hashed = rule;
                for (prompts::PlateLetter& x : hashed.letters) x.atlas.hash = 0x57CC7D522625B4AAull;
                prompts::SetPlateRules({hashed});
                std::uint64_t (*same)(void*) = [](void*) -> std::uint64_t { return 0x57CC7D522625B4AAull; };
                std::uint64_t (*other)(void*) = [](void*) -> std::uint64_t { return 1; };
                const int moved = prompts::PlateKindOf(true, 0x3580, 0x14, 256, 256, 0x80, 0x80, 0x80, 2, 1, 8, 9, &which,
                                                       &letter, same, nullptr);
                const int stranger = prompts::PlateKindOf(true, 0x3580, 0x14, 256, 256, 0x80, 0x80, 0x80, 2, 1, 8, 9,
                                                          &which, &letter, other, nullptr);
                Check(moved == 3 && stranger == 0, "prompts: a plate atlas by its texels' hash, wherever it lies");
                prompts::SetPlateRules({rule});
            }
            Check(plate == 1 && rim == 2 && l == 3 && got == 'L' && brown == 0 && shade == 4 && prompts::PlateInputOf(0, "L1") == 10 &&
                      prompts::PlateInputOf(0, "R1") == -1,
                  "prompts: a lettered plate's piece, rim and letter; its label's input; the game's other text not");
            prompts::SetPlateRules({});
        }
        forced("steam");
        // Xbox and Steam one set (the maintainer 2026-12-10): the grips in both, the same faces.
        Check(prompts::IconOfInput(prompts::Template::kSteam, 16) &&
                  prompts::IconOfInput(prompts::Template::kXbox, 16) == prompts::IconOfInput(prompts::Template::kSteam, 16) &&
                  prompts::IconOfInput(prompts::Template::kSteam, 14)->rgba == xbox->rgba,
              "prompts: XBOX = the Steam set - grips, its faces the Xbox Series'");
    }
    forced("");
    prompts::Update();
}

void MemoryCardKeepsSaves() {
    namespace mc2 = ps2host::mc2;
    namespace fs = std::filesystem;
    const fs::path card = fs::temp_directory_path() / "ps2host_tests_memcard";
    std::error_code error;
    fs::remove_all(card, error);
    mc2::SetCardDirectory(card.u8string());
    auto context = std::make_unique<lifted::Context>();
    lifted::Context& c = *context;
    constexpr u32 kName = 0x00100100, kBuffer = 0x00100200, kEntries = 0x00100400, kCount = 0x00100300;
    auto name = [&](const char* text) {
        for (u32 i = 0;; ++i) {
            generated::Write8(kName + i, u8(text[i]));
            if (!text[i]) break;
        }
        c.r[5] = kName;
    };
    auto call = [&](void (*handler)(lifted::Context&)) { handler(c); return u32(c.r[2]); };
    // Slot 2 (socket 1) has no card: libmc2's ENODEV, the info zeroed.
    c.r[4] = 1;
    c.r[5] = kBuffer;
    generated::Write32(kBuffer, 7);
    Check(call(mc2::GetInfo) == 0x81010013 && ps2host::GuestMemory().Read(kBuffer, 4) == 0,
          "memory card: none in slot 2");
    c.r[4] = 1;
    name("SLOT2");
    c.r[6] = 0x8427;
    Check(call(mc2::Create) == 0x81010013, "memory card: nothing made in an empty slot 2");
    {
        // A card in slot 2 (God of War II's full card moved there, 12-09): its own directory, slot 1's apart.
        const fs::path card2 = fs::temp_directory_path() / "ps2host_tests_memcard2";
        fs::remove_all(card2, error);
        mc2::SetCardDirectory(card2.u8string(), 1);
        c.r[4] = 1;
        c.r[5] = kBuffer;
        Check(call(mc2::GetInfo) == 0x81010013, "memory card: slot 2's place named, no card there yet");
        fs::create_directories(card2, error);                 // a card moved in
        c.r[4] = 1;
        c.r[5] = kBuffer;
        Check(call(mc2::GetInfo) == 0 && ps2host::GuestMemory().Read(kBuffer, 4) == 2, "memory card: one in slot 2");
        name("SLOT2");
        c.r[6] = 0x8427;
        Check(call(mc2::Create) == 0 && fs::is_directory(card2 / "SLOT2", error) &&
                  !fs::exists(card / "SLOT2", error),
              "memory card: slot 2 writes its own directory");
        c.r[4] = 0;
        name("SLOT2");
        c.r[6] = 0;
        Check(call(mc2::Lookup) == 0x81010002, "memory card: slot 1 does not see slot 2's");
        mc2::SetCardDirectory("", 1);
        fs::remove_all(card2, error);
    }
    {
        // The rotation (Option P, 12-09): a full card 1 to slot 2, slot 2's to the archive, card 1 new and empty.
        const fs::path root = fs::temp_directory_path() / "ps2host_tests_rotate";
        fs::remove_all(root, error);
        const fs::path one = root / "memcard", two = root / "memcard2", archive = root / "memcard_archive";
        fs::create_directories(one / "A", error);
        mc2::SetCardDirectory(one.u8string());
        mc2::SetCardDirectory("", 1);
        mc2::CardLimits limits;
        limits.saves = 2;
        Check(!mc2::RotateIfFull(limits) && fs::is_directory(one / "A", error), "memory card: 1 of 2 saves stays");
        fs::create_directories(one / "B", error);
        Check(mc2::RotateIfFull(limits) && fs::is_directory(two / "B", error) && fs::is_directory(one, error) &&
                  fs::is_empty(one, error),
              "memory card: full card 1 moves to slot 2, a new one in slot 1");
        fs::create_directories(one / "C", error);
        fs::create_directories(one / "D", error);
        std::size_t archived = 0;
        const bool moved = mc2::RotateIfFull(limits);
        for (auto it = fs::directory_iterator(archive, error); !error && it != fs::directory_iterator();
             it.increment(error))
            archived += fs::is_directory(it->path() / "B", error) ? 1 : 0;
        Check(moved && archived == 1 && fs::is_directory(two / "D", error) && !fs::exists(two / "B", error),
              "memory card: slot 2's card kept in the archive, card 1 in slot 2");
        mc2::SetCardDirectory("", 1);
        mc2::SetCardDirectory(card.u8string());
        fs::remove_all(root, error);
    }
    c.r[4] = 0;
    name("SAVE");
    c.r[6] = 0x8427;
    Check(call(mc2::Create) == 0, "memory card: a directory made");
    Check(call(mc2::Create) == 0x81010011, "memory card: making it again is EEXIST");
    name("SAVE/data");
    c.r[6] = 0x8417;
    Check(call(mc2::Create) == 0, "memory card: a file made");
    for (u32 i = 0; i < 1500; ++i) generated::Write8(kBuffer + i, u8(i * 7));
    c.r[6] = kBuffer; c.r[7] = 0; c.r[8] = 1500;
    Check(call(mc2::WriteFile) == 1500, "memory card: written");
    for (u32 i = 0; i < 1500; ++i) generated::Write8(kBuffer + i, 0);
    c.r[6] = kBuffer; c.r[7] = 100; c.r[8] = 0;
    bool same = call(mc2::ReadFile) == 1400;
    for (u32 i = 0; i < 1400 && same; ++i) same = generated::ReadU8(kBuffer + i) == u8((i + 100) * 7);
    Check(same, "memory card: read back from an offset to the end");
    name("SAVE/data");
    c.r[6] = 0; c.r[7] = 1; c.r[8] = kEntries; c.r[9] = kCount;
    Check(call(mc2::GetDir) == 0 && generated::ReadU32(kCount) == 1 && generated::ReadU32(kEntries + 0x10) == 1500 &&
              (generated::ReadU32(kEntries + 0x14) & 0xFFFF) == 0x8497,
          "memory card: the listing gives the size and a written file's mode");
    // A subdirectory's "*": "." and ".." first, counted (God of War II wants its save's 14 files as 16).
    name("SAVE/*");
    c.r[6] = 0; c.r[7] = 16; c.r[8] = kEntries; c.r[9] = kCount;
    Check(call(mc2::GetDir) == 0 && generated::ReadU32(kCount) == 3 && generated::ReadU8(kEntries + 0x18) == '.' &&
              generated::ReadU8(kEntries + 0x19) == 0 && (generated::ReadU32(kEntries + 0x14) & 0xFFFF) == 0x8427 &&
              generated::ReadU8(kEntries + 0x38 + 0x19) == '.' &&
              (generated::ReadU32(kEntries + 0x38 + 0x14) & 0xFFFF) == 0xA426 &&
              generated::ReadU8(kEntries + 0x70 + 0x18) == 'd',
          "memory card: a subdirectory lists . and .. first");
    name("*");
    Check(call(mc2::GetDir) == 0 && generated::ReadU32(kCount) == 1 && generated::ReadU8(kEntries + 0x18) == 'S',
          "memory card: the root lists its directories alone");
    name("SAVE/missing");
    Check(call(mc2::GetDir) == 0 && generated::ReadU32(kCount) == 0, "memory card: listing nothing is no error");
    name("NONE/data");
    Check(call(mc2::GetDir) == 0x81010002, "memory card: listing in no directory is ENOENT");
    name("SAVE/missing");
    c.r[6] = kBuffer; c.r[7] = 0; c.r[8] = 0;
    Check(call(mc2::ReadFile) == 0x81010002, "memory card: reading what is not there is ENOENT");
    name("../outside");
    c.r[6] = 0x8417;
    Check(call(mc2::Create) == 0x81010016 && !fs::exists(card.parent_path() / "outside"),
          "memory card: a path out of the card is refused");
    name("SAVE");
    c.r[6] = kEntries;
    Check(call(mc2::Lookup) == 0x81010011 && (generated::ReadU32(kEntries) & 0x20) != 0,
          "memory card: the lookup finds a directory");
    c.r[5] = kBuffer;
    Check(call(mc2::GetInfo) == 0 && generated::ReadU32(kBuffer) == 2 && generated::ReadU32(kBuffer + 4) == 1 &&
              generated::ReadU32(kBuffer + 8) < 8000,
          "memory card: a formatted PS2 card, its free space less the save");
    mc2::SetCardDirectory("");
    fs::remove_all(card, error);
}

// dbcman (dbc.cpp) answers libdbc's version check with the version of the DBCMAN the game loads (loadfile.cpp, its
// .iopmod): God of War II's 3.10 - its libdbc 3.10 refuses 3.0 and finds no controller; 3.0 without one.
void DbcmanAnswersTheDiscsVersion() {
    ps2host::InstallIopServers();
    const ps2host::RpcServer dbc = ps2host::FindRpcServer(0x80001300u), loadfile = ps2host::FindRpcServer(0x80000006u);
    Check(bool(dbc) && bool(loadfile) && bool(ps2host::FindRpcServer(0x8000131Eu)) &&
              bool(ps2host::FindRpcServer(0x8000131Fu)),
          "dbcman: its servers registered, 3.1's 0x8000131E/F too");
    if (!dbc || !loadfile) return;
    auto version = [&] {
        const std::vector<u8> answer = dbc(0x80001363u, std::vector<u8>(0x30, 0));
        u32 v = 0;
        if (answer.size() >= 4) std::memcpy(&v, answer.data(), 4);
        return v;
    };
    // A module in IOP memory (sceSifLoadModuleBuffer, loadfile procedure 6): an ELF header, one .iopmod section.
    std::vector<u8> elf(0xB0, 0);
    auto put = [&](std::size_t o, u32 v, std::size_t n) { std::memcpy(&elf[o], &v, n); };
    put(0, 0x464C457Fu, 4);
    put(0x20, 0x40, 4);                                  // shoff
    put(0x2E, 0x28, 2);                                  // shentsize
    put(0x30, 1, 2);                                     // shnum
    put(0x40 + 4, 0x70000080u, 4);                       // .iopmod
    put(0x40 + 16, 0x80, 4);
    put(0x40 + 20, 0x30, 4);
    put(0x80 + 0x18, 0x0310, 2);                         // version 3.10
    std::memcpy(&elf[0x80 + 0x1A], "Dbc_Manager", 11);
    const u32 address = 0x1F0000;
    ps2host::Memory& m = ps2host::GuestMemory();
    for (std::size_t i = 0; i < elf.size(); ++i) m.Write(ps2host::kIopRamBase + address + u32(i), elf[i], 1);
    std::vector<u8> request(0x104, 0);
    std::memcpy(&request[0], &address, 4);
    loadfile(6, request);
    Check(version() == 0x0310, "dbcman: answers 3.10 after the game's DBCMAN 3.10 is loaded");
    ps2host::SetDbcmanVersion(0x0300);
    Check(version() == 0x0300, "dbcman: answers 3.0 as set");
}

// sceCdReadDvdDualInfo (S-command 0x27, cdvd.cpp): a dual-layer image - layer 1's own primary volume descriptor at
// the sector layer 0's volume size names - answers on_dual 1 and layer 1 from 16 sectors before that descriptor
// (God of War II asks at start-up until it succeeds); a single-layer image answers 0, 0 - both with result 1.
void CdReadsDvdDualInfo() {
    using ps2host::kSectorSize;
    ps2host::InstallIopServers();
    const ps2host::RpcServer scmd = ps2host::FindRpcServer(0x80000593u);
    Check(bool(scmd), "dual info: the S-command server registered");
    if (!scmd) return;
    auto words = [&](std::vector<u8> image) {
        ps2host::GuestDisc().Use(std::move(image));
        const std::vector<u8> answer = scmd(0x27, {});
        u32 w[3] = {9, 9, 9};
        if (answer.size() >= 12) std::memcpy(w, answer.data(), 12);
        return std::vector<u32>(w, w + 3);
    };
    std::vector<u8> image(40 * kSectorSize, 0);
    auto pvd = [&](u32 sector, u32 volume) {
        u8* p = &image[sector * kSectorSize];
        p[0] = 1;
        std::memcpy(p + 1, "CD001", 5);
        std::memcpy(p + 80, &volume, 4);
    };
    pvd(16, 24);                                        // layer 0: 24 sectors
    Check(words(image) == std::vector<u32>{1, 0, 0}, "dual info: a single-layer image");
    pvd(24, 16);                                        // layer 1 from sector 8: its descriptor at 8 + 16
    Check(words(image) == std::vector<u32>{1, 1, 8}, "dual info: a dual-layer image, layer 1 from sector 8");
    ps2host::GuestDisc().Use({});
}

// A file in a dual-layer disc's layer 1 (God of War II EU's PART2.PAK): Disc::Find looks there after layer 0,
// the file's sectors counted from the disc's start.
void DiscFindsLayer1Files() {
    using ps2host::kSectorSize;
    std::vector<u8> image(40 * kSectorSize, 0);
    auto put = [&](u32 at, u32 value) { std::memcpy(&image[at], &value, 4); };
    auto pvd = [&](u32 sector, u32 volume, u32 root) {
        u8* p = &image[sector * kSectorSize];
        p[0] = 1;
        std::memcpy(p + 1, "CD001", 5);
        put(sector * kSectorSize + 80, volume);
        put(sector * kSectorSize + 156 + 2, root);
        put(sector * kSectorSize + 156 + 10, kSectorSize);
    };
    pvd(16, 24, 17);                                    // layer 0: 24 sectors, an empty root at 17
    pvd(24, 16, 10);                                    // layer 1 from 8: its root at 8 + 10
    u8* record = &image[18 * kSectorSize];
    record[0] = 40;
    put(18 * kSectorSize + 2, 12);                      // the file at layer 1's sector 12: the disc's 20
    put(18 * kSectorSize + 10, 100);
    record[32] = 7;
    std::memcpy(record + 33, "B.BIN;1", 7);
    ps2host::GuestDisc().Use(std::move(image));
    ps2host::Disc::File file;
    Check(ps2host::GuestDisc().Layer1Start() == 8, "layer 1: starts at sector 8");
    Check(ps2host::GuestDisc().Find("\\B.BIN;1", &file) && file.lsn == 20 && file.size == 100,
          "layer 1: its file found, from the disc's start");
    Check(!ps2host::GuestDisc().Find("\\C.BIN;1", &file), "layer 1: a missing file is not found");
    const auto files = ps2host::GuestDisc().Files();    // what an unpacked disc is made of
    Check(files.size() == 1 && files[0].path == "B.BIN" && files[0].lsn == 20 && files[0].size == 100,
          "layer 1: its file listed for unpacking, by name");
    ps2host::GuestDisc().Use({});
}

// libmc's server (mcserv.cpp, RPC 0x80000400) as a libmc game saves: the card
// seen, a save directory and file made, written in two calls (the bytes before
// the buffer's alignment carried in the request), closed, listed, read back
// after a seek, deleted; a path out of the card refused; no card, no card.
void McservKeepsSaves() {
    namespace mc2 = ps2host::mc2;
    namespace fs = std::filesystem;
    const fs::path card = fs::temp_directory_path() / "ps2host_tests_mcserv";
    std::error_code error;
    fs::remove_all(card, error);
    ps2host::InstallMcserv();
    const ps2host::RpcServer server = ps2host::FindRpcServer(0x80000400u);
    Check(bool(server), "mcserv: registered");
    if (!server) return;
    constexpr u32 kInfo = 0x00100100, kData = 0x00100200, kTable = 0x00100800;
    auto request = [](std::size_t size) { return std::vector<u8>(size, 0); };
    auto put = [](std::vector<u8>& data, std::size_t at, u32 value) { std::memcpy(&data[at], &value, 4); };
    auto path = [](std::vector<u8>& data, const char* text) { std::memcpy(&data[0x14], text, std::strlen(text) + 1); };
    auto result = [&](u32 procedure, const std::vector<u8>& data) {
        const std::vector<u8> answer = server(procedure, data);
        s32 value = 0;
        if (answer.size() >= 4) std::memcpy(&value, answer.data(), 4);
        return value;
    };
    auto open = [&](const char* name, u32 mode) {
        std::vector<u8> data = request(0x414);
        put(data, 8, mode);
        path(data, name);
        return result(0x02, data);
    };

    mc2::SetCardDirectory("");
    std::vector<u8> info = request(0x30);
    put(info, 0x1C, kInfo);
    Check(result(0x01, info) == -10 && ps2host::GuestMemory().Read(kInfo, 4) == 0, "mcserv: no card, no card");
    // Asked again while still empty: below -10, not -10 again (ZOE reads -10..-1 as "the card changed" and
    // rebuilt its load/save menu every second with slot 2 empty).
    Check(result(0x01, info) == -11 && ps2host::GuestMemory().Read(kInfo, 4) == 0,
          "mcserv: an empty slot asked again is still empty, not news");
    std::vector<u8> slot2 = request(0x30);
    put(slot2, 4, 1);
    put(slot2, 0x1C, kInfo);
    mc2::SetCardDirectory(card.u8string());
    Check(result(0x01, slot2) == -10 && result(0x01, slot2) == -11, "mcserv: port 2, empty beside a card: -10, then -11");
    Check(result(0x01, info) == -1 && ps2host::GuestMemory().Read(kInfo, 4) == 2 &&
              ps2host::GuestMemory().Read(kInfo + 0x90, 4) == 1,
          "mcserv: a new formatted PS2 card the first time");
    Check(result(0x01, info) == 0, "mcserv: the same card after that");
    {
        // Port 2 with a card (Option P's rotation moved one there, 12-09): its own directory, port 1's apart.
        const fs::path card2 = fs::temp_directory_path() / "ps2host_tests_mcserv2";
        fs::remove_all(card2, error);
        fs::create_directories(card2, error);
        mc2::SetCardDirectory(card2.u8string(), 1);
        Check(result(0x01, slot2) == -1 && ps2host::GuestMemory().Read(kInfo, 4) == 2, "mcserv: a card in port 2");
        std::vector<u8> mkdir2 = request(0x414);
        put(mkdir2, 0, 1);
        put(mkdir2, 8, 0x40);
        path(mkdir2, "/PORT2");
        Check(result(0x02, mkdir2) == 0 && fs::is_directory(card2 / "PORT2", error) && !fs::exists(card / "PORT2", error),
              "mcserv: port 2 writes its own card");
        mc2::SetCardDirectory("", 1);
        fs::remove_all(card2, error);
    }

    Check(open("/BESLES-50111ZOE", 0x40) == 0 && fs::is_directory(card / "BESLES-50111ZOE"),
          "mcserv: the save directory made");
    Check(open("/BESLES-50111ZOE", 0x40) == -4, "mcserv: making it again is refused as there");
    const s32 fd = open("/BESLES-50111ZOE/save.dat", 0x200 | 0x2);
    Check(fd >= 0, "mcserv: a file opened to create it");

    // write 1: 3 bytes before the 16-byte alignment in the request, 13 from guest memory
    for (u32 i = 0; i < 64; ++i) ps2host::GuestMemory().Write(kData + i, u8(0x40 + i), 1);
    std::vector<u8> write = request(0x30);
    put(write, 0, u32(fd));
    put(write, 0x14, 3);
    write[0x20] = 'Z'; write[0x21] = 'O'; write[0x22] = 'E';
    put(write, 0xC, 13);
    put(write, 0x18, kData);
    Check(result(0x06, write) == 16, "mcserv: a write with leading bytes counts them");
    // write 2: 32 more from memory, no leading bytes
    std::vector<u8> write2 = request(0x30);
    put(write2, 0, u32(fd));
    put(write2, 0xC, 32);
    put(write2, 0x18, kData + 13);
    Check(result(0x06, write2) == 32, "mcserv: a second write goes on");
    std::vector<u8> close = request(0x30);
    put(close, 0, u32(fd));
    Check(result(0x03, close) == 0, "mcserv: closed");
    Check(fs::file_size(card / "BESLES-50111ZOE" / "save.dat", error) == 48, "mcserv: the file holds both writes");

    std::vector<u8> list = request(0x414);
    put(list, 0xC, 8);
    put(list, 0x10, kTable);
    path(list, "/BESLES-50111ZOE/*");
    const s32 listed = result(0x0D, list);
    bool found = false;
    for (s32 i = 0; i < listed; ++i) {
        const u32 entry = kTable + 64 * u32(i);
        char name[32] = {};
        for (u32 k = 0; k < 31; ++k) name[k] = char(ps2host::GuestMemory().Read(entry + 0x20 + k, 1));
        if (std::strcmp(name, "save.dat") == 0)
            found = ps2host::GuestMemory().Read(entry + 0x10, 4) == 48 &&
                    (ps2host::GuestMemory().Read(entry + 0x14, 2) & 0xFFFF) == 0x8417;
    }
    Check(listed == 3 && found, "mcserv: the listing has . .. and the file with its size");

    const s32 rd = open("/BESLES-50111ZOE/save.dat", 0x1);
    std::vector<u8> seek = request(0x30);
    put(seek, 0, u32(rd));
    put(seek, 0x10, 2);
    put(seek, 0x14, 0);
    Check(rd >= 0 && result(0x04, seek) == 2, "mcserv: opened to read, seeked");
    std::vector<u8> read = request(0x30);
    put(read, 0, u32(rd));
    put(read, 0xC, 100);
    put(read, 0x18, kData + 0x100);
    bool same = result(0x05, read) == 46 && ps2host::GuestMemory().Read(kData + 0x100, 1) == 'E';
    for (u32 i = 0; i < 45 && same; ++i) same = ps2host::GuestMemory().Read(kData + 0x101 + i, 1) == u32(0x40 + i);
    Check(same, "mcserv: read back from the seek to the end");
    put(close, 0, u32(rd));
    result(0x03, close);

    Check(open("/../outside", 0x200 | 0x2) == -5 && !fs::exists(card.parent_path() / "outside"),
          "mcserv: a path out of the card is refused");
    Check(open("/BESLES-50111ZOE/missing", 0x1) == -4, "mcserv: opening what is not there is no entry");
    std::vector<u8> remove = request(0x414);
    path(remove, "/BESLES-50111ZOE/save.dat");
    Check(result(0x0F, remove) == 0 && !fs::exists(card / "BESLES-50111ZOE" / "save.dat"), "mcserv: deleted");
    mc2::SetCardDirectory("");
    fs::remove_all(card, error);
}

// Random microprograms (vu_corpus.cpp, from engine/tools/vurecomp.py
// --corpus), compiled ahead of time, run as the interpreter runs them: from
// random registers and memory, every register, flag, pipeline, cycle and
// byte of data memory the same at the end - and the pairs counted.
/* A program of the test corpus in a VU's instruction memory (NOPs around
   it), and random registers, flags and data memory from `seed`, which goes
   on: two VUs given the same seed start the same. */
void PrepareVuRun(ps2host::Vu& vu, const ps2host::VuCompiled& program, u32& seed) {
    auto next = [&] { return seed = seed * 1664525u + 1013904223u; };
    auto number = [&]() -> u32 {
        const u32 r = next();
        switch (r % 6) {
            case 0: return 0;
            case 1: return 0x3F800000u ^ (r & 0x80000000u);                    // +-1
            case 2: return (r & 0x807FFFFFu) | 0x3F000000u;                     // about one
            case 3: return (r & 0x807FFFFFu) | 0x43000000u;                     // about 128-256
            default: return next();
        }
    };
    for (std::size_t at = 0; at < vu.micro.size(); at += 8) {
        const u32 nop[2] = {0x8000033Cu, 0x000002FFu};
        std::memcpy(vu.micro.data() + at, nop, 8);
    }
    const u32* code = program.code;
    const u32 runs_in = *code++;
    for (u32 r = 0; r < runs_in; ++r) {
        std::memcpy(vu.micro.data() + code[0], code + 2, 4 * code[1]);
        code += 2 + code[1];
    }
    for (int r = 1; r < 32; ++r)
        for (u32& lane : vu.regs.vf[r]) lane = number();
    for (u32& lane : vu.regs.vacc) lane = number();
    for (int r = 1; r < 16; ++r) vu.regs.vc[r] = next() % ((next() & 1) ? 16 : 0x10000);
    vu.regs.vc[20] = 0x3F800000u | (next() & 0x7FFFFF);
    vu.regs.vc[21] = number();
    vu.regs.vc[22] = number();
    for (std::size_t b = 0; b < vu.data.size(); b += 4) {
        const u32 value = number();
        std::memcpy(vu.data.data() + b, &value, 4);
    }
    vu.mac = next() & 0xFFFF;
    vu.status = next() & 0xFFF;
    vu.clip = next() & 0xFFFFFF;
    vu.p = number();
}

void VuCompiledIsTheInterpreter() {
    std::size_t count = 0;
    const ps2host::VuCompiled* programs = VuGeneratedPrograms(&count);
    u32 seed = 77;
    u32 wrong = 0, runs = 0, entered = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const ps2host::VuCompiled& program = programs[i];
        if (!program.block_count) continue;
        for (int trial = 0; trial < 6; ++trial) {
            auto interpreted = std::make_unique<ps2host::Vu>(program.unit);
            auto ahead = std::make_unique<ps2host::Vu>(program.unit);
            const u32 start = seed;
            for (ps2host::Vu* vu : {interpreted.get(), ahead.get()}) {
                seed = start;
                PrepareVuRun(*vu, program, seed);
            }
            interpreted->use_compiled = false;
            const u64 limit = 3000;
            const u64 a = interpreted->Run(program.entry, limit), b = ahead->Run(program.entry, limit);
            ++runs;
            if (ahead->compiled_pairs()) ++entered;
            if (a != b || !interpreted->SameState(*ahead)) {
                if (wrong < 12) {       // (the first few: where)
                    std::fprintf(stderr, "  program %zu trial %d: cycles %llu / %llu", i, trial,
                                 (unsigned long long)a, (unsigned long long)b);
                    for (int r = 0; r < 32; ++r)
                        for (int l = 0; l < 4; ++l)
                            if (interpreted->regs.vf[r][l] != ahead->regs.vf[r][l])
                                std::fprintf(stderr, " vf%d.%d %08X/%08X", r, l, unsigned(interpreted->regs.vf[r][l]),
                                             unsigned(ahead->regs.vf[r][l]));
                    for (int l = 0; l < 4; ++l)
                        if (interpreted->regs.vacc[l] != ahead->regs.vacc[l])
                            std::fprintf(stderr, " acc.%d %08X/%08X", l, unsigned(interpreted->regs.vacc[l]),
                                         unsigned(ahead->regs.vacc[l]));
                    for (int r = 0; r < 32; ++r)
                        if (interpreted->regs.vc[r] != ahead->regs.vc[r])
                            std::fprintf(stderr, " vc%d %08X/%08X", r, unsigned(interpreted->regs.vc[r]),
                                         unsigned(ahead->regs.vc[r]));
                    std::fprintf(stderr, "\n");
                }
                ++wrong;
            }
        }
    }
    char what[128];
    std::snprintf(what, sizeof what, "VU programs compiled ahead run as interpreted (%u of %u runs differ)", wrong, runs);
#if PS2_VU_RELAXED
    // A RELAXED build (a test: the compiled FMACs in plain IEEE arithmetic, the interpreter still the PS2's) differs
    // on purpose - said, not failed.
    std::printf("RELAXED VU float: %s\n", what);
    Check(runs > 0, what);
#else
    Check(wrong == 0 && runs > 0, what);
#endif
    // (A jump to a register's address mostly leaves for the NOPs around: the
    // interpreter goes on there.)
    std::snprintf(what, sizeof what, "VU compiled programs taken where they are (%u of %u runs)", entered, runs);
    Check(entered == runs, what);
}

// --vu-fast: the corpus's VU1 programs that never read MAC or STATUS
// (vurecomp's fast_eligible) run their flag-free blocks, and end as the
// exact blocks do in everything else - registers, memory, CLIP, Q and P,
// every pipeline and cycle - and in the pairs counted.
void VuFastIsTheExactButFlags() {
    std::size_t count = 0;
    const ps2host::VuCompiled* programs = VuGeneratedPrograms(&count);
    u32 seed = 991;
    u32 wrong = 0, runs = 0, flags_differ = 0, ended = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const ps2host::VuCompiled& program = programs[i];
        if (!program.block_count || !program.fast_blocks) continue;
        for (int trial = 0; trial < 20; ++trial) {
            auto exact = std::make_unique<ps2host::Vu>(program.unit);
            auto fast = std::make_unique<ps2host::Vu>(program.unit);
            const u32 start = seed;
            for (ps2host::Vu* vu : {exact.get(), fast.get()}) {
                seed = start;
                PrepareVuRun(*vu, program, seed);
            }
            fast->fast = true;
            const u64 limit = 3000;
            const u64 a = exact->Run(program.entry, limit), b = fast->Run(program.entry, limit);
            ++runs;
            if (a != b || !exact->SameState(*fast, false) || !fast->compiled_pairs()) {
                ++wrong;
                std::fprintf(stderr, "[fast] program %zu entry %X trial %d: pairs %llu %llu, compiled %llu\n", i,
                             program.entry, trial, (unsigned long long)a, (unsigned long long)b,
                             (unsigned long long)fast->compiled_pairs());
                for (int r = 0; r < 32; ++r)
                    for (int l = 0; l < 4; ++l)
                        if (exact->regs.vf[r][l] != fast->regs.vf[r][l]) std::fprintf(stderr, "  vf%d.%d\n", r, l);
                for (int r = 0; r < 32; ++r)
                    if (exact->regs.vc[r] != fast->regs.vc[r])
                        std::fprintf(stderr, "  vc%d %X %X\n", r, exact->regs.vc[r], fast->regs.vc[r]);
                if (exact->clip != fast->clip) std::fprintf(stderr, "  clip\n");
                if (std::memcmp(exact->data.data(), fast->data.data(), exact->data.size())) std::fprintf(stderr, "  data\n");
            }
            // A run stopped by the limit ends in the interpreter (the last
            // block does not fit), with the flags exact: only the others tell.
            if (b < limit) {
                ++ended;
                if (!exact->SameState(*fast)) ++flags_differ;
            }
        }
    }
    char what[160];
    std::snprintf(what, sizeof what, "VU fast blocks run as the exact ones but for MAC and STATUS (%u of %u runs differ)",
                  wrong, runs);
    Check(wrong == 0 && runs >= 100, what);
    // The fast blocks do leave the flags alone (else they were not taken).
    std::snprintf(what, sizeof what, "VU fast blocks taken: the flags differ in %u of the %u runs that end themselves",
                  flags_differ, ended);
    Check(ended >= 50 && flags_differ > ended / 2, what);
}

void VuTimingIsVisible() {
    ps2host::Vu vu(0);
    auto f = [](float x) { std::uint32_t u; std::memcpy(&u, &x, 4); return u; };
    const std::uint32_t kNopU = 0x000002FF, kNopL = 0x8000033C, kI = 0x80000000, kEnd = 0x40000000;
    const std::uint32_t program[] = {
        0x100200FF, 0x0100006C,         // iaddiu vi2, vi0, 0xFF    sub.x vf1, vf0, vf0 (zero: MAC Zx)
        0x34011000, kNopU,              // fmand vi1, vi2: the flags from before
        0x81E003BC, kNopU,              // div Q, vf0w, vf0w
        kNopL, 0x002000DC,              // mulq.w vf3, vf0, Q: the Q from before
        0x34031000, kNopU,              // fmand vi3, vi2: four cycles on, the sub's
        0x800003BF, kNopU,              // waitq
        kNopL, 0x0020011C,              // mulq.w vf4, vf0, Q
        f(3), kI | kNopU,               // loi 3
        f(5), kI | 0x0020015E,          // loi 5                    muli.w vf5, vf0, I
        kNopL, kEnd | 0x0020019E,       //                          muli.w vf6, vf0, I [E]
        kNopL, kNopU};
    std::memcpy(vu.micro.data(), program, sizeof program);
    vu.Run(0);
    Check(vu.regs.vc[1] == 0 && vu.regs.vc[3] == 8, "VU: FMAND sees the MAC flags four cycles late");
    Check(vu.regs.vf[3][3] == 0 && vu.regs.vf[4][3] == f(1), "VU: Q arrives after DIV's latency; WAITQ waits");
    Check(vu.regs.vf[5][3] == f(3) && vu.regs.vf[6][3] == f(5), "VU: an upper beside LOI reads the old I");
}

// An upper operation into VF0 writes nowhere, but its flags are its result's:
// Burnout 3 tests a box against planes with `msubz.xyzw vf00, ...` and FMAND,
// and with VF0's 0, 0, 0, 1 read back instead culled and clipped nothing.
void VuFlagsOfAResultIntoVf0() {
    ps2host::Vu vu(0);
    auto f = [](float x) { std::uint32_t u; std::memcpy(&u, &x, 4); return u; };
    const std::uint32_t kNopU = 0x000002FF, kNopL = 0x8000033C, kEnd = 0x40000000;
    const std::uint32_t program[] = {
        0x100200FF, 0x01E1002C,         // iaddiu vi2, vi0, 0xFF    sub.xyzw vf0, vf0, vf1
        kNopL, kNopU,
        kNopL, kNopU,
        kNopL, kNopU,
        0x34011000, kNopU,              // fmand vi1, vi2: the sub's flags
        kNopL, kEnd | kNopU,
        kNopL, kNopU};
    std::memcpy(vu.micro.data(), program, sizeof program);
    const std::uint32_t vf1[4] = {f(1), f(-2), f(0), f(3)};
    std::memcpy(vu.regs.vf[1], vf1, sizeof vf1);
    vu.Run(0);
    // 0 - (1, -2, 0, 3): x and w negative (MAC 0x80, 0x10), z zero (0x02).
    Check(vu.regs.vc[1] == 0x92, "VU: an upper into VF0 sets the flags of its result");
    Check(vu.regs.vf[0][0] == 0 && vu.regs.vf[0][2] == 0 && vu.regs.vf[0][3] == f(1), "VU: VF0 stays 0, 0, 0, 1");
}

// The IPU: FDEC and VDEC on known bits, and BDEC on two intra macroblocks of
// flat blocks (DC only), the second split over the input FIFO's quadwords
// so that it runs out of data after its first block's DC - retried, the
// DC predictor must not have moved (a retry once added the luma DC again
// each time, and a movie's slice went white from there).
void IpuDecodesAndRetriesCleanly() {
    ps2host::InstallIpu();
    ps2host::Memory& m = ps2host::GuestMemory();
    auto command = [&](u32 word) { m.Write(0x10002000u, word, 4); };
    auto busy = [&] { return (m.Read(0x10002000u, 8) >> 63) & 1; };
    std::vector<u8> bytes;
    auto pack = [&](const std::string& bits) {      // MSB first, as the stream is read
        bytes.assign((bits.size() + 7) / 8, 0);
        for (std::size_t i = 0; i < bits.size(); ++i)
            if (bits[i] == '1') bytes[i / 8] |= u8(0x80 >> (i % 8));
        bytes.resize((bytes.size() + 15) / 16 * 16, 0);
    };
    auto push = [&](std::size_t quadword) {
        for (u32 w = 0; w < 4; ++w) {
            u32 word = 0;
            std::memcpy(&word, &bytes[quadword * 16 + w * 4], 4);
            m.Write(0x10007010u + 4 * w, word, 4);
        }
    };
    auto first_luma = [&] {                         // the macroblock's Y[0][0], the rest drained
        const u64 q = m.Read(0x10007000u, 8);
        m.Read(0x10007008u, 8);
        for (int i = 1; i < 48; ++i) { m.Read(0x10007000u, 8); m.Read(0x10007008u, 8); }
        return s16(q & 0xFFFF);
    };
    m.Write(0x10002010u, 1u << 30, 4);              // reset; MPEG-2, IDP 0, zig-zag, B.14
    // FDEC and VDEC: 0x000001B3, then a 1-bit address increment of 1.
    pack("00000000000000000000000110110011" "1");
    command(0x00000000u);                           // BCLR, BP 0
    push(0);
    command(0x40000000u);                           // FDEC
    Check(!busy() && u32(m.Read(0x10002000u, 4)) == 0x000001B3u, "IPU: FDEC reads 32 bits");
    command(0x40000000u | 32);                      // FDEC past them
    command(0x30000000u);                           // VDEC, address increment
    Check(u32(m.Read(0x10002000u, 4)) == 0x00010001u, "IPU: VDEC gives the increment and its length");
    // Two macroblocks: luma blocks "100" (DC size 0) "10" (end of block),
    // chroma "00" "10"; the second's first luma DC "00" "1" (+1).
    const std::string flat = std::string("10010") + "10010" + "10010" + "10010" + "0010" + "0010";
    const std::string plus = std::string("00110") + "10010" + "10010" + "10010" + "0010" + "0010";
    // The first at bit 210, the second at 238: its first DC in the second
    // quadword, the end-of-block code after it running into the third.
    // Then the slice's stuffing to the byte and a start code (SCD).
    pack(std::string(210, '0') + flat + plus + "000000" + "00000000" "00000000" "00000001" "10110011");
    command(0x0000007Fu);                           // BCLR, BP 127
    push(0);
    push(1);
    command(0x40000000u | 63);                      // FDEC past 63 more: bit 190
    command(0x2C000000u | 20);                      // BDEC past 20: intra, DC reset, QSC 0
    Check(!busy() && first_luma() == 128, "IPU: BDEC of a flat intra block");
    command(0x28000000u);                           // BDEC: intra
    for (int i = 0; i < 5; ++i) busy();             // tried, and tried again, short of data
    Check(busy(), "IPU: BDEC waits for data");
    push(2);
    Check(!busy() && first_luma() == 129, "IPU: a retried BDEC keeps its DC predictor");
    Check(((m.Read(0x10002010u, 4) >> 15) & 1) && u32(m.Read(0x10002030u, 4)) == 0x000001B3u,
          "IPU: BDEC goes over a slice's stuffing to the start code (SCD)");
}

// MAX and MINI hand back an operand as it is: Burnout 3's car microcode
// builds its GIF tag's REGS (0x412, a denormal as a float) with LOI and MAXI;
// cleaned to 0, every vertex went to PRIM and no car was drawn.
// The MMI lane operations and PEXTL* in SSE2 (lifted_support.cpp) give
// what the lane-by-lane model gives, over random values and lanes at their
// limits (0, 1, the signed extremes, all ones).
void MmiLanesAreScalar() {
    u64 seed = 0x9E3779B97F4A7C15ull;
    auto next = [&] {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return seed;
    };
    static const u64 kEdges[] = {0, 1, 0x7F7F7F7F7F7F7F7Full, 0x8080808080808080ull, 0x7FFF7FFF7FFF7FFFull,
                                 0x8000800080008000ull, 0x7FFFFFFF7FFFFFFFull, 0x8000000080000000ull, ~0ull,
                                 0xFF00FF00FF00FF00ull};
    auto value = [&]() -> u64 {
        const u64 r = next();
        if (r % 3 == 0) return kEdges[(r >> 8) % (sizeof kEdges / sizeof kEdges[0])];
        if (r % 3 == 1) return next() & next();     // more zero lanes
        return next();
    };
    u32 wrong = 0, checked = 0;
    for (int op = lifted::kPmaxw; op <= lifted::kPminh; ++op)
        for (int trial = 0; trial < 4000; ++trial) {
            const u64 alo = value(), ahi = value(), blo = trial & 1 ? alo : value(), bhi = value();
            u64 lo1, hi1, lo2, hi2;
            lifted::Lanes(op, lo1, hi1, alo, ahi, blo, bhi);
            lifted::LanesScalar(op, lo2, hi2, alo, ahi, blo, bhi);
            ++checked;
            if (lo1 != lo2 || hi1 != hi2) ++wrong;
        }
    for (u32 width : {8u, 16u, 32u})
        for (int trial = 0; trial < 4000; ++trial) {
            const u64 a = value(), b = value();
            u64 lo1, hi1, lo2, hi2;
            lifted::Interleave(lo1, hi1, a, b, width);
            lifted::InterleaveScalar(lo2, hi2, a, b, width);
            ++checked;
            if (lo1 != lo2 || hi1 != hi2) ++wrong;
        }
    for (u32 width : {16u, 32u, 64u})
        for (u32 kind = 0; kind < 3; ++kind)
            for (int trial = 0; trial < 2000; ++trial) {
                const u64 blo = value(), bhi = value();
                const u32 amount = u32(value());
                u64 lo1, hi1, lo2, hi2;
                lifted::ShiftLanes(lo1, hi1, blo, bhi, width, kind, amount);
                lifted::ShiftLanesScalar(lo2, hi2, blo, bhi, width, kind, amount);
                ++checked;
                if (lo1 != lo2 || hi1 != hi2) ++wrong;
            }
    char what[128];
    std::snprintf(what, sizeof what, "MMI lanes in SSE2 are the model's (%u of %u differ)", wrong, checked);
    Check(wrong == 0, what);
}

void VuMaxKeepsADenormal() {
    ps2host::Vu vu(0);
    const std::uint32_t kNopU = 0x000002FF, kNopL = 0x8000033C, kI = 0x80000000, kEnd = 0x40000000;
    const std::uint32_t program[] = {
        0x00000412, kI | kNopU,         // loi 0x412
        kNopL, 0x0040005D,              //                          maxi.z vf1, vf0, I
        0x00000412, kI | kNopU,         // loi 0x412
        kNopL, 0x0040009F,              //                          minii.z vf2, vf0, I
        kNopL, kEnd | kNopU,
        kNopL, kNopU};
    std::memcpy(vu.micro.data(), program, sizeof program);
    vu.Run(0);
    Check(vu.regs.vf[1][2] == 0x412 && vu.regs.vf[2][2] == 0, "VU: MAXI and MINII compare and keep the bits");
}

// UNPACK V3: w is the stream's next component (ps2autotests dma/vif/unpack): within a run, across two runs (a DMA
// chunk ending inside the data), and 0 past the unpack's end; V3-8's padding byte.
void VifV3WritesTheNextComponent() {
    auto run = [](const std::vector<std::uint32_t>& stream, std::size_t split) {
        ps2host::Vu vu(1);
        for (int a = 0; a < 4; ++a) for (int f = 0; f < 4; ++f) vu.Quad(std::uint32_t(a))[f] = 0xFFFFFFFFu;
        ps2host::VifStream vif;
        vif.vu = &vu;
        vif.Words(stream.data(), std::uint32_t(split), 0);
        vif.Words(stream.data() + split, std::uint32_t(stream.size() - split), 0);
        std::vector<std::uint32_t> out;
        for (int a = 0; a < 3; ++a) for (int f = 0; f < 4; ++f) out.push_back(vu.Quad(std::uint32_t(a))[f]);
        return out;
    };
    // STCYCL 1 1, UNPACK V3-32 two elements at 0: 1 2 3, 4 5 6.
    const std::vector<std::uint32_t> v3 = {0x01000101u, 0x68020000u, 1, 2, 3, 4, 5, 6};
    const std::vector<std::uint32_t> want = {1, 2, 3, 4, 4, 5, 6, 0, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    bool ok = run(v3, v3.size()) == want && run(v3, 5) == want;
    // UNPACK V3-8 sign-extended, one element: 0x88 0x99 0xAA + a padding byte 0.
    const std::vector<std::uint32_t> v38 = {0x01000101u, 0x6A010000u, 0x00AA9988u};
    const std::vector<std::uint32_t> got = run(v38, v38.size());
    ok = ok && got[0] == 0xFFFFFF88u && got[1] == 0xFFFFFF99u && got[2] == 0xFFFFFFAAu && got[3] == 0;
    Check(ok, "VIF: UNPACK V3 writes w from the stream's next component");
}

// CONTROLS > BUTTON MAPPING's bindings (input_bind.h): the text form both ways, a controller's buttons moved.
void BindingsReadWriteAndMove() {
    using namespace ps2host::bind;
    Map kd, pd, m;
    KeyboardDefault(&kd);
    PadDefault(&pd);
    bool ok = Parse(Kind::kKeyboard, "", kd, &m) && std::memcmp(&m, &kd, sizeof m) == 0;
    ok = ok && Format(Kind::kKeyboard, kd, kd).empty();
    ok = ok && Parse(Kind::kKeyboard, "cross:sc39+sc25, select:none", kd, &m) && m.src[14][0] == 0x39 &&
         m.src[14][1] == 0x25 && m.src[0][0] == 0;
    ok = ok && Format(Kind::kKeyboard, m, kd) == "select:none,cross:sc39+sc25";
    Map again;
    ok = ok && Parse(Kind::kKeyboard, Format(Kind::kKeyboard, m, kd), kd, &again) && std::memcmp(&again, &m, sizeof m) == 0;
    ok = ok && !Parse(Kind::kKeyboard, "cross:south", kd, &m) && !Parse(Kind::kPad, "lleft:cross", pd, &m);
    // KEYBOARD & MOUSE (2026-12-08): mouse buttons as keyboard sources, the right stick and DODGE (Left Shift).
    ok = ok && kd.src[kDodge][0] == 0x2A && kd.src[kRStickLeft][0] == 0;
    ok = ok && Parse(Kind::kKeyboard, "square:mouse1,triangle:mouse2,r1:mouse4+sc18,rleft:sc24", kd, &m) &&
         m.src[15][0] == kMouseSource + 1 && m.src[12][0] == kMouseSource + 2 && m.src[11][0] == kMouseSource + 4 &&
         m.src[11][1] == 0x18 && m.src[kRStickLeft][0] == 0x24;
    ok = ok && Format(Kind::kKeyboard, m, kd) == "r1:mouse4+sc18,triangle:mouse2,square:mouse1,rleft:sc24";
    ok = ok && !Parse(Kind::kKeyboard, "square:mouse6", kd, &m) && !Parse(Kind::kPad, "square:mouse1", pd, &m);
    ok = ok && MouseBit(kMouseSource + 1) == 1u && MouseBit(kMouseSource + 2) == 4u && MouseBit(kMouseSource + 3) == 2u;
    // A controller: Cross from the Square button's place, Square from nothing; L2 from R1's place.
    ok = ok && Parse(Kind::kPad, "cross:square,square:none,l2:r1", pd, &m);
    u16 buttons = u16((1u << 15) | (1u << 11));                     // Square and R1 held
    u8 pressure[16] = {};
    pressure[15] = 0xFF;
    pressure[11] = 0x80;
    ApplyPad(m, &buttons, pressure);
    ok = ok && buttons == u16((1u << 14) | (1u << 8) | (1u << 11)) && pressure[14] == 0xFF && pressure[8] == 0x80 &&
         pressure[15] == 0;
    ok = ok && (Duplicates(Kind::kPad, m) & (1u << 8)) && (Duplicates(Kind::kPad, m) & (1u << 11));
    Check(ok, "input: bindings parse, format and move a controller's buttons");
}

// EFU exact (PS2HOST_VU_EFU=exact) against the hardware's own results, and through the interpreter: an ESIN
// microprogram run with the switch on gives the series' bits, with it off libm's.
void VuEfuExactIsTheHardware() {
    struct Row { int index; u32 v[4]; u32 p; };
    static const Row kRows[] = {
#include "vu_efu_hardware.inc"
    };
    int wrong = 0;
    for (const Row& row : kRows) {
        const u32 got = lifted::efu::Exact(row.index, row.v, 2);
        if (got != row.p) {
            if (wrong < 5) std::printf("  EFU 0x%02X (%08X %08X %08X %08X): %08X, hardware %08X\n", row.index,
                                       row.v[0], row.v[1], row.v[2], row.v[3], got, row.p);
            ++wrong;
        }
    }
    Check(wrong == 0 && sizeof kRows / sizeof kRows[0] == 166, "VU: EFU exact gives the hardware's results");
    // esin p, vf1z ; waitp ; mfp.x vf2, p  - vf1 = 3pi/2 (the series' -0.6, libm's -0.99999994: sin of the float nearest 3pi/2).
    const std::uint32_t kNopU = 0x000002FF, kNopL = 0x8000033C, kEnd = 0x40000000;
    const std::uint32_t program[] = {
        0x800007FC | (1u << 11) | (2u << 21), kNopU,   // esin p, vf1z (fs 1, fsf z)
        0x800007BF, kNopU,                             // waitp
        0x8102067C, kNopU,                             // mfp.x vf2, p
        kNopL, kEnd | kNopU,
        kNopL, kNopU};
    u32 results[2] = {};
    for (int exact = 0; exact < 2; ++exact) {
        ps2host::Vu vu(1);
        std::memcpy(vu.micro.data(), program, sizeof program);
        for (u32& lane : vu.regs.vf[1]) lane = 0x4096CBE4u;
        const bool before = lifted::g_efu_exact;
        lifted::g_efu_exact = exact != 0;
        vu.Run(0);
        lifted::g_efu_exact = before;
        results[exact] = vu.regs.vf[2][0];
    }
    if (results[1] != 0xBF1A9934u || results[0] != 0xBF7FFFFFu)
        std::printf("  ESIN 3pi/2: exact %08X (want BF1A9934), libm %08X (want BF7FFFFF)\n", results[1], results[0]);
    Check(results[1] == 0xBF1A9934u && results[0] == 0xBF7FFFFFu, "VU: the interpreter's ESIN follows the EFU switch");
}

// The IOP interpreter against emu.py, the verified R5900 interpreter: one MIPS I
// instruction per vector (engine/tools/iop_vectors.py).
struct CpuVector {
    const char* name;
    u32 word;
    u32 regs[32];
    u8 data[64];
    u32 out[32];
    u32 hi, lo;
    u8 data_out[64];
};

const CpuVector kCpuVectors[] = {
#include "iop_cpu_vectors.inc"
};

void IopInstructionsMatchTheR5900() {
    using namespace ps2host::iop;
    Vm& vm = TheVm();
    int failures = 0;
    for (const CpuVector& v : kCpuVectors) {
        vm.Write(0x00100000u, v.word, 4);
        for (u32 i = 0; i < 64; ++i) vm.Write(0x00100100u + i, v.data[i], 1);
        Context c;
        for (u32 i = 1; i < 32; ++i) c.r[i] = v.regs[i];
        c.hi = v.regs[0];
        c.lo = v.regs[0] ^ 0x5A5A5A5Au;
        c.pc = 0x00100000u;
        c.npc = 0x00100004u;
        vm.Step(c, 1);
        bool ok = c.hi == v.hi && c.lo == v.lo;
        for (u32 i = 1; i < 32; ++i) ok = ok && c.r[i] == v.out[i];
        for (u32 i = 0; i < 64; ++i) ok = ok && vm.Read(0x00100100u + i, 1) == v.data_out[i];
        if (!ok && failures++ < 5) {
            char what[96];
            std::snprintf(what, sizeof what, "IOP %s (0x%08X) matches the R5900", v.name, unsigned(v.word));
            Check(false, what);
        }
    }
    Check(failures == 0, "every IOP instruction vector matches");
}

// Modules compiled ahead of time (ioprecomp.py) run as the interpreter runs
// them: random programs, entered at any word (a thread resumes where its
// quantum ended, in a delay slot too), stopped at any limit - the registers,
// HI/LO, pc and npc, the memory window and the count of instructions the same.
void IopCompiledIsTheInterpreter() {
    using namespace ps2host::iop;
    Vm& vm = TheVm();
    std::size_t count = 0;
    const CompiledModule* modules = IopGeneratedModules(&count);
    constexpr u32 kBase = 0x00100000u, kWindow = 0x00180000u;
    u32 seed = 4242;
    auto next = [&]() { seed = seed * 1664525u + 1013904223u; return seed; };
    int runs = 0, wrong = 0;
    u64 compiled_seen = 0;
    const bool saved = vm.use_compiled;
    for (std::size_t m = 0; m < count; ++m) {
        std::size_t words = 0;
        const std::uint32_t* image = IopGeneratedImage(m, &words);
        for (std::size_t i = 0; i < words; ++i) vm.Write(kBase + 4 * u32(i), image[i], 4);
        std::fill(vm.compiled.begin(), vm.compiled.end(), std::make_pair(nullptr, 0u));
        BindCompiled(vm, modules[m], kBase);
        for (int trial = 0; trial < 12; ++trial) {
            Context start;
            for (u32 r = 1; r < 32; ++r) start.r[r] = next();
            start.r[9] = kWindow;
            start.r[31] = kReturnFromCall;
            start.hi = next();
            start.lo = next();
            const u32 entry = trial == 0 ? 0 : 4 * (next() % u32(words));
            start.pc = kBase + entry;
            // Sometimes as if in a delay slot: the next address elsewhere in the program.
            start.npc = trial % 4 == 3 ? kBase + 4 * (next() % u32(words)) : start.pc + 4;
            const u64 limit = trial % 3 == 0 ? 100000 : 1 + next() % 200;
            u8 window[64];
            for (u8& b : window) b = u8(next());
            Context results[2];
            u8 after[2][64];
            u64 counted[2];
            std::string stopped[2];
            for (int side = 0; side < 2; ++side) {
                for (u32 i = 0; i < 64; ++i) vm.Write(kWindow + i, window[i], 1);
                Context c = start;
                vm.use_compiled = side == 1;
                const u64 before = vm.instructions, compiled_before = vm.compiled_instructions;
                stopped[side].clear();
                try {
                    vm.Step(c, limit);
                } catch (const ps2host::Unimplemented& stop) {
                    // Past the program's end (a branch to its last word, a delay slot entered): what is in
                    // memory there may stop the run - both sides alike, the same message.
                    stopped[side] = stop.what;
                }
                counted[side] = vm.instructions - before;
                if (side == 1) compiled_seen += vm.compiled_instructions - compiled_before;
                results[side] = c;
                for (u32 i = 0; i < 64; ++i) after[side][i] = u8(vm.Read(kWindow + i, 1));
            }
            ++runs;
            bool same = counted[0] == counted[1] && stopped[0] == stopped[1] &&
                        std::memcmp(after[0], after[1], 64) == 0 &&
                        results[0].hi == results[1].hi && results[0].lo == results[1].lo &&
                        results[0].pc == results[1].pc && results[0].npc == results[1].npc;
            for (u32 r = 0; r < 32; ++r) same = same && results[0].r[r] == results[1].r[r];
            if (!same && wrong++ < 5)
                std::fprintf(stderr, "[iop compiled] program %zu entry +%X npc %08X limit %llu: pc %08X/%08X, "
                             "instructions %llu/%llu\n", m, unsigned(entry), unsigned(start.npc),
                             (unsigned long long)limit, unsigned(results[0].pc), unsigned(results[1].pc),
                             (unsigned long long)counted[0], (unsigned long long)counted[1]);
        }
    }
    vm.use_compiled = saved;
    std::fill(vm.compiled.begin(), vm.compiled.end(), std::make_pair(nullptr, 0u));
    char what[128];
    std::snprintf(what, sizeof what, "IOP programs compiled ahead run as interpreted (%d of %d runs differ)", wrong,
                  runs);
    Check(wrong == 0 && runs > 0, what);
    Check(compiled_seen > 0, "IOP compiled code ran");
}

}  // namespace

// A core's sound-data input (a block transfer's PCM): heard at its BVOL in the
// dry mix MMIX lets it into; silent at BVOL 0, and once stopped.
void SpuPlaysItsSoundDataInput() {
    using ps2host::iop::Spu2;
    std::vector<Spu2::u8> pcm(0x800);
    for (int block = 0; block < 2; ++block)
        for (int i = 0; i < 256; ++i) {
            const Spu2::s16 left = 8192, right = -8192;
            std::memcpy(&pcm[block * 0x400 + i * 2], &left, 2);
            std::memcpy(&pcm[block * 0x400 + 0x200 + i * 2], &right, 2);
        }
    auto play = [&](Spu2::u32 bvol, bool stop) {
        Spu2 spu;
        std::vector<Spu2::s16> heard;
        spu.SetOutput([&](const Spu2::s16* frames, Spu2::u32 count) { heard.assign(frames, frames + 2 * count); });
        spu.SetParam(0x0801, 0x00C0);                   // MMIX, core 1: the input, dry
        spu.SetParam(0x0F01, bvol);                     // BVOLL
        spu.SetParam(0x1001, bvol);                     // BVOLR
        spu.SetInput(1, pcm.data(), Spu2::u32(pcm.size()));
        if (stop) spu.SetInput(1, nullptr, 0);
        spu.Advance(1000, [](Spu2::u32) {});
        spu.Advance(11000, [](Spu2::u32) {});           // 10 ms: 480 samples
        return heard;
    };
    const std::vector<Spu2::s16> loud = play(0x7FFF, false);
    Check(loud.size() >= 2 && loud[loud.size() - 2] > 1000 && loud.back() < -1000,
          "SPU2: the sound-data input, left and right");
    const std::vector<Spu2::s16> muted = play(0, false), stopped = play(0x7FFF, true);
    Check(!muted.empty() && muted[muted.size() - 2] == 0 && muted.back() == 0,
          "SPU2: the sound-data input at BVOL 0 is silent");
    Check(!stopped.empty() && stopped.back() == 0, "SPU2: a stopped input is silent");
}

// The cores' routing (PCSX2's mixer): core 0's output is core 1's external
// input, heard at core 1's AVOL (silent at 0); MMIX's external bits (0-3) do
// not let the sound-data input in - its own are 4-7.
void SpuRoutesCore0ThroughCore1() {
    using ps2host::iop::Spu2;
    auto play = [](Spu2::u32 avol) {
        Spu2 spu;
        Spu2::u8 loop[16] = {0x00, 0x07};
        for (int i = 2; i < 16; ++i) loop[i] = 0x11;
        spu.Write(0x5000, loop, 16);
        std::vector<Spu2::s16> heard;
        spu.SetOutput([&](const Spu2::s16* frames, Spu2::u32 count) { heard.assign(frames, frames + 2 * count); });
        spu.SetAddr(0x2000, 0x5000);                // voice 0 of core 0
        spu.SetParam(0x0000, 0x3FFF);
        spu.SetParam(0x0100, 0x3FFF);
        spu.SetParam(0x0200, 0x1000);
        spu.SetParam(0x0300, 0x000F);
        spu.SetParam(0x0400, 0x1FC0);
        spu.SetParam(0x0D01, avol);                 // AVOLL, core 1
        spu.SetParam(0x0E01, avol);
        spu.SetSwitch(0x1800, 1);
        spu.SetSwitch(0x1A00, 1);
        spu.SetSwitch(0x1500, 1);
        spu.Advance(1000, [](Spu2::u32) {});
        spu.Advance(2000, [](Spu2::u32) {});
        return heard.size() == 96 ? int(heard[90]) : -1;
    };
    Check(play(0x7FFF) > 3500, "SPU2: core 0 heard through core 1");
    Check(play(0) == 0, "SPU2: core 0 silent at core 1's AVOL 0");
    std::vector<Spu2::u8> pcm(0x800, 0x40);
    Spu2 spu;
    std::vector<Spu2::s16> heard;
    spu.SetOutput([&](const Spu2::s16* frames, Spu2::u32 count) { heard.assign(frames, frames + 2 * count); });
    spu.SetParam(0x0801, 0x000F);                   // MMIX, core 1: the external input only
    spu.SetInput(1, pcm.data(), Spu2::u32(pcm.size()));
    spu.Advance(1000, [](Spu2::u32) {});
    spu.Advance(2000, [](Spu2::u32) {});
    Check(!heard.empty() && heard.back() == 0, "SPU2: the external bits keep the sound-data input out");
}

// SPEECH (God of War II's voice slider, 2026-12-10): a voice playing SPU RAM tagged speech is scaled by
// SetSpeechGain, an untagged one not; 100 % is the original exactly, and a Write clears the tag.
void SpuScalesSpeechVoices() {
    using ps2host::iop::Spu2;
    auto play = [](bool tag, Spu2::u32 percent, bool rewrite) {
        Spu2 spu;
        Spu2::u8 loop[16] = {0x00, 0x07};
        for (int i = 2; i < 16; ++i) loop[i] = 0x11;
        spu.Write(0x5000, loop, 16);
        if (tag) spu.TagSpeech(0x5000, 16, true);
        if (rewrite) spu.Write(0x5000, loop, 16);
        spu.SetSpeechGain(percent);
        std::vector<Spu2::s16> heard;
        spu.SetOutput([&](const Spu2::s16* frames, Spu2::u32 count) { heard.assign(frames, frames + 2 * count); });
        spu.SetAddr(0x2000, 0x5000);
        spu.SetParam(0x0000, 0x3FFF);
        spu.SetParam(0x0100, 0x3FFF);
        spu.SetParam(0x0200, 0x1000);
        spu.SetParam(0x0300, 0x000F);
        spu.SetParam(0x0400, 0x1FC0);
        spu.SetParam(0x0D01, 0x7FFF);
        spu.SetParam(0x0E01, 0x7FFF);
        spu.SetSwitch(0x1800, 1);
        spu.SetSwitch(0x1A00, 1);
        spu.SetSwitch(0x1500, 1);
        spu.Advance(1000, [](Spu2::u32) {});
        spu.Advance(2000, [](Spu2::u32) {});
        return heard.size() == 96 ? int(heard[90]) : -1;
    };
    const int plain = play(false, 100, false), plain_200 = play(false, 200, false);
    const int speech_100 = play(true, 100, false), speech_200 = play(true, 200, false), speech_50 = play(true, 50, false);
    Check(plain > 1000 && plain_200 == plain && speech_100 == plain, "SPU2 speech: untagged voices and 100 % as before");
    Check(speech_200 > plain * 19 / 10 && speech_50 > plain * 4 / 10 && speech_50 < plain * 6 / 10,
          "SPU2 speech: a tagged voice at 200 % and 50 %");
    Check(play(true, 200, true) == plain, "SPU2 speech: a Write over it clears the tag");
}

// A voice's samples go through the hardware's Gaussian interpolation, whose
// four taps sum to 0x7F80, not 0x8000: a block of 4096s plays as ~4080 (4095
// through linear interpolation, as before).
void SpuInterpolatesAsTheHardware() {
    using ps2host::iop::Spu2;
    Spu2 spu;
    Spu2::u8 loop[16] = {0x00, 0x07};
    for (int i = 2; i < 16; ++i) loop[i] = 0x11;
    spu.Write(0x5000, loop, 16);
    std::vector<Spu2::s16> heard;
    spu.SetOutput([&](const Spu2::s16* frames, Spu2::u32 count) { heard.assign(frames, frames + 2 * count); });
    spu.SetAddr(0x2000, 0x5000);
    spu.SetParam(0x0000, 0x3FFF);
    spu.SetParam(0x0100, 0x3FFF);
    spu.SetParam(0x0200, 0x1000);
    spu.SetParam(0x0300, 0x000F);
    spu.SetParam(0x0400, 0x1FC0);
    spu.SetSwitch(0x1800, 1);
    spu.SetSwitch(0x1A00, 1);
    spu.SetSwitch(0x1500, 1);
    spu.Advance(1000, [](Spu2::u32) {});
    spu.Advance(2000, [](Spu2::u32) {});
    Check(heard.size() == 96 && heard[90] >= 4070 && heard[90] <= 4088,
          "SPU2: a voice's samples through the Gaussian table");
}

// The reverb runs at 24 kHz, its input and output resampled by the hardware's
// half-band FIR: a 1.5 kHz tone through it, its 24 kHz image (22.5 kHz) below
// -40 dB of the tone. A step's output held for two samples left it at -20 dB.
void SpuReverbHasNoImage() {
    using ps2host::iop::Spu2;
    std::vector<Spu2::u8> pcm(0x1000);              // 1,024 samples: 32 periods of 1.5 kHz
    for (int block = 0; block < 4; ++block)
        for (int i = 0; i < 256; ++i) {
            const double t = double(block * 256 + i) / 48000.0;
            const Spu2::s16 s = Spu2::s16(8000.0 * std::sin(2.0 * 3.14159265358979 * 1500.0 * t));
            std::memcpy(&pcm[block * 0x400 + i * 2], &s, 2);
            std::memcpy(&pcm[block * 0x400 + 0x200 + i * 2], &s, 2);
        }
    Spu2 spu;
    std::vector<Spu2::s16> heard;
    spu.SetOutput([&](const Spu2::s16* frames, Spu2::u32 count) { heard.insert(heard.end(), frames, frames + 2 * count); });
    spu.SetParam(0x0801, 0x0030);                   // MMIX, core 1: the input, wet only
    spu.SetParam(0x0F01, 0x7FFF);
    spu.SetParam(0x1001, 0x7FFF);
    Check(spu.SetEffectAttr(1, 0x101, 0x3FFF, 0x3FFF, 0, 0) == 0, "SPU2: the Room preset on core 1");
    spu.SetCoreAttr(0x3, 1);                        // SD_CORE_EFFECT_ENABLE, core 1
    spu.SetInput(1, pcm.data(), Spu2::u32(pcm.size()));
    spu.Advance(1000, [](Spu2::u32) {});
    spu.Advance(1000 + 300000, [](Spu2::u32) {});   // 300 ms
    auto bin = [&](double hz) {
        double re = 0, im = 0;
        const std::size_t from = heard.size() / 2 - 9600;
        for (std::size_t k = 0; k < 9600; ++k) {
            const double w = 2.0 * 3.14159265358979 * hz * double(k) / 48000.0;
            re += heard[2 * (from + k)] * std::cos(w);
            im += heard[2 * (from + k)] * std::sin(w);
        }
        return std::sqrt(re * re + im * im);
    };
    const double tone = bin(1500), image = bin(22500);
    Check(tone > 1e5, "SPU2: the reverb passes the tone");
    Check(image < tone * 0.01, "SPU2: the reverb's output has no 24 kHz image");
}

// The input's half-buffer interrupt comes from where the SPU2 plays: each half
// begun stops the Advance there (the IOP refills the half before it is read
// again), InputHalf says which half plays, and PlayedUs where it stopped.
void SpuInputInterruptsAtEachHalf() {
    using ps2host::iop::Spu2;
    std::vector<Spu2::u8> pcm(0x1000);              // two halves of 512 samples
    Spu2 spu;
    Spu2::u32 played = 0;
    spu.SetOutput([&](const Spu2::s16*, Spu2::u32 count) { played += count; });
    spu.SetInput(1, pcm.data(), Spu2::u32(pcm.size()));
    std::vector<Spu2::u32> halves;
    auto half = [&](Spu2::u32 core) { halves.push_back(spu.InputHalf(core)); };
    spu.Advance(1000, [](Spu2::u32) {}, half);
    spu.Advance(1000 + 30000, [](Spu2::u32) {}, half);  // 30 ms: 1,440 samples due
    Check(played == 512 && halves.size() == 1 && halves[0] == 1, "SPU2: the input stops at its second half");
    Check(spu.PlayedUs() < 1000 + 30000, "SPU2: an input's stop leaves the rest owed");
    spu.Advance(1000 + 30000, [](Spu2::u32) {}, half);
    spu.Advance(1000 + 30000, [](Spu2::u32) {}, half);
    Check(played == 1440 && halves.size() == 2 && halves[1] == 0, "SPU2: the rest played, a half at a time");
}

void SpuDecodesAdpcmAndPlaysAVoice() {
    using ps2host::iop::Spu2;
    // Shift 0, filter 0: a nibble is the sample's top four bits.
    Spu2::u8 block[16] = {0x00, 0x00, 0x81};
    Spu2::s32 out[28], older = 0, old = 0;
    Spu2::DecodeBlock(block, out, &older, &old);
    Check(out[0] == 4096 && out[1] == -32768 && out[2] == 0, "ADPCM: shift 0, filter 0");
    // Filter 1 predicts 60/64 of the previous sample.
    Spu2::u8 predicted[16] = {0x1C};
    older = 0;
    old = 64;
    Spu2::DecodeBlock(predicted, out, &older, &old);
    Check(out[0] == 60, "ADPCM: filter 1 predicts from the previous sample");

    // A voice looping one block of 4096s, at full volume once its attack is done.
    Spu2 spu;
    Spu2::u8 loop[16] = {0x00, 0x07};
    for (int i = 2; i < 16; ++i) loop[i] = 0x11;
    spu.Write(0x5000, loop, 16);
    std::vector<Spu2::s16> heard;
    spu.SetOutput([&](const Spu2::s16* frames, Spu2::u32 count) { heard.assign(frames, frames + 2 * count); });
    spu.SetAddr(0x2000, 0x5000);                    // SSA, voice 0 of core 0
    spu.SetParam(0x0000, 0x3FFF);                   // VOLL
    spu.SetParam(0x0100, 0x3FFF);                   // VOLR
    spu.SetParam(0x0200, 0x1000);                   // pitch: 48 kHz
    spu.SetParam(0x0300, 0x000F);                   // ADSR1: fastest attack, full sustain
    spu.SetParam(0x0400, 0x1FC0);                   // ADSR2: sustain holds
    spu.SetSwitch(0x1800, 1);                       // VMIXL
    spu.SetSwitch(0x1A00, 1);                       // VMIXR
    spu.SetSwitch(0x1500, 1);                       // KON
    auto none = [](Spu2::u32) {};
    spu.Advance(1000, none);
    spu.Advance(2000, none);                        // 48 samples
    Check(heard.size() == 96, "SPU2: a millisecond is 48 stereo frames");
    Check(heard.size() == 96 && heard[90] > 3500 && heard[90] < 4200 && heard[91] == heard[90],
          "SPU2: a voice sounds at its volume");
    Check(spu.GetSwitch(0x1700) & 1, "SPU2: ENDX after the loop's end");
    Check(spu.GetParam(0x0500) == 0x7FFF, "SPU2: ENVX after the attack");
    // A sweep: VOLL 0xA020 (linear, decreasing, rate 0x20 - a step of 64 a
    // sample) fades the voice from where it was to nothing in about 512
    // samples; VOLR stays. Burnout 3 quiets the voices it leaves running so:
    // played at full volume instead, a race's twenty of them clipped.
    spu.SetParam(0x0000, 0xA020);
    spu.Advance(3000, none);                        // 48 samples on
    const int fading = heard[90];
    spu.Advance(15000, none);                       // 576 more
    Check(fading > 2500 && fading < heard[91], "SPU2: a decreasing sweep lowers the volume from where it was");
    Check(heard[2 * 575] == 0 && heard[2 * 575 + 1] > 3500, "SPU2: the sweep reaches silence, the other side plays on");
    Check(spu.GetParam(0x0600) == 0, "SPU2: VOLXL, the current volume, is the sweep's");

    // Wet-only voices need their capture buffers even with reverb disabled.
    // Burnout 3 DMA-reads this mix to process the player's engine sound.
    Spu2 captured;
    captured.Write(0x5000, loop, 16);
    std::vector<Spu2::s16> capture_output;
    captured.SetOutput([&](const Spu2::s16* frames, Spu2::u32 count) { capture_output.assign(frames, frames + 2 * count); });
    captured.SetAddr(0x2000, 0x5000);
    captured.SetParam(0x0000, 0x3FFF);
    captured.SetParam(0x0100, 0x3FFF);
    captured.SetParam(0x0200, 0x1000);
    captured.SetParam(0x0300, 0x000F);
    captured.SetParam(0x0400, 0x1FC0);
    captured.SetSwitch(0x1900, 1);
    captured.SetSwitch(0x1B00, 1);
    captured.SetSwitch(0x1500, 1);
    captured.SetAddr(0x1F00, 0x2820);
    captured.SetAddr(0x1F01, 0x2820);
    captured.SetCoreAttr(0x04, 1);
    captured.SetCoreAttr(0x05, 1);
    unsigned capture_irqs = 0;
    auto capture_irq = [&](Spu2::u32 core) { capture_irqs |= 1u << core; };
    captured.Advance(1000, capture_irq);
    captured.Advance(2000, capture_irq);
    // The interrupt (IRQA 0x2820: the ring's 16th sample) ends the batch
    // there, for the IOP to answer it; the rest plays on the next Advance.
    Check(capture_output.size() == 2 * 17, "SPU2: a batch stops at the sample its interrupt came on");
    captured.Advance(2000, capture_irq);
    auto capture_sample = [&](unsigned address) {
        Spu2::u8 bytes[2]; captured.Read(address, bytes, 2);
        return int(Spu2::s16(unsigned(bytes[0]) | unsigned(bytes[1]) << 8));
    };
    Check(capture_sample(0x2800 + 94) > 3500 && capture_sample(0x2C00 + 94) > 3500,
          "SPU2: wet capture is written at 48 kHz without audible reverb");
    Check(capture_sample(0x2000 + 94) == 0 && capture_sample(0x2400 + 94) == 0 &&
          capture_output.back() == 0, "SPU2: a wet-only voice does not leak into the dry output");
    Check(capture_irqs == 3, "SPU2: both cores see a capture-buffer write at their IRQA");
    captured.Advance(12000, none);                  // Fill the complete ring before fading.
    captured.SetParam(0x0000, 0);
    captured.SetParam(0x0100, 0);
    captured.Advance(14000, none);                  // 624 samples total: wrapped at 512
    Check(capture_sample(0x2800 + 94) == 0 && capture_sample(0x2C00 + 94) == 0 &&
          capture_sample(0x2800 + 400) > 3500,
          "SPU2: 512-sample captures wrap and retain the unoverwritten part");
    // Voice 1 and 3 taps are before voice volume and mix routing.
    captured.SetAddr(0x2002, 0x5000);
    captured.SetParam(0x0202, 0x1000);
    captured.SetParam(0x0302, 0x000F);
    captured.SetParam(0x0402, 0x1FC0);
    captured.SetSwitch(0x1500, 2);
    captured.Advance(15000, none);
    Check(capture_sample(0x0800 + 300) > 3500,
          "SPU2: the raw voice-1 tap captures post-envelope audio at zero volume");

    // B3ROUTE returns planar, signed PCM to core 1's input RAM. BVOL is
    // signed 16-bit (unlike a voice volume's signed 15-bit fixed mode).
    Spu2 pcm;
    std::vector<Spu2::s16> pcm_output;
    pcm.SetOutput([&](const Spu2::s16* frames, Spu2::u32 count) { pcm_output.assign(frames, frames + 2 * count); });
    std::vector<Spu2::u8> pcm_data(0x800);
    for (unsigned i = 0; i < 512; ++i) {
        pcm_data[i*2] = 0x10; pcm_data[i*2+1] = 0x27;     // left: +10000
        pcm_data[0x400+i*2] = 0xF0; pcm_data[0x401+i*2] = 0xD8; // right: -10000
    }
    pcm.Write(0x4800, pcm_data.data(), unsigned(pcm_data.size()));
    pcm.SetParam(0x0801, 0x0C0);                   // PCM directly to both speakers
    pcm.SetParam(0x0F81, 0x7FFF);
    pcm.SetParam(0x1081, 0x4000);
    pcm.Advance(1000, none); pcm.Advance(2000, none);
    Check(pcm_output[90] > 9900 && pcm_output[90] < 10000 &&
          pcm_output[91] >= -5000 && pcm_output[91] < -4900,
          "SPU2: planar PCM input plays at independent signed 16-bit volumes");
    Check(pcm.GetParam(0x0801) == 0x0C0 && pcm.GetParam(0x0F81) == 0x7FFF &&
          pcm.GetParam(0x1081) == 0x4000, "SPU2: input parameters read back");
    pcm.SetParam(0x0801, 0x040);                   // gate off only the left input
    pcm.Advance(3000, none);
    Check(pcm_output[90] == 0 && pcm_output[91] < -4900,
          "SPU2: MMIX gates PCM separately on each side");
    pcm.SetParam(0x0801, 0x0C0);
    pcm.SetParam(0x0F81, 0x8000);                  // negative unity, not a sweep
    pcm.SetParam(0x1081, 0);
    pcm.Advance(4000, none);
    Check(pcm_output[90] < -9900 && pcm_output[91] == 0,
          "SPU2: signed PCM volume can invert or silence the input");
    pcm.Advance(15000, none);                     // crosses the 512-sample ring
    Check(pcm_output[900] < -9900 && pcm_output[901] == 0,
          "SPU2: PCM input wraps at 512 samples");

    // Host engine gain changes only returned PCM, with a 5 ms ramp. The
    // guest's samples and volume registers remain untouched.
    pcm.SetParam(0x0F81, 0x7FFF);
    pcm.SetParam(0x1081, 0x7FFF);
    pcm.Advance(16000, none);
    const int unity_left = pcm_output[90], unity_right = pcm_output[91];
    pcm.SetInputVolume(1, 50);
    pcm.Advance(25000, none);
    Check(pcm_output[700] >= 4990 && pcm_output[700] <= 5000 &&
          pcm_output[701] >= -5000 && pcm_output[701] <= -4990,
          "SPU2: host PCM gain halves both channels after the ramp");
    pcm.SetInputVolume(1, 0);
    pcm.Advance(35000, none);
    Check(pcm_output[0] > 0 && pcm_output[700] == 0 && pcm_output[701] == 0,
          "SPU2: gain fades smoothly to silence");
    pcm.SetInputVolume(1, 200);
    pcm.Advance(45000, none);
    Check(pcm_output[700] >= 19980 && pcm_output[700] <= 20000,
          "SPU2: host PCM gain can boost to 200 percent");
    pcm.SetInputVolume(1, 100);
    pcm.Advance(55000, none);
    Check(pcm_output[700] == unity_left && pcm_output[701] == unity_right,
          "SPU2: 100 percent preserves the original PCM exactly");
    Spu2::u8 retained[2] = {};
    pcm.Read(0x4800, retained, 2);
    Check(retained[0] == 0x10 && retained[1] == 0x27 &&
          pcm.GetParam(0x0F81) == 0x7FFF,
          "SPU2: host gain preserves guest input RAM and BVOL");

    // Voices (traffic/effects/music) remain audible with player PCM muted.
    Spu2::u8 traffic[16] = {0x00, 0x07};
    for (int i = 2; i < 16; ++i) traffic[i] = 0x11;
    pcm.Write(0x5000, traffic, 16);
    pcm.SetAddr(0x2001, 0x5000);
    pcm.SetParam(0x0001, 0x3FFF);
    pcm.SetParam(0x0101, 0x3FFF);
    pcm.SetParam(0x0201, 0x1000);
    pcm.SetParam(0x0301, 0x000F);
    pcm.SetParam(0x0401, 0x1FC0);
    pcm.SetParam(0x0801, 0x0CC0);
    pcm.SetSwitch(0x1801, 1);
    pcm.SetSwitch(0x1A01, 1);
    pcm.SetSwitch(0x1501, 1);
    pcm.SetInputVolume(1, 0);
    pcm.Advance(70000, none);
    Check(pcm_output[1000] > 3500 && pcm_output[1001] > 3500,
          "SPU2: PCM mute does not mute the other ADPCM voices");

    // The reverb: one loud sample sent only to it (VMIXEL/VMIXER, not the dry
    // mix) comes out later, and keeps coming out after the voice has ended.
    Spu2 wet;
    Spu2::u8 burst[16] = {0x00, 0x01};              // loop end, no repeat: one block, then silence
    for (int i = 2; i < 16; ++i) burst[i] = 0x77;   // 28 loud samples (the envelope rises through them)
    wet.Write(0x5000, burst, 16);
    std::vector<Spu2::s16> tail;
    wet.SetOutput([&](const Spu2::s16* frames, Spu2::u32 count) { tail.assign(frames, frames + 2 * count); });
    wet.SetAddr(0x2000, 0x5000);
    wet.SetParam(0x0000, 0x3FFF);
    wet.SetParam(0x0100, 0x3FFF);
    wet.SetParam(0x0200, 0x1000);
    wet.SetParam(0x0300, 0x000F);
    wet.SetParam(0x0400, 0x1FC0);
    wet.SetSwitch(0x1900, 1);                       // VMIXEL
    wet.SetSwitch(0x1B00, 1);                       // VMIXER
    Check(wet.SetEffectAttr(0, 0x101, 0x3FFF, 0x3FFF, 0, 0) == 0, "SPU2: the Room preset, its work area cleared");
    wet.SetCoreAttr(0x2, 1);                        // SD_CORE_EFFECT_ENABLE
    wet.SetSwitch(0x1500, 1);
    wet.Advance(1000, none);
    wet.Advance(201000, none);                      // 200 ms
    int loud_late = 0;
    for (std::size_t i = 2 * 4800; i < tail.size(); ++i) loud_late += std::abs(int(tail[i])) > 8;
    Check(tail.size() == 2 * 9600 && tail[0] == 0, "SPU2: nothing dry");
    Check(loud_late > 100, "SPU2: the reverb's tail, long after the sound ended");
    Check(wet.SetEffectAttr(0, 10, 0, 0, 0, 0) == -1, "SPU2: no eleventh preset");
}

// Two overlays loaded at the same address: a call runs the function of the one
// whose code is in memory, and FlushCache makes a call look again.
int g_overlay_ran = 0;
void OverlayA(lifted::Context&) { g_overlay_ran = 1; }
void OverlayB(lifted::Context&) { g_overlay_ran = 2; }

void OverlaysRunWhatIsLoaded() {
    static const ps2host::FunctionEntry a[] = {{0x00500000u, OverlayA, "a", 16u}};
    static const ps2host::FunctionEntry b[] = {{0x00500000u, OverlayB, "b", 16u}};
    static const u32 a_checks[] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
    static const u32 b_checks[] = {0x55555555u, 0x66666666u, 0x77777777u, 0x88888888u};
    static const ps2host::OverlayEntry overlays[] = {
        {"a", 0x00500000u, 0x00500100u, a, 1, a_checks},
        {"b", 0x00500000u, 0x00500100u, b, 1, b_checks},
    };
    ps2host::RegisterOverlays(overlays, 2);
    ps2host::Memory& m = ps2host::GuestMemory();
    lifted::Context c{};
    for (int i = 0; i < 4; ++i) m.Write(0x00500000u + 4 * i, b_checks[i], 4);
    ps2host::CodeChanged();
    ps2host::Dispatch(c, 0x00500000u);
    Check(g_overlay_ran == 2, "overlays: the loaded one's function runs");
    for (int i = 0; i < 4; ++i) m.Write(0x00500000u + 4 * i, a_checks[i], 4);
    ps2host::CodeChanged();
    ps2host::Dispatch(c, 0x00500000u);
    Check(g_overlay_ran == 1, "overlays: another loaded over it, and flushed: its function runs");
    m.Write(0x00500000u, 0u, 4);
    ps2host::CodeChanged();
    bool refused = false;
    try {
        ps2host::Dispatch(c, 0x00500000u);
    } catch (const ps2host::Unimplemented&) {
        refused = true;
    }
    Check(refused, "overlays: code neither overlay's is not run as either");
    ps2host::RegisterOverlays(nullptr, 0);
}

// Relocatable overlays (design 7d, 2026-11-12): a function is found by its whole code wherever the game loaded
// it - two that share their first 16 bytes (ZOE's stage stubs share a prologue) told apart by the rest; a
// copy that differs anywhere, or a FlushCache after other code went there, is not run as it.
void RelocatablesRunWhereverLoaded() {
    static const ps2host::FunctionEntry a[] = {{0x01F00000u, OverlayA, "a", 32u}};
    static const ps2host::FunctionEntry b[] = {{0x01F10000u, OverlayB, "b", 32u}};
    static u8 a_code[32], b_code[32];
    for (int i = 0; i < 32; ++i) a_code[i] = b_code[i] = u8(0x40 + i);
    b_code[31] = 0xEE;                              // the same first 31 bytes
    static const ps2host::RelocatableEntry entries[] = {{"a", &a[0], a_code}, {"b", &b[0], b_code}};
    ps2host::RegisterRelocatables(entries, 2);
    ps2host::Memory& m = ps2host::GuestMemory();
    lifted::Context c{};
    auto load = [&](u32 at, const u8* code) {
        for (u32 i = 0; i < 32; ++i) m.Write(at + i, code[i], 1);
        ps2host::CodeChanged();
    };
    g_overlay_ran = 0;
    load(0x00A61B40u, b_code);
    ps2host::Dispatch(c, 0x00A61B40u);
    Check(g_overlay_ran == 2, "relocatables: b's code at a heap address runs b's translation");
    load(0x00FEBBE0u, a_code);
    ps2host::Dispatch(c, 0x00FEBBE0u);
    Check(g_overlay_ran == 1, "relocatables: a's code elsewhere runs a's (the last byte tells them apart)");
    load(0x00A61B40u, a_code);
    ps2host::Dispatch(c, 0x00A61B40u);
    Check(g_overlay_ran == 1, "relocatables: other code loaded and flushed at the same address: its own runs");
    m.Write(0x00A61B40u + 16, 0u, 1);
    ps2host::CodeChanged();
    bool refused = false;
    try {
        ps2host::Dispatch(c, 0x00A61B40u);
    } catch (const ps2host::Unimplemented&) {
        refused = true;
    }
    Check(refused, "relocatables: a copy that differs in one byte is not run as either");
    ps2host::RegisterRelocatables(nullptr, 0);
}

// A CHD (v5, uncompressed hunks of 3 sectors, unit 2048 - a DVD image's) read as the image it holds: its sectors,
// across hunks, and its size (libchdr; the last hunk padded).
void ChdReadsAsTheImage() {
    using ps2host::kSectorSize;
    const u32 sectors = 10, hunk = 3 * kSectorSize, hunks = (sectors * kSectorSize + hunk - 1) / hunk;
    std::vector<u8> image(std::size_t(sectors) * kSectorSize);
    for (std::size_t i = 0; i < image.size(); ++i) image[i] = u8(i * 7 + i / kSectorSize);
    auto be32 = [](std::vector<u8>& v, u32 x) {
        for (int b = 3; b >= 0; --b) v.push_back(u8(x >> (8 * b)));
    };
    auto be64 = [&](std::vector<u8>& v, u64 x) {
        be32(v, u32(x >> 32));
        be32(v, u32(x));
    };
    std::vector<u8> chd = {'M', 'C', 'o', 'm', 'p', 'r', 'H', 'D'};
    be32(chd, 124);
    be32(chd, 5);
    for (int i = 0; i < 4; ++i) be32(chd, 0);            // no codec: uncompressed
    be64(chd, image.size());                            // logical bytes
    be64(chd, 124);                                     // the map
    be64(chd, 0);                                       // no metadata
    be32(chd, hunk);
    be32(chd, kSectorSize);
    chd.resize(124, 0);                                 // (the hashes)
    const u32 first = (124 + 4 * hunks + hunk - 1) / hunk;
    for (u32 h = 0; h < hunks; ++h) be32(chd, first + h);
    chd.resize(std::size_t(first) * hunk, 0);
    chd.insert(chd.end(), image.begin(), image.end());
    chd.resize(std::size_t(first + hunks) * hunk, 0);
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "ps2host_test.chd";
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(chd.data()), std::streamsize(chd.size()));
    }
    ps2host::Disc disc;
    Check(disc.Open(path.string()) && disc.IsOpen(), "chd: opened");
    Check(disc.Sectors() == sectors, "chd: its image's sectors");
    std::vector<u8> got(std::size_t(4) * kSectorSize);
    Check(disc.Read(2, 4, got.data()) && std::memcmp(got.data(), &image[2 * kSectorSize], got.size()) == 0,
          "chd: sectors read across hunks as the image's");
    Check(disc.Read(9, 1, got.data()) && std::memcmp(got.data(), &image[9 * kSectorSize], kSectorSize) == 0,
          "chd: the last sector (its hunk padded)");
    Check(!disc.Read(10, 1, got.data()), "chd: past the end");
    disc.Open("");
    std::error_code e;
    std::filesystem::remove(path, e);
}

// The settings' file read past a UTF-8 byte order mark: its first line's key is the setting's, not the mark's
// (ps2-port-engine 90281dd; then the run's settings again: none, and nowhere to write them).
void SettingsReadPastAByteOrderMark() {
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "ps2host_settings_bom.ini";
    {
        std::ofstream out(path, std::ios::binary);
        out << "\xEF\xBB\xBF" "disc=C:\\games\\disc.iso\r\nfullscreen=on\r\n";
    }
    ps2host::LoadSettings(path.string());
    Check(ps2host::Setting("disc") == "C:\\games\\disc.iso", "settings: the first key after a byte order mark");
    Check(ps2host::Setting("fullscreen") == "on", "settings: a line after it, its CR trimmed");
    ps2host::LoadSettings("");
    std::error_code e;
    std::filesystem::remove(path, e);
}

// SPR_FROM in destination chain mode: the tags in the scratchpad send their quadwords where each says, to the end
// tag. Nothing was copied before (God of War II's skinning matrices: stale palettes, stretched objects).
void ScratchpadDestinationChain() {
    ps2host::InstallDevices();
    ps2host::Memory& m = ps2host::GuestMemory();
    const u32 spr = 0x70000000u;
    auto tag = [&](u32 at, u32 qwc, u32 id, u32 address) {
        m.Write(spr + at, u64(qwc | id << 28) | u64(address) << 32, 8);
        m.Write(spr + at + 8, 0, 8);
    };
    tag(0x00, 2, 1, 0x00100000u);                                       // cnt: 2 quadwords
    for (u32 k = 0; k < 8; ++k) m.Write(spr + 0x10 + 4 * k, 0xA0 + k, 4);
    tag(0x30, 1, 7, 0x00100200u);                                       // end: 1 quadword elsewhere
    for (u32 k = 0; k < 4; ++k) m.Write(spr + 0x40 + 4 * k, 0xB0 + k, 4);
    for (u32 k = 0; k < 0x60; k += 4) m.Write(0x00100000u + k, 0, 4);
    m.Write(0x1000D080u, 0, 4);                                         // SADR
    m.Write(0x1000D020u, 0, 4);                                         // QWC
    m.Write(0x1000D010u, 0, 4);                                         // MADR
    m.Write(0x1000D000u, 0x104, 4);                                     // STR, chain
    bool ok = true;
    for (u32 k = 0; k < 8; ++k) ok = ok && u32(m.Read(0x00100000u + 4 * k, 4)) == 0xA0 + k;
    for (u32 k = 0; k < 4; ++k) ok = ok && u32(m.Read(0x00100200u + 4 * k, 4)) == 0xB0 + k;
    Check(ok, "SPR_FROM destination chain: each tag's quadwords reach its ADDR");
    Check(u32(m.Read(0x1000D010u, 4)) == 0x00100210u && u32(m.Read(0x1000D080u, 4)) == 0x50u &&
              (u32(m.Read(0x1000D000u, 4)) & 0x100u) == 0,
          "SPR_FROM destination chain: MADR, SADR after the end tag, STR clear");
}

/* The EE FPU's inline forms (generated.h) give the out-of-line forms' bits: random patterns and the edges - zeros,
   denormals, exponent 255, results near FLT_MIN, FLT_MAX and 2**128, cancellations. */
void EeFpuInlineMatchesOutOfLine() {
    if (!generated::g_ee_fpu_inline) return;        // (PS2RT_EE_ROUND_NEAREST / PS2RT_EE_FPU_SLOW: nothing inline)
    static const u32 edges[] = {0x00000000u, 0x80000000u, 0x00000001u, 0x807FFFFFu, 0x00800000u, 0x80800000u,
                                0x3F800000u, 0xBF800000u, 0x3F800001u, 0x7F7FFFFFu, 0xFF7FFFFFu, 0x7F800000u,
                                0xFF800000u, 0x7FFFFFFFu, 0x5F800000u, 0x1F800000u, 0x20000000u, 0x3F7FFFFFu,
                                0x4B800000u, 0x33800000u, 0x7F000000u, 0x00FFFFFFu, 0x3EAAAAABu, 0xC0490FDBu};
    std::uint64_t x = 0x9E3779B97F4A7C15ull;
    auto next = [&] {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        const u32 r = u32(x);
        switch ((x >> 40) & 7u) {
            case 0: return edges[(x >> 44) % (sizeof edges / sizeof edges[0])];
            case 1: return (r & 0x807FFFFFu) | (u32(0x60u + ((x >> 48) & 0x3Fu)) << 23);   // near 2**-30..2**33
            case 2: return (r & 0x807FFFFFu) | (u32(0xF0u + ((x >> 48) & 0x0Fu)) << 23);   // near the top
            case 3: return (r & 0x807FFFFFu) | (u32(0x00u + ((x >> 48) & 0x0Fu)) << 23);   // near the bottom
            default: return r;
        }
    };
    int bad = 0;
    for (int i = 0; i < 2000000 && bad < 5; ++i) {
        const u32 a = next(), b = next(), c = next();
        const bool ok = generated::FloatAdd(a, b) == generated::FloatAddSlow(a, b) &&
                        generated::FloatSub(a, b) == generated::FloatSubSlow(a, b) &&
                        generated::FloatSub(a, a) == generated::FloatSubSlow(a, a) &&
                        generated::FloatMul(a, b) == generated::FloatMulSlow(a, b) &&
                        generated::FloatMulAdd(c, a, b) == generated::FloatMulAddSlow(c, a, b) &&
                        generated::FloatMulSub(c, a, b) == generated::FloatMulSubSlow(c, a, b) &&
                        generated::FloatValue(a) == generated::FloatValueSlow(a);
        if (!ok) {
            std::printf("  EE FPU inline differs: a %08X b %08X c %08X\n", unsigned(a), unsigned(b), unsigned(c));
            ++bad;
        }
    }
    Check(bad == 0, "the EE FPU's inline forms give the out-of-line forms' bits");
}

int main() {
    // The tests check the host as it ships: diagnosis switches a run's environment may carry (port.py runs them in
    // it) are cleared first - PS2HOST_SPU_NO_MIX made twelve SPU2 tests fail (P1's A/B, 2026-12-02).
    for (const char* name : {"PS2HOST_SPU_NO_MIX", "PS2HOST_SPU_NO_REVERB", "PS2HOST_SPU_LOG", "PS2HOST_SPU_STATS",
                             "PS2HOST_CORE_HINTS", "PS2HOST_SPU_INPUT_DUMP"}) {
#if defined(_WIN32)
        _putenv_s(name, "");
#else
        unsetenv(name);
#endif
    }
    SettingsReadPastAByteOrderMark();
    EeFpuInlineMatchesOutOfLine();
    GsAntialiasesTriangleEdges();
    GuestBlankRateIsTheSettings();
    VuClampLanesKeepsTheSign();
    SurroundDecodesEachSourceToItsSpeaker();
    ClutLoadReadsOnlyItsBlocks();
    RecompOptionsPagesNavigate();
    ChdReadsAsTheImage();
    OverlaysRunWhatIsLoaded();
    RelocatablesRunWhereverLoaded();
    MirrorsReachTheSameRam();
    LoadsExtendAsTheEeDoes();
    OutsideMemoryFaults();
    ScratchpadAndHooks();
    BiosIsReadOnly();
    Kseg1ReachesDeviceRegisters();
    DiscFindsFilesByPath();
    DubLineOnlyWithASecondVoice();
    GameTextsDrawWhereAsked();
    WideWritesReachEveryWordsHook();
    VifSkipsDataAndAppliesMaskPath3();
    DmaChainsAreWalked();
    GsLayoutsArePermutations();
    GsDrawsASprite();
    GsFogsTowardsFogcol();
    GsLoadsACsm2Clut();
    GsReusesCsm1Cluts();
    Path3GoesOneGroupPerWindow();
    VifUnpacksInRunsAsWordByWord();
    GsKeepsAFlatDepthExact();
    GsFillsTopLeft();
    GsTakesImagesInBlocks();
    GsTouchCoversTheBlocksWritten();
    ConsoleClockIsJapans();
    GsTakesRegisterPacketsInBlocks();
    TexturePackNamesAsPcsx2();
#if PS2HOST_VULKAN
    GpuMemorySwizzlesAsTheGs();
    GpuScaledColourTransfersAsTheGs();
    RenderResolutionStepsAsTheXboxPorts();
    GpuDecodesTexturesAsTheGs();
#endif
    VifRunsMicroprogramsOnAVu();
    MemoryCardKeepsSaves();
    PromptIcons();
    McservKeepsSaves();
    CdReadsDvdDualInfo();
    DiscFindsLayer1Files();
    GsReportsItsEvents();
    DbcmanAnswersTheDiscsVersion();
    VuLanesAreTheModel();
    VuAdderDropsAFarSmallerOperand();
    VuCompiledIsTheInterpreter();
#if PS2RT_VU_SSE
    // On a thread of its own, as the EE's: the macro ops restore the mode their thread had at its first one
    // (ps2rt::OwnFpModes), and this thread's tests change it in between.
    std::thread(MacroChainIsItsOpsOneAtATime).join();
#endif
    VuFastIsTheExactButFlags();
    VuTimingIsVisible();
    VuFlagsOfAResultIntoVf0();
    VuMaxKeepsADenormal();
    VuEfuExactIsTheHardware();
    BindingsReadWriteAndMove();
    VifV3WritesTheNextComponent();
    MmiLanesAreScalar();
    IpuDecodesAndRetriesCleanly();
    ScratchpadDestinationChain();
    IopInstructionsMatchTheR5900();
    IopCompiledIsTheInterpreter();
    SpuDecodesAdpcmAndPlaysAVoice();
    SpuPlaysItsSoundDataInput();
    SpuInputInterruptsAtEachHalf();
    SpuReverbHasNoImage();
    SpuInterpolatesAsTheHardware();
    SpuRoutesCore0ThroughCore1();
    SpuScalesSpeechVoices();
    std::printf(g_failures ? "host tests: %d failed\n" : "host tests: all passed\n", g_failures);
    return g_failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
