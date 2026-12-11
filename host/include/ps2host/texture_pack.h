#pragma once
/* Texture packs: PCSX2's texture replacements, used as PCSX2 uses them.

   A pack is a folder of .dds and .png files - in folders of their own if it
   likes; only a file's name counts - each named for the texture it replaces
   as PCSX2 names it (GSTextureReplacements.cpp): XXH3 hashes of the texture's
   GS memory and of its CLUT, its region, and its format and size -

     <texture>-<bits>.dds              <texture>-<clut>-<bits>.dds
     <texture>-r<w>x<h>-<bits>.dds     <texture>-<clut>-r<w>x<h>-<bits>.dds

   hashes in hex, bits PSM | TW << 6 | TH << 10 (TCC at bit 14, ignored) |
   TEXA's TA0 << 15, AEM << 23, TA1 << 24 for 24- and 16-bit formats. The
   hash covers what PCSX2's HashTextureLevel does: a texture's blocks as GS
   memory holds them, or its texels expanded (16- and 24-bit formats, a
   region, one smaller than a block) - so a pack made for PCSX2 replaces the
   same textures here.

   Files are read in the background, the first time their texture is drawn:
   the texture as the game has it until then (a frame or two). */

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ps2host/gs.h"

namespace ps2host {
namespace texture_pack {

/* A replacement as the renderer takes it (GsRenderer::UploadReplacement),
   under its file's `id`: RGBA8 (format 0; alpha as the GS's, 0x80 is 1.0, as
   PCSX2's packs have it) or BC1, BC2, BC3, BC7 (1-4) as the DDS stores them;
   `levels` largest first, one after another in `data`. A PNG's levels below
   the first are made here; a DDS has the ones it has (as PCSX2). */
struct Image {
    std::uint64_t id = 0;
    std::uint32_t format = 0, width = 0, height = 0, levels = 1;
    std::vector<std::uint8_t> data;
};
enum Format : std::uint32_t { kRgba8 = 0, kBc1 = 1, kBc2 = 2, kBc3 = 3, kBc7 = 4 };

/* Whether the GPU takes block-compressed images; if not, DDS files are
   decoded to RGBA8 as they are read. */
void SetBlockCompression(bool on);

/* Which texture: PCSX2's TextureName, as its file names spell it. */
struct Name {
    std::uint64_t texture = 0, clut = 0;
    std::uint32_t region_w = 0, region_h = 0;
    std::uint32_t bits = 0;
    bool operator==(const Name& o) const {
        return texture == o.texture && clut == o.clut && region_w == o.region_w && region_h == o.region_h &&
               bits == o.bits;
    }
    std::string Text() const;           // as a file is named, without its extension
};

/* The pack in `directory` (and its folders): the files it has, by name. The
   number of them; 0 for none or no such folder. */
std::size_t Open(const std::string& directory);
std::size_t Count();

/* Whether replacements are drawn (Tab, the "texture_pack" setting). Each
   change bumps Generation: textures the game has already drawn come back as
   it has them, or replaced. */
bool Enabled();
void SetEnabled(bool on);
std::uint64_t Generation();

/* PCSX2's name for the texture TEX0 describes, CLAMP's region of it, with
   TEXA, from `memory` - and `clut`, the GS model's 256 entries (Gs::Clut). */
Name NameOf(const gs::Memory& memory, std::uint64_t tex0, std::uint64_t clamp, std::uint64_t texa,
            const std::uint32_t* clut);

/* The replacement for `name`: an override's, or the pack's (when it is on);
   null if there is none - or while its file is still being read (asked for
   here: `*pending` says so; a later call has it). */
std::shared_ptr<const Image> Find(const Name& name, bool* pending);

/* A game's own replacements (overrides), beside any pack and drawn whether
   the pack is on or not: the PNG `png` (alpha as the GS's, 0x80 opaque) for
   the texture `name` names - spelt as a pack file's name, without its
   extension; null clears that one. A PNG passed again (the same pointer) is
   not decoded again. False for a name or PNG that cannot be read. Each
   change bumps Generation. */
bool SetOverride(const std::string& name, const std::uint8_t* png, std::size_t bytes);
/* An override a game draws itself: its pixels (RGBA8 as a PNG's, rows top
   down, alpha as the GS's) as an image, its smaller levels made - kept to
   use (SetOverride below) as often as the game likes, no work again. */
std::shared_ptr<const Image> MakeImage(std::vector<std::uint32_t> rgba, std::uint32_t width, std::uint32_t height);
/* That image for the texture `name` names (as SetOverride's PNG); null
   clears it. False for a name that cannot be read. */
bool SetOverride(const std::string& name, std::shared_ptr<const Image> image);
void ClearOverrides();

/* Parts of a texture painted over (keyboard & mouse prompts, prompts.h: a game's button symbols as cells of an
   atlas - God of War II's shell texture): the texture `name` names is decoded as the game has it, then each
   cell's rectangle (texels of level 0) holds these pixels instead - RGBA8, rows top down, alpha as the GS's (0x80
   opaque). Empty clears. Each change bumps Generation (the texture comes back once). False for a name that
   cannot be read or a cell whose pixels are not w x h. */
struct Cell {
    std::uint32_t x = 0, y = 0, w = 0, h = 0;
    std::vector<std::uint32_t> rgba;
};
bool SetCells(const std::string& name, std::vector<Cell> cells);
/* The cells for `name` (the bridge's, after a decode); false for none. */
bool CellsFor(const Name& name, std::vector<Cell>* out);
/* The cells painted into `pixels` (width x height, level 0 at the top). */
void PaintCells(const std::vector<Cell>& cells, std::vector<std::uint32_t>* pixels, std::uint32_t width,
                std::uint32_t height);

/* Whether anything could be replaced: overrides, or a pack that is on. Inline, one flag kept up to date by
   Open, SetEnabled and the overrides (asked for every texture lookup: 1 % of the GS thread as a call). */
namespace detail {
extern std::atomic<bool> g_active;
}  // namespace detail
inline bool Active() { return detail::g_active.load(std::memory_order_relaxed); }
/* Whether a texture of these bits (PSM | TW << 6 | TH << 10) could be: the
   cheap test before NameOf's hashing. */
bool Wanted(std::uint32_t bits);
/* The same for a port's own overrides and cells alone (SetOverride, SetCells - prompt icons), not a pack's files:
   a texture of these bits is then named even where the GPU holds its newest blocks (read back first). */
bool OverrideWanted(std::uint32_t bits);
/* Whether a texture of these bits at this TBP is read back for its name (above): any of its class, unless every
   override of the class is pinned (ReadBackOnlyAt) - then only at their TBPs. */
bool ReadBack(std::uint32_t bits, std::uint32_t tbp);
/* An override (SetOverride's name) read back only where the game keeps it - its TBPs: for a mapped texture whose
   size and format the world's textures share (God of War II's 3D Circle sign, 64x64 T4). Empty: anywhere again.
   Elsewhere it is named from the CPU's copy as any texture is. */
bool ReadBackOnlyAt(const std::string& name, const std::vector<std::uint32_t>& tbps);

/* The draws of the texture `name` names in another colour (prompts::TintTexture - God of War II's orange ring around
   its 3D Circle sign, coloured by its vertices alone): each vertex's RGB becomes `rgb` (0xRRGGBB) times its own
   brightness (its largest channel) over `reference`, at most 255 - the shading kept, the hue the tint's. Negative
   clears. Pinned with ReadBackOnlyAt as an override is. Each change bumps Generation. False for a bad name. */
bool SetTint(const std::string& name, std::int32_t rgb, std::uint32_t reference = 0x80);
/* The tint for `name` (the bridge's, when it names a texture): its RGB, `*reference` its reference; -1 none. */
std::int32_t TintFor(const Name& name, std::uint32_t* reference);

}  // namespace texture_pack
}  // namespace ps2host
