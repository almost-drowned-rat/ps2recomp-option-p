/*
 * Button prompts in the player's device's icons (Option P, the maintainer 2026-12-09: "wie auch die maus +
 * keyboard steuerung teil von option p", then a template a controller family): a prompt shows the key, mouse
 * button or controller button BOUND to that input (BUTTON MAPPING) in its device's icons (Template, below) - a
 * PlayStation controller keeps the game's own symbols.
 *
 * The icons: Kenney Input Prompts 1.5A - "Keyboard & Mouse/Default" (and for the mouse's side buttons two made for
 * Option P from its mouse, only where a side button is bound), its Xbox Series, Steam Deck and Nintendo
 * Switch 2 sets (CC0, LICENSES/Kenney-Input-Prompts-CC0.txt) - built in from engine/data/prompts/<template>. A
 * port only says where its prompts are:
 *  - its own menus ask IconFor(input) and draw it (GameText::image; null: the pad's symbol, as before);
 *  - the game's own prompt pictures: MapTexture(name, input) - each a texture of its own, named as a texture
 *    pack's file (PCSX2's) - or MapCell (a cell of an atlas); in a template other than the game's it is drawn as
 *    the icon (texture_pack.h), else as the game has it. Game pictures are never shipped: only the icons.
 * Update runs each window pump (window.cpp): it follows the device and the bindings.
 */

#ifndef PS2HOST_PROMPTS_H
#define PS2HOST_PROMPTS_H

#include <cstdint>
#include <string>
#include <vector>

namespace ps2host {
enum class ControllerFamily : std::uint8_t;     // (run.h)
namespace prompts {

/* An icon: RGBA8 as a PNG's (rows top down, alpha 0-255), at the set's size. */
struct Icon {
    std::vector<std::uint32_t> rgba;
    std::uint32_t width = 0, height = 0;
    std::string name;                       // its file's name, without ".png" (keyboard_k, mouse_left, ...)
};

/* The icons a prompt is drawn in (the maintainer 2026-12-09, a template a device family): the game's own symbols
   for a PlayStation controller (a PS2 port's own system: never replaced) and any other unknown one; keyboard and
   mouse - the bound key's; an Xbox controller - Kenney's Xbox Series; a Steam Controller (Steam Deck too) - the
   Xbox Series icons, with Kenney's Steam Deck back grips L4 R4 L5 R5, Quick Access and Steam button where one of
   those is bound (bind::PadExtraSource; the maintainer's correction 2026-12-09); a Nintendo
   controller - Kenney's Nintendo Switch 2 console buttons. Followed from the device pressed last; forced (each set
   shown without its controller - "auf ansage ein template laden") by PS2HOST_PROMPT_ICONS or pc_settings.ini
   prompt_icons = auto | keyboard | xbox | steam | switch2 | playstation (the game's own). */
enum class Template { kGame, kKeyboard, kXbox, kSteam, kSwitch2 };
Template CurrentTemplate();
/* A controller template's icon of input `input` (0-15 the DualShock 2's by place, 16 on bind::kExtra* - the Steam
   template's grips, Quick Access, guide); null: none in that template. */
struct Icon;
const Icon* IconOfInput(Template t, int input);
/* A controller's button (a binding's source: bind::PadSource / PadExtraSource) in that controller's family's
   template - or the forced template's (PS2HOST_PROMPT_ICONS, prompt_icons); null for the game's own (a PlayStation
   controller: the port draws its symbol of the source's input). BUTTON MAPPING's rows. */
const Icon* IconOfPadSource(ControllerFamily family, std::uint16_t src);

/* Whether keyboard and mouse are the template now. */
bool KeyboardActive();
/* Whether the port replaces any of the game's button symbols (symbol colours, plates, mapped textures or cells):
   RECOMP OPTIONS' BUTTON ICONS line shows only then. */
bool IconsUsed();

/* The icon for DualShock 2 input `input` (0 select ... 15 square, the bits of BoundButtonsNow; bind::kStick*
   for the keyboard's left-stick keys) in the current template: the key or mouse button bound to it, or the
   controller's button bound to it (BUTTON MAPPING, by place) in that controller's set; null for the game's own
   symbols or nothing bound. The pointer stays valid. */
const Icon* IconFor(int input);

/* The icon for a key or mouse source as bindings name them (input_bind.h); null for one without an icon. */
const Icon* IconOfSource(std::uint16_t src);

/* Bumped whenever what IconFor gives may change (device, bindings): a port redraws its legend then. */
std::uint64_t Generation();

/* The game's own prompt picture: the texture `name` (a pack file's name, without its extension) stands for
   input `input`. In a template other than the game's it is drawn as IconFor(input). */
void MapTexture(const std::string& name, int input);
/* A button symbol that is a cell of a texture (an atlas: God of War II's shell texture): the rectangle x, y, w, h
   (texels) of the texture `name` stands for `input`. In a template other than the game's IconFor(input) is drawn
   there instead, scaled to the cell (texture_pack::SetCells); the rest of the texture stays the game's. */
void MapCell(const std::string& name, std::uint32_t x, std::uint32_t y, std::uint32_t w, std::uint32_t h, int input);
/* A part of a prompt drawn in the game's colour by its vertices alone (God of War II's orange ring around its 3D
   Circle sign, P1 2026-12-11): in a template other than the game's, while it has an icon for `input`, the draws of
   the texture `name` take that icon's colour (TintOf) - each vertex's brightness (its largest channel, `reference`
   full) kept (texture_pack::SetTint). The game's template: as the game has it. Pin it with ReadBackOnlyAt where its
   class is common. */
/* Which of the icon's colours: kFace its outline or face colour; kBackground its dark fill (the maintainer
   2026-12-11, God of War II's ring: "in die selbe farbe des hintergrundes" - the ring merges into the icon's disc). */
enum class TintSource { kFace, kBackground };
void TintTexture(const std::string& name, int input, std::uint32_t reference = 0x80,
                 TintSource source = TintSource::kFace);
/* The colour TintTexture gives for `input` now (0xRRGGBB); -1 no icon. */
std::int32_t TintOf(int input, TintSource source = TintSource::kFace);
/* A prompt's part drawn WITHOUT a texture in one colour (God of War II's 3D Circle sign: its orange ring, ~100 small
   flat triangles of C9530B - P1 2026-12-11): in a template other than the game's, while it has an icon for `input`,
   untextured draws of exactly `rgb` (0xRRGGBB, any alpha) no larger than 64 GS pixels either way take TintOf(input,
   source) - alpha kept, drawn as before otherwise (not dropped). Negative `input` clears that colour. */
void TintColour(std::uint32_t rgb, int input, TintSource source = TintSource::kFace);
/* The bridge's: the colour an untextured draw of r, g, b takes now (0xRRGGBB); -1 none. */
std::int32_t ColourTintOf(std::uint8_t r, std::uint8_t g, std::uint8_t b);
void ClearTextures();

/* A game's button symbols drawn WITHOUT a texture (God of War II, P1 2026-12-09: its shell text's inline
   [XButton] ... and its QTE discs - flat triangles of one colour, fading in through darker tints of it, with a
   black edge): the port names each symbol's colour (0xRRGGBB, its full brightness) and input. While the template has
   an icon for that input, the GPU bridge drops such 2D draws (untextured, no depth test) of that colour or a darker
   tint of it - and near-black ones inside where a symbol was the frame before (its edge) - and the icon is drawn
   in their place: square, centred on them, `scale` times their size (1.25: over a disc behind it), as opaque as
   they were (fades and pulses as the game's). Empty: none. */
struct SymbolColour {
    std::uint32_t rgb;
    int input;
};
/* `base_rgb`: the colour of an untextured base the game draws under each symbol (God of War II's dark disc of
   points, 0x141414 - not concentric with the symbol): such draws touching a symbol are dropped too and taken into
   its place, so the icon is centred on the base and `scale` is of the base; -1 none. */
void SetSymbolColours(const std::vector<SymbolColour>& colours, float scale = 1.25f, std::int32_t base_rgb = -1);
/* More bases (P1 2026-12-09: God of War II's scrolls put a TEXTURED stone disc, vertex colour 0x535353, under their
   symbols): each a colour (+-6), `textured` whether a textured draw of that vertex colour counts too - dropped and
   taken in as base_rgb's. Replaces the list (base_rgb stays one of them). */
struct SymbolBase {
    std::uint32_t rgb;
    bool textured;
};
void SetSymbolBases(const std::vector<SymbolBase>& bases);
/* The bridge's: whether a draw of this colour is a symbols' base (textured: one a textured base may be). */
bool SymbolBaseOf(bool textured, std::uint8_t r, std::uint8_t g, std::uint8_t b);

/* A game's LETTERED plates (God of War II, P1 2026-12-09: the tutorial's inline [L1], the colossus' "L1 + R1",
   "R1 HALTEN"): an untextured plate of one colour, a rim (a small texture) round it, and on it white letters - cells
   of a font atlas the game's other text uses too (so no MapCell: every "R" would go). The port names the plate's
   colour, the rim's texture, the letters' colour, each letter's cell in its atlas and the labels they spell; a plate
   whose letters spell a label is dropped whole (plate, rim, letters) while the template has an icon for the label's
   input, the icon drawn on it - from the frame after its spelling was read (one frame of the game's first).
   Textures by where they are: TBP (blocks), PSM, TW x TH as TEX0 has them. Letters elsewhere (the game's other text,
   other colours) are never touched. */
struct PlateTexture {
    std::uint32_t tbp, psm, width, height;
    /* Its texels' hash - a texture pack name's first part (texture_pack::Name::texture) - where the game uploads it
       wherever there is room (God of War II's shell font: TBP 3580, 3700, 3800 ... P1 2026-12-09): set, the texture
       is known by PSM, TW x TH and this, its TBP ignored (the bridge hashes a candidate once a frame a TBP). */
    std::uint64_t hash = 0;
};
struct PlateLetter {
    PlateTexture atlas;
    std::uint32_t x, y, w, h;               // the letter's cell (texels)
    char letter;
};
struct PlateLabel {
    std::string text;                       // the letters left to right ("L1")
    int input;
};
struct PlateRule {
    std::uint32_t plate_rgb = 0;            // the plate's colour (any alpha, +-6)
    std::vector<PlateTexture> rims;         // its rim's textures (drawn touching it)
    std::uint32_t letter_rgb = 0x808080;    // the letters' colour (+-6)
    std::int32_t shadow_rgb = -1;           // their shadow's (the same cells, another colour: dropped, not read), -1 none
    std::vector<PlateLetter> letters;
    std::vector<PlateLabel> labels;
    float scale = 1.0f;                     // the icon's side: the plate box's larger side times this
};
void SetPlateRules(const std::vector<PlateRule>& rules);
/* Bases known by their TEXTURE, not their vertex colour (P1 2026-12-10: God of War II's title, difficulty and load
   screens put a grey textured disc - T8 64x64, vertex colour 666666 there, 808080 on the load screen, which every
   plain texture has - under each symbol, a pixel right of the dark base: it stuck out beside the icon). A draw of one
   of these textures touching a symbol's place (the frame before's) is dropped - and only dropped: never taken into
   the place, the icon stays centred where it was. Replaces the list. */
void SetSymbolBaseTextures(const std::vector<PlateTexture>& textures);
/* The bridge's: whether a textured draw's texture is one of SetSymbolBaseTextures' (`texels_hash` asked only where
   a hashed one could be it). */
bool SymbolBaseTextureOf(std::uint32_t tbp, std::uint32_t psm, std::uint32_t tw, std::uint32_t th,
                         std::uint64_t (*texels_hash)(void*) = nullptr, void* hash_context = nullptr);
/* A port's function setting its symbol colours, bases and plate rules (SetSymbolColours / SetSymbolBases /
   SetPlateRules), registered from a static initializer - only the pointer kept (order-safe) - so the engine can set
   them where none of the port's code runs: --gs-replay, before its first frame (P1 2026-12-09: a capture's plates
   replayed with the rules and their [plate] lines). InstallRegisteredRules: calls it, if any (true then). */
void RegisterRules(void (*install)());
bool InstallRegisteredRules();

/* The bridge's side (gpu_bridge.cpp) of plates: what a 2D draw is to a rule (0 nothing, 1 a plate piece, 2 a rim,
   3 a letter - its letter in *letter, 4 a letter's shadow; `rule` which), its texels' rectangle (textured) given; and a label's input
   (-1 none, or no icon for it now). */
/* `texels_hash` (may be null): the draw's texture's hash (PlateTexture::hash), asked only where a hashed texture
   could be it. */
int PlateKindOf(bool textured, std::uint32_t tbp, std::uint32_t psm, std::uint32_t tw, std::uint32_t th,
                std::uint8_t r, std::uint8_t g, std::uint8_t b, float u0, float v0, float u1, float v1, int* rule,
                char* letter, std::uint64_t (*texels_hash)(void*) = nullptr, void* hash_context = nullptr);
int PlateInputOf(int rule, const std::string& text);
float PlateScale(int rule);

/* The bridge's side (gpu_bridge.cpp): whether any symbol is wanted now (cheap); which input an untextured draw of
   this colour is (-1 none, -2 a symbol's black edge); a frame's symbols, where they were drawn (GS pixels, after
   XYOFFSET), handed over at its end. -3: the symbols' base's colour. */
bool SymbolsWanted();
int SymbolInputOf(std::uint8_t r, std::uint8_t g, std::uint8_t b);
struct SymbolPlace {
    int input;
    float x0, y0, x1, y1;
    std::uint8_t alpha;         // the GS's: 0x80 opaque
    float scale = 0;            // the icon's side to the place's larger side (0: SetSymbolColours')
    /* A lettered plate's whole box: the icon's drawn part (its alpha's bounds - a shoulder button's art is a wide
       shape in a square canvas) fitted into the box, its shape kept, times `scale` (P1 2026-12-09: in a square the
       scroll's RB showed at half the plate). */
    bool fit = false;
};
void PublishSymbols(std::vector<SymbolPlace> places);

/* Each window pump (window.cpp): follows the device and the bindings, sets or clears the overrides. */
void Update();

}  // namespace prompts
}  // namespace ps2host

#endif  /* PS2HOST_PROMPTS_H */
