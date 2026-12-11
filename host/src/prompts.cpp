/*
 * Button prompts in the player's device's icons (prompts.h).
 */

#include "ps2host/prompts.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>

#include "ps2host/gs.h"
#include "ps2host/input_bind.h"
#include "ps2host/run.h"
#include "ps2host/settings.h"
#include "ps2host/texture_pack.h"

#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#include "stb_image.h"          // (its implementation: texture_pack.cpp)

namespace ps2host {
namespace prompts {

namespace {

struct PromptFile {
    const char* name;
    const unsigned char* bytes;
    std::size_t size;
};
#include "prompts_kbm.inc"

/* The icons dark (the maintainer 2026-12-09, every template: "standardmaessig das schwarze icon mit weisser
   schrift"): Kenney ships them white-filled (the letter cut out) and as an outline (white border and letter, the
   inside clear) - made at load from both: the shape (either's alpha, holes closed - a flood from outside) near-black,
   the outline drawn over it (white; an Xbox face's own colour where its outline is Kenney's coloured one), and the
   filled icon's red (a mouse button's pressed part) over that. An icon without an outline stays as Kenney has it. */
void MakeDark(Icon* icon, const std::vector<u32>& outline) {
    const u32 w = icon->width, h = icon->height;
    const std::size_t n = std::size_t(w) * h;
    if (outline.size() != n) return;
    auto alpha = [&](std::size_t i) { return std::max(icon->rgba[i] >> 24, outline[i] >> 24); };
    // Outside: clear pixels reached from the border through clear pixels.
    std::vector<u8> outside(n, 0);
    std::vector<std::size_t> todo;
    auto seed = [&](std::size_t i) {
        if (!outside[i] && alpha(i) < 128) outside[i] = 1, todo.push_back(i);
    };
    for (u32 x = 0; x < w; ++x) seed(x), seed(std::size_t(h - 1) * w + x);
    for (u32 y = 0; y < h; ++y) seed(std::size_t(y) * w), seed(std::size_t(y) * w + w - 1);
    while (!todo.empty()) {
        const std::size_t i = todo.back();
        todo.pop_back();
        const u32 x = u32(i % w), y = u32(i / w);
        if (x > 0) seed(i - 1);
        if (x + 1 < w) seed(i + 1);
        if (y > 0) seed(i - w);
        if (y + 1 < h) seed(i + w);
    }
    std::vector<u32> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        // The dark shape (its edge as soft as Kenney's), then the outline over it, then the filled icon's red.
        float a = outside[i] ? float(alpha(i)) / 255.0f : 1.0f;
        a *= 235.0f / 255.0f;
        float r = 20, g = 20, b = 20;
        const u32 o = outline[i];
        const float oa = float(o >> 24) / 255.0f;
        r = r * (1 - oa) + float(o & 0xFF) * oa, g = g * (1 - oa) + float(o >> 8 & 0xFF) * oa,
        b = b * (1 - oa) + float(o >> 16 & 0xFF) * oa;
        a = a + oa * (1 - a);
        const u32 f = icon->rgba[i];
        if ((f >> 24) > 128 && (f & 0xFF) > 150 && (f >> 8 & 0xFF) < 120) r = float(f & 0xFF), g = float(f >> 8 & 0xFF),
            b = float(f >> 16 & 0xFF), a = std::max(a, float(f >> 24) / 255.0f);
        out[i] = u32(r + 0.5f) | u32(g + 0.5f) << 8 | u32(b + 0.5f) << 16 | u32(a * 255.0f + 0.5f) << 24;
    }
    icon->rgba = std::move(out);
}

// Every icon, decoded once (a set of ~200 small PNGs: a few milliseconds), then only read.
const std::map<std::string, Icon>& Icons() {
    static std::map<std::string, Icon> icons;
    static std::once_flag once;
    std::call_once(once, [] {
        std::map<std::string, std::vector<u32>> outlines;       // "<folder>/<name>" -> its _outline's texels
        for (const PromptFile& f : kPromptFiles) {
            if (!f.name) break;                 // (the table's end: none at all while no set is chosen)
            int w = 0, h = 0, channels = 0;
            unsigned char* data = stbi_load_from_memory(f.bytes, int(f.size), &w, &h, &channels, 4);
            if (!data) continue;
            std::vector<u32> texels(std::size_t(w) * h);
            std::memcpy(texels.data(), data, texels.size() * 4);
            stbi_image_free(data);
            const std::string full = f.name;
            static const std::string kOutline = "_outline";
            if (full.size() > kOutline.size() && full.compare(full.size() - kOutline.size(), kOutline.size(), kOutline) == 0) {
                outlines[full.substr(0, full.size() - kOutline.size())] = std::move(texels);
                continue;
            }
            Icon icon;
            const char* slash = std::strchr(f.name, '/');
            icon.name = slash ? slash + 1 : f.name;            // (the file's own name: "kbm/keyboard_k" -> keyboard_k)
            icon.width = u32(w);
            icon.height = u32(h);
            icon.rgba = std::move(texels);
            icons.emplace(full, std::move(icon));
        }
        for (auto& [name, icon] : icons) {
            auto found = outlines.find(name);
            if (found != outlines.end()) MakeDark(&icon, found->second);
        }
    });
    return icons;
}

// An icon by its folder (the template: kbm, xbox, steam, switch2) and file name.
const Icon* Named(const char* folder, const char* name) {
    const auto& icons = Icons();
    auto found = icons.find(std::string(folder) + "/" + name);
    return found == icons.end() ? nullptr : &found->second;
}
const Icon* Named(const char* name) { return Named("kbm", name); }

// The controller templates' files: each DualShock 2 input by place (0 select ... 15 square).
// Then a controller's extras (bind::PadExtraSource - 16 on): only the Steam template has them.
const char* const kInputFiles[bind::kPadControls + bind::kPadExtras] = {
    "select", "l3", "r3", "start", "up", "right", "down", "left", "l2", "r2", "l1", "r1", "triangle", "circle",
    "cross", "square", "l4", "r4", "l5", "r5", "quickaccess", "guide"};

// A set-1 scan code (0xE0xx the extended keys) as the icon set's files are named (engine/data/prompts/kbm).
const char* KeyIconName(u16 code) {
    static const struct { u16 code; const char* name; } kNames[] = {
        {0x01, "keyboard_escape"}, {0x0E, "keyboard_backspace"}, {0x0F, "keyboard_tab"}, {0x1C, "keyboard_enter"},
        {0x1D, "keyboard_ctrl"}, {0x2A, "keyboard_shift"}, {0x36, "keyboard_shift"}, {0x38, "keyboard_alt"},
        {0x39, "keyboard_space"}, {0x3A, "keyboard_capslock"}, {0x45, "keyboard_numlock"},
        {0x46, "keyboard_scroll_lock"}, {0x57, "keyboard_f11"}, {0x58, "keyboard_f12"},
        {0xE048, "keyboard_arrow_up"}, {0xE050, "keyboard_arrow_down"}, {0xE04B, "keyboard_arrow_left"},
        {0xE04D, "keyboard_arrow_right"}, {0xE01C, "keyboard_numpad_enter"}, {0xE01D, "keyboard_ctrl"},
        {0xE038, "keyboard_alt"}, {0xE047, "keyboard_home"}, {0xE04F, "keyboard_end"}, {0xE049, "keyboard_page_up"},
        {0xE051, "keyboard_page_down"}, {0xE052, "keyboard_insert"}, {0xE053, "keyboard_delete"},
        {0x0C, "keyboard_minus"}, {0x0D, "keyboard_equals"}, {0x1A, "keyboard_bracket_open"},
        {0x1B, "keyboard_bracket_close"}, {0x27, "keyboard_semicolon"}, {0x28, "keyboard_apostrophe"},
        {0x29, "keyboard_tilde"}, {0x2B, "keyboard_slash_back"}, {0x33, "keyboard_comma"},
        {0x34, "keyboard_period"}, {0x35, "keyboard_slash_forward"}};
    for (const auto& k : kNames)
        if (k.code == code) return k.name;
    static const char* const kDigits[] = {"keyboard_1", "keyboard_2", "keyboard_3", "keyboard_4", "keyboard_5",
                                          "keyboard_6", "keyboard_7", "keyboard_8", "keyboard_9", "keyboard_0"};
    static const char* const kRow1[] = {"keyboard_q", "keyboard_w", "keyboard_e", "keyboard_r", "keyboard_t",
                                        "keyboard_y", "keyboard_u", "keyboard_i", "keyboard_o", "keyboard_p"};
    static const char* const kRow2[] = {"keyboard_a", "keyboard_s", "keyboard_d", "keyboard_f", "keyboard_g",
                                        "keyboard_h", "keyboard_j", "keyboard_k", "keyboard_l"};
    static const char* const kRow3[] = {"keyboard_z", "keyboard_x", "keyboard_c", "keyboard_v", "keyboard_b",
                                        "keyboard_n", "keyboard_m"};
    static const char* const kF[] = {"keyboard_f1", "keyboard_f2", "keyboard_f3", "keyboard_f4", "keyboard_f5",
                                     "keyboard_f6", "keyboard_f7", "keyboard_f8", "keyboard_f9", "keyboard_f10"};
    if (code >= 0x02 && code <= 0x0B) return kDigits[code - 0x02];
    if (code >= 0x10 && code <= 0x19) return kRow1[code - 0x10];
    if (code >= 0x1E && code <= 0x26) return kRow2[code - 0x1E];
    if (code >= 0x2C && code <= 0x32) return kRow3[code - 0x2C];
    if (code >= 0x3B && code <= 0x44) return kF[code - 0x3B];
    return nullptr;
}

// The controller the player pressed last (Update: a button newly down or a stick pushed far): its binding's name
// and its family - the template its prompts are drawn in.
std::mutex g_controller_lock;
std::string g_controller_name;
std::atomic<int> g_controller_family{int(ControllerFamily::kOther)};
std::atomic<int> g_template{int(Template::kGame)};

// A forced template (the maintainer 2026-12-09: "auf ansage ein template laden" - each set shown without its
// controller): PS2HOST_PROMPT_ICONS, else pc_settings.ini prompt_icons; auto (or none) follows the device.
Template Forced(bool* forced) {
    const char* env = std::getenv("PS2HOST_PROMPT_ICONS");
    const std::string v = env ? std::string(env) : Setting("prompt_icons", "auto");
    *forced = true;
    if (v == "keyboard") return Template::kKeyboard;
    if (v == "xbox") return Template::kXbox;
    if (v == "steam") return Template::kSteam;
    if (v == "switch2") return Template::kSwitch2;
    if (v == "game" || v == "playstation") return Template::kGame;
    *forced = false;
    return Template::kGame;
}

// The template now: forced, or the device's - the keyboard's, or the last controller's family's (a PlayStation
// controller and any other: the game's own symbols).
// BUTTON ICONS (the maintainer 2026-12-10: "ob stock icons, xbox, steam, oder nintendo icons gezeigt werden sollen
// ... im ui wechseln"): prompt_icons from the menu or the ini picks the CONTROLLER's set - keyboard and mouse,
// pressed last, still show their keys. PS2HOST_PROMPT_ICONS forces a template whatever the device (the tests).
Template Current() {
    bool forced = false;
    const Template t = Forced(&forced);
    if (forced && (std::getenv("PS2HOST_PROMPT_ICONS") || t == Template::kKeyboard)) return t;
    if (LastInputDevice() == InputDevice::kKeyboard) return Template::kKeyboard;
    if (forced) return t;
    if (LastInputDevice() != InputDevice::kController) return Template::kGame;
    switch (ControllerFamily(g_controller_family.load(std::memory_order_relaxed))) {
        case ControllerFamily::kXbox: return Template::kXbox;
        case ControllerFamily::kSteam: return Template::kSteam;
        case ControllerFamily::kSwitch: return Template::kSwitch2;
        default: return Template::kGame;
    }
}

const char* Folder(Template t) {
    // Xbox and Steam one set (the maintainer 2026-12-10: "wir kombinieren steam und xbox. wir benennen steam zu xbox
    // um und streichen xbox"): the Steam folder's - Xbox Series faces, the Steam Deck's extras only where bound.
    return t == Template::kXbox || t == Template::kSteam ? "steam" : t == Template::kSwitch2 ? "switch2" : nullptr;
}

// What the icons hang on: the template, the keyboard's binding and the controller's.
u64 Signature() {
    u64 h = 0x9E3779B97F4A7C15ull * u64(1 + g_template.load(std::memory_order_relaxed));
    const bind::Map& km = bind::KeyboardMap();
    for (int c = 0; c < bind::kControls; ++c)
        for (int i = 0; i < bind::kSources; ++i) h = (h ^ km.src[c][i]) * 0x100000001B3ull;
    std::string name;
    {
        std::lock_guard<std::mutex> hold(g_controller_lock);
        name = g_controller_name;
    }
    if (!name.empty()) {
        const bind::Map& pm = bind::PadMap(name);
        for (int c = 0; c < bind::kPadControls; ++c)
            for (int i = 0; i < bind::kSources; ++i) h = (h ^ pm.src[c][i]) * 0x100000001B3ull;
    }
    for (char ch : name) h = (h ^ u8(ch)) * 0x100000001B3ull;
    return h;
}

// The last controller pressed (each window pump): newly down buttons or a stick pushed well off centre.
void FollowControllers() {
    static std::map<u32, u16> before;
    for (const HostDevice& d : WindowControllers()) {
        HostPadState pad;
        if (!WindowControllerPad(d.id, &pad)) continue;
        bool pushed = false;
        for (int i = 0; i < 4; ++i) pushed = pushed || std::abs(int(pad.sticks[i]) - 0x80) > 0x50;
        u16& was = before[d.id];
        const bool pressed = (pad.buttons & ~was) != 0 || pushed;
        was = pad.buttons;
        if (!pressed) continue;
        std::lock_guard<std::mutex> hold(g_controller_lock);
        g_controller_name = d.name;
        g_controller_family.store(int(d.family), std::memory_order_relaxed);
    }
}

std::atomic<u64> g_generation{1};
std::atomic<u64> g_signature{0};

std::mutex g_textures_lock;
std::map<std::string, int> g_textures;          // MapTexture's: texture name -> input
struct CellMap {
    u32 x, y, w, h;
    int input;
};
std::map<std::string, std::vector<CellMap>> g_cells;    // MapCell's: texture name -> its cells
struct TintMap {
    int input;
    u32 reference;
    TintSource source;
};
std::map<std::string, TintMap> g_tints;                 // TintTexture's: texture name -> its tint

// An icon's colour (TintTexture), of its opaque texels the most common (5 bits a channel), averaged - 0xRRGGBB: its
// face (the texels not of the dark fill, MakeDark's: its outline, an Xbox face's colour) or its background (that
// fill's).
std::int32_t IconColour(const Icon& icon, TintSource source) {
    const bool background = source == TintSource::kBackground;
    std::map<u32, std::pair<u32, u64>> buckets;       // 15-bit colour -> count, sum of R | G | B (21 bits each)
    for (const u32 c : icon.rgba) {
        const u32 r = c & 0xFF, g = c >> 8 & 0xFF, b = c >> 16 & 0xFF;
        if ((c >> 24) < 0xC0 || (std::max({r, g, b}) < 0x60) != background) continue;
        auto& [count, sum] = buckets[(r >> 3) | (g >> 3) << 5 | (b >> 3) << 10];
        ++count;
        sum += u64(r) | u64(g) << 21 | u64(b) << 42;
    }
    if (buckets.empty()) return background ? 0x141414 : 0xFFFFFF;
    auto best = buckets.begin();
    for (auto it = buckets.begin(); it != buckets.end(); ++it)
        if (it->second.first > best->second.first) best = it;
    const u32 n = best->second.first;
    const u64 s = best->second.second;
    const u32 r = u32((s & 0x1FFFFF) / n), g = u32((s >> 21 & 0x1FFFFF) / n), b = u32((s >> 42) / n);
    return std::int32_t(r << 16 | g << 8 | b);
}
bool g_textures_changed = false;

// An icon scaled to w x h (each texel the average of the icon's texels under it), alpha as the GS's.
std::vector<u32> Scaled(const Icon& icon, u32 w, u32 h) {
    std::vector<u32> out(std::size_t(w) * h);
    for (u32 y = 0; y < h; ++y)
        for (u32 x = 0; x < w; ++x) {
            const u32 x0 = x * icon.width / w, x1 = std::max(x0 + 1, (x + 1) * icon.width / w);
            const u32 y0 = y * icon.height / h, y1 = std::max(y0 + 1, (y + 1) * icon.height / h);
            u64 sum[4] = {}, n = 0;
            for (u32 sy = y0; sy < y1; ++sy)
                for (u32 sx = x0; sx < x1; ++sx, ++n) {
                    const u32 c = icon.rgba[std::size_t(sy) * icon.width + sx];
                    const u32 a = c >> 24;
                    // (colour weighted by alpha: no dark fringe where the icon fades out)
                    sum[0] += (c & 0xFF) * a, sum[1] += (c >> 8 & 0xFF) * a, sum[2] += (c >> 16 & 0xFF) * a;
                    sum[3] += a;
                }
            const u32 a = u32(sum[3] / n);
            const u32 r = sum[3] ? u32(sum[0] / sum[3]) : 0, g = sum[3] ? u32(sum[1] / sum[3]) : 0,
                      bl = sum[3] ? u32(sum[2] / sum[3]) : 0;
            out[std::size_t(y) * w + x] = r | g << 8 | bl << 16 | ((a + 1) >> 1) << 24;
        }
    return out;
}

// An icon as a texture override (alpha as the GS's: 0x80 opaque), made once per icon.
std::shared_ptr<const texture_pack::Image> OverrideImage(const Icon& icon) {
    static std::map<const Icon*, std::shared_ptr<const texture_pack::Image>> made;     // (by the icon: its folder's)
    auto found = made.find(&icon);
    if (found != made.end()) return found->second;
    std::vector<u32> rgba = icon.rgba;
    for (u32& c : rgba) c = (c & 0xFFFFFF) | ((((c >> 24) + 1) >> 1) << 24);
    auto image = texture_pack::MakeImage(std::move(rgba), icon.width, icon.height);
    made.emplace(&icon, image);
    return image;
}

}  // namespace

bool KeyboardActive() { return g_template.load(std::memory_order_relaxed) == int(Template::kKeyboard); }

Template CurrentTemplate() { return Template(g_template.load(std::memory_order_relaxed)); }

const Icon* IconOfPadSource(ControllerFamily family, u16 src) {
    if (!src) return nullptr;
    bool forced = false;
    Template t = Forced(&forced);
    if (!forced || t == Template::kKeyboard)
        t = family == ControllerFamily::kXbox    ? Template::kXbox
            : family == ControllerFamily::kSteam  ? Template::kSteam
            : family == ControllerFamily::kSwitch ? Template::kSwitch2
                                                  : Template::kGame;
    return IconOfInput(t, int(src) - 1);
}

const Icon* IconOfInput(Template t, int input) {
    const char* folder = Folder(t);
    if (!folder || input < 0 || input >= bind::kPadControls + bind::kPadExtras) return nullptr;
    return Named(folder, kInputFiles[input]);
}

const Icon* IconOfSource(u16 src) {
    if (!src) return nullptr;
    if (bind::IsMouseSource(src)) {
        static const char* const kMouse[bind::kMouseButtons] = {"mouse_left", "mouse_right", "mouse_scroll",
                                                                "mouse_side_back", "mouse_side_forward"};
        return Named(kMouse[src - bind::kMouseSource - 1]);
    }
    const char* name = KeyIconName(src);
    return name ? Named(name) : nullptr;
}

const Icon* IconFor(int input) {
    if (input < 0 || input >= bind::kControls) return nullptr;
    const Template t = CurrentTemplate();
    if (t == Template::kKeyboard) {
        const bind::Map& km = bind::KeyboardMap();
        for (int i = 0; i < bind::kSources; ++i)
            if (const Icon* icon = IconOfSource(km.src[input][i])) return icon;
        return nullptr;
    }
    if (!Folder(t) || input >= bind::kPadControls) return nullptr;
    // A controller's: the button bound to that input, by its place (BUTTON MAPPING); none known (a template shown
    // without its controller, or nothing bound): the input's own place.
    std::string name;
    {
        std::lock_guard<std::mutex> hold(g_controller_lock);
        name = g_controller_name;
    }
    if (!name.empty()) {
        const bind::Map& pm = bind::PadMap(name);
        for (int i = 0; i < bind::kSources; ++i)
            if (const u16 src = pm.src[input][i]) return IconOfInput(t, int(src) - 1);
    }
    return IconOfInput(t, input);
}

std::uint64_t Generation() { return g_generation.load(std::memory_order_relaxed); }

void MapTexture(const std::string& name, int input) {
    std::lock_guard<std::mutex> hold(g_textures_lock);
    g_textures[name] = input;
    g_textures_changed = true;
}

void MapCell(const std::string& name, u32 x, u32 y, u32 w, u32 h, int input) {
    if (!w || !h) return;
    std::lock_guard<std::mutex> hold(g_textures_lock);
    std::vector<CellMap>& cells = g_cells[name];
    for (CellMap& cell : cells)
        if (cell.x == x && cell.y == y && cell.w == w && cell.h == h) {
            cell.input = input;
            g_textures_changed = true;
            return;
        }
    cells.push_back({x, y, w, h, input});
    g_textures_changed = true;
}

void TintTexture(const std::string& name, int input, std::uint32_t reference, TintSource source) {
    std::lock_guard<std::mutex> hold(g_textures_lock);
    g_tints[name] = {input, reference, source};
    g_textures_changed = true;
}

std::int32_t TintOf(int input, TintSource source) {
    const Icon* icon = IconFor(input);
    return icon ? IconColour(*icon, source) : -1;
}

namespace {
struct ColourTint {
    u32 rgb;
    int input;
    TintSource source;
};
std::mutex g_colour_tints_lock;
std::vector<ColourTint> g_colour_tints;                            // TintColour's (under its lock)
// The colours in effect now (Update): game colour -> tint, for the bridge (taken again when the generation moves).
std::shared_ptr<const std::vector<std::pair<u32, u32>>> g_colour_tints_now;
std::atomic<u32> g_colour_tint_inputs{0};                          // their inputs (SymbolsWanted)
}  // namespace

void TintColour(std::uint32_t rgb, int input, TintSource source) {
    rgb &= 0xFFFFFF;
    {
        std::lock_guard<std::mutex> hold(g_colour_tints_lock);
        g_colour_tints.erase(std::remove_if(g_colour_tints.begin(), g_colour_tints.end(),
                                            [&](const ColourTint& t) { return t.rgb == rgb; }),
                             g_colour_tints.end());
        if (input >= 0) g_colour_tints.push_back({rgb, input, source});
    }
    g_signature.store(0, std::memory_order_relaxed);               // (Update takes them in)
}

std::int32_t ColourTintOf(std::uint8_t r, std::uint8_t g, std::uint8_t b) {
    if (!g_colour_tint_inputs.load(std::memory_order_relaxed)) return -1;
    static thread_local std::shared_ptr<const std::vector<std::pair<u32, u32>>> now;
    static thread_local u64 seen = ~0ull;
    if (seen != g_generation.load(std::memory_order_relaxed)) {
        std::lock_guard<std::mutex> hold(g_colour_tints_lock);
        now = g_colour_tints_now;
        seen = g_generation.load(std::memory_order_relaxed);
    }
    if (!now) return -1;
    const u32 rgb = u32(r) << 16 | u32(g) << 8 | b;
    for (const auto& [from, to] : *now)
        if (from == rgb) return std::int32_t(to);
    return -1;
}

void ClearTextures() {
    std::lock_guard<std::mutex> hold(g_textures_lock);
    for (const auto& t : g_textures) texture_pack::SetOverride(t.first, std::shared_ptr<const texture_pack::Image>());
    for (const auto& t : g_cells) texture_pack::SetCells(t.first, {});
    for (const auto& t : g_tints) texture_pack::SetTint(t.first, -1);
    g_textures.clear();
    g_cells.clear();
    g_tints.clear();
    std::lock_guard<std::mutex> hold_colours(g_colour_tints_lock);
    g_colour_tints.clear();
    g_signature.store(0, std::memory_order_relaxed);
}

// ------------------------------------------------------------- untextured symbols (SetSymbolColours)

namespace {
struct SymbolTable {
    std::vector<SymbolColour> colours;
    float scale = 1.25f;
    std::int32_t base = -1;                 // the symbols' base's colour (0xRRGGBB), -1 none
};
std::mutex g_symbol_lock;
std::shared_ptr<const SymbolTable> g_symbol_table;          // the port's (under g_symbol_lock)
std::atomic<u32> g_symbol_inputs{0};                        // the inputs with an icon now: the bridge's to drop
std::vector<SymbolPlace> g_symbol_places;                   // the last frame's (under g_symbol_lock)
std::vector<SymbolPlace> g_symbol_edges;                    // the bridge's own copy: where black edges are dropped
bool g_symbol_places_new = false;

std::shared_ptr<const SymbolTable> Table() {
    std::lock_guard<std::mutex> hold(g_symbol_lock);
    return g_symbol_table;
}
std::shared_ptr<const std::vector<PlateRule>> g_plate_rules;   // SetPlateRules' (under g_symbol_lock)
std::shared_ptr<const std::vector<PlateRule>> Plates() {
    std::lock_guard<std::mutex> hold(g_symbol_lock);
    return g_plate_rules;
}

// An icon made as opaque as the symbol was (`alpha` the GS's), made once a level.
const std::vector<u32>& Faded(const Icon& icon, u8 alpha) {
    static std::map<std::pair<const Icon*, int>, std::vector<u32>> made;
    const int level = std::min(16, (int(alpha) + 4) / 8);           // 17 levels: 0x80 opaque
    auto& out = made[{&icon, level}];
    if (out.empty()) {
        out = icon.rgba;
        for (u32& c : out) c = (c & 0xFFFFFF) | (((c >> 24) * u32(level) / 16) << 24);
    }
    return out;
}

// The symbols as pictures in the game's picture (SetGameSymbolTexts): each square on screen, centred on where it was
// drawn, `scale` times its size.
void ShowSymbols() {
    std::vector<SymbolPlace> places;
    {
        std::lock_guard<std::mutex> hold(g_symbol_lock);
        if (!g_symbol_places_new) return;
        g_symbol_places_new = false;
        places = g_symbol_places;
    }
    const auto table = Table();
    u32 shown_w = 0, shown_h = 0;
    gs::TheGs().ShownSize(&shown_w, &shown_h);
    std::vector<GameText> texts;
    if (shown_w && shown_h) {
        const float aspect = GamePictureAspect();               // the picture's shape as shown (4:3, wider)
        for (const SymbolPlace& p : places) {
            const Icon* icon = IconFor(p.input);
            if (!icon) continue;
            // Its size in the picture's lines (448 a frame), the larger of its two sides, square on screen.
            const float h_lines = (p.y1 - p.y0) / float(shown_h), w_lines = (p.x1 - p.x0) / float(shown_w) * aspect;
            const float scale = p.scale > 0 ? p.scale : table ? table->scale : 1.25f;
            const float side = std::max(h_lines, w_lines) * scale;             // (of the picture's height)
            const float cx = (p.x0 + p.x1) / 2 / float(shown_w), cy = (p.y0 + p.y1) / 2 / float(shown_h);
            GameText g;
            g.image = Faded(*icon, p.alpha);
            g.image_w = icon->width;
            g.image_h = icon->height;
            g.height = side;
            g.width = side / aspect;
            if (p.fit) {
                // Its drawn part (the alpha's bounds) fitted into the plate's box, its shape kept.
                u32 bx0 = icon->width, by0 = icon->height, bx1 = 0, by1 = 0;
                for (u32 y = 0; y < icon->height; ++y)
                    for (u32 x = 0; x < icon->width; ++x)
                        if ((icon->rgba[std::size_t(y) * icon->width + x] >> 24) > 8)
                            bx0 = std::min(bx0, x), by0 = std::min(by0, y), bx1 = std::max(bx1, x + 1),
                            by1 = std::max(by1, y + 1);
                if (bx1 > bx0 && by1 > by0) {
                    const u32 tw = bx1 - bx0, th = by1 - by0;
                    std::vector<u32> crop(std::size_t(tw) * th);
                    for (u32 y = 0; y < th; ++y)
                        std::copy_n(g.image.begin() + std::ptrdiff_t(std::size_t(by0 + y) * icon->width + bx0), tw,
                                    crop.begin() + std::ptrdiff_t(std::size_t(y) * tw));
                    const float art = float(tw) / float(th);                   // its shape (square pixels)
                    const float box_h = (p.y1 - p.y0) / float(shown_h), box_w = (p.x1 - p.x0) / float(shown_w) * aspect;
                    const float h = std::min(box_h, box_w / art) * scale;      // (of the picture's height)
                    g.image = std::move(crop);
                    g.image_w = tw;
                    g.image_h = th;
                    g.height = h;
                    g.width = h * art / aspect;
                }
            }
            g.x = cx - g.width / 2;
            g.y = cy - g.height / 2;
            // PS2HOST_SYMBOL_LOG=1: each place as drawn (GS pixels), the picture it is mapped against and the icon's
            // rectangle (fractions) - 200 lines, only when they change.
            static const bool log = std::getenv("PS2HOST_SYMBOL_LOG") != nullptr;
            static int lines = 0;
            if (log && lines < 200) {
                ++lines;
                std::fprintf(stderr,
                             "[symbol] input %d gs %.1f,%.1f-%.1f,%.1f alpha %02X shown %ux%u aspect %.3f -> x %.4f y "
                             "%.4f w %.4f h %.4f (centre %.1f,%.1f gs)\n",
                             p.input, p.x0, p.y0, p.x1, p.y1, unsigned(p.alpha), unsigned(shown_w), unsigned(shown_h),
                             aspect, g.x, g.y, g.width, g.height, cx * shown_w, cy * shown_h);
            }
            texts.push_back(std::move(g));
        }
    }
    // PS2HOST_SYMBOL_LOG=1: each change of the layer's entry count, with why (P1 2026-12-09: "0 entries" in his
    // captures while holding R1 at a chest).
    static const bool log_layer = std::getenv("PS2HOST_SYMBOL_LOG") != nullptr;
    static std::size_t last_count = ~std::size_t(0);
    static int layer_lines = 0;
    if (log_layer && texts.size() != last_count && layer_lines < 300) {
        ++layer_lines;
        int no_icon = 0;
        for (const SymbolPlace& p : places) no_icon += !IconFor(p.input);
        std::fprintf(stderr, "[symbol] layer %zu entries: places %zu (no icon %d), shown %ux%u, template %d\n",
                     texts.size(), places.size(), no_icon, unsigned(shown_w), unsigned(shown_h),
                     g_template.load(std::memory_order_relaxed));
    }
    last_count = texts.size();
    SetGameSymbolTexts(texts);
}
}  // namespace

bool IconsUsed() {
    if (Table() || Plates()) return true;
    {
        std::lock_guard<std::mutex> hold(g_colour_tints_lock);
        if (!g_colour_tints.empty()) return true;
    }
    std::lock_guard<std::mutex> hold(g_textures_lock);
    return !g_textures.empty() || !g_cells.empty() || !g_tints.empty();
}

void SetSymbolColours(const std::vector<SymbolColour>& colours, float scale, std::int32_t base_rgb) {
    auto table = std::make_shared<SymbolTable>();
    table->colours = colours;
    table->scale = scale;
    table->base = base_rgb;
    {
        std::lock_guard<std::mutex> hold(g_symbol_lock);
        g_symbol_table = colours.empty() ? nullptr : std::move(table);
    }
    g_generation.fetch_add(1, std::memory_order_relaxed);      // (the bridge's copy of the table: taken again)
}

bool SymbolsWanted() {
    return g_symbol_inputs.load(std::memory_order_relaxed) != 0 ||
           g_colour_tint_inputs.load(std::memory_order_relaxed) != 0;
}

int SymbolInputOf(u8 r, u8 g, u8 b) {
    const u32 wanted = g_symbol_inputs.load(std::memory_order_relaxed);
    if (!wanted) return -1;
    static thread_local std::shared_ptr<const SymbolTable> table;
    static thread_local u64 table_seen = ~0ull;
    if (table_seen != g_generation.load(std::memory_order_relaxed)) {
        table = Table();
        table_seen = g_generation.load(std::memory_order_relaxed);
    }
    if (!table) return -1;
    if (table->base >= 0) {                                     // (the base, first: it may be as dark as an edge)
        const int R = table->base >> 16 & 0xFF, G = table->base >> 8 & 0xFF, B = table->base & 0xFF;
        if (std::abs(r - R) <= 6 && std::abs(g - G) <= 6 && std::abs(b - B) <= 6) return -3;
    }
    if (SymbolBaseOf(false, r, g, b)) return -3;
    if (r <= 16 && g <= 16 && b <= 16) return -2;              // (a black edge: the bridge checks where)
    const int sum = int(r) + g + b;
    for (const SymbolColour& s : table->colours) {
        if (!(wanted >> s.input & 1)) continue;
        const int R = int(s.rgb >> 16 & 0xFF), G = int(s.rgb >> 8 & 0xFF), B = int(s.rgb & 0xFF);
        const int ref = R + G + B;
        if (!ref) continue;
        // The colour or a darker tint of it (a fade in: 9191F2, 8989E5 ... of 9999FF): the same shape scaled.
        const float k = float(sum) / float(ref);
        if (k < 0.4f || k > 1.08f) continue;
        if (std::abs(r - k * R) <= 14 && std::abs(g - k * G) <= 14 && std::abs(b - k * B) <= 14) return s.input;
    }
    return -1;
}

namespace {
std::shared_ptr<const std::vector<SymbolBase>> g_symbol_bases;     // SetSymbolBases' (under g_symbol_lock)
}  // namespace

void SetSymbolBases(const std::vector<SymbolBase>& bases) {
    auto made = std::make_shared<const std::vector<SymbolBase>>(bases);
    {
        std::lock_guard<std::mutex> hold(g_symbol_lock);
        g_symbol_bases = bases.empty() ? nullptr : made;
    }
    g_generation.fetch_add(1, std::memory_order_relaxed);
}

bool SymbolBaseOf(bool textured, u8 r, u8 g, u8 b) {
    if (!g_symbol_inputs.load(std::memory_order_relaxed)) return false;
    static thread_local std::shared_ptr<const std::vector<SymbolBase>> bases;
    static thread_local u64 seen = ~0ull;
    if (seen != g_generation.load(std::memory_order_relaxed)) {
        std::lock_guard<std::mutex> hold(g_symbol_lock);
        bases = g_symbol_bases;
        seen = g_generation.load(std::memory_order_relaxed);
    }
    if (!bases) return false;
    for (const SymbolBase& s : *bases)
        if ((s.textured || !textured) && std::abs(int(r) - int(s.rgb >> 16 & 0xFF)) <= 6 &&
            std::abs(int(g) - int(s.rgb >> 8 & 0xFF)) <= 6 && std::abs(int(b) - int(s.rgb & 0xFF)) <= 6)
            return true;
    return false;
}

namespace {
void (*&RegisteredRules())() {
    static void (*install)() = nullptr;     // (constant-initialised: safe from any static initializer)
    return install;
}
}  // namespace

void RegisterRules(void (*install)()) { RegisteredRules() = install; }

bool InstallRegisteredRules() {
    if (!RegisteredRules()) return false;
    RegisteredRules()();
    return true;
}

void SetPlateRules(const std::vector<PlateRule>& rules) {
    auto made = std::make_shared<const std::vector<PlateRule>>(rules);
    {
        std::lock_guard<std::mutex> hold(g_symbol_lock);
        g_plate_rules = rules.empty() ? nullptr : made;
    }
    g_generation.fetch_add(1, std::memory_order_relaxed);
}

namespace {
// The bridge thread's copy of the plate rules (taken again when the generation moves).
const std::vector<PlateRule>* BridgePlates() {
    static thread_local std::shared_ptr<const std::vector<PlateRule>> rules;
    static thread_local u64 seen = ~0ull;
    if (seen != g_generation.load(std::memory_order_relaxed)) {
        rules = Plates();
        seen = g_generation.load(std::memory_order_relaxed);
    }
    return rules.get();
}
bool Near(u32 rgb, u8 r, u8 g, u8 b) {
    return std::abs(int(r) - int(rgb >> 16 & 0xFF)) <= 6 && std::abs(int(g) - int(rgb >> 8 & 0xFF)) <= 6 &&
           std::abs(int(b) - int(rgb & 0xFF)) <= 6;
}
struct HashAsk {
    std::uint64_t (*fn)(void*) = nullptr;
    void* context = nullptr;
    bool asked = false;
    std::uint64_t value = 0;
    std::uint64_t Get() {
        if (!asked && fn) value = fn(context);
        asked = true;
        return value;
    }
};
bool Same(const PlateTexture& t, u32 tbp, u32 psm, u32 tw, u32 th, HashAsk* hash) {
    if (t.psm != psm || t.width != tw || t.height != th) return false;
    if (t.hash) return hash && hash->fn && hash->Get() == t.hash;
    return t.tbp == tbp;
}
}  // namespace

int PlateKindOf(bool textured, u32 tbp, u32 psm, u32 tw, u32 th, u8 r, u8 g, u8 b, float u0, float v0, float u1,
                float v1, int* rule, char* letter, std::uint64_t (*texels_hash)(void*), void* hash_context) {
    HashAsk hash{texels_hash, hash_context};
    if (!g_symbol_inputs.load(std::memory_order_relaxed)) return 0;
    const std::vector<PlateRule>* rules = BridgePlates();
    if (!rules) return 0;
    for (std::size_t n = 0; n < rules->size(); ++n) {
        const PlateRule& p = (*rules)[n];
        *rule = int(n);
        if (!textured) {
            if (Near(p.plate_rgb, r, g, b)) return 1;
            continue;
        }
        for (const PlateTexture& t : p.rims)
            if (Same(t, tbp, psm, tw, th, &hash)) return 2;
        const bool shadow = p.shadow_rgb >= 0 && Near(u32(p.shadow_rgb), r, g, b);
        if (!shadow && !Near(p.letter_rgb, r, g, b)) continue;
        // A letter (or its shadow): the cell its texels' centre lies in.
        const float cu = (u0 + u1) / 2, cv = (v0 + v1) / 2;
        for (const PlateLetter& l : p.letters)
            if (cu >= float(l.x) && cu < float(l.x + l.w) && cv >= float(l.y) && cv < float(l.y + l.h) &&
                Same(l.atlas, tbp, psm, tw, th, &hash)) {     // (the cell first: the hash asked last)
                *letter = l.letter;
                return shadow ? 4 : 3;
            }
    }
    return 0;
}

namespace {
std::shared_ptr<const std::vector<PlateTexture>> g_base_textures;     // SetSymbolBaseTextures' (under g_symbol_lock)
}  // namespace

void SetSymbolBaseTextures(const std::vector<PlateTexture>& textures) {
    auto made = std::make_shared<const std::vector<PlateTexture>>(textures);
    {
        std::lock_guard<std::mutex> hold(g_symbol_lock);
        g_base_textures = textures.empty() ? nullptr : made;
    }
    g_generation.fetch_add(1, std::memory_order_relaxed);
}

bool SymbolBaseTextureOf(u32 tbp, u32 psm, u32 tw, u32 th, std::uint64_t (*texels_hash)(void*), void* hash_context) {
    if (!g_symbol_inputs.load(std::memory_order_relaxed)) return false;
    static thread_local std::shared_ptr<const std::vector<PlateTexture>> textures;
    static thread_local u64 seen = ~0ull;
    if (seen != g_generation.load(std::memory_order_relaxed)) {
        std::lock_guard<std::mutex> hold(g_symbol_lock);
        textures = g_base_textures;
        seen = g_generation.load(std::memory_order_relaxed);
    }
    if (!textures) return false;
    HashAsk hash{texels_hash, hash_context};
    for (const PlateTexture& t : *textures)
        if (Same(t, tbp, psm, tw, th, &hash)) return true;
    return false;
}

int PlateInputOf(int rule, const std::string& text) {
    const std::vector<PlateRule>* rules = BridgePlates();
    if (!rules || rule < 0 || std::size_t(rule) >= rules->size()) return -1;
    const u32 wanted = g_symbol_inputs.load(std::memory_order_relaxed);
    for (const PlateLabel& l : (*rules)[std::size_t(rule)].labels)
        if (l.text == text && l.input >= 0 && l.input < 32 && (wanted >> l.input & 1)) return l.input;
    return -1;
}

float PlateScale(int rule) {
    const std::vector<PlateRule>* rules = BridgePlates();
    return rules && rule >= 0 && std::size_t(rule) < rules->size() ? (*rules)[std::size_t(rule)].scale : 1.0f;
}

void PublishSymbols(std::vector<SymbolPlace> places) {
    std::lock_guard<std::mutex> hold(g_symbol_lock);
    if (places.empty() && g_symbol_places.empty()) return;
    g_symbol_places = std::move(places);
    g_symbol_places_new = true;
}

void Update() {
    FollowControllers();
    g_template.store(int(Current()), std::memory_order_relaxed);
    {
        // The inputs whose symbols are replaced now: those of the port's table the template has an icon for.
        u32 inputs = 0;
        if (const auto table = Table())
            for (const SymbolColour& s : table->colours)
                if (s.input >= 0 && s.input < 32 && IconFor(s.input)) inputs |= 1u << s.input;
        if (const auto plates = Plates())
            for (const PlateRule& rule : *plates)
                for (const PlateLabel& l : rule.labels)
                    if (l.input >= 0 && l.input < 32 && IconFor(l.input)) inputs |= 1u << l.input;
        g_symbol_inputs.store(inputs, std::memory_order_relaxed);
        if (!inputs) PublishSymbols({});
        // TintColour's colours in effect now: those whose input the template has an icon for.
        {
            auto now = std::make_shared<std::vector<std::pair<u32, u32>>>();
            u32 tint_inputs = 0;
            std::lock_guard<std::mutex> hold(g_colour_tints_lock);
            for (const ColourTint& t : g_colour_tints) {
                const std::int32_t to = TintOf(t.input, t.source);
                if (to < 0) continue;
                now->emplace_back(t.rgb, u32(to));
                tint_inputs |= 1u << (t.input & 31);
            }
            const bool same = g_colour_tints_now ? *g_colour_tints_now == *now : now->empty();
            if (!same) {
                g_colour_tints_now = now->empty() ? nullptr : std::move(now);
                g_generation.fetch_add(1, std::memory_order_relaxed);
            }
            g_colour_tint_inputs.store(tint_inputs, std::memory_order_relaxed);
        }
        ShowSymbols();
    }
    const u64 signature = Signature();
    const bool changed = signature != g_signature.load(std::memory_order_relaxed);
    if (changed) {
        g_signature.store(signature, std::memory_order_relaxed);
        g_generation.fetch_add(1, std::memory_order_relaxed);
    }
    std::lock_guard<std::mutex> hold(g_textures_lock);
    if (!changed && !g_textures_changed) return;
    g_textures_changed = false;
    for (const auto& t : g_textures) {
        const Icon* icon = IconFor(t.second);
        texture_pack::SetOverride(t.first, icon ? OverrideImage(*icon) : std::shared_ptr<const texture_pack::Image>());
    }
    for (const auto& [name, maps] : g_cells) {
        std::vector<texture_pack::Cell> cells;
        for (const CellMap& m : maps)
            if (const Icon* icon = IconFor(m.input)) cells.push_back({m.x, m.y, m.w, m.h, Scaled(*icon, m.w, m.h)});
        texture_pack::SetCells(name, std::move(cells));       // (none: the texture as the game has it)
    }
    for (const auto& [name, tint] : g_tints) {
        const std::int32_t rgb = TintOf(tint.input, tint.source);
        const bool set = texture_pack::SetTint(name, rgb, tint.reference);
        // PS2HOST_TINT_LOG=1: each tint as set (P1 2026-12-11: the ring's tint not seen in a replay).
        static const bool log = std::getenv("PS2HOST_TINT_LOG") != nullptr;
        if (log)
            std::fprintf(stderr, "[tint] %s: input %d -> %06X (reference %X)%s\n", name.c_str(), tint.input,
                         unsigned(rgb), unsigned(tint.reference), set ? "" : " - NAME NOT READ");
    }
}

}  // namespace prompts
}  // namespace ps2host
