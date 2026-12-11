/*
 * RECOMP OPTIONS pages' logic (recomp_options.h) - ZOE's pages (zoe_us/port/overrides.cpp, 2026-11-20/23) made the
 * engine's, for every port (God of War II's OPTIONS, M4 2026-11-26).
 */

#include "ps2host/recomp_options.h"

#include <chrono>
#include <utility>

#include "ps2host/run.h"

namespace ps2host {
namespace options {

namespace {

struct State {
    int page = kClosed, row = 0;
    unsigned long long ready = 0;   // the clock's time (ns) from which a held direction or a button acts again
    bool moved = false;
    std::vector<PortLine> port_lines;
    std::function<std::string(const std::string&)> label;
    std::function<bool(const std::string&, std::size_t)> side_by_side;
    std::function<void(const std::string&)> changed;
    std::vector<std::string> no_restart;
    unsigned confirm = 0x2000u, back = 0x4000u, reset = 0x1000u;
    bool top_language = true, top_button_mapping = true;    // SetTopLines
    // The start-only lines as this run had them when the pages first opened: RESTART NEEDED at every leave while
    // they differ (ZOE 2026-11-20 issue 4).
    std::vector<std::pair<std::string, std::string>> restart_seen;
    bool restart_taken = false;
    std::vector<std::pair<std::string, std::function<std::string()>>> restart_keys;    // AddRestartKey
};

State& S() {
    static State state;
    return state;
}

constexpr unsigned kUp = 0x10u, kRight = 0x20u, kDown = 0x40u, kLeft = 0x80u;
// Between repeats held: ten of NTSC's blanks, in real time - counted in Input's calls it ran with the game's calls
// (God of War II calls the pad from its timing core: the rows flew by with the d-pad held, the maintainer's play
// session 2026-11-27; ZOE's ten a 59.94-Hz frame are the same 167 ms).
constexpr unsigned long long kRepeatNs = 10ull * 16'683'333ull;

unsigned long long SteadyNs() {
    return static_cast<unsigned long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               std::chrono::steady_clock::now().time_since_epoch())
                                               .count());
}
unsigned long long (*g_now)() = SteadyNs;     // SetClockForTests

// The page an engine setting goes on: by its panel page, or for DISPLAY and RENDERING by name (TEXTURE FILTERING on
// RENDERING beside the shader lines, the maintainer 2026-11-23).
int PageOfSetting(const PcSetting& s) {
    // OPTION-P (the maintainer 2026-12-10, "klingt sehr gut"): the emulation's own settings - RENDERING's (gone),
    // TEXTURES, CORE HINTS (from PERFORMANCE), BUTTON ICONS.
    if (s.label == "BUTTON ICONS" || s.label == "TEXTURE FILTERING" || s.label == "SHADER COMPILE" ||
        s.label == "SHADER NOTICE" || s.label == "TEXTURES" || s.label == "CORE HINTS")
        return kOptionP;
    if (s.page == "POST PROCESSING") return kPost;
    if (s.page == "PERFORMANCE") return kRate;
    if (s.label == "DISPLAY MODE" || s.label == "RENDER RESOLUTION" || s.label == "ASPECT RATIO" ||
        s.label == "STRETCH CUTSCENES" || s.label == "FIELD OF VIEW")
        return kDisplay;
    if (s.label == "LANGUAGE" || s.label == "DUB") return kLanguage;
    return kTop;
}

std::vector<std::pair<std::string, std::string>> RestartLines() {
    std::vector<std::pair<std::string, std::string>> out;
    for (const auto& s : PcSettings()) {
        bool skip = false;
        for (const auto& l : S().no_restart) skip = skip || s.label == l;
        if (s.restart && !skip) out.push_back({s.label, s.value});
    }
    // The port's own start-only lines (God of War II's FRAME RATE: its logic rate written once, as the game starts).
    for (const PortLine& p : S().port_lines)
        if (p.restart) out.push_back({p.label, p.get ? p.get() : ""});
    // Start-only values set outside these pages (God of War II's LANGUAGE, a row of the game's own OPTIONS).
    for (const auto& [name, get] : S().restart_keys) out.push_back({name, get ? get() : ""});
    return out;
}

void TakeBaseline() {
    State& st = S();
    if (st.restart_taken) return;
    st.restart_seen = RestartLines();
    st.restart_taken = true;
}

void Back() {
    State& st = S();
    if (st.page == kTop) {
        if (RestartLines() != st.restart_seen) {
            Open(kRestart, 1);
            return;
        }
        Close();
        return;
    }
    if (st.page == kRestart) {
        Close();
        return;
    }
    const int from = st.page;
    const std::vector<Line> top = Lines(kTop);
    int row = 0;
    for (int i = 0; i < int(top.size()); ++i)
        if (top[std::size_t(i)].kind == Kind::kGroup && top[std::size_t(i)].arg == from) row = i;
    Open(kTop, row);
}

void Change(const Line& line, int step) {
    State& st = S();
    if (line.kind == Kind::kSetting) {
        StepPcSetting(line.arg, step);
        if (st.changed) {
            const auto settings = PcSettings();
            if (line.arg >= 0 && line.arg < int(settings.size())) st.changed(settings[std::size_t(line.arg)].label);
        }
    } else if (line.kind == Kind::kPort && line.arg >= 0 && line.arg < int(st.port_lines.size())) {
        if (st.port_lines[std::size_t(line.arg)].step) st.port_lines[std::size_t(line.arg)].step(step);
    }
}

void Reset(const Line& line) {
    State& st = S();
    if (line.kind == Kind::kSetting) {
        ResetPcSetting(line.arg);
        if (st.changed) {
            const auto settings = PcSettings();
            if (line.arg >= 0 && line.arg < int(settings.size())) st.changed(settings[std::size_t(line.arg)].label);
        }
    } else if (line.kind == Kind::kPort && line.arg >= 0 && line.arg < int(st.port_lines.size())) {
        if (st.port_lines[std::size_t(line.arg)].reset) st.port_lines[std::size_t(line.arg)].reset();
    }
}

}  // namespace

const char* PageName(int page) {
    switch (page) {
        case kPost: return "POST PROCESSING";
        case kDisplay: return "DISPLAY";
        case kRate: return "PERFORMANCE";
        case kRender: return "RENDERING";
        case kEnhance: return "ENHANCEMENTS";     // was GAME ENHANCEMENTS (the maintainer 2026-12-06: shorter)
        case kLanguage: return "LANGUAGE";
        case kOptionP: return "OPTION-P";
        case kRestart: return "RESTART NEEDED";
        default: return "";
    }
}

void AddPortLine(const PortLine& line) { S().port_lines.push_back(line); }
void SetLabels(std::function<std::string(const std::string&)> label) { S().label = std::move(label); }
void SetSideBySide(std::function<bool(const std::string&, std::size_t)> side_by_side) {
    S().side_by_side = std::move(side_by_side);
}
void SetChanged(std::function<void(const std::string&)> changed) { S().changed = std::move(changed); }
void SetNoRestart(std::vector<std::string> labels) { S().no_restart = std::move(labels); }
void SetButtons(unsigned confirm, unsigned back, unsigned reset) {
    // Reset on the face button the game's menus leave free: Square where back is Triangle (God of War II).
    if (reset == 0) reset = back == 0x1000u ? 0x8000u : 0x1000u;
    S().confirm = confirm, S().back = back, S().reset = reset;
}
void SetTopLines(bool language, bool button_mapping) {
    S().top_language = language;
    S().top_button_mapping = button_mapping;
}
unsigned ConfirmButton() { return S().confirm; }
unsigned BackButton() { return S().back; }
unsigned ResetButton() { return S().reset; }

std::vector<Line> Lines(int page) {
    State& st = S();
    std::vector<Line> lines;
    const std::vector<PcSetting> settings = PcSettings();
    const auto setting = [&](int i) {
        const PcSetting& s = settings[std::size_t(i)];
        const std::string label = st.label ? st.label(s.label) : s.label;
        const bool row = st.side_by_side ? st.side_by_side(s.label, s.values.size()) : s.values.size() == 2;
        lines.push_back({Kind::kSetting, label, i, s.value, row ? s.values : std::vector<std::string>{}});
    };
    // (A port's line on RENDERING - gone 2026-12-10 - is on OPTION-P.)
    const auto port_page = [](int p) { return p == kRender ? int(kOptionP) : p; };
    const auto port = [&](int on) {
        for (int i = 0; i < int(st.port_lines.size()); ++i) {
            const PortLine& p = st.port_lines[std::size_t(i)];
            if (port_page(p.page) == on) lines.push_back({Kind::kPort, p.label, i, p.get ? p.get() : "", p.values});
        }
    };
    const auto language = [&] {
        port(kLanguage);
        for (int i = 0; i < int(settings.size()); ++i)
            if (settings[std::size_t(i)].label == "DUB") setting(i);
        for (int i = 0; i < int(settings.size()); ++i)
            if (settings[std::size_t(i)].label == "LANGUAGE") setting(i);
    };
    if (page == kTop) {
        // DISPLAY first, then POST PROCESSING (the maintainer 2026-11-20).
        // (RENDERING gone, the maintainer 2026-12-10: its lines on OPTION-P - "option-p vor enhancments".)
        for (int group : {kDisplay, kPost, kRate, kOptionP, kEnhance}) {
            bool any = false;
            for (const auto& s : settings) any = any || PageOfSetting(s) == group;
            for (const auto& p : st.port_lines) any = any || port_page(p.page) == group;
            if (any) lines.push_back({Kind::kGroup, PageName(group), group, "", {}});
        }
        port(kTop);
        for (int i = 0; i < int(settings.size()); ++i)
            if (PageOfSetting(settings[std::size_t(i)]) == kTop) setting(i);
        // LANGUAGE's one line right here, where its page would hold no other (God of War II's LANGUAGE: "language
        // brauch keinen unterpunkt", the maintainer 2026-11-26); its page with two or more (ZOE: DUB, LANGUAGE).
        if (st.top_language) {
            const std::size_t before = lines.size();
            language();
            if (lines.size() - before != 1) {
                lines.resize(before);
                lines.push_back({Kind::kGroup, PageName(kLanguage), kLanguage, "", {}});
            }
        }
        // BUTTON MAPPING (the maintainer 2026-11-21): the engine's page, a player's only way to it - unless the
        // port's game menu has it (SetTopLines).
        if (st.top_button_mapping) lines.push_back({Kind::kButtonMapping, "BUTTON MAPPING", 0, "", {}});
    } else if (page == kLanguage) {
        language();
    } else if (page == kRestart) {
        lines.push_back({Kind::kRestartNow, "RESTART NOW", 0, "", {}});
        lines.push_back({Kind::kRestartLater, "LATER", 0, "", {}});
    } else if (page == kOptionP) {
        // OPTION-P (the maintainer 2026-12-10): BUTTON ICONS, then RENDERING's lines and CORE HINTS as here, then
        // the port's own (God of War II's VU FLOAT, ALPHA TEST).
        for (const char* name : {"BUTTON ICONS", "TEXTURE FILTERING", "SHADER COMPILE", "SHADER NOTICE", "TEXTURES",
                                 "CORE HINTS"})
            for (int i = 0; i < int(settings.size()); ++i)
                if (settings[std::size_t(i)].label == name) setting(i);
        for (int i = 0; i < int(settings.size()); ++i) {         // any other an engine puts there later
            const std::string& l = settings[std::size_t(i)].label;
            if (PageOfSetting(settings[std::size_t(i)]) == kOptionP && l != "BUTTON ICONS" && l != "TEXTURE FILTERING" &&
                l != "SHADER COMPILE" && l != "SHADER NOTICE" && l != "TEXTURES" && l != "CORE HINTS")
                setting(i);
        }
        port(kOptionP);
    } else if (page != kClosed) {
        port(page);
        for (int i = 0; i < int(settings.size()); ++i)
            if (PageOfSetting(settings[std::size_t(i)]) == page) setting(i);
    }
    return lines;
}

void AddRestartKey(const std::string& name, std::function<std::string()> get) {
    State& st = S();
    // Added after the baseline: its value now is its baseline (the keys come last in RestartLines, as here).
    if (st.restart_taken) st.restart_seen.push_back({name, get ? get() : ""});
    st.restart_keys.push_back({name, std::move(get)});
}
void NoteRestartBaseline() { TakeBaseline(); }
bool RestartNeeded() {
    TakeBaseline();
    return RestartLines() != S().restart_seen;
}
bool OpenRestartIfNeeded() {
    if (!RestartNeeded()) return false;
    Open(kRestart, 1);
    return true;
}

void Open(int page, int row) {
    State& st = S();
    TakeBaseline();
    st.page = page;
    st.row = row;
    st.ready = g_now() + kRepeatNs;
    st.moved = true;
}

void SetClockForTests(unsigned long long (*now_ns)()) { g_now = now_ns ? now_ns : SteadyNs; }

void Close() {
    State& st = S();
    if (st.page != kClosed) st.moved = true;
    st.page = kClosed;
    st.row = 0;
}

bool IsOpen() { return S().page != kClosed; }
int CurrentPage() { return S().page; }
int CurrentRow() { return S().row; }

bool TakeMoved() {
    const bool moved = S().moved;
    S().moved = false;
    return moved;
}

void Input(unsigned held, unsigned pressed, const std::function<void(Sound)>& sound) {
    State& st = S();
    if (st.page == kClosed) return;
    const unsigned buttons = st.confirm | st.back | st.reset;
    pressed &= buttons;
    held &= 0xF0u;
    const auto play = [&](Sound s) {
        if (sound) sound(s);
    };
    const std::vector<Line> lines = Lines(st.page);
    const int n = int(lines.size());
    if (n == 0) {                           // (a page with no line: Back alone)
        if (pressed == st.back) Back();
        return;
    }
    if (st.row >= n) st.row = n - 1;
    const unsigned long long now = g_now();
    const bool ready = now >= st.ready;
    const Line& line = lines[std::size_t(st.row)];
    const bool changes = line.kind == Kind::kSetting || line.kind == Kind::kPort;
    if (ready && (held == kUp || held == kDown)) {
        st.row = (st.row + (held == kDown ? 1 : n - 1)) % n;
        st.ready = now + kRepeatNs;
        st.moved = true;
        play(Sound::kMove);
    } else if (ready && (held == kLeft || held == kRight) && changes) {
        Change(line, held == kRight ? 1 : -1);
        st.ready = now + kRepeatNs;
        play(Sound::kMove);
    } else if (pressed == st.confirm && ready) {
        play(Sound::kConfirm);
        if (line.kind == Kind::kGroup) Open(line.arg);
        else if (line.kind == Kind::kButtonMapping) OpenPcMenuControls();
        else if (line.kind == Kind::kRestartLater) Back();
        else if (line.kind == Kind::kRestartNow) RequestRestart();
        else Change(line, 1);
        st.ready = now + kRepeatNs;
    } else if (pressed == st.back) {
        play(Sound::kConfirm);
        Back();
        st.ready = now + kRepeatNs;
    } else if (pressed == st.reset && changes) {
        Reset(line);
        play(Sound::kMove);
    }
}

}  // namespace options
}  // namespace ps2host
