/*
 * RECOMP OPTIONS: the ports' standard settings pages in a game's own menu (porting guide 4b; ZOE's layout is the
 * standard, the maintainer 2026-11-20/21) - the pages' logic here, their drawing the port's, in its game's look.
 *
 * Pages: the top page (the groups DISPLAY, POST PROCESSING, PERFORMANCE, RENDERING - each only with a line on it -,
 * the settings on no group's page, LANGUAGE, BUTTON MAPPING), each group's page, LANGUAGE's, and RESTART NEEDED
 * (RESTART NOW / LATER), shown on leaving the top page while a start-only setting differs from how this run began.
 * The lines are the engine's PC settings (PcSettings, run.h), placed by label, and the port's own (AddPortLine: a
 * game setting of its own, ZOE's subtitle captions). No EXIT line: Back leaves every page.
 *
 * Input each frame the pages are up (or each window pump under SELECT's SETTINGS): Up / Down move (repeat every
 * 10 frames held), Left / Right change, Confirm opens a group / changes a line, Default resets a line, Back goes
 * up a page. The port names its confirm / back / default buttons (SetButtons: ZOE's Circle / Cross / Triangle) and
 * plays its game's sounds (the `sound` callback).
 */
#pragma once

#include <functional>
#include <string>
#include <vector>

namespace ps2host {
namespace options {

/* kEnhance, ENHANCEMENTS: the port's own improvements over the original (God of War II's BETTER SHADOWS, off =
   the PS2's picture) - its port lines alone, the group shown once a port puts one there.
   kOptionP, OPTION-P (the maintainer 2026-12-10: "eine neue line ... nur option-p spezifische optionen", named
   "Option-P"): the toolkit's own features - BUTTON ICONS first; a port's lines may go there too. */
enum Page { kClosed = -1, kTop, kPost, kDisplay, kRate, kRender, kLanguage, kRestart, kEnhance, kOptionP };
const char* PageName(int page);         // "POST PROCESSING", "DISPLAY", ... ("" for the top page)

enum class Kind { kGroup, kSetting, kPort, kButtonMapping, kRestartNow, kRestartLater };
struct Line {
    Kind kind;
    std::string label;
    int arg = 0;                        // the group's page, the setting's PcSettings index, the port line's index
    std::string value;                  // shown
    std::vector<std::string> values;    // a short list to show side by side (ON / OFF), else empty
};

/* A port's own line, on `page`, before the engine's settings there: its value read when drawn, `step` +-1 on
   Left / Right (Confirm: +1), `reset` on Default. `restart`: it takes effect at the next start only - RESTART
   NEEDED on leaving while its value differs from the one the pages first opened with, as a start-only setting. */
struct PortLine {
    int page = kTop;
    std::string label;
    std::function<std::string()> get;
    std::vector<std::string> values;    // shown side by side when given
    std::function<void(int)> step;
    std::function<void()> reset;
    bool restart = false;
};
void AddPortLine(const PortLine& line);
/* The port's name for an engine line ("LANGUAGE" -> "SUBTITLE LANGUAGE"), and which show their values side by side
   (default: those with two). */
void SetLabels(std::function<std::string(const std::string&)> label);
void SetSideBySide(std::function<bool(const std::string& label, std::size_t values)> side_by_side);
/* After an engine line changed (StepPcSetting / ResetPcSetting) - a port that applies one at once itself (ZOE:
   SUBTITLE LANGUAGE into the game's language word). */
void SetChanged(std::function<void(const std::string& label)> changed);
/* Settings that start only at the next run, left off RESTART NEEDED's comparison (ZOE: LANGUAGE, applied at once). */
void SetNoRestart(std::vector<std::string> labels);
/* The port's buttons as DualShock 2 press bits (0x1000 triangle, 0x2000 circle, 0x4000 cross, 0x8000 square):
   choose and back as the game's own menus have them. `reset` (a line to its default) left 0: the face button
   they leave free - Square where back is Triangle (God of War II), else Triangle (ZOE: Circle / Cross / Triangle)
   (the maintainer 2026-11-26). The port's hint shows the buttons as set (ConfirmButton ...). */
void SetButtons(unsigned confirm, unsigned back, unsigned reset = 0);
/* LANGUAGE and BUTTON MAPPING on the top page (both by default: ZOE). Off where the port's game menu has them
   (God of War II: LANGUAGE a row of the game's OPTIONS, BUTTON MAPPING under CONTROLS - OpenPcMenuControls, the
   page the top line opens; the maintainer 2026-11-26). A start-only line on LANGUAGE's page still counts for
   RESTART NEEDED. */
void SetTopLines(bool language, bool button_mapping);

/* RESTART NEEDED for a game menu of the port's own (God of War II's OPTIONS with LANGUAGE in it; P1's request
   2026-12-06 - one implementation for every port). The start-only values: the engine's start-only settings (less
   SetNoRestart's), the port lines with `restart`, and the keys added here - a value the port sets outside these pages
   (`get` reads it now; God of War II: "game_language"). They are compared with how they were at the baseline: taken
   the first time the pages open, NoteRestartBaseline (call it as the game's own menu opens; once a run, later calls
   do nothing) or RestartNeeded is called. OpenRestartIfNeeded on leaving the game's menu: true = RESTART NEEDED is up
   (row LATER), drawn and driven as every page (Lines / Input; RESTART NOW = RequestRestart, LATER / Back close it) -
   the port leaves its menu once IsOpen() is false again. Every leave while they differ, after LATER too. */
void AddRestartKey(const std::string& name, std::function<std::string()> get);
void NoteRestartBaseline();
bool RestartNeeded();
bool OpenRestartIfNeeded();
unsigned ConfirmButton();
unsigned BackButton();
unsigned ResetButton();

std::vector<Line> Lines(int page);
void Open(int page = kTop, int row = 0);
void Close();
bool IsOpen();
int CurrentPage();
int CurrentRow();
/* A row moved or a page changed since the last call (the port's selection frame built again). */
bool TakeMoved();
enum class Sound { kMove, kConfirm };
/* One look at the pad: `held` the directions (0x10 up, 0x20 right, 0x40 down, 0x80 left), `pressed` new presses.
   A held direction repeats in real time (every 167 ms), however often the port calls. */
void Input(unsigned held, unsigned pressed, const std::function<void(Sound)>& sound = nullptr);
/* For tests: the clock the repeat reads (ns); nullptr the steady clock again. */
void SetClockForTests(unsigned long long (*now_ns)());

}  // namespace options
}  // namespace ps2host
