/*
 * Button bindings per input device (the ports' CONTROLS > BUTTON MAPPING rule, Orta's model:
 * xboxrecomp_option_c src/input/xinput_bind.h): what each DualShock 2 input of the game is driven by.
 *
 * A device is the keyboard or a controller model (by its name: identical controllers share one binding). A
 * binding maps each control - the 16 DualShock 2 inputs in libpad's order (select l3 r3 start up right down left
 * l2 r2 l1 r1 triangle circle cross square) and, for the keyboard, the left stick's four directions (lleft lright
 * lup ldown) - to up to two sources: a key by its place (a set-1 scan code, 0xE0xx for the extended keys: the
 * arrows) or a controller's button by its place (the DualShock 2 input at that place: south is cross whatever the
 * controller calls it). Sticks of a controller are not bound.
 *
 * The device's own binding always acts; the default layout stays where the PC settings panel reads it (the
 * panel's own navigation is not bound), so a bad binding can be undone, and PS2HOST_BIND_RESET=1 starts with the
 * defaults (the emergency exit).
 *
 * Text form (pc_settings.ini "bind.keyboard", "bind.pad.<controller name>"): "control:source[+source],..." on
 * top of the default, "control:none" unbinds; keyboard sources "sc<hex scan code>" or "mouse1".."mouse5" (left,
 * right, middle, back, forward), controller sources the
 * DualShock 2 names (cross circle ... as above). Only controls that differ from the default are written.
 */

#ifndef PS2HOST_INPUT_BIND_H
#define PS2HOST_INPUT_BIND_H

#include <string>

#include "ps2rt/types.h"

namespace ps2host {
namespace bind {

enum class Kind { kKeyboard, kPad };
constexpr int kSources = 2;
constexpr int kPadControls = 16;            // the DualShock 2 inputs
constexpr int kControls = 25;               // and the keyboard's left stick: lleft lright lup ldown,
                                            // its right stick: rleft rright rup rdown, and dodge
constexpr int kStickLeft = 16, kStickRight = 17, kStickUp = 18, kStickDown = 19;
/* KEYBOARD & MOUSE (the maintainer 2026-12-08, God of War II #2): the right stick's four directions (unbound by
   default), and DODGE - while it is held the left stick's keys push the right stick instead (God of War's dodge on
   the right stick, as God of War 1 and 3's PC ports have it; Left Shift by default). */
constexpr int kRStickLeft = 20, kRStickRight = 21, kRStickUp = 22, kRStickDown = 23, kDodge = 24;
/* Controller sources are the DualShock 2 input + 1 (0 is "none"); then a controller's buttons beyond a DualShock's
   (the maintainer 2026-12-09, the Steam Controller / Steam Deck template): the back grips L4 R4 L5 R5, Quick Access
   ("...") and the Steam / guide button - extra n's source kPadControls + 1 + n, bit n of HostPadState::extra. */
constexpr u16 PadSource(int input) { return u16(input + 1); }
constexpr int kPadExtras = 6;
constexpr int kExtraL4 = 0, kExtraR4 = 1, kExtraL5 = 2, kExtraR5 = 3, kExtraQuickAccess = 4, kExtraGuide = 5;
constexpr u16 PadExtraSource(int extra) { return u16(kPadControls + 1 + extra); }
constexpr bool IsPadExtraSource(u16 src) { return src > kPadControls && src <= kPadControls + kPadExtras; }
/* The keyboard's binding takes mouse buttons too: "mouse1" left, "mouse2" right, "mouse3" middle, "mouse4" back,
   "mouse5" forward - source kMouseSource + n (above every scan code). */
constexpr u16 kMouseSource = 0xFF00;
constexpr int kMouseButtons = 5;
constexpr bool IsMouseSource(u16 src) { return src > kMouseSource && src <= kMouseSource + kMouseButtons; }
/* A mouse source's bit in the window's held mouse buttons (HostMouseHeld: 0 left, 1 middle, 2 right, 3 back,
   4 forward). */
constexpr u32 MouseBit(u16 src) {
    return src == kMouseSource + 1 ? 1u : src == kMouseSource + 2 ? 4u : src == kMouseSource + 3 ? 2u
         : src == kMouseSource + 4 ? 8u : src == kMouseSource + 5 ? 16u : 0u;
}

struct Map {
    u16 src[kControls][kSources] = {};      // 0: an unused slot
};

int Controls(Kind kind);
/* A port's own default layout: controls a and b (DualShock 2 inputs, 0 select ... 3 start) trade their default
   sources on the keyboard and every controller (ZOE: Start and Select - SELECT's menu on the Start button, the
   game's pause on Select; the maintainer 2026-11-21). Before the bindings are first read. */
void SwapDefaults(int a, int b);
void KeyboardDefault(Map* m);
void PadDefault(Map* m);
const char* ControlName(int control);
/* "sc1C" for a key, "cross" for a controller's button, "none". */
std::string SourceName(Kind kind, u16 src);
/* Text on top of `def`: false (out untouched) on an unknown control or source. */
bool Parse(Kind kind, const std::string& text, const Map& def, Map* out);
std::string Format(Kind kind, const Map& m, const Map& def);
/* Bit c: control c shares a source with another control. */
u32 Duplicates(Kind kind, const Map& m);
/* Control c to exactly this source (0: unbound). */
void Set(Map* m, int control, u16 src);
bool Uses(Kind kind, const Map& m, u16 src);

/* The stored bindings (pc_settings.ini; PS2HOST_BIND_RESET=1: the defaults, nothing read). */
const Map& KeyboardMap();
const Map& PadMap(const std::string& controller);
void StoreKeyboard(const Map& m);
void StorePad(const std::string& controller, const Map& m);
/* A controller's buttons (bit n: input n at its place; `extra` its buttons beyond, HostPadState::extra) and their
   pressures through its binding. */
void ApplyPad(const Map& m, u16* buttons, u8 pressure[16], u8 extra = 0);
/* A controller extra's name in a binding's text ("l4" ...). */
const char* PadExtraName(int extra);

}  // namespace bind
}  // namespace ps2host

#endif  /* PS2HOST_INPUT_BIND_H */
