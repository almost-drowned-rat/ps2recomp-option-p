/*
 * The IOP's controller manager, dbcman (server 0x80001300), on the host: the
 * devices behind the SDK's libdbc and, above it, libpad2. A DualShock 2 is
 * attached on port 0, driven by every device - the window's game controllers
 * (SDL3, any SDL knows) and the keyboard while the window has focus - and
 * none on port 1, until a game gives each port its players' devices
 * (SetPortDevices): then port 1 has a DualShock 2 too, driven by its own.
 *
 * The protocol, as Burnout 3's copies of libdbc (0x00215F18-0x00216D20) and
 * libpad2 (0x00215620-0x00215EE0) speak it:
 *
 *   0x80001363  version: answer word 0 = major << 8 | minor (libdbc 3.0 needs 3)
 *   0x80001304  sceDbcSetWorkAddr: +4 the EE work area; its first 16 words are
 *               each socket's status, 1 when a device is there
 *   0x80001301  sceDbcCreateSocket: +8 the port, +0x28 and +0x2C the EE
 *               addresses of the socket's two 0x80-byte data blocks; answer
 *               +0x24 the socket (-1: none)
 *   0x80001302  sceDbcDeleteSocket: +0 the socket
 *   0x80001303  sceDbcGetDepNumber: +0 the socket; answer +4 (0: present)
 *   0x8000131B  sceDbcSendData2: +0 the socket, +4 a header, +8 the length,
 *               +0xC the data: a command's length (word), its data's length
 *               (word), the data, the command. Command 3 with two bytes of
 *               data sets a DualShock 2's motors (Burnout 3's 0x00217070):
 *               the small motor in bit 0, the large one's 0-255 above it.
 *
 * The device writes its state into the socket's blocks, the newer one
 * marked by the larger counter at +0x7C. A block:
 *   +0 state (1: connected)   +2 data length   +3 profile length
 *   +4 status (non-zero: valid)   +0x1C the data, then the profile
 * The profile is a bitmask of 40 inputs; libpad2 lays the data out by it
 * (0x00215E30): inputs 16-31 and 35-38 are a byte each (analog), the others
 * a bit each, in input order. A DualShock 2 has inputs 0-31: 16 buttons
 * (active low: a pressed button's bit is 0), the four stick bytes, then 12
 * pressures - 18 bytes,
 * profile FF FF FF FF 00.
 */

#include "ps2platform/keys.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "ps2host/host.h"
#include "ps2host/input_bind.h"
#include "ps2host/memory.h"
#include "ps2host/run.h"

namespace ps2host {

namespace {

// The version 0x80001363 answers: the disc's DBCMAN.IRX's own (.iopmod, SetDbcmanVersion - God of War II's 3.10,
// whose libdbc wants (version >> 4) == 0x31), else 3.0 as Burnout 3's libdbc expects.
u32 g_version = 0x0300;
constexpr u32 kDataBytes = 18, kProfileBytes = 5;

struct Socket {
    u32 port = 0, block[2] = {0, 0};
    u32 counter = 0;
};

struct Dbc {
    u32 work = 0;
    std::map<s32, Socket> sockets;
};

// Ports 0 and 1 are the controller ports, 2 and 3 the memory card slots. A
// socket opens on any of them; what is plugged in shows in its blocks. There is
// a DualShock 2 on port 0, one on port 1 while it has devices of its own
// (SetPortDevices), and no memory card.
constexpr u32 kPorts = 4, kPadPorts = 2;
bool g_assigned = false;                        // SetPortDevices: each port its devices
bool g_split = false;                           // SetPortsSplit: ... and they drive them now
std::vector<u32> g_port_devices[kPadPorts];
bool Present(u32 port) { return port == 0 || (port == 1 && g_assigned && !g_port_devices[1].empty()); }
// Whether a port is player 1's, every device's: port 0 - and port 1 too
// while seated and not split (a game's menus: its screens for player 2 then
// work from any device).
bool Split() { return g_assigned && g_split; }
bool Everyones(u32 port) { return port == 0 || (port == 1 && Present(1) && !g_split); }
// Whether a device drives a port: split, its seat's; otherwise everyone's.
bool Drives(u32 port, u32 device) {
    if (!Split()) return Everyones(port);
    if (port >= kPadPorts) return false;
    const auto& d = g_port_devices[port];
    return std::find(d.begin(), d.end(), device) != d.end();
}

Dbc& D() {
    static Dbc dbc;
    return dbc;
}

u32 At(const std::vector<u8>& data, std::size_t offset) {
    u32 value = 0;
    if (offset + 4 <= data.size()) std::memcpy(&value, &data[offset], 4);
    return value;
}

void Put(std::vector<u8>& data, std::size_t offset, u32 value) {
    if (offset + 4 <= data.size()) std::memcpy(&data[offset], &value, 4);
}

// The keyboard as a DualShock 2, the ports' common default layout (THPS 2X's,
// maintainer 2026-10-14/2026-11-07: keys by PHYSICAL POSITION - scan codes, the
// same feel on every keyboard layout; on QWERTZ the L2 key is labelled Y):
//   W A S D  left stick            arrow keys  D-pad
//   Enter / Backspace  Start / Select
//   I / J / K / L  Triangle / Square / Cross / Circle (north / west / south / east)
//   U / O  L1 / R1                 Z / P  L2 / R2
// (input, key, the key a scan code rather than a virtual key). Inputs 0-15 are
// the buttons in libpad's order: Select, L3, R3, Start, Up, Right, Down, Left,
// L2, R2, L1, R1, Triangle, Circle, Cross, Square. The keyboard and every
// controller drive player 1 together (merged below), never one instead of the other.
// The keys above are the default of the keyboard's binding now (input_bind.h, CONTROLS > BUTTON MAPPING).
// A binding's key (input_bind.h: a set-1 scan code, 0xE0xx the extended ones) as a virtual key.
int VirtualKeyOfSource(u16 src) { return ps2platform::KeyOfScanCode(src); }

// Scripted presses (--press): (input, first frame, last frame, pressure), and
// the scripted controller pressing it (--press padN:..., N from 1), or 0: the
// player's own presses, on port 0 whoever drives it.
struct Press { int input; u64 from, to; u8 pressure; u32 device; };
std::vector<Press>& Script() {
    static std::vector<Press> presses;
    return presses;
}
// Scripted keys (--key): (virtual key, first frame, last frame).
struct KeyPress { int key; u64 from, to; };
std::vector<KeyPress>& KeyScript() {
    static std::vector<KeyPress> keys;
    return keys;
}
u64 g_frame = 0;

bool Pressed(int key) { return (WindowFocused() || KeysScripted()) && HostKeyDown(key); }
// A keyboard binding's source down now: a key, or a mouse button (KEYBOARD & MOUSE, the maintainer 2026-12-08).
bool SourceDown(u16 src) {
    if (bind::IsMouseSource(src)) return WindowFocused() && (HostMouseHeld() & bind::MouseBit(src)) != 0;
    return HostKeyDown(VirtualKeyOfSource(src));
}
bool SourcePressed(u16 src) {
    if (bind::IsMouseSource(src)) return SourceDown(src);
    return Pressed(VirtualKeyOfSource(src));
}
u16 g_held = 0;                     // PadButtonsHeld: port 0's
u16 g_stick_dpad = 0;               // PadMenuHeld: port 0's left stick as d-pad bits
std::atomic<bool> g_hold_game_input{false};     // HoldGameInput
u16 (*g_pad_hook)() = nullptr;      // SetPadHook
bool (*g_stick_hook)(u8*, u8*) = nullptr;   // SetStickHook
void (*g_controller_filter)(HostPadState*) = nullptr;     // SetControllerFilter
u16 (*g_keyboard_mapper)() = nullptr;                       // SetKeyboardMapper
// LastInputDevice: the device of the last press, and when; what each held.
InputDevice g_last_device = InputDevice::kNone;
u64 g_last_input_frame = 0;
struct Before {                     // each port's, the read before
    u16 keys = 0, controller = 0;
    bool sticks = false;
};
Before g_before[kPadPorts];

// A scripted controller (--press padN:...) as a controller reads now.
HostPadState ScriptedPad(u32 n) {
    HostPadState pad;
    for (const Press& p : Script())
        if (p.device == n && g_frame >= p.from && g_frame <= p.to) {
            pad.buttons |= u16(1u << p.input);
            if (p.input == 8) pad.l2 = p.pressure;
            if (p.input == 9) pad.r2 = p.pressure;
        }
    return pad;
}
std::vector<u32> ScriptedDevices() {
    std::vector<u32> n;
    for (const Press& p : Script())
        if (p.device && std::find(n.begin(), n.end(), p.device) == n.end()) n.push_back(p.device);
    std::sort(n.begin(), n.end());
    return n;
}

// --record-input and --replay-input (RecordInput, ReplayInput): the reports,
// by the frame each starts at.
std::FILE* g_record = nullptr;
u8 g_recorded[kDataBytes] = {};
bool g_recorded_any = false;
struct Report { u64 frame; u8 data[kDataBytes]; };
std::vector<Report> g_replay;
std::size_t g_replay_next = 0;
bool g_replaying = false;

// The report as recorded or replayed: a replay's replaces the pad's whole.
void RecordOrReplay(u8* data) {
    if (g_replaying) {
        while (g_replay_next < g_replay.size() && g_replay[g_replay_next].frame <= g_frame) ++g_replay_next;
        if (g_replay_next) std::memcpy(data, g_replay[g_replay_next - 1].data, kDataBytes);
        else for (u32 i = 0; i < kDataBytes; ++i) data[i] = i < 2 ? 0xFF : i < 6 ? 0x80 : 0;
        g_held = u16(~(u32(data[0]) | u32(data[1]) << 8));
    }
    if (g_record && (!g_recorded_any || std::memcmp(data, g_recorded, kDataBytes) != 0)) {
        std::fprintf(g_record, "%llu", (unsigned long long)g_frame);
        for (u32 i = 0; i < kDataBytes; ++i) std::fprintf(g_record, " %02X", data[i]);
        std::fputc('\n', g_record);
        std::fflush(g_record);
        std::memcpy(g_recorded, data, kDataBytes);
        g_recorded_any = true;
    }
}

}  // namespace

// The game's inputs held now through the player's bindings (BUTTON MAPPING): the keyboard's and every window
// controller's, bit n the DualShock 2 input n (1: held) - what SELECT's menu reads (it follows the binding: the
// port's swapped defaults, SwapDefaults). Not the scripted presses, not the game's own controller filter.
u16 BoundButtonsNow() {
    u16 held = 0;
    const bind::Map& km = bind::KeyboardMap();
    for (int c = 0; c < bind::kPadControls; ++c)
        for (int i = 0; i < bind::kSources; ++i)
            if (km.src[c][i] && WindowFocused() && SourceDown(km.src[c][i])) held |= u16(1u << c);
    if (!WindowFocused()) return held;
    for (const HostDevice& d : WindowControllers()) {
        HostPadState pad;
        if (!WindowControllerPad(d.id, &pad)) continue;
        u8 pressure[16] = {};
        bind::ApplyPad(bind::PadMap(d.name), &pad.buttons, pressure, pad.extra);
        held |= pad.buttons;
    }
    return held;
}

// The maintainer 2026-12-08 (ZOE v0.8.8 test): the stick did nothing in SELECT's menu - its pad report neutral while
// the menu is open (PadData), so PadMenuHeld's bits 0 there. Read from the devices as BoundButtonsNow does.
u16 StickDpadNow() {
    if (!WindowFocused()) return 0;
    constexpr int kTilt = 0x50;                             // (PadMenuHeld's)
    u16 held = 0;
    // The keyboard's left stick (W A S D by default: its binding's kStick* controls, as PadData reads them) - the
    // maintainer's next look the same day: Enter's menu, W A S D still nothing.
    const bind::Map& km = bind::KeyboardMap();
    auto key = [&](int control) {
        for (int i = 0; i < bind::kSources; ++i)
            if (km.src[control][i] && SourceDown(km.src[control][i])) return true;
        return false;
    };
    if (key(bind::kStickUp)) held |= 0x10u;
    if (key(bind::kStickRight)) held |= 0x20u;
    if (key(bind::kStickDown)) held |= 0x40u;
    if (key(bind::kStickLeft)) held |= 0x80u;
    for (const HostDevice& d : WindowControllers()) {
        HostPadState pad;
        if (!WindowControllerPad(d.id, &pad)) continue;
        const int x = int(pad.sticks[2]) - 0x80, y = int(pad.sticks[3]) - 0x80;     // the left stick (X, Y)
        held |= u16((y < -kTilt ? 0x10u : 0u) | (x > kTilt ? 0x20u : 0u) | (y > kTilt ? 0x40u : 0u) |
                    (x < -kTilt ? 0x80u : 0u));
    }
    return held;
}

namespace {

void PadData(u32 port, u8* data) {
    u16 buttons = 0xFFFF;                                   // active low: nothing pressed
    u8 pressure[16] = {};                                   // each input's, the most any source gives
    u16 keys = 0;
    int key_lx = 0x80, key_ly = 0x80;                       // W A S D: the left stick (centred: none)
    int key_rx = 0x80, key_ry = 0x80;                       // the right stick's keys, or W A S D under DODGE
    if (Drives(port, kKeyboardDevice)) {
        if (g_keyboard_mapper) {
            keys = g_keyboard_mapper();
            for (int i = 0; i < 16; ++i)
                if (keys & (1u << i)) pressure[i] = 0xFF;
        }
        // The keyboard's binding (CONTROLS > BUTTON MAPPING, input_bind.h; the default is the old fixed layout).
        const bind::Map& km = bind::KeyboardMap();
        auto held = [&](int control) {
            for (int i = 0; i < bind::kSources; ++i)
                if (km.src[control][i] && SourcePressed(km.src[control][i])) return true;
            return false;
        };
        if (!g_keyboard_mapper)
            for (int c = 0; c < bind::kPadControls; ++c)
                if (held(c)) keys |= u16(1u << c), pressure[c] = 0xFF;
        // A stick from four keys: both of a pair held, centred.
        auto axis = [&](int minus, int plus, int* v) {
            if (held(minus)) *v = 0x00;
            if (held(plus)) *v = *v == 0x00 ? 0x80 : 0xFF;
        };
        // DODGE held (God of War II #2): the left stick's keys push the right stick - the left one stays centred.
        const bool dodge = held(bind::kDodge);
        axis(bind::kStickLeft, bind::kStickRight, dodge ? &key_rx : &key_lx);
        axis(bind::kStickUp, bind::kStickDown, dodge ? &key_ry : &key_ly);
        if (key_rx == 0x80) axis(bind::kRStickLeft, bind::kRStickRight, &key_rx);
        if (key_ry == 0x80) axis(bind::kRStickUp, bind::kRStickDown, &key_ry);
    }
    const bool key_stick = key_lx != 0x80 || key_ly != 0x80;
    const bool key_rstick = key_rx != 0x80 || key_ry != 0x80;
    buttons &= u16(~keys);
    // PS2HOST_SCRIPT_CONTROLLER=1: scripted presses as a controller's (a
    // game's controller filter sees them; L2's and R2's pressure the
    // triggers' travel) - to test a game's own controls in a scripted run.
    // The player's own presses (--press without padN:) are player 1's.
    static const bool script_controller = std::getenv("PS2HOST_SCRIPT_CONTROLLER") != nullptr;
    HostPadState scripted;
    if (Everyones(port))
        for (const Press& p : Script())
            if (!p.device && g_frame >= p.from && g_frame <= p.to) {
                if (script_controller) {
                    scripted.buttons |= u16(1u << p.input);
                    if (p.input == 8) scripted.l2 = p.pressure;
                    if (p.input == 9) scripted.r2 = p.pressure;
                    continue;
                }
                buttons &= u16(~(1u << p.input));
                pressure[p.input] = std::max(pressure[p.input], p.pressure);
            }
    // The port's controllers, each as the player pressed it, then through a
    // game's own controls (SetControllerFilter), together: the buttons any
    // holds, the most pressure, the sticks of the first pushed off centre.
    std::vector<HostPadState> pads;
    std::vector<std::string> pad_names;                     // each window controller's (its binding's), "" else
    for (const HostDevice& d : WindowControllers()) {
        HostPadState pad;
        if (Drives(port, d.id) && WindowControllerPad(d.id, &pad)) pads.push_back(pad), pad_names.push_back(d.name);
    }
    if (script_controller && Everyones(port) && pads.empty()) pads.push_back(scripted);
    for (u32 n : ScriptedDevices())
        if (Drives(port, kScriptedDevice + n)) pads.push_back(ScriptedPad(n));
    const bool controller = !pads.empty();
    HostPadState pad;
    u16 controller_held = 0;
    bool sticks = false;
    for (std::size_t n = 0; n < pads.size(); ++n) {
        HostPadState& p = pads[n];
        p.port = u8(port);
        controller_held |= p.buttons;
        for (int i = 0; i < 4; ++i) sticks = sticks || std::abs(int(p.sticks[i]) - 0x80) > 0x50;
        for (int i = 0; i < 16; ++i)
            if (p.buttons & (1u << i)) p.pressure[i] = 0xFF;
        if (p.buttons & (1u << 8)) p.pressure[8] = std::max<u8>(p.l2, 1);
        if (p.buttons & (1u << 9)) p.pressure[9] = std::max<u8>(p.r2, 1);
        // The controller's binding (CONTROLS > BUTTON MAPPING): its buttons by place onto the inputs; the
        // triggers' travel follows L2 / R2 wherever they come from.
        if (n < pad_names.size()) {
            bind::ApplyPad(bind::PadMap(pad_names[n]), &p.buttons, p.pressure, p.extra);
            p.l2 = (p.buttons & (1u << 8)) ? p.pressure[8] : 0;
            p.r2 = (p.buttons & (1u << 9)) ? p.pressure[9] : 0;
        }
        // A game's own controls (SetControllerFilter): the controller's alone.
        if (g_controller_filter) g_controller_filter(&p);
        if (n == 0) {
            pad = p;
            continue;
        }
        pad.buttons |= p.buttons;
        for (int i = 0; i < 16; ++i) pad.pressure[i] = std::max(pad.pressure[i], p.pressure[i]);
        pad.l2 = std::max(pad.l2, p.l2);
        pad.r2 = std::max(pad.r2, p.r2);
        bool centred = true;
        for (int i = 0; i < 4; ++i) centred = centred && std::abs(int(pad.sticks[i]) - 0x80) <= 0x10;
        if (centred) std::copy(std::begin(p.sticks), std::end(p.sticks), std::begin(pad.sticks));
    }
    if (controller) {
        for (int i = 0; i < 16; ++i)
            if (pad.buttons & (1u << i)) pressure[i] = std::max(pressure[i], pad.pressure[i]);
        buttons &= u16(~pad.buttons);
    }
    // A key or a controller's button newly down, or a stick pushed well off
    // its centre: that device the player's now.
    Before& before = g_before[port < kPadPorts ? port : 0];
    if (keys & ~before.keys) g_last_device = InputDevice::kKeyboard, g_last_input_frame = g_frame;
    if (controller && ((controller_held & ~before.controller) || (sticks && !before.sticks)))
        g_last_device = InputDevice::kController, g_last_input_frame = g_frame;
    before.keys = keys;
    before.controller = controller_held;
    before.sticks = sticks;
    if (g_pad_hook && Everyones(port)) {
        // (asked once a frame: both ports' the same)
        static u64 hook_frame = ~0ull;
        static u16 hook_buttons = 0;
        if (hook_frame != g_frame) hook_buttons = g_pad_hook(), hook_frame = g_frame;
        const u16 hooked = hook_buttons;
        buttons &= u16(~hooked);
        for (int i = 0; i < 16; ++i)
            if (hooked & (1u << i)) pressure[i] = 0xFF;
    }
    // Select is the port's menu's (EnableSelectMenu), never the game's - where the menu does not open (scenes,
    // movies, menus: SetSelectAllowed) it does nothing (the maintainer 2026-11-21: Select skipping a scene as Start
    // "sorgt für mehr Probleme als es wert ist" - taken out again).
    if (!SelectToGame()) buttons |= 1u;
    if (PcMenuOpen()) {                     // the PC settings panel has the keys
        buttons = 0xFFFF;
        pad = HostPadState{};
        std::fill(std::begin(pressure), std::end(pressure), u8(0));
    }
    if (port == 0) g_held = u16(~buttons);
    data[0] = u8(buttons);
    data[1] = u8(buttons >> 8);
    // Then, as libpad's DualShock 2 report has them: the sticks (right X, Y,
    // left X, Y), centred without a controller, and the pressure of the
    // pressure-sensitive buttons - right, left, up, down, triangle, circle,
    // cross, square, L1, R1, L2, R2 - full when pressed, the triggers' own
    // travel for L2 and R2 (or wherever a controller filter puts it), a
    // scripted press's its own. (Sticks read as 0 are pushed fully up and
    // left: with them there, the frontend saw input held and never a press.)
    for (u32 i = 2; i < 6; ++i) data[i] = controller ? pad.sticks[i - 2] : 0x80;
    // The keyboard's W A S D over a controller's left stick while held (merged, as the buttons).
    if (key_stick && !PcMenuOpen()) {
        data[4] = u8(key_lx);
        data[5] = u8(key_ly);
    }
    if (key_rstick && !PcMenuOpen()) {                      // (the right stick's keys / DODGE: data 2, 3)
        data[2] = u8(key_rx);
        data[3] = u8(key_ry);
    }
    // PadMenuHeld: the left stick (a controller's, or W A S D) as the d-pad for the port's own pages, taken before a
    // hold makes the game's report neutral (the maintainer's fresh-user session 2026-12-06: W A S D did nothing in
    // God of War II's OPTIONS, only in the game's main menu).
    if (port == 0 && PcMenuOpen()) g_stick_dpad = 0;       // (the panel has the keys; its sticks read 0 there)
    else if (port == 0) {
        constexpr int kTilt = 0x50;
        const int x = int(data[4]) - 0x80, y = int(data[5]) - 0x80;
        g_stick_dpad = u16((y < -kTilt ? 0x10u : 0u) | (x > kTilt ? 0x20u : 0u) | (y > kTilt ? 0x40u : 0u) |
                           (x < -kTilt ? 0x80u : 0u));
    }
    // The game's own left stick (SetStickHook), after the merge and PadMenuHeld's look (a port's pages keep the
    // player's stick); asked once a frame, both ports the same.
    if (g_stick_hook && Everyones(port) && !PcMenuOpen()) {
        static u64 stick_frame = ~0ull;
        static bool stick_on = false;
        static u8 stick_x = 0x80, stick_y = 0x80;
        if (stick_frame != g_frame) stick_on = g_stick_hook(&stick_x, &stick_y), stick_frame = g_frame;
        if (stick_on) data[4] = stick_x, data[5] = stick_y;
    }
    static const int kPressure[12] = {5, 7, 4, 6, 12, 13, 14, 15, 10, 11, 8, 9};
    for (u32 i = 0; i < 12; ++i) data[6 + i] = (buttons >> kPressure[i]) & 1 ? 0 : pressure[kPressure[i]];
    if (port == 0) RecordOrReplay(data);    // (port 0's alone: one player's session)
    // Held (HoldGameInput): the game's report neutral - no button, the sticks centred, no pressure - after
    // PadButtonsHeld took the real one (scripted presses and a replay's too) and a recording kept it: the port's
    // own page over a game menu that goes on reading the pad (God of War II's PAUSE > Options, 2026-11-26).
    if (g_hold_game_input.load(std::memory_order_relaxed))
        for (u32 i = 0; i < kDataBytes; ++i) data[i] = i < 2 ? 0xFF : i < 6 ? 0x80 : 0;
}

// A port's motors: its controllers' - every controller's while port 0 has them all.
void PortRumble(u32 port, u8 large, u8 small) {
    if (!Split()) {
        if (port == 0) HostRumble(large, small);
        return;
    }
    for (const HostDevice& d : WindowControllers())
        if (Drives(port, d.id)) HostRumbleOf(d.id, large, small);
}

// PS2HOST_DBC_LOG=1: every dbcman call with its frame and first words, and each socket's written state when its
// buttons change or a write is skipped (DbcFrame) - to see a game make, drop or move its sockets.
bool DbcLog() {
    static const bool on = std::getenv("PS2HOST_DBC_LOG") != nullptr;
    return on;
}

std::vector<u8> Server(u32 procedure, const std::vector<u8>& request) {
    Dbc& d = D();
    if (DbcLog())
        std::fprintf(stderr, "[dbc] frame %llu: procedure 0x%08X, %zu bytes: %08X %08X %08X %08X | +24 %08X +28 %08X +2C %08X\n",
                     (unsigned long long)g_frame, unsigned(procedure), request.size(), unsigned(At(request, 0)),
                     unsigned(At(request, 4)), unsigned(At(request, 8)), unsigned(At(request, 0xC)),
                     unsigned(At(request, 0x24)), unsigned(At(request, 0x28)), unsigned(At(request, 0x2C)));
    std::vector<u8> answer(request.size() < 0x30 ? 0x30 : request.size(), 0);
    std::copy(request.begin(), request.end(), answer.begin());
    switch (procedure) {
        case 0x80001363u:
            Put(answer, 0, g_version);
            return answer;
        case 0x80001304u:
            d.work = At(request, 4);
            return answer;
        case 0x80001301u: {
            Socket s;
            s.port = At(request, 8);
            s.block[0] = At(request, 0x28);
            s.block[1] = At(request, 0x2C);
            s32 id = -1;
            if (s.port < kPorts)
                for (s32 n = 0; n < 16 && id < 0; ++n)
                    if (!d.sockets.count(n)) id = n;
            if (id >= 0) d.sockets[id] = s;
            char text[128];
            std::snprintf(text, sizeof text, "DBC: socket %d on port %u (blocks 0x%08X, 0x%08X)%s",
                          int(id), unsigned(s.port), unsigned(s.block[0]), unsigned(s.block[1]),
                          id < 0 ? ": no such port" : Present(s.port) ? "" : ": nothing plugged in");
            Note("dbc socket " + std::to_string(s.port), text);
            Put(answer, 0x24, u32(id));
            return answer;
        }
        case 0x80001302u:
            d.sockets.erase(s32(At(request, 0)));
            return answer;
        case 0x80001303u: {
            const auto found = d.sockets.find(s32(At(request, 0)));
            Put(answer, 4, found != d.sockets.end() && Present(found->second.port) ? 0 : u32(-1));
            return answer;
        }
        case 0x8000131Bu: {
            const u32 command_bytes = At(request, 0xC), data_bytes = At(request, 0x10);
            if (data_bytes == 2 && command_bytes == 1 && request.size() > 0x16 && request[0x16] == 3) {
                const u32 value = u32(request[0x14]) | u32(request[0x15]) << 8;
                const u8 small = (value & 1) ? 255 : 0, large = u8(std::min(255u, value >> 1));
                if (std::getenv("PS2HOST_RUMBLE_LOG"))     // the controller side's clock (vulkan_display)
                    std::fprintf(stderr, "[rumble] %lld ms: game dbc large %u small %u (0x%04X)\n",
                                 static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch()).count()),
                                 unsigned(large), unsigned(small), unsigned(value));
                const auto socket = d.sockets.find(s32(At(request, 0)));
                PortRumble(socket != d.sockets.end() ? socket->second.port : 0, large, small);
            } else {
                char text[128];
                std::snprintf(text, sizeof text, "DBC: SendData2 command length %u, data length %u (ignored)",
                              unsigned(command_bytes), unsigned(data_bytes));
                Note("dbc senddata2 " + std::to_string(command_bytes) + "/" + std::to_string(data_bytes), text);
            }
            return answer;
        }
        case 0x8000131Au: {
            // sceDbcReceiveData: +0 socket, +4 command, +8 room. Answer: +0x20C
            // the result (< 0: failed), +8 the length, +0xC the data - whose
            // first byte libpad2 reads as the device's state (1: connected).
            if (answer.size() < 0x210) answer.resize(0x210, 0);
            const auto found = d.sockets.find(s32(At(request, 0)));
            const bool there = found != d.sockets.end() && Present(found->second.port);
            Put(answer, 0x20C, there ? 0 : u32(-1));
            Put(answer, 8, there ? 1 : 0);
            answer[0xC] = there ? 1 : 0;
            return answer;
        }
        default: {
            char text[96];
            std::snprintf(text, sizeof text, "IOP: dbcman procedure 0x%08X is not implemented (zeros)",
                          unsigned(procedure));
            Note("dbcman " + std::to_string(procedure), text);
            std::fill(answer.begin(), answer.end(), 0);
            return answer;
        }
    }
}

/*
 * The older controller module, padman (servers 0x80000100 and 0x80000101),
 * behind libpad 2.x - as Mister Mosquito's copy (0x0010AF50-0x0010C100,
 * "PsIIlibpad  2300", padman 4.x) speaks it. A call is procedure 1 with a
 * 0x80-byte buffer: +0 the command, then its arguments; the answer's result
 * is at +0xC.
 *
 *   0x12  version: +0xC = major << 8 | minor (the library needs major 4)
 *   0x10  init      0x0F  end
 *   0x01  scePadPortOpen: +4 port, +8 slot, +0x10 the EE pad area (two
 *         0x80-byte frames); answer +0x14 the IOP address libpad DMAs its
 *         actuator settings to
 *   0x0E  scePadPortClose: +4 port, +8 slot
 *
 * The module writes the pad's state into the older of the two frames each
 * frame, numbering it past the other:
 *   +0x00 the report: 0 (ok), the mode ID (0x73: DualShock, analog), the
 *         buttons (active low), the sticks; its length at +0x60
 *   +0x58 u32 frame number (libpad reads the frame with the larger)
 *   +0x50 u16 mode table (pad types: 4 digital, 7 DualShock), +0x64 2 (a
 *         controller with modes), +0x65 the mode ID, +0x68 modes, +0x69 the
 *         current mode, +0x6A actuators
 *   +0x70 state (6: stable), +0x71 request state (0: done, 2: busy),
 *   +0x72 1 (a controller is there)
 */
struct PadArea {
    u32 port = 0, slot = 0, area = 0;
    u32 frame = 0;
};
std::map<u64, PadArea>& PadAreas() {
    static std::map<u64, PadArea> areas;
    return areas;
}
constexpr u8 kPadmanMode = 0x73;                // DualShock, analog: 3 halfwords after the header
// scePadSetActAlign's per port (0x08): which byte of SetActDirect's data drives which motor - libpad's default
// before any (small motor first, then the large one).
u8 g_padman_align[2][6] = {{0, 1, 0xFF, 0xFF, 0xFF, 0xFF}, {0, 1, 0xFF, 0xFF, 0xFF, 0xFF}};

std::vector<u8> Padman(u32 /*procedure*/, const std::vector<u8>& request) {
    std::vector<u8> answer(request.size() < 0x80 ? 0x80 : request.size(), 0);
    std::copy(request.begin(), request.end(), answer.begin());
    const u32 command = At(request, 0);
    switch (command) {
        case 0x12:
            Put(answer, 0xC, 0x0400);
            return answer;
        case 0x10: case 0x0F:
            Put(answer, 0xC, 1);
            return answer;
        case 0x01: {
            PadArea p;
            p.port = At(request, 4);
            p.slot = At(request, 8);
            p.area = At(request, 0x10);
            PadAreas()[u64(p.port) << 32 | p.slot] = p;
            char text[96];
            std::snprintf(text, sizeof text, "PAD: port %u slot %u open (pad area 0x%08X)%s",
                          unsigned(p.port), unsigned(p.slot), unsigned(p.area),
                          Present(p.port) && p.slot == 0 ? "" : ": nothing plugged in");
            Note("padman open " + std::to_string(p.port), text);
            Put(answer, 0xC, 1);
            Put(answer, 0x14, 0x001F0000u + 0x100 * (p.port * 4 + p.slot));
            return answer;
        }
        case 0x0E:
            PadAreas().erase(u64(At(request, 4)) << 32 | At(request, 8));
            Put(answer, 0xC, 1);
            return answer;
        // RUMBLE (porting guide 4c; ZOE US, 2026-11-19): 0x08 scePadSetActAlign - +4 port, +0xC six bytes, each
        // actuator's place in the 0x07 data (0 the small motor, 1 the large, 0xFF none); 0x07 scePadSetActDirect -
        // +4 port, +0xC six bytes: by the alignment the small motor's (on when not 0) and the large one's (0-255).
        // ZOE: align 00 01 FF FF FF FF, then 01 DC (both on, the large at 220) fading DC CB BA ... 32, then 00 00.
        case 0x08: {
            const u32 port = At(request, 4) & 1;
            for (u32 i = 0; i < 6 && 0xC + i < request.size(); ++i) g_padman_align[port][i] = request[0xC + i];
            Put(answer, 0xC, 1);
            return answer;
        }
        case 0x07: {
            const u32 port = At(request, 4) & 1;
            u8 small = 0, large = 0;
            for (u32 i = 0; i < 6 && 0xC + i < request.size(); ++i) {
                const u8 value = request[0xC + i];
                if (g_padman_align[port][i] == 0) small = value ? 255 : 0;
                else if (g_padman_align[port][i] == 1) large = value;
            }
            if (std::getenv("PS2HOST_RUMBLE_LOG"))     // the time on the controller side's clock (vulkan_display)
                std::fprintf(stderr, "[rumble] %lld ms: game port %u large %u small %u\n",
                             static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now().time_since_epoch()).count()),
                             unsigned(port), unsigned(large), unsigned(small));
            PortRumble(port, large, small);
            Put(answer, 0xC, 1);
            return answer;
        }
        default: {
            char text[96];
            std::snprintf(text, sizeof text, "PAD: padman command 0x%X (answered done)", unsigned(command));
            Note("padman " + std::to_string(command), text);
            if (std::getenv("PS2HOST_RUMBLE_LOG")) {        // the call's words (the actuator commands among them)
                std::fprintf(stderr, "[pad] padman command 0x%X:", unsigned(command));
                for (u32 i = 0; i < 0x20 && i + 4 <= request.size(); i += 4) std::fprintf(stderr, " %08X", unsigned(At(request, i)));
                std::fputc('\n', stderr);
            }
            Put(answer, 0xC, 1);
            return answer;
        }
    }
}

void PadmanFrame() {
    Memory& m = GuestMemory();
    for (auto& [key, p] : PadAreas()) {
        const u32 f = p.area + 0x80 * ((p.frame + 1) & 1);
        ++p.frame;
        const bool present = Present(p.port) && p.slot == 0;
        for (u32 i = 0; i < 0x80; i += 4) m.Write(f + i, 0, 4);
        m.Write(f + 0x58, p.frame, 4);
        m.Write(f + 0x70, present ? 6 : 0, 1);           // stable, or disconnected
        m.Write(f + 0x71, 0, 1);
        if (!present) continue;
        u8 data[kDataBytes];
        PadData(p.port, data);
        static const bool pad_log = std::getenv("PS2HOST_PAD_LOG") != nullptr;
        if (pad_log && (data[0] != 0xFF || data[1] != 0xFF))
            std::fprintf(stderr, "[pad] frame %llu port %u area 0x%08X frame# %u buttons %02X%02X\n",
                         (unsigned long long)g_frame, unsigned(p.port), unsigned(f), unsigned(p.frame), data[1], data[0]);
        const u32 length = 2 + 2 * (kPadmanMode & 0xF);
        m.Write(f + 0, 0, 1);
        m.Write(f + 1, kPadmanMode, 1);
        for (u32 i = 0; i + 2 < length; ++i) m.Write(f + 2 + i, data[i], 1);
        m.Write(f + 0x60, length, 4);
        m.Write(f + 0x50, 4, 2);                         // digital,
        m.Write(f + 0x52, 7, 2);                         // DualShock
        m.Write(f + 0x64, 2, 1);
        m.Write(f + 0x65, kPadmanMode, 1);
        m.Write(f + 0x68, 2, 1);
        m.Write(f + 0x69, 1, 1);
        m.Write(f + 0x6A, 2, 1);
        m.Write(f + 0x72, 1, 1);
    }
}

}  // namespace

bool ScriptPress(const std::string& spec, u64 from, u64 to, u8 pressure) {
    static const char* const kNames[16] = {"select", "l3", "r3", "start", "up", "right", "down", "left",
                                           "l2", "r2", "l1", "r1", "triangle", "circle", "cross", "square"};
    // padN:BUTTON - scripted controller N's (from 1).
    std::string button = spec;
    u32 device = 0;
    if (spec.compare(0, 3, "pad") == 0 && spec.find(':') != std::string::npos) {
        device = u32(std::strtoul(spec.c_str() + 3, nullptr, 10));
        if (!device || device > 0xFFFF) return false;
        button = spec.substr(spec.find(':') + 1);
    }
    for (int i = 0; i < 16; ++i)
        if (button == kNames[i]) {
            Script().push_back({i, from, to, pressure, device});
            return true;
        }
    return false;
}

std::vector<HostDevice> HostDevices() {
    std::vector<HostDevice> list;
    list.push_back({kKeyboardDevice, "Keyboard & mouse", ControllerFamily::kOther});
    for (const HostDevice& d : WindowControllers()) list.push_back(d);
    for (u32 n : ScriptedDevices())
        list.push_back({kScriptedDevice + n, "Scripted controller " + std::to_string(n), ControllerFamily::kOther});
    return list;
}

bool HostDevicePad(u32 id, HostPadState* state) {
    if (id > kScriptedDevice && id <= kScriptedDevice + 0xFFFF) {
        *state = ScriptedPad(id - kScriptedDevice);
        return true;
    }
    return id != kKeyboardDevice && WindowControllerPad(id, state);
}

void SplitChanged();

void SetPortDevices(u32 port, const std::vector<u32>& devices) {
    if (port >= kPadPorts) return;
    if (!g_assigned) {
        g_assigned = true;
        for (auto& d : g_port_devices) d.clear();
    }
    const bool was = Split();
    g_port_devices[port] = devices;
    if (Split() || was) SplitChanged();
    std::string text = "players: port " + std::to_string(port) + " has";
    for (u32 id : devices) text += " " + std::to_string(id);
    std::fprintf(stderr, "[pad] %s\n", text.c_str());
}

// The ports split or joined: motors stopped (their controllers change), and
// the trigger effects follow port 0's controllers while split (the
// keyboard's id, no controller's, when it has none: none has them).
void SplitChanged() {
    for (const HostDevice& d : WindowControllers()) HostRumbleOf(d.id, 0, 0);
    std::vector<u32> targets;
    if (Split()) {
        for (u32 id : g_port_devices[0])
            if (id != kKeyboardDevice) targets.push_back(id);
        if (targets.empty()) targets.push_back(kKeyboardDevice);
    }
    HostTriggerTargets(targets);
}

void ResetPortDevices() {
    if (!g_assigned) return;
    const bool was = Split();
    g_assigned = false;
    for (auto& d : g_port_devices) d.clear();
    if (was) SplitChanged();
    std::fprintf(stderr, "[pad] players: every device on port 0 again\n");
}

void SetPortsSplit(bool on) {
    const bool was = Split();
    g_split = on;
    if (Split() != was) SplitChanged();
}

bool PortsAssigned() { return g_assigned; }

bool ScriptKey(const std::string& key, u64 from, u64 to) {
    static const std::pair<const char*, int> kNames[] = {
        {"enter", ps2platform::key::kReturn},    {"escape", ps2platform::key::kEscape},
        {"space", ps2platform::key::kSpace},     {"backspace", ps2platform::key::kBack},
        {"tab", ps2platform::key::kTab},         {"up", ps2platform::key::kUp},
        {"down", ps2platform::key::kDown},       {"left", ps2platform::key::kLeft},
        {"right", ps2platform::key::kRight},     {"lshift", ps2platform::key::kLShift},
        {"rshift", ps2platform::key::kRShift},   {"lctrl", ps2platform::key::kLControl},
        {"rctrl", ps2platform::key::kRControl}};
    int vk = 0;
    if (key.size() == 1 && std::isalnum(static_cast<unsigned char>(key[0])))
        vk = std::toupper(static_cast<unsigned char>(key[0]));
    else if (key.size() > 2 && key[0] == '0' && (key[1] == 'x' || key[1] == 'X'))
        vk = int(std::strtol(key.c_str() + 2, nullptr, 16));
    else
        for (const auto& [name, code] : kNames)
            if (key == name) vk = code;
    if (vk <= 0 || vk > 0xFE) return false;
    KeyScript().push_back({vk, from, to});
    return true;
}

bool ScriptedKeyDown(int key) {
    for (const KeyPress& k : KeyScript())
        if (k.key == key && g_frame >= k.from && g_frame <= k.to) return true;
    return false;
}

bool KeysScripted() { return !KeyScript().empty(); }

bool RecordInput(const std::string& path) {
    g_record = std::fopen(path.c_str(), "w");
    return g_record != nullptr;
}

bool ReplayInput(const std::string& path) {
    std::FILE* file = std::fopen(path.c_str(), "r");
    if (!file) return false;
    char line[256];
    while (std::fgets(line, sizeof line, file)) {
        Report r{};
        char* at = line;
        r.frame = std::strtoull(at, &at, 10);
        u32 i = 0;
        for (; i < kDataBytes; ++i) {
            char* end = nullptr;
            const unsigned long value = std::strtoul(at, &end, 16);
            if (end == at) break;
            r.data[i] = u8(value);
            at = end;
        }
        if (i == kDataBytes) g_replay.push_back(r);
    }
    std::fclose(file);
    g_replaying = true;
    return !g_replay.empty();
}

// Developer runs only (no player sees these): PS2HOST_HOLD=ADDR=VALUE[/SIZE],... writes each value (hex, SIZE 1, 2
// or 4 bytes, 4 without) to guest memory every frame - a test's cheat, e.g. a life counter kept full to reach a
// game's ending in a scripted run. PS2HOST_DUMP_RAM_EVERY=N[,DIR]: EE RAM written every N frames as
// DIR/ram_<frame>.bin (DIR "." without) - to find such a counter by comparing dumps.
namespace {
// *PTR+OFF~VALUE: through a pointer - the word at PTR (an object's address, wherever it was made) plus OFF.
struct Hold { u32 address; u32 value; u32 size; bool if_below = false; bool through = false; u32 offset = 0; };
const std::vector<Hold>& Holds() {
    static const std::vector<Hold> holds = [] {
        std::vector<Hold> out;
        const char* env = std::getenv("PS2HOST_HOLD");
        if (!env) return out;
        std::string spec = env;
        std::size_t at = 0;
        while (at < spec.size()) {
            std::size_t end = spec.find(',', at);
            if (end == std::string::npos) end = spec.size();
            const std::string one = spec.substr(at, end - at);
            at = end + 1;
            const std::size_t eq = one.find_first_of("=~");
            if (eq == std::string::npos) continue;
            Hold h{0, 0, 4};
            {
                const char* p = one.c_str();
                if (*p == '*') h.through = true, ++p;
                char* end_of = nullptr;
                h.address = u32(std::strtoul(p, &end_of, 16));
                if (h.through && end_of && *end_of == '+') h.offset = u32(std::strtoul(end_of + 1, nullptr, 16));
            }
            const std::size_t slash = one.find('/', eq);
            h.value = u32(std::strtoul(one.c_str() + eq + 1, nullptr, 16));
            if (slash != std::string::npos) h.size = u32(std::strtoul(one.c_str() + slash + 1, nullptr, 10));
            if (h.size != 1 && h.size != 2) h.size = 4;
            // ADDR~VALUE: a float written only while the one there lies in (0, VALUE) - a counter inside an
            // object that is not always there (the memory holds something else before it is made).
            if (one.find('~') != std::string::npos) {
                h.if_below = true;
                h.size = 4;
                h.value = u32(std::strtoul(one.c_str() + one.find('~') + 1, nullptr, 16));
            }
            out.push_back(h);
            std::fprintf(stderr, "[hold] %08X = %X (%u bytes) every frame\n", unsigned(h.address), unsigned(h.value),
                         unsigned(h.size));
        }
        return out;
    }();
    return holds;
}
void HoldFrame() {
    if (Holds().empty()) return;
    Memory& m = GuestMemory();
    for (const Hold& h : Holds()) {
        u32 address = h.address;
        if (h.through) {
            const u32 base = u32(m.Read(h.address, 4)) & 0x1FFFFFFFu;
            if (base < 0x00100000u || base >= 0x02000000u) continue;     // no object now
            address = base + h.offset;
        }
        if (h.if_below) {
            const u32 now_bits = u32(m.Read(address, 4));
            float now, limit;
            std::memcpy(&now, &now_bits, 4);
            std::memcpy(&limit, &h.value, 4);
            // (at least 1: a pointer read as a float is tiny but above 0 - the object's memory after it is gone)
            if (!(now >= 1.0f && now < limit)) continue;
        }
        m.Write(address, h.value, h.size);
    }
}
void DumpRamFrame() {
    static const char* env = std::getenv("PS2HOST_DUMP_RAM_EVERY");
    if (!env) return;
    static const u64 every = std::max<u64>(1, std::strtoull(env, nullptr, 10));
    if (g_frame % every) return;
    static const std::string dir = [] {
        const char* comma = std::strchr(env, ',');
        return std::string(comma ? comma + 1 : ".");
    }();
    const std::string name = dir + "/ram_" + std::to_string(g_frame) + ".bin";
    const u8* ram = GuestMemory().rdram();
    if (std::FILE* f = std::fopen(name.c_str(), "wb")) {
        std::fwrite(ram, 1, 32u << 20, f);
        std::fclose(f);
    }
}
}  // namespace

// Each frame: every socket's device writes its state into the next block.
void DbcFrame() {
    ++g_frame;
    HoldFrame();
    DumpRamFrame();
    PadmanFrame();
    Dbc& d = D();
    Memory& m = GuestMemory();
    for (auto& [id, s] : d.sockets) {
        const bool present = Present(s.port);
        if (d.work) m.Write(d.work + 4 * u32(id), present ? 1 : 0, 4);
        const u32 b = s.block[(s.counter + 1) & 1];
        if (!b) {
            if (DbcLog() && g_frame % 300 == 0)
                std::fprintf(stderr, "[dbc] frame %llu: socket %d port %u skipped: no block\n",
                             (unsigned long long)g_frame, int(id), unsigned(s.port));
            continue;
        }
        if (!present) {                                 // an empty port: disconnected
            m.Write(b + 0, 0, 1);
            m.Write(b + 4, 0, 4);
            m.Write(b + 0x7C, ++s.counter, 4);
            continue;
        }
        u8 data[kDataBytes];
        PadData(s.port, data);
        if (DbcLog()) {
            static std::map<s32, u32> shown;
            const u32 buttons = u32(data[0]) | u32(data[1]) << 8;
            auto it = shown.find(id);
            if (it == shown.end() || it->second != buttons || g_frame % 300 == 0) {
                std::fprintf(stderr, "[dbc] frame %llu: socket %d port %u -> block 0x%08X counter %u, buttons %04X\n",
                             (unsigned long long)g_frame, int(id), unsigned(s.port), unsigned(b), unsigned(s.counter + 1),
                             unsigned(buttons));
                shown[id] = buttons;
            }
        }
        m.Write(b + 0, 1, 1);                           // connected
        m.Write(b + 1, 0, 1);
        m.Write(b + 2, kDataBytes, 1);
        m.Write(b + 3, kProfileBytes, 1);
        m.Write(b + 4, 1, 4);                           // valid
        for (u32 i = 0; i < kDataBytes; ++i) m.Write(b + 0x1C + i, data[i], 1);
        const u8 profile[kProfileBytes] = {0xFF, 0xFF, 0xFF, 0xFF, 0x00};
        for (u32 i = 0; i < kProfileBytes; ++i) m.Write(b + 0x1C + kDataBytes + i, profile[i], 1);
        m.Write(b + 0x7C, ++s.counter, 4);
    }
}

void InstallDbc() {
    RegisterRpcServer(0x80001300u, Server);
    // libdbc binds a client of its own to each send (SendData2, SendData3):
    // their servers' ids are the procedures', and dbcman answers them alike.
    RegisterRpcServer(0x8000131Bu, Server);
    RegisterRpcServer(0x8000131Cu, Server);
    // dbcman 3.1's two more (libdbc 3.10, God of War II 0x2B6DD8): a double-buffered send of up to 0x80 bytes,
    // {+0, +4, +8 length, +0xC data}, called in turn on each. libdbc's init waits for both to be bound.
    // 0x8000131F procedure 1 is 3.0's SendData2 again (P1's static reading of God of War II, 2026-11-25: 0x1889A0's
    // pad update -> 0x2B7A30 -> 0x2B6DD8; +0 the port handle, +4 0x0103400B, +8 0x28, +0xC command length 1, +0x10
    // data length 2, +0x14 the motor value (big << 1 | small), +0x16 the command 0x03) - the motors as 0x8000131B.
    // The rest is noted with its first words, the answer zeros.
    // Both buffers carry it (P1 2026-12-06, the maintainer's "rumbles too long": the game alternates them - 0x8000131E
    // procedure 0 had the same request, unanswered, so every other motor update, the 'off' among them, was lost and
    // the controller kept the last level): taken by the request's shape on either.
    for (u32 sid : {0x8000131Eu, 0x8000131Fu})
        RegisterRpcServer(sid, [sid](u32 procedure, const std::vector<u8>& request) {
            const bool motors = request.size() > 0x16 && At(request, 4) == 0x0103400Bu && At(request, 0xC) == 1 &&
                                At(request, 0x10) == 2 && request[0x16] == 3;
            if (motors || (sid == 0x8000131Fu && procedure == 1)) return Server(0x8000131Bu, request);
            char text[192];
            std::snprintf(text, sizeof text, "DBC: server 0x%08X procedure %u, %zu bytes: %08X %08X %08X %08X %08X %08X "
                          "(not implemented, zeros)", unsigned(sid), unsigned(procedure), request.size(),
                          unsigned(At(request, 0)), unsigned(At(request, 4)), unsigned(At(request, 8)),
                          unsigned(At(request, 0xC)), unsigned(At(request, 0x10)), unsigned(At(request, 0x14)));
            Note("dbc " + std::to_string(sid) + " " + std::to_string(procedure) + " " +
                     std::to_string(request.size() > 0xC ? At(request, 8) : 0),
                 text);
            return std::vector<u8>(request.size() < 0x30 ? 0x30 : request.size(), 0);
        });
    RegisterRpcServer(0x80000100u, Padman);
    RegisterRpcServer(0x80000101u, Padman);
}

void SetDbcmanVersion(u32 version) {
    g_version = version;
    char text[80];
    std::snprintf(text, sizeof text, "DBC: dbcman answers version %u.%02X (the disc's DBCMAN.IRX)",
                  unsigned(version >> 8), unsigned(version & 0xFF));
    Note("dbcman version", text);
}

u16 PadButtonsHeld() { return g_held; }
u16 PadMenuHeld() { return u16(g_held | g_stick_dpad); }

InputDevice LastInputDevice(u64* frame) {
    if (frame) *frame = g_last_input_frame;
    return g_last_device;
}

void SetPadHook(u16 (*hook)()) { g_pad_hook = hook; }
void SetStickHook(bool (*hook)(u8* lx, u8* ly)) { g_stick_hook = hook; }

void HoldGameInput(bool hold) { g_hold_game_input.store(hold, std::memory_order_relaxed); }
bool GameInputHeld() { return g_hold_game_input.load(std::memory_order_relaxed); }

void SetControllerFilter(void (*filter)(HostPadState* pad)) { g_controller_filter = filter; }
void SetKeyboardMapper(u16 (*mapper)()) { g_keyboard_mapper = mapper; }

namespace {
struct MouseStep {
    u64 frame;
    float x, y;
    char action;            // 'L', 'R', 'U', 'D' or 0
};
std::vector<MouseStep>& MouseScript() {
    static std::vector<MouseStep> steps;
    return steps;
}
}  // namespace

bool ScriptMouse(const std::string& spec) {
    MouseStep step{};
    char action[2] = {};
    const int n = std::sscanf(spec.c_str(), "%llu:%f,%f,%1[LRUD]", reinterpret_cast<unsigned long long*>(&step.frame),
                              &step.x, &step.y, action);
    if (n < 3) return false;
    step.action = action[0];
    MouseScript().push_back(step);
    std::sort(MouseScript().begin(), MouseScript().end(),
              [](const MouseStep& a, const MouseStep& b) { return a.frame < b.frame; });
    return true;
}

bool ScriptedMouse(HostMouseState* state) {
    if (MouseScript().empty()) return false;
    *state = HostMouseState{};
    for (const MouseStep& s : MouseScript()) {
        if (s.frame > g_frame) break;
        state->over = true;
        state->x = s.x;
        state->y = s.y;
        if (s.frame == g_frame) {
            state->moved = true;
            if (s.action == 'L') state->pressed |= 1;
            if (s.action == 'R') state->pressed |= 4;
            if (s.action == 'U') state->wheel += 1.0f;
            if (s.action == 'D') state->wheel -= 1.0f;
        }
    }
    return true;
}

}  // namespace ps2host
