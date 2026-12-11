/*
 * The host's run state, shared by its parts: dispatch, the kernel, devices and
 * the report. Not part of the interface a game port uses (host.h).
 */

#ifndef PS2HOST_RUN_H
#define PS2HOST_RUN_H

#include <atomic>
#include <cstdint>
#include <map>
#include <string>
#include <functional>
#include <vector>

#include "ps2host/host.h"
#include "ps2rt/lifted.h"

namespace ps2gpu {
class Display;
}

namespace ps2host {

/* Thrown when the guest asks for something the host does not provide yet: the
   run stops there and the report says what it was. */
struct Unimplemented {
    std::string what;
};

/* Thrown when the guest program exits through the kernel. */
struct GuestExit {
    s32 code;
};

/* Run a guest function: an override if there is one, else the translated code. */
void Dispatch(lifted::Context& c, u32 address);

/* A fresh EE register context. VU0's vf0 reads (0, 0, 0, 1) in hardware: macro
   code multiplies by vf0w for a 1.0 (Burnout 3's menu fades do), so it starts
   so, and nothing writes it (lifted::Cop2 drops writes to vf0). */
inline lifted::Context NewContext() {
    lifted::Context c{};
    c.vf[0][3] = 0x3F800000u;
    return c;
}

/* What the run touched, for the report at the end. */
struct Stats {
    std::map<u32, u64> calls;                  /* function -> times called */
    std::map<s32, u64> syscalls;               /* service -> times called, beyond the array's */
    u64 syscall_counts[0x200] = {};            /* service + 0x100 -> times called */
    std::vector<u32> stopped_in;               /* the stack when the run stopped */
    std::vector<u32> interrupted_in;           /* ...and, if that was a handler, the thread's */
    std::vector<std::string> notes;            /* one line per first-time event */
    /* Code run where it was copied to: (run address, the executable's copy). */
    std::vector<std::pair<u32, u32>> discovered;
};
Stats& RunStats();

/* Whether --trace was given: log every call and kernel service, not only the first. */
bool Tracing();

/* A one-time note: logged the first time `key` is seen, then only counted. */
void Note(const std::string& key, const std::string& text);
/* Whether a Note under `key` would be logged (so its text is worth making). */
bool Noting(const std::string& key);
// --notes: every event noted, repeats included (Noting's answer for any key).
bool NotingAll();

/* Threads (threads.cpp): run the program's first thread from `entry` under the
   kernel's scheduler; returns only by throwing why the run ended. */
void RunThreads(const lifted::Context& initial, u32 entry, s64 loop_budget);
/* The running thread's guest call stack (or the interrupt handlers'). */
std::vector<u32>& CurrentCalls();
/* The sampler's (profile.cpp): the guest call stack now, innermost first, up
   to max entries, read while the EE's host thread is suspended. */
int GuestCallsNow(u32* out, int max);
/* Guest coroutines: code that switches guest stacks itself - a game's own task
   system, saving a task's registers and jumping into another's - cannot run
   as nested native calls. Each guest stack runs on a host fiber of the EE
   thread running it instead, and the port's overrides of the game's switch
   routines switch fibers where the game switched stacks. The thread keeps its
   own fiber (null below); blocking in the kernel inside a coroutine resumes it
   there. Never in an interrupt handler. */
struct Coroutine;
/* A coroutine of the running thread that runs `body` once first switched to;
   when body returns, it is finished and the thread's own fiber resumes. */
Coroutine* CreateCoroutine(std::function<void()> body);
/* Run `to` (null: the thread's own fiber) until something switches back. */
void SwitchCoroutine(Coroutine* to);
/* The coroutine running now; null on the thread's own fiber. */
Coroutine* CurrentCoroutine();
bool CoroutineFinished(const Coroutine* co);
/* Free a coroutine that is not running; native frames left on it are dropped. */
void DeleteCoroutine(Coroutine* co);
/* In an interrupt handler: the call stack of the thread it interrupted. */
std::vector<u32> InterruptedCalls();
/* Every guest register context: the threads' and the interrupt handlers'. */
void ForEachContext(void (*visit)(lifted::Context&));
/* Each thread's state, for the report. */
std::string ThreadReport();
/* The thread, semaphore and interrupt services; false for any other service. */
bool ThreadSyscall(lifted::Context& c, s32 number, u64& result);

/* The IOP over SIF (iop.cpp): the transfers SifSetDma queues, and delivering
   one queued answer to the EE (false when none waits). */
void SifDma(u32 transfers, u32 count);
bool DeliverIopReply();
/* Whether an answer from the IOP waits to be delivered. */
bool IopReplyPending();
/* A packet from the IOP to the EE (a module's sceSifSendCmd): queued, and
   delivered as the SIF0 interrupt at the next safe point. */
void QueueIopPacket(std::vector<u8> packet);
/* A module's command sent from an IOP interrupt handler (sceSifSendCmd in
   one): delivered now, with the answers due before it, unless the EE is in
   an interrupt itself - so the EE's handler for it runs before the IOP goes
   on, as on the console, where it takes microseconds. */
void DeliverIopPacketNow();
/* A host RPC server's: its answer (the RPC end) reaches the EE `ns` later, on
   the host clock (virtual under --virtual-time) - a device's time, such as a
   CD read's. */
void DelayRpcReply(u64 ns);
/* Ask for interrupts to be delivered at the running thread's next loop head. */
void RequestDelivery();
/* The RPC-end packet answering an RPC request packet, for a server at
   `server` with receive buffers `buffer`/`cbuffer` (IOP addresses). */
void QueueRpcEnd(const std::vector<u8>& request, u32 server, u32 buffer, u32 cbuffer);
/* The IOP services the engine implements: CD/DVD (cdvd.cpp), ... */
void InstallIopServers();
void InstallFileIo();
void InstallLoadFile();
/* The release of the IOP's SDK modules ("2800"): the ROM's, or the replacement
   image's the IOP was rebooted with. Four characters, not terminated. */
const char* IopRelease();
/* The IOP rebooted with a replacement image from the disc (IOPRPnnn.IMG):
   the releases of its modules - loadfile's answers its version check. */
void UseIopImage(const std::string& path);
void InstallDbc();
/* The version dbcman answers (major << 8 | minor): the disc's DBCMAN.IRX's, from its .iopmod (loadfile.cpp). */
void SetDbcmanVersion(u32 version);
void InstallIopHeap();
/* libmc's memory card server (mcserv.cpp) over --memcard's directory. */
void InstallMcserv();
/* Signal an EE semaphore from the host (the IOP finishing a request); the
   running thread is not preempted. */
void SignalSemaphore(u32 id);
/* Run the DMA-completion handlers registered for a channel, as its interrupt. */
void RaiseDmac(u32 channel);
/* A channel's transfer has completed: its interrupt is delivered at the running
   thread's next loop head, or between threads - never inside the store that
   started the transfer, since code goes on to set up for the interrupt. */
void PostDmac(u32 channel);
/* A channel a device moves at its own pace (the IPU's) has finished: its
   D_STAT bit, and its interrupt as PostDmac (devices.cpp). */
void DmaChannelEnded(u32 channel);
/* Set (before budgets are spent) when the run must end, so the loop-head hook
   does not take a spent budget for its own request. */
std::atomic<bool>& StopRequested();

/* SDK library routines the host implements, applied by name (sdk.cpp). */
void ApplySdkOverrides(const FunctionEntry* table, std::size_t count);

/* The EE kernel: lifted::Syscall's implementation (kernel.cpp). */
void KernelSyscall(lifted::Context& c);
const char* SyscallName(s32 service);
/* A vertical blank's start, for the kernel: SetVSyncFlag's flag and CSR written, once (threads.cpp DeliverFrame). */
void KernelVblank(u64 frame);
/* GsPutIMR's mask, from any thread: bit 8 SIGNAL, 9 FINISH, ... masked when set (0xFF00 until put). */
u32 KernelGsImr();

/* Device registers with hardware meaning (devices.cpp). */
void InstallDevices();
/* Each vertical blank: write the displayed picture to `dir` every `every`
   frames, at most `limit` of them (--frames). */
void SetFrameDumps(const std::string& dir, int every, int limit, u64 from = 0);
/* The GPU renderer (gpu_bridge.cpp). Shadow: it draws beside the software GS;
   each frame its targets are compared with local memory (and written as BMP
   files into `dump_dir` when that is not empty); ShadowRtt also samples GPU
   targets as textures. Primary (--gpu): it draws instead of the software GS. */
enum class GpuMode { Shadow, ShadowRtt, Primary };
bool StartGpuRenderer(std::string* error, GpuMode mode, bool show);
void GpuShadowFrame(u64 frame, const std::string& dump_dir);
/* The frame's button symbols and lettered plates read and published now (prompts.h), not at the next frame's first
   draw - for --gs-replay, whose last picture has no next frame (on the thread that draws). */
void GpuSymbolsFrameEnd();
/* A capture (F12): the GPU's passes of `frame` dumped into `passes_dir`;
   then the picture shown, at the internal resolution and the PS2's, into
   `dir` (screen.bmp, screen_1x.bmp) - what it was, as text. GpuPrimary:
   the GPU draws (--gpu), so there is something to capture. */
void GpuCaptureBegin(u64 frame, const std::string& passes_dir);
std::string GpuCaptureScreen(const std::string& dir);
/* A target as the GPU holds it, at the internal resolution: <prefix>_target.bmp (colour) and <prefix>_alpha.bmp
   (its alpha as grey). False without --gpu or such a target (a GS replay's PS2HOST_REPLAY_DUMP_TARGET). */
bool GpuDumpTarget(const std::string& prefix, u32 fbp, u32 fbw, u32 psm);
/* --frames-dir's picture under --gpu: the buffer shown as the GPU drew it, at the PS2's resolution (local memory
   has the GPU's drawing only where something wrote it back - God of War II's dumps changed every 60 blanks,
   P1 2026-11-25). False: no GPU or no such target (the dump falls back to local memory). */
bool GpuWriteFrame(const std::string& path);
bool GpuPrimary();
/* The GPU renderer's internal resolution, now, as a factor on the lines (a
   GS replay's, 4:3; a run takes RENDER RESOLUTION's setting between frames
   - 0 goes back to it). */
void GpuSetScale(double factor);
/* SOFT DATE (ps2gpu::SetSoftDate, a port's GAME ENHANCEMENT): blended destination-alpha-tested draws into the
   target at `fbp` softened over `radius` GS pixels; radius 0 the GS's test (off). God of War II's BETTER SHADOWS:
   its shadows' DATE darkening of FBP 0x108. Any time; the next batches take it. Without --gpu: nothing. */
/* `multiply` (128ths, 0 the original): that darkening as the target times (128 - multiply) / 128 (NATURAL SHADOWS;
   with radius 0 at the GS's own edge). */
void GpuSetSoftDate(u32 fbp, u32 radius, u32 multiply = 0);
/* ALPHA TEST FAST (ps2gpu::SetAlphaTestFast, a port's RECOMP OPTION): two-pass alpha tests without batch ends, as
   PCSX2 draws them - not exact where a batch's primitives overlap. Any time. Without --gpu: nothing. */
void GpuSetAlphaTestFast(bool fast);
/* FEEDBACK FAST (ps2gpu::SetFeedbackFast): a primitive reading its own target where its batch drew does not end the
   batch, as PCSX2 draws it - not exact where they read each other's pixels. Any time. Without --gpu: nothing. */
void GpuSetFeedbackFast(bool fast);
/* RENDER RESOLUTION (gpu_bridge.cpp; the ports' rule): the line's text, the
   shown picture's size in the image's pixels ("896X784"), and a step either
   way, saved; false at the ends or where the device cannot hold it (the
   step refused). */
std::string RenderResolutionText();
bool StepRenderScale(int step);
/* F12 (the window's; no controller combination - games use them): capture the next frame. */
void RequestCapture();
std::string GpuShadowSummary();
/* The GPU bridge's texture decodes so far (--gs-replay's per-pass counts): [0] from the CPU's copy, [1] other texels
   an image kept under the key held (taken back, no decode), [2] from the GPU's own copy of local memory, [3] kept
   images let go at the limit a key keeps. */
void GpuDecodeCounts(u64 counts[4]);
/* --until-frame: stop the run when frame N is done (with --virtual-time, the
   same point every time). */
void SetUntilFrame(u64 frame);
/* --frame-times N: every N frames, a line with the frame rate over them. */
void SetFrameTimes(unsigned every);
/* --frame-log FILE: a row per vertical blank kept in memory (no I/O while the game runs) - the time, whether
   the game showed a new picture, and the busy/wait clocks of the threads - and written as CSV at the end. */
void SetFrameLog(bool on);
bool WriteFrameLog(const std::string& path);
/* The GS on a thread of its own (gs_thread.cpp; --gs-inline keeps it on the
   EE's): what feeds the GS goes through these, in order; SyncGs waits until
   the GS has taken all of it, before anything reads the GS's state. */
void StartGsThread();
/* Whether the GS runs on its own thread (StartGsThread, not stopped): only then are its ring's ends known
   (Gs::on_flush at each), and only then does the GPU bridge keep runs back (PS2HOST_GPU_RUNS). */
bool GsThreadRunning();
// The EE's time waiting for the GS thread to catch up (its Syncs, a full ring) so far, ns; VIF1's stage 2's the same.
u64 GsEeWaitNanoseconds();
u64 GsVif1WaitNanoseconds();
/* An on_draw keeps primitives back until Gs::on_flush (the GPU bridge's runs): SyncGs / GsDrain then ask the GS
   thread for them and wait until they are handed over, rather than it handing them over at every end of its ring. */
void GsKeepsBack(bool on);
/* On the EE: wait until VIF1's worker and the GS thread have taken all that
   was given them (a backlog run up while fast-forwarding, drained before
   frames are paced again). */
void GsDrain();
void StopGsThread();
void SyncGs();
void GsQword(int path, u64 low, u64 high);
void GsWord(int path, u32 word);
void GsWords(int path, const u32* words, u32 count, u32 from = ~0u);
/* SIGNAL / FINISH / LABEL raised by `raise` (address 0x60-0x62, the A+D value) as their write is handed to the GS
   thread (GsWords...), in stream order, instead of when the GS thread reaches it; empty: off. Set before the GIF's
   first word. GsEarlyEvents: whether on (the GS's own on_event then leaves them). */
void SetGsEarlyEvents(std::function<void(u32, u64)> raise);
bool GsEarlyEvents();
void GsPrivileged(u32 address, u64 value);
/* The end of frame N, in the GS's stream: the handler (the GPU bridge's, when
   the GPU draws: hand the frame to the GPU, show its picture) runs on the GS
   thread once the frame's packets are taken, so the EE need not wait for
   them. False when there is no handler: the EE syncs and does it itself. */
void SetGsFrameHandler(std::function<void(u64)> handler);
/* A game's choice (default off; real time, --gpu): a frame's picture is
   taken at its blank's end, not its start - when the GS stream has moved
   past the displayed buffer (the first draw to another, or the next frame's
   end). What the game does to the displayed buffer in the blank - a copy of
   its finished frame there (Burnout 3), DISPFB flipped by its vertical blank
   handler - the console's CRTC shows in the very next field; taken at the
   blank's start, every picture went out a frame late. For a game that draws
   its next frame into the displayed buffer itself, the picture would go out
   only at the next frame's end: it keeps this off. */
void SetPresentAtBlankEnd(bool on);
/* VIF1, VU1 and what feeds the GS on a thread of their own, in real time
   (vif1_worker.cpp): Vif1Run queues a command the worker runs in order (at
   once without the worker, or on it); JoinVif1 waits until all have run. */
void StartVif1Worker();
/* Whether real time runs VIF1 on its worker (default yes; --vif1-sync: no). */
void SetVif1Worker(bool on);
/* A port's default for VIF1's split (vif1_split.h; default on): before the worker starts (RegisterGameOverrides).
   PS2HOST_VIF1_SPLIT=0 / 1 given for the run wins. */
void SetVif1SplitDefault(bool on);
/* Real time: vertical blanks `factor` times as often as the display's (1:
   as they come) - for stretches the game only waits through, a loading
   screen counting frames while it loads (a game's hook turns it on and
   off). */
void SetFastForward(unsigned factor);
/* Real time, from a guest thread (a game's override): the IOP runs a short
   slice and what it answered is delivered - its replies, due timers, a
   better thread woken - as in the EE's idle wait, so a loading step the game
   takes once a frame can be taken again within the frame (the vertical
   blanks, and what the screen shows, at their own pace). False, at once,
   outside real time: there the step waits for its frame. */
bool RunIopBetweenSteps();
/* Real time: the next vertical blank is due (the EE has not taken it yet). */
bool BlankDue();
/* --fast-until N[:F]: in real time, the blanks F times as fast (8 unless
   said) until frame N - a scripted run's way to what is to be measured -
   then at their rate. Faster than the EE keeps up with, the game falls
   behind its frame count and the run's presses miss. */
void SetFastUntil(u64 frame, unsigned factor);
/* --real-time-from N: a --virtual-time run goes on in real time from frame
   N (the clock carrying on from where it was, the blanks' timer and VIF1's
   worker started): a scripted run's exact way to what is to be measured,
   measured as it is played. */
void SetRealTimeFrom(u64 frame);
/* The clock out of virtual time, carrying on from where it was. */
void LeaveVirtualClock();
/* The factor SetFastForward set (1: none). */
unsigned FastForward();
/* Real time: when the last vertical blank was due (ClockNs), on the timer's
   own grid - not when the EE took it, which it does at its next loop head. */
u64 LastVblankNs();
/* The vertical blanks delivered so far - FrameDone's frame, --until-frame's (the diagnosis switches' frames;
   LastVblankNs / 16683334 lags it in real time). */
u64 GuestFrame();
/* The guest's vertical blank rate (EE side: the blank interrupt, VSync's flag, the speed count, LastVblankNs;
   the IOP's own WaitVblank stays NTSC's): 59.94 unless the port changes it - the "guest_hz" setting, or
   PS2HOST_GUEST_HZ over it, or SetGuestHz at any time (God of War II's 120 Hz mode, a game run at twice its
   blanks with its step halved, 2026-11-26). 30-240. GuestBlankNs: its period. */
double GuestHz();
/* Virtual time: how far the slice under way has got (its loop iterations so far x their time) - the clock
   itself moves a whole slice (1 ms) at a time. Deterministic; 0 in real time. EE timer reads add it with the
   "virtual_timer_fine" setting (God of War II: Timer0 per picture in whole milliseconds, its blank clamp made
   game time 3.7 % fast at 120 Hz, P1 2026-11-26). */
u64 VirtualSliceNs();
/* Whether EE timer reads add VirtualSliceNs: the "virtual_timer_fine" setting or PS2HOST_VIRTUAL_TIMER_FINE, read
   at the first timer read - or SetVirtualTimerFine from a port at any time (over both). */
bool VirtualTimerFine();
void SetVirtualTimerFine(bool on);
u64 GuestBlankNs();
void SetGuestHz(double hz);
/* A movie's whole-screen picture handed to the game (sdk.cpp's native sceMpegGetPicture): NoteMoviePicture marks
   it, LastMoviePictureNs says when (LastVblankNs's clock; 0 never) - a port showing movies alone 4:3. */
void NoteMoviePicture();
u64 LastMoviePictureNs();
/* The calling thread runs the game in real time (the EE's, the GS thread,
   VIF1's worker): Windows is asked not to slow it for power (on a hybrid
   processor, not to park it on an efficiency core) and to run it above
   normal priority. */
void FastThread();
/* The "core_hints" setting (CORE HINTS on PERFORMANCE, off by default, at the next start; PS2HOST_CORE_HINTS=1/0 over
   it): the calling busy thread asks for a physical core of its own -
   `slot` 0 the EE, 1 the GS thread, 2 VIF1's worker, 3 the renderer's, 4 VIF1's stage 2 - so that two of them do not share one core's
   two logical ones (SMT: on 4 cores / 8 threads God of War II ran 3-4 pictures a second slower than on 4 / 4, P1's
   deck_threads, 2026-12-02). A hint (ps2platform::PreferPhysicalCore). */
void HintCore(int slot);
bool Vif1Async();
bool OnVif1Worker();
// "[vif1] stage 2: X ms busy, N VU1 pairs" once (PS2HOST_VIF1_SPLIT's stage 2; the fixed-work gate's number).
void SayVif1Stage2();
// The EE's time waiting for VIF1's worker so far (ns): its joins, its waits for a frame's room and the queue's.
u64 Vif1EeWaitNanoseconds();
bool Vif1Busy();
void Vif1Run(std::function<void()> command);
/* Vif1Run for a frame's end: the EE waits while the worker is two frames
   behind. */
void Vif1RunFrame(std::function<void()> command);
/* `why` and `address` name the wait for PS2HOST_JOIN_LOG. */
void JoinVif1(const char* why = nullptr, u32 address = 0);
/* PS2HOST_VIF1_SPLIT: vif1_split.h. Its stage 1's working time (microseconds; 0 without the split) -
   Vif1BusyMicroseconds is stage 2's then. */
u64 Vif1Stage1BusyMicroseconds();
/* GIF_STAT read while the worker has work (memory.cpp): what it will hold
   once the worker has run what is queued, as the EE can tell (devices.cpp),
   checked on the worker in turn; false when it cannot tell, and the read
   waits. Vif1Settled: a read with the queue run (the EE's). */
bool Vif1Guessable(u32 address, u32 size);
bool Vif1Guess(u32 address, u32* value);
void Vif1Settled(u32 address, u32 value);
/* Guesses made, and those found wrong. */
void Vif1Guesses(u64* guesses, u64* wrong);
/* --check-guesses (virtual time): every status read compared with the guess
   real time would have made, as if the worker were always behind. */
void SetCheckGuesses(bool on);
/* How long the worker has worked, in all (microseconds). */
u64 Vif1BusyMicroseconds();
/* How long the EE has waited for it, in all (microseconds): for its queue to
   empty, for it to catch up a frame, for room in the queue. */
void Vif1WaitMicroseconds(u64* join, u64* frame, u64* full);
/* The worker's own waits for work, in all: how often its queue ran empty, its
   time asleep (microseconds), and the time from the command that woke it being
   queued to the worker starting it (microseconds) - the wake's cost. */
void Vif1IdleCounts(u64* empties, u64* idle_us, u64* wake_us);
bool GsFrame(u64 frame);
/* When the EE ended frame `frame` (GsFrame; ClockNs), 0 if not known. */
u64 FrameEndedNs(u64 frame);
/* On the GS thread, as frame `frame` is finished (real time): when it should
   be shown (ClockNs) so frames reach the screen evenly spaced - each the
   same time after the EE ended it, the longest delay of the last few -
   rather than as each happened to come through VIF1's worker and the GS
   thread. The display's own thread waits for it (Display::PresentImageAt). */
u64 FrameDue(u64 frame);
/* How long the GS thread has worked, in all (microseconds). */
u64 GsBusyMicroseconds();
/* ...of it in the frame handler (the GPU bridge's frame end, its picture's present and pacing included). */
u64 GsFrameHandlerMicroseconds();
/* How long the GPU has worked on what --gpu handed it, in all (microseconds;
   0 without it, or where the GPU keeps no time). */
u64 GpuBusyMicroseconds();
/* PS2HOST_GPU_PROFILE: the GPU's time since the last report, by what it did ("" without it). */
std::string GpuProfileText();
bool UntilFrameReached();
/* --gs-trace-frame: trace the GS during one frame. */
void SetGsTraceFrame(long long frame);
/* --gs-dump-frame N: GS local memory, all 4 MB, written to
   <frames dir or .>/gsmem_<N>.bin when frame N is done (with --gpu, as the
   GPU has it) - to set beside another run's (engine/tools/gsmem.py). */
void SetGsDumpFrame(long long frame);
void FrameDone(u64 frame);
/* GAME SPEED (devices.cpp) since the mark, in %: what the player sees (the maintainer 2026-11-22) - the share of
   the time the game ran, a wait between two blanks longer than 1.5 of the console's (59.94 Hz) counted as
   stopped (the owed blanks caught up after it do not make up for it), and never above the blanks taken a real
   second against 59.94. False until a mark is set (the first call) or under --virtual-time. Moves the mark on. */
struct GameSpeedMark {
    u64 frames = 0, ns = 0, stall_ns = 0;
};
bool GameSpeed(GameSpeedMark* mark, double* percent);
/* The game's own pictures (gpu_bridge.cpp: a frame whose shown buffer changed - a flip, as ARMSX2's "internal
   FPS"): since the start, in the last window (ns), and the longest wait between two since this reader's last call
   (reader 0 the overlay, 1 the log; a wait going on counts), in ms. The PERFORMANCE OVERLAY's FPS, SPEED (against
   SetGamePictureRate) and FRAME TIME all come from them (the maintainer 2026-11-22: what the player sees - a game
   that moves a step a picture slows with its pictures while its blanks go on). */
u64 GamePictures();
int GamePicturesInLast(u64 window_ns);
double TakeLongestGamePictureGap(int reader);
/* The pictures a second the game is made for (a port's; 59.94 unless set - a 30-FPS game sets 29.97). */
void SetGamePictureRate(double per_second);
double GamePictureRate();
/* A game whose logic steps by the time its blanks tell (God of War II: dt from the blanks; under load it shows
   every second picture, its time going on in full) is as fast as the blanks it gets, not as its pictures: the
   overlay's SPEED then the blanks' speed against GuestHz (GameSpeed), FPS still its pictures (the maintainer's
   catapult session 2026-12-01: 30 FPS / 50 % felt as 60 / 100 %). Off: SPEED from the pictures (ZOE: a step a
   picture). devices.cpp. */
void SetGameSpeedFromBlanks(bool on);
bool GameSpeedFromBlanks();
/* The PERFORMANCE OVERLAY's setting ("performance_overlay": off, fps, frametime, speed, fps+frametime,
   fps+speed, frametime+speed, all - unset, the old "fps_counter"'s: on = fps, both = fps+frametime), and
   whether it shows a part ("fps", "frametime", "speed"). window.cpp. */
std::string SettingPerformanceOverlay();
bool SettingOverlayShows(const char* part);
/* One part of the overlay on or off (the menu's switches), the others kept. */
void SetOverlayPart(const char* part, bool on);
/* The window (window.cpp): opened with --window, presented each frame. */
bool OpenWindow(const wchar_t* title, int width, int height);
/* The game's name, for the window's title (instead of the host's own, "PS2
   port"): set before the window opens. */
void SetGameTitle(const std::string& title);
const std::string& GameTitle();
bool WindowOpen();
bool WindowClosed();
void PresentFrame();
/* The window's events alone (PresentFrame without the picture, which the GS
   thread presents): false once it has been closed. */
bool PumpWindow();
/* SELECT's menu open: the game held here (the frame's window pump, devices.cpp) until it closes; false when the
   window closed meanwhile. */
bool HoldForSelectMenu();
/* Fullscreen on or off (saved as the "fullscreen" setting, settings.h, which
   the window opens with); and whether it is. */
void SetWindowFullscreen(bool on);
bool WindowFullscreen();
/* RECOMP OPTIONS' DISPLAY MODE: "windowed", "fullscreen" (a refresh the game's frames divide evenly, the
   display switched where it must) or "borderless" (the desktop's own mode); saved as "fullscreen" (on/off,
   which Alt+Enter flips) and "fullscreen_mode" (which fullscreen). */
void SetWindowDisplayMode(const std::string& mode);
std::string WindowDisplayMode();
/* Vertical sync on or off (the "vsync" setting): no tearing, or the least
   delay. */
void SetWindowVsync(bool on);
bool WindowVsync();
/* The picture's shape (the "aspect" setting: "4:3", "16:9" or "auto", the
   window's own), shown so; and as width over height, for a game to draw it
   so - auto's the window's now. */
void SetWindowAspect(const std::string& aspect);
float PictureAspect();
/* Anti-aliasing (the "antialiasing" setting): "off", the default; "fxaa"
   or "smaa" (SMAA 1x, gpu/third_party/smaa), the picture's edges smoothed
   before it is scaled to the window. SSAA left Option P (the maintainer 2026-12-07): an old "ssaa2" / "ssaa4"
   reads as "smaa" (AntiAliasingSetting); a RENDER RESOLUTION above the window is always averaged down. */
void SetWindowAntiAliasing(const std::string& mode);
std::string AntiAliasingSetting();
/* Upscaling (the "upscaling" setting): "linear", the default - a picture
   drawn smaller than shown filtered bilinearly up to the window - or
   "fsr1", AMD's FSR 1 (its edge-adaptive upscale, EASU). Under it FSR PRESET ("fsr_preset"):
   quality (default) / balanced / performance - drawing at the shown size / 1.5, 1.7, 2.0 (FsrPresetRatio;
   gpu_bridge's WantedScale; RENDER RESOLUTION's own size then unused). */
void SetWindowUpscaling(const std::string& mode);
float FsrPresetRatio();
/* SHARPENING (the "sharpening" setting, the maintainer 2026-12-07; replaces FSR SHARPNESS): FSR 1's RCAS at the
   shown size after any scaling - off / low / medium / high / max. Unset: "fsr_sharpness"'s (high its default)
   under UPSCALING FSR, else off (SharpeningSetting). */
void SetWindowSharpening(const std::string& level);
std::string SharpeningSetting();
float SharpeningStops();
/* GPU BLENDING (the "gpu_blending" setting, the maintainer 2026-12-07, report 188076): auto (the default: dynamic
   blending off on AMD's proprietary driver only) / fast (on where offered) / compatible (off, as
   PS2HOST_GPU_DYNAMIC_BLEND=0). Taken when the device is made - at the next start (ApplyGpuBlendingSetting, before
   the window's or the bridge's own device). */
std::string GpuBlendingSetting();
void ApplyGpuBlendingSetting();
/* The picture's size in the window as last shown (0 x 0 before the first, or without a window). */
void WindowShownSize(u32* width, u32* height);
/* BLOOM (porting guide 4b; off by default): the "bloom" setting on / off and "bloom_strength" 1-10 (5) -
   BloomStrength() 0 when off; ApplyBloomSetting() hands it to the display at once. */
int BloomStrength();
void ApplyBloomSetting();
/* ASPECT RATIO / FIELD OF VIEW (porting guide 4, 4b): a game with its own wide picture - its projection + HUD
   patch (or its own widescreen setting) in the port - says so here, with `shows_wide`: true while the picture is
   the wide one (3D play), false on its 4:3 screens (menus, movies), which then stand 4:3 between bars. Without
   it ASPECT RATIO and FIELD OF VIEW offer nothing (the picture is 4:3, never stretched).
   WideAspect(): the shape the patch draws for (4:3 when off or unsupported; 21:9 the screen's exact one in
   2.30-2.42); FieldOfViewExtra(): FIELD OF VIEW's 0 (original) .. 30 degrees, in steps of 5. */
void SetWidescreen(std::function<bool()> shows_wide);
/* A line of text in the game's picture - a port's own line in the game's menu (RECOMP OPTIONS in its OPTIONS
   screen): its top left at x, y and `height` tall, all fractions of the picture (0..1), in `colour` (0xRRGGBB),
   blended in before the picture is scaled. An empty text removes it. */
void SetGameLabel(const std::string& text, float x, float y, float height, u32 colour);
/* Several lines at once (a port's own menu page drawn in the game's screen) - all of them replacing what
   SetGameLabel / SetGameTexts showed before; an empty list removes them. Liberation Sans Bold with a dark edge,
   as the game's own menu lettering: `height` the capitals' height and `y` their top, `x` the left edge (or the
   right edge with `right`), fractions of the picture; `colour` 0xRRGGBB. UTF-8 (FRANÇAIS). */
struct GameText {
    std::string text;
    float x = 0, y = 0, height = 0;
    u32 colour = 0xFFFFFF;
    bool right = false;
    float stretch = 1.0f;       // the letters' width times this (a game's wider lettering: ZOE's menu ~1.2)
    bool centre = false;        // x is the text's middle (a subtitle)
    // Instead of the text: a coverage mask (mask_w x mask_h, 0..255) the port built from the game's own lettering
    // (ZOE: RECOMP OPTIONS from its menu's letters), drawn in `colour` into x, y, `width` x `height` (fractions),
    // filtered as the game's own; no edge.
    std::vector<std::uint8_t> mask;
    u32 mask_w = 0, mask_h = 0;
    float width = 0;
    // Or a picture in its own colours (keyboard & mouse prompts: prompts::IconFor's icon in a port's legend) -
    // RGBA8 as a PNG's (R the low byte, alpha 0..255), image_w x image_h, drawn into x, y, `width` x `height`
    // (fractions), filtered; `colour` unused.
    std::vector<std::uint32_t> image;
    u32 image_w = 0, image_h = 0;
};
void SetGameTexts(const std::vector<GameText>& texts);
/* A second font for the letters Liberation Sans has not (ZOE's Japanese subtitles: Noto Sans JP, SIL OFL - the port
   ships it and its licence), the same em size; kept by the caller. */
void SetGameTextFallbackFont(const unsigned char* data, std::size_t size);
/* A second layer over SetGameTexts' (a port's subtitles drawn by it - ZOE's Japanese ones): the same lines, shown
   with whatever SetGameTexts shows; an empty list removes them. */
void SetGameSubtitleTexts(const std::vector<GameText>& texts);
/* A third, the toolkit's own (prompts.cpp: icons in place of a game's untextured button symbols), shown with both. */
void SetGameSymbolTexts(const std::vector<GameText>& texts);
/* The game's picture's shape as shown (width / height: 4:3, or the screen's with a wide patch) - a GameText's
   fractions square on screen with width = height / this. */
float GamePictureAspect();
/* Every GameText layer as shown now (F12's screen_shown.bmp: the picture with them). */
std::vector<GameText> ShownGameTexts();
bool WidescreenSupported();
float WideAspect();
int FieldOfViewExtra();
/* FIELD OF VIEW's line for a port that reads FieldOfViewExtra (the default); false hides it and FieldOfViewExtra
   reads 0 - a game of fixed camera angles (God of War II, the maintainer 2026-12-09). Before the menus open. */
void SetFieldOfViewSupported(bool on);
bool FieldOfViewSupported();
/* A line after the window's title (a game's tool says what it is doing);
   empty for the title alone. */
void SetWindowStatus(const std::string& status);
/* A panel of text over the picture (a game's tool, its menu): the lines,
   the first a heading, one starting with '>' picked out; none when empty. */
void SetWindowOverlay(const std::vector<std::string>& lines);
/* The PC settings panel (pc_menu.cpp): F9 over any game, for debugging (no
   controller combination; the player's settings are the port's own page) - resolution, aspect, fullscreen, v-sync, frame pacing, the
   texture pack. UpdatePcMenu reads its keys (PumpWindow calls it); while it
   is open the game gets no input (PcMenuOpen). */
void UpdatePcMenu();
bool PcMenuOpen();
/* SELECT's menu (the maintainer 2026-11-21): a port whose game leaves Select unused turns it on - Select then
   opens EXIT GAME / EXIT TO MENU (the game started again: its title) / BACK over the picture, the game held still
   meanwhile, and the game never sees Select. The internal "select" setting "stock" (pc_settings.ini only) gives
   Select back to the game. */
void EnableSelectMenu(bool on);
/* The port draws SELECT's menu in its game's own look (the maintainer 2026-11-20: as if the game's) - called with
   the row (0 RESUME, 1 SETTINGS, 2 EXIT GAME, 3 EXIT TO MENU) whenever it opens or moves, and open = false as it
   closes; an exit asked first (YES / NO, NO chosen at first): row 4 + 2 * (0 EXIT GAME, 1 EXIT TO MENU) + (0 YES,
   1 NO). Without it, overlay lines. */
void SetSelectMenuLook(void (*draw)(bool open, int row));
/* BUTTON MAPPING in a port's own look (the maintainer 2026-11-21: a port's menus look like its game's): opened from
   its page (OpenPcMenuControls) the engine keeps the page's logic - rows, binding, capture - and calls `draw` with
   its lines (DEVICE, RESET TO DEFAULT, each input with its source; capture: "PRESS A KEY / BUTTON") and the row
   chosen, open = false as it closes; Circle chooses, Cross goes back, no Back row. */
namespace prompts {
struct Icon;
}
/* (The maintainer 2026-12-09: DEVICE chooses KEYBOARD + MOUSE or CONTROLLER, and each input's sources show as
   icons - `icons`: the keys' / mouse buttons' (Kenney's, dark), a controller's in its family's set; null where the
   game's own symbol is meant (a PlayStation controller): `pad_inputs` then the DualShock 2 input (0-15) whose symbol
   the port draws, -1 none. `value` keeps the text, for a port drawing no icons.) */
struct ControlsLine {
    std::string label, value;
    bool capture = false, doubled = false;
    const prompts::Icon* icons[2] = {nullptr, nullptr};
    int pad_inputs[2] = {-1, -1};
};
void SetControlsLook(void (*draw)(bool open, const std::vector<ControlsLine>& lines, int row));
/* SELECT's rows (the maintainer 2026-11-20): RESUME, SETTINGS, EXIT GAME, EXIT TO MENU (row 0-3). SETTINGS: the
   port's pages - `step` each window pump with the input as DS2 bits (held: 4 up, 5 right, 6 down, 7 left; pressed:
   12 triangle, 13 circle, 14 cross), first with none (open them); false when they closed (back on SELECT's menu).
   EXIT TO MENU: the port's way to its title (without one the game starts again). */
void SetSelectSettings(bool (*step)(unsigned held, unsigned pressed));
void SetExitToMenu(void (*go)());
/* Where Select opens SELECT's menu (the maintainer 2026-11-21: in gameplay only - not the title, menus, movies,
   loads): the port says so (none: anywhere). */
void SetSelectAllowed(bool (*allowed)());
/* Whether Select opens SELECT's menu here (SetSelectAllowed's; elsewhere it is the game's Start: dbc.cpp). */
bool SelectMenuHere();
/* The game's inputs held now through the player's bindings (dbc.cpp): bit n the DualShock 2 input n. */
u16 BoundButtonsNow();
/* The controllers' left sticks now, pushed past ~60 %, and the keyboard's left-stick keys (W A S D), as d-pad bits (0x10 up, 0x20 right, 0x40 down, 0x80 left) -
   read from the devices, so also while SELECT's menu makes the game's report neutral (dbc.cpp). */
u16 StickDpadNow();
/* The panel's own page shown (F9, or BUTTON MAPPING opened alone by OpenPcMenuControls) - a port's own pages
   step back meanwhile. */
bool PcPanelOpen();
/* A port's own line on the F9 debug panel (internal: not in a player's build), after its settings: "label < value >",
   Left / Right step it - the value read each time it is drawn (ZOE: the subtitle timing of the scene playing). */
void AddDebugLine(const std::string& label, std::string (*get)(), void (*step)(int));
bool SelectMenuOpen();
bool SelectToGame();
void UpdateSelectMenu();
/* The PC settings for a game's own menu (a port's PC SETTINGS screen): each
   one's short name and value in capitals (RESOLUTION, 2X) and a line of help;
   a texture pack's only when one is loaded. StepPcSetting changes the n-th to
   its next value (step 1) or the one before (-1), applied and saved. */
struct PcSetting {
    std::string label, value, help;
    std::string page;           // "" (the list), "POST PROCESSING" or "PERFORMANCE": the panel's page it is on
    bool restart = false;       // taken at the next start (RESTART NEEDED)
    std::vector<std::string> values;    // its values as shown (none for a line whose list is not fixed)
};
std::vector<PcSetting> PcSettings();
void StepPcSetting(int index, int step);
/* The n-th back to its default (a game page's Triangle / Y on a line, the maintainer 2026-11-20). */
void ResetPcSetting(int index);
/* The languages the running disc has, as the "language" setting's values (en fr de it ja es): the PC settings'
   LANGUAGE line offers these only, and is shown only for two or more (the ports' rule). A port's overrides call
   it; the game reads the setting itself (at its next start). */
void SetLanguages(const std::vector<std::string>& languages);
/* The voices a port can play, as the "dub" setting's values (en ja ...), and when the line is shown at all (ZOE: only
   with the player's Japanese disc set in the launcher - M9; the maintainer 2026-11-20): the DUB line under LANGUAGE,
   taken at the next start (RESTART NEEDED). */
void SetDubs(const std::vector<std::string>& dubs, bool (*available)());
/* The panel opened from a game's own menu (a port's PC SETTINGS entry); OpenPcMenuControls on its CONTROLS >
   BUTTON MAPPING page (a port's CONTROLS entry; the bindings: input_bind.h). PcMenuOpen: open (or its keys
   still held after closing) - the game gets no input meanwhile. */
void OpenPcMenu();
void OpenPcMenuControls();
/* Texture packs (gpu_bridge.cpp): the packs in the player's "textures" folder (a folder each), the one drawn
   ("off": none), and a choice of one - drawn from the next picture on, kept in the "texture_pack" setting. */
std::vector<std::string> TexturePacks();
std::string TexturePack();
void SelectTexturePack(const std::string& name);
/* A port's EXIT GAME: the run ends as when the window is closed. */
void QuitGame();
/* RESTART NEEDED's RESTART NOW: the run ends (QuitGame) and the executable starts again as it was started (its
   command line, main.cpp) - for the settings that take effect only at a start (language, boot animation). */
void RequestRestart();
bool RestartRequested();
/* A port's look at the 2D on its way to the GS (VIF1 DIRECT, PATH2): each
   block of words, `from` the guest address of the first, before the GS takes
   it. A copy - the guest's packets stay as the game wrote them - on the EE
   thread, in order. Widescreen: a port places its HUD in a wider picture. */
void SetPath2Filter(std::function<void(u32* words, u32 count, u32 from)> filter);
/* The window's display, null when there is none (or no Vulkan one). */
ps2gpu::Display* WindowDisplay();
/* What the window shows instead of the software GS's picture (BGRA, as
   Gs::Picture gives it); false falls back to the software picture. */
void SetPictureSource(std::function<bool(std::vector<u32>*, u32*, u32*)> source);
/* Whether the window has the keyboard (input is read only then). */
bool WindowFocused();
/* A developer's build (the F9 debug panel built in): a port's debugging keys only there, never in a player's
   release (PS2HOST_DEBUG_PANEL OFF - the maintainer 2026-11-24). */
bool DeveloperBuild();
/* Whether a key (a Win32 virtual key) is down, on the window's keyboard. */
bool HostKeyDown(int key);
/* The window's game controller, as a DualShock 2 reads (window.cpp): false
   when none is plugged in. `buttons` bit n is input n held; the sticks are
   right X, Y, left X, Y (0x80 centred); l2, r2 the triggers' travel. */
// (Steam: Valve's controllers, the Steam Deck's own; Switch: Nintendo's - the prompts' templates, prompts.h.)
enum class ControllerFamily : u8 { kOther, kPlayStation, kXbox, kSteam, kSwitch };
struct HostPadState {
    u16 buttons = 0;
    u8 extra = 0;               // buttons beyond a DualShock's (bind::kExtra*: back grips, Quick Access, guide)
    u8 sticks[4] = {0x80, 0x80, 0x80, 0x80};
    u8 l2 = 0, r2 = 0;
    u8 pressure[16] = {};       // each input's pressure (a controller filter's to change; 0xFF pressed)
    ControllerFamily family = ControllerFamily::kOther;     // whose: its buttons' names and marks
    u8 port = 0;                // the controller port it drives (a controller filter's to tell players apart)
};
bool HostPad(HostPadState* state);
/* The players' devices: the keyboard, each controller plugged in (in the
   order they were) and each scripted one (--press padN:...), by an id that
   stays while it is there. HostDevicePad reads one controller as HostPad
   does (false: gone, or the keyboard). */
constexpr u32 kKeyboardDevice = 0;
constexpr u32 kScriptedDevice = 0xFFFF0000u;        // + n: --press padN:BUTTON@FRAME
struct HostDevice {
    u32 id = kKeyboardDevice;
    std::string name;           // "Keyboard", the controller's own name
    ControllerFamily family = ControllerFamily::kOther;
};
std::vector<HostDevice> HostDevices();
bool HostDevicePad(u32 id, HostPadState* state);
/* Which devices drive each controller port, 0 and 1 (players 1 and 2). By
   default port 0 has every device - the keyboard, every controller, every
   scripted press - and port 1 none: nothing plugged in. SetPortDevices
   seats a port's players: port 1 then has a controller plugged in. While
   SetPortsSplit(true) - a game's two players playing - each port is driven
   by its own devices alone, its rumble theirs, the trigger effects
   (HostTriggerEffects) port 0's; otherwise (its menus) every device drives
   both ports, as player 1 - the game's screens for player 2 (its car's
   choice) answering any. ResetPortDevices: the default again. */
void SetPortDevices(u32 port, const std::vector<u32>& devices);
void SetPortsSplit(bool on);
/* The window's controllers alone (window.cpp; HostDevices adds the rest),
   one's state, one's motors, and the controllers trigger effects are for
   (none: every one). */
std::vector<HostDevice> WindowControllers();
bool WindowControllerPad(u32 id, HostPadState* state);
void HostRumbleOf(u32 id, u8 large, u8 small);
void HostTriggerTargets(const std::vector<u32>& ids);
void ResetPortDevices();
bool PortsAssigned();
/* The mouse over the window (window.cpp), in the picture's terms: x and y
   from 0 to 1 across the game's picture as shown (past them outside it);
   `held` the buttons down (bit 0 left, 1 middle, 2 right), and since the last
   call `pressed` those that went down, `wheel` the notches turned (up
   positive), `moved` whether it moved. False without a window that has one. */
struct HostMouseState {
    bool over = false;
    float x = 0.0f, y = 0.0f;
    u32 held = 0, pressed = 0;
    float wheel = 0.0f;
    bool moved = false;
};
bool TakeHostMouse(HostMouseState* state);
/* The mouse buttons down now (HostMouseState's `held` bits: 0 left, 1 middle, 2 right, 3 back, 4 forward), taking
   nothing - mouse buttons bound to the game's inputs (KEYBOARD & MOUSE, input_bind.h). 0 without a window. */
u32 HostMouseHeld();
/* The game's own pointer (RGBA pixels, rows top-down, clicking at hot_x,
   hot_y), scaled with the window; shown while ShowHostCursor(true), the
   system's otherwise (hidden in fullscreen). */
void SetHostCursor(const u32* rgba, u32 width, u32 height, u32 hot_x, u32 hot_y);
void ShowHostCursor(bool on);
/* The window's controller's motors, as a DualShock 2's: the large one 0-255,
   the small one 0-255 (a DualShock 2's is on or off: 0 or 255). */
void HostRumble(u8 large, u8 small);
/* A controller's adaptive triggers (a DualSense's), left and right: off, a
   resistance from `start` (0-255 of the travel) of `force` (0-255), or a
   vibration from `start` of `force` at `frequency` Hz - until set again. */
struct HostTriggerEffect {
    enum Kind : u8 { kOff, kResistance, kVibration } kind = kOff;
    u8 start = 0, force = 0, frequency = 0;
};
void HostTriggerEffects(const HostTriggerEffect& left, const HostTriggerEffect& right);
/* The controller left as it was found (the game ending): motors stopped,
   trigger effects off. */
void ReleaseController();
/* Controllers (dbc.cpp): each frame, the devices write their state. */
void DbcFrame();
/* The DualShock 2's buttons as the game last read them (bit n: input n held,
   libpad's order - 3 is Start): the keyboard, the game controller and
   --press together. For hooks that act on a button as the game would. */
u16 PadButtonsHeld();
/* For a port's own menu pages: PadButtonsHeld with the left stick (a controller's, or the keyboard's W A S D) pushed
   past ~60 % as d-pad bits (0x10 up, 0x20 right, 0x40 down, 0x80 left) - while HoldGameInput holds too. */
u16 PadMenuHeld();
/* The device the player last pressed something on - a key, or a
   controller's button or stick (scripted presses are neither) - and the pad
   read (frame) it was, a press later than the last: kNone before any. */
enum class InputDevice { kNone, kController, kKeyboard };
InputDevice LastInputDevice(u64* frame = nullptr);
/* A game's own input, as DualShock 2 buttons held (bit n: input n), asked for
   each time the pad is read (once a frame, on the EE's thread, at the
   vertical blank): what the mouse means, say. */
void SetPadHook(u16 (*hook)());
/* A game's own left stick (God of War II's "move the stick left and right" prompt, 2026-12-08): asked once a frame
   like the pad hook; when it returns true, its *lx / *ly (0x00 left/up, 0x80 centred, 0xFF right/down) replace the
   left stick for both ports - after the controllers' and W A S D, not while the PC panel is open, and HoldGameInput
   still makes the report neutral. */
void SetStickHook(bool (*hook)(u8* lx, u8* ly));
/* The game's pad held neutral (true) - no button, sticks centred, no pressure - while the port's own page is
   over a game menu that goes on reading the pad (RECOMP OPTIONS over God of War II's PAUSE > Options).
   PadButtonsHeld and BoundButtonsNow still give the real buttons, --press and a replay's included. */
void HoldGameInput(bool hold);
bool GameInputHeld();
/* --press: hold `button` (cross, start, up, ...) for 6 frames from `frame` -
   the player's, on port 0; `padN:button` scripted controller N's (from 1), a
   device of its own (HostDevices) a game can give a port (SetPortDevices). */
bool ScriptPress(const std::string& button, u64 from, u64 to, u8 pressure = 0xFF);
/* --key: hold a key (a Win32 virtual key) from frame `from` to `to`, as if
   the player held it in a window with the focus - a game's own keys
   (SetKeyboardMapper) tested in a scripted run. `key` is a letter or digit,
   a name (enter, escape, space, backspace, tab, up, down, left, right,
   lshift, rshift, lctrl, rctrl) or a virtual key's number (0x20). */
bool ScriptKey(const std::string& key, u64 from, u64 to);
/* Whether a scripted key is held now (HostKeyDown), and whether there are
   any (a scripted run's keys count as the focused window's). */
bool ScriptedKeyDown(int key);
bool KeysScripted();
/* --record-input FILE: every pad report the game reads that differs from the
   one before, as `frame byte byte ...` lines - buttons, sticks and pressures,
   whatever gave them. --replay-input FILE: those reports instead of the pad's,
   each from its frame on. With --virtual-time a recorded session replays
   exactly: a bug met by playing becomes a scripted run. False when the file
   cannot be opened or read. */
bool RecordInput(const std::string& path);
bool ReplayInput(const std::string& path);
/* --paced: a --virtual-time run's vertical blanks no closer than the
   display's, so a person can play it (and record it) at the game's speed. */
void SetPaced(bool on);
/* A game's own controls: the controller's state each pad read, before the
   game sees it - its buttons (DualShock 2 inputs, libpad's order) and their
   pressures to change as the filter likes; the keyboard and scripted presses
   are not given to it. LastInputDevice sees what the player pressed. */
void SetControllerFilter(void (*filter)(HostPadState* pad));
/* A game's own keys: the DualShock 2 inputs the keyboard holds (bit n: input
   n), asked each pad read in place of the host's keys (Backspace Select,
   Enter Start, the arrows the D-pad, 1 3 Q E L2 R2 L1 R1, V C X Z Triangle
   Circle Cross Square) - a game whose player chooses them. Read with
   HostKeyDown while WindowFocused. */
void SetKeyboardMapper(u16 (*mapper)());
/* --mouse FRAME:X,Y[,L|R|U|D]: the mouse at (X, Y) of the picture (0 to 1)
   from that frame - and its left or right button clicked, or the wheel
   turned up or down, then. With any, the window's own mouse is not read. */
bool ScriptMouse(const std::string& spec);
bool ScriptedMouse(HostMouseState* state);
/* Real time: vertical blanks that came while the last was still undelivered (threads.cpp). */
u64 LostVblanks();
/* Real time: how long the EE has slept with every thread waiting - its
   headroom (threads.cpp). */
u64 IdleNanoseconds();
/* The EE timers (timers.cpp): their registers, the host time to their next
   interrupt (< 0: none), and raising the interrupts that are due. */
void InstallTimers();
s64 NanosToNextTimerEvent();
void DeliverTimers();
/* The host's clock, in nanoseconds (timers.cpp), which the EE timers, alarms
   and the IOP's time follow. Real time by default. With --virtual-time it is
   the scheduler's: each spent loop budget advances it by a fixed slice and
   waiting skips it to the next event, so a scripted run is the same run on any
   machine, under any load. Chosen before anything reads it. */
u64 ClockNs();
void SetVirtualClock(bool on);
bool VirtualClock();
/* Disc reads: in a drive's time (a 24x CD's, after a seek - the console's), or
   fast, as quickly as a PC reads the image (cdvd.cpp). Fast with --fast-disc,
   or in real time when the player's "fast_loading" setting says so - off
   unless the game's port defaults it on (SetFastLoadingDefault), as a game may
   time things by its reads (Mister Mosquito's stage loader does). Scripted
   runs keep the drive's time, so their pictures stay as recorded. */
bool FastDisc();
/* Fast or not from now on: a settings menu's "fast_loading" taking effect at
   once (a scripted run's stays the drive's). */
void SetFastDisc(bool on);
void SetFastLoadingDefault(bool on);
/* VU1's fast mode (--vu-fast: no MAC/STATUS flags where nothing can read
   them - the same pictures, less VU1 time) as the default, for a game whose
   scripted runs draw every picture the same with it; --vu-exact turns it
   off again. */
void SetVuFastDefault(bool on);
/* Frame pacing (the "frame_pacing" setting: pictures shown evenly spaced,
   a little more delay) when the player has not chosen: on, unless the game's
   port defaults it off. */
void SetFramePacingDefault(bool on);
bool FramePacingDefault();
/* FRAME PACING's four (the maintainer 2026-11-22; the "frame_pacing" setting, in the settings file only): where
   the guest's vertical blank comes from - TIMER, the 59.94 Hz timer, or DISPLAY, every n-th blank of the display
   itself (a 60 / 120 / 180 / 240 Hz one; a picture then stays exactly n refreshes) - and how the pictures go out -
   PACED, evenly spaced (FrameDue), or IMMEDIATE, each as soon as it is done: timer+paced, timer+immediate,
   display+paced, display+immediate. Unset or "auto": the best the device has - TIMER for now (DISPLAY held pictures on the Odin 2,
   2026-11-22), paced as the port's default says (SetFramePacingDefault). The
   old values: on = timer+paced, off = timer+immediate (option-p), timer / display = that source, paced (option-c). */
std::string FramePacingSetting();           // one of the four, or "auto"
bool FramePacingDisplaySource();            // DISPLAY wanted (auto: where it can be had)
bool FramePacingPaced();
/* SHADER COMPILE (the "shader_compile" setting: off / skip / wait / hybrid, hybrid unless chosen) handed to the
   renderer (ps2gpu::SetShaderCompileMode), at the start and when RECOMP OPTIONS changes it. */
void ApplyShaderCompileSetting();
/* SHADER NOTICE: draws are waiting for, skipped for or standing in for pipelines being made (ps2gpu). */
bool GpuBuildingShaders();
/* ANISOTROPIC FILTER (the "anisotropic" setting: off / 2 / 4 / 8 / 16, off unless chosen) handed to the
   renderer (ps2gpu::SetAnisotropy), at the start and when RECOMP OPTIONS changes it. */
void ApplyAnisotropySetting();
/* TEXTURE FILTERING (the "texture_filtering" setting: accurate / fast / auto; a line on RENDERING, beside SHADER COMPILE / SHADER NOTICE): ACCURATE
   the GS's own filter in the shader, bit for bit; FAST the GPU's sampler where it can (ps2gpu::SetTextureFiltering);
   AUTO (unset) FAST on Android, ACCURATE elsewhere. At the start (the bridge's) and when the setting changes. */
void ApplyTextureFilteringSetting();
/* A port's default for palettized textures: false (the toolkit's) decodes their indices, the CLUT looked up per texel
   in the shader - a new CLUT no new decode; true bakes the CLUT into RGBA texels at decode (the same pixels, as the GS
   filters after its lookup; one decode a CLUT, none a texel). PS2HOST_GPU_BAKED_CLUT=0 / 1 wins over it; TEXTURE
   FILTERING FAST bakes regardless. */
void SetPaletteBakedDefault(bool on);
/* The GPU pipelines a game is known to draw with (the keys of a
   gpu_pipelines.txt a run kept beside its settings), made from the start in
   the background - none made in the middle of a player's first race
   (ps2gpu::SetPipelineHints). Called as the game's overrides register. */
void SetGpuPipelineHints(const u32* keys, std::size_t count);
void AdvanceClock(u64 ns);
/* Run the INTC handlers for `cause`, if it is enabled (threads.cpp). */
void RaiseIntc(u32 cause);
/* RaiseIntc from any thread (VIF1's worker): INTC_STAT at once, the handlers on the EE's thread between threads. */
void PostIntc(u32 cause);
/* INTC_STAT: the causes raised (a frame's vertical blanks, RaiseIntc's), and
   clearing those written as 1 (threads.cpp). */
u32 IntcStat();
void ClearIntcStat(u32 bits);
/* Sound (audio.cpp): opened with --audio; the SPU2 hands it 16-bit stereo
   frames at 48 kHz. */
bool OpenAudio();
/* The game's own surround mode (ps2host/surround.h): `on` says whether the game encodes its matrix surround right now
   (God of War II: its "Sound Mode: Surround"), asked on the audio thread every block - a plain read of the game's
   setting, nothing else. Given before the sound opens (the port's start): on a 5.1 device the sound then goes out as
   six channels - the game's surround taken apart while `on`, its stereo on the front pair otherwise. No source (every
   port without one): stereo, as ever. Nothing of our own: the game's option, joined to today's devices. */
void SetSurroundSource(bool (*on)());
/* Stops the sound and finishes the WAV recording (--audio-wav), before the
   process ends. */
void CloseAudio();
/* ...and/or recorded to a WAV file (--audio-wav). */
bool OpenWavDump(const std::string& path);
void AudioFrames(const short* frames, unsigned count);
/* Whether the SPU2's output goes anywhere (a device or --audio-wav). */
bool AudioActive();

}  // namespace ps2host

#endif  /* PS2HOST_RUN_H */
