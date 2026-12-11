/*
 * The IOP libraries a module imports, implemented by the host (iop_vm.h).
 *
 * Each function is bound by library and export number; the numbers and names
 * are the SDK's (engine/data/iop_exports.csv, from ps2sdk's export tables), and
 * the error codes are the kernel's (ps2sdk kerr.h). Arguments arrive as the
 * IOP's calling convention passes them: $a0-$a3, then the stack.
 *
 *   sysmem, sysclib, stdio   memory, C library, console output (logged as [iop])
 *   intrman                  interrupts: the host has no interrupt masking
 *   thbase, thsemap, thevent the IOP kernel's threads, semaphores, event flags,
 *                            clock and alarms, on the interpreter's scheduler
 *   sifman, sifcmd           SIF DMA and commands, to and from the EE (iop.cpp)
 *   libsd                    the sound processor (SPU2): state is kept, sound
 *                            data is copied into SPU RAM, and transfer interrupts
 *                            arrive at the rate the hardware's would - nothing
 *                            is played yet.
 *
 * A function the host lacks stops the run with its name (iop_vm.cpp).
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <cctype>
#include <map>
#include <memory>
#include <sstream>
#include <unordered_set>

#include "iop_vm_internal.h"
#include "spu2.h"
#include "ps2host/disc.h"
#include "ps2host/memory.h"
#include "ps2host/run.h"
#include "ps2host/profile.h"
#include "ps2host/settings.h"
#include "ps2platform/platform.h"

namespace ps2host {
namespace iop {

namespace {

constexpr s32 KE_OK = 0, KE_ILLEGAL_CONTEXT = -100, KE_UNKNOWN_THID = -407;
constexpr s32 KE_NOT_DORMANT = -414, KE_NOT_WAIT = -416, KE_CAN_NOT_WAIT = -417;
constexpr s32 KE_RELEASE_WAIT = -418, KE_SEMA_ZERO = -419, KE_EVF_COND = -421, KE_UNKNOWN_SEMID = -408;
constexpr u32 WEF_OR = 1, WEF_CLEAR = 0x10;
constexpr u64 kClockHz = 36864000;              // the IOP's system clock

using Map = LibraryTable;

u32 A(Vm& vm, Context& c, int i) { return Arg(vm, c, i); }

Outcome Ret(Context& c, u32 value) {
    Return(c, value);
    return Outcome::Return;
}

u64 UsToClock(u64 us) { return us * kClockHz / 1000000; }
u64 ClockToUs(u64 clock) { return clock * 1000000 / kClockHz; }

void Log(const std::string& text) {
    std::string line = text;
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
    if (!line.empty()) std::fprintf(stderr, "[iop] %s\n", line.c_str());
}

// ---------------------------------------------------------------- threads

Outcome CreateThread(Vm& vm, Context& c) {
    const u32 p = A(vm, c, 0);           // iop_thread_t: attr, option, thread, stacksize, priority
    Thread t;
    t.id = vm.next_id++;
    t.entry = vm.Read(p + 8, 4);
    t.stack_size = (vm.Read(p + 12, 4) + 15) & ~15u;
    t.priority = s32(vm.Read(p + 16, 4));
    t.stack = vm.Allocate(t.stack_size);
    if (!t.stack) return Ret(c, u32(-400));          // KE_NO_MEMORY
    t.wait = Wait::Dormant;
    vm.threads[t.id] = t;
    return Ret(c, t.id);
}

Outcome Start(Vm& vm, Context& c, u32 id, u32 arg) {
    auto found = vm.threads.find(id);
    if (found == vm.threads.end()) return Ret(c, u32(KE_UNKNOWN_THID));
    Thread& t = found->second;
    if (t.wait != Wait::Dormant) return Ret(c, u32(KE_NOT_DORMANT));
    t.c = Context{};
    t.c.r[4] = arg;
    t.c.r[28] = c.r[28];
    t.c.r[29] = t.stack + t.stack_size - 16;
    t.c.r[31] = kThreadExit;
    t.c.pc = t.entry;
    t.c.npc = t.entry + 4;
    vm.MakeReady(t);
    Return(c, KE_OK);
    return vm.reschedule && !vm.in_interrupt ? Outcome::Yield : Outcome::Return;
}

Outcome StartThread(Vm& vm, Context& c) { return Start(vm, c, A(vm, c, 0), A(vm, c, 1)); }
Outcome StartThreadArgs(Vm& vm, Context& c) { return Start(vm, c, A(vm, c, 0), A(vm, c, 2)); }

Outcome ExitThread(Vm& vm, Context& c) {
    Thread* t = vm.Current();
    if (!t) return Ret(c, u32(KE_ILLEGAL_CONTEXT));
    t->ready = false;
    t->wait = Wait::Dormant;
    return Outcome::Block;
}

Outcome DeleteThread(Vm& vm, Context& c) {
    auto found = vm.threads.find(A(vm, c, 0));
    if (found == vm.threads.end()) return Ret(c, u32(KE_UNKNOWN_THID));
    if (found->second.wait != Wait::Dormant || found->first == vm.current) return Ret(c, u32(KE_NOT_DORMANT));
    vm.Free(found->second.stack);
    vm.threads.erase(found);
    return Ret(c, KE_OK);
}

Outcome TerminateThread(Vm& vm, Context& c) {
    auto found = vm.threads.find(A(vm, c, 0));
    if (found == vm.threads.end()) return Ret(c, u32(KE_UNKNOWN_THID));
    found->second.ready = false;
    found->second.wait = Wait::Dormant;
    return Ret(c, KE_OK);
}

Outcome GetThreadId(Vm& vm, Context& c) {
    return Ret(c, vm.in_interrupt ? u32(KE_ILLEGAL_CONTEXT) : vm.current);
}

Outcome ChangeThreadPriority(Vm& vm, Context& c) {
    u32 id = A(vm, c, 0);
    if (id == 0) id = vm.current;
    auto found = vm.threads.find(id);
    if (found == vm.threads.end()) return Ret(c, u32(KE_UNKNOWN_THID));
    found->second.priority = s32(A(vm, c, 1));
    Return(c, KE_OK);
    return vm.in_interrupt ? Outcome::Return : Outcome::Yield;
}

Outcome RotateThreadReadyQueue(Vm& vm, Context& c) {
    Return(c, KE_OK);
    return vm.in_interrupt ? Outcome::Return : Outcome::Yield;
}

Outcome GetThreadCurrentPriority(Vm& vm, Context& c) {
    Thread* t = vm.Current();
    return Ret(c, t ? u32(t->priority) : u32(KE_ILLEGAL_CONTEXT));
}

Outcome SleepThread(Vm& vm, Context& c) {
    Thread* t = vm.Current();
    if (!t) return Ret(c, u32(KE_CAN_NOT_WAIT));
    Return(c, KE_OK);
    if (t->wakeups > 0) {
        --t->wakeups;
        return Outcome::Return;
    }
    vm.Block(c, Wait::Sleep, 0);
    return Outcome::Block;
}

Outcome WakeupThread(Vm& vm, Context& c) {
    auto found = vm.threads.find(A(vm, c, 0));
    if (found == vm.threads.end()) return Ret(c, u32(KE_UNKNOWN_THID));
    Thread& t = found->second;
    if (!t.ready && t.wait == Wait::Sleep) {
        t.c.r[2] = KE_OK;
        vm.MakeReady(t);
    } else {
        ++t.wakeups;
    }
    Return(c, KE_OK);
    return vm.reschedule && !vm.in_interrupt ? Outcome::Yield : Outcome::Return;
}

// (i)ReleaseWaitThread(id): a waiting thread's wait ends in KE_RELEASE_WAIT.
Outcome ReleaseWaitThread(Vm& vm, Context& c) {
    auto found = vm.threads.find(A(vm, c, 0));
    if (found == vm.threads.end()) return Ret(c, u32(KE_UNKNOWN_THID));
    Thread& t = found->second;
    if (t.ready || t.wait == Wait::Dormant || t.wait == Wait::None) return Ret(c, u32(KE_NOT_WAIT));
    if (t.wait == Wait::Sema) {
        auto& waiting = vm.semaphores[t.object].waiting;
        waiting.erase(std::remove(waiting.begin(), waiting.end(), t.id), waiting.end());
    }
    t.c.r[2] = u32(KE_RELEASE_WAIT);
    vm.MakeReady(t);
    Return(c, KE_OK);
    return vm.reschedule && !vm.in_interrupt ? Outcome::Yield : Outcome::Return;
}

Outcome CancelWakeupThread(Vm& vm, Context& c) {
    u32 id = A(vm, c, 0);
    if (id == 0) id = vm.current;
    auto found = vm.threads.find(id);
    if (found == vm.threads.end()) return Ret(c, u32(KE_UNKNOWN_THID));
    const s32 count = found->second.wakeups;
    found->second.wakeups = 0;
    return Ret(c, u32(count));
}

// WaitVblankStart / WaitVblankEnd (vblank): the thread waits until the next
// field starts or ends - here, until the next 1/59.94 s boundary of the IOP's
// clock, which is when the host delivers the vertical blank.
Outcome WaitVblank(Vm& vm, Context& c) {
    Thread* t = vm.Current();
    if (!t) return Ret(c, u32(KE_CAN_NOT_WAIT));
    constexpr u64 kFieldUs = 16683;
    t->until_us = (vm.NowUs() / kFieldUs + 1) * kFieldUs;
    Return(c, KE_OK);
    vm.Block(c, Wait::Delay, 0);
    return Outcome::Block;
}

Outcome DelayThread(Vm& vm, Context& c) {
    Thread* t = vm.Current();
    if (!t) return Ret(c, u32(KE_CAN_NOT_WAIT));
    t->until_us = vm.NowUs() + A(vm, c, 0);
    Return(c, KE_OK);
    vm.Block(c, Wait::Delay, 0);
    return Outcome::Block;
}

void PutClock(Vm& vm, u32 p, u64 clock) {
    vm.Write(p, u32(clock), 4);
    vm.Write(p + 4, u32(clock >> 32), 4);
}

u64 GetClock(Vm& vm, u32 p) { return u64(vm.Read(p, 4)) | (u64(vm.Read(p + 4, 4)) << 32); }

Outcome GetSystemTime(Vm& vm, Context& c) {
    PutClock(vm, A(vm, c, 0), UsToClock(vm.NowUs()));
    return Ret(c, KE_OK);
}

Outcome GetSystemTimeLow(Vm& vm, Context& c) { return Ret(c, u32(UsToClock(vm.NowUs()))); }

Outcome USec2SysClock(Vm& vm, Context& c) {
    PutClock(vm, A(vm, c, 1), UsToClock(A(vm, c, 0)));
    return Ret(c, KE_OK);
}

Outcome SysClock2USec(Vm& vm, Context& c) {
    const u64 us = ClockToUs(GetClock(vm, A(vm, c, 0)));
    vm.Write(A(vm, c, 1), u32(us / 1000000), 4);
    vm.Write(A(vm, c, 2), u32(us % 1000000), 4);
    return Ret(c, KE_OK);
}

Outcome SetAlarm(Vm& vm, Context& c) {
    const u64 clock = GetClock(vm, A(vm, c, 0));
    const u32 handler = A(vm, c, 1), arg = A(vm, c, 2);
    vm.alarms[handler] = {vm.NowUs() + ClockToUs(clock), handler, arg};
    return Ret(c, KE_OK);
}

Outcome CancelAlarm(Vm& vm, Context& c) {
    vm.alarms.erase(A(vm, c, 0));
    return Ret(c, KE_OK);
}

// look_ctype_table() (sysclib): the character classes, a byte a character as
// the C library's ctype macros index them: upper 0x01, lower 0x02, digit 0x04,
// space 0x08, punctuation 0x10, control 0x20, hex digit 0x40, blank 0x80. Kept
// in IOP memory, made the first time it is asked for.
Outcome LookCtypeTable(Vm& vm, Context& c) {
    static u32 table = 0;
    if (!table) {
        table = vm.Allocate(256);
        if (!table) return Ret(c, 0);
        for (u32 ch = 0; ch < 256; ++ch) {
            u32 flags = 0;
            if (ch >= 'A' && ch <= 'Z') flags |= 0x01;
            if (ch >= 'a' && ch <= 'z') flags |= 0x02;
            if (ch >= '0' && ch <= '9') flags |= 0x04;
            if (ch == ' ' || (ch >= '\t' && ch <= '\r')) flags |= 0x08;
            if (ch > ' ' && ch < 0x7F && !(flags & 0x07)) flags |= 0x10;
            if (ch < ' ' || ch == 0x7F) flags |= 0x20;
            if ((ch >= '0' && ch <= '9') || (ch >= 'A' && ch <= 'F') || (ch >= 'a' && ch <= 'f'))
                flags |= 0x40;
            if (ch == ' ') flags |= 0x80;
            vm.Write(table + ch, flags, 1);
        }
    }
    return Ret(c, table);
}

// ---------------------------------------------------------------- message boxes

constexpr s32 KE_UNKNOWN_MBXID = -410, KE_MBOX_NOMSG = -424, KE_WAIT_DELETE = -425;

Outcome CreateMbx(Vm& vm, Context& c) {
    MessageBox box;
    box.attr = vm.Read(A(vm, c, 0), 4);          // iop_mbx_t: attr, option
    const u32 id = vm.next_id++;
    vm.mailboxes[id] = box;
    return Ret(c, id);
}

Outcome DeleteMbx(Vm& vm, Context& c) {
    auto found = vm.mailboxes.find(A(vm, c, 0));
    if (found == vm.mailboxes.end()) return Ret(c, u32(KE_UNKNOWN_MBXID));
    for (const auto& waiter : found->second.waiting) {
        Thread& t = vm.threads[waiter.first];
        t.c.r[2] = u32(KE_WAIT_DELETE);
        vm.MakeReady(t);
    }
    vm.mailboxes.erase(found);
    return Ret(c, KE_OK);
}

// SendMbx / iSendMbx(id, message): to the first thread waiting, or queued.
Outcome SendMbx(Vm& vm, Context& c) {
    auto found = vm.mailboxes.find(A(vm, c, 0));
    if (found == vm.mailboxes.end()) return Ret(c, u32(KE_UNKNOWN_MBXID));
    MessageBox& box = found->second;
    const u32 message = A(vm, c, 1);
    if (!box.waiting.empty()) {
        const std::pair<u32, u32> waiter = box.waiting.front();
        box.waiting.pop_front();
        Thread& t = vm.threads[waiter.first];
        vm.Write(waiter.second, message, 4);
        t.c.r[2] = KE_OK;
        vm.MakeReady(t);
    } else {
        box.messages.push_back(message);
    }
    Return(c, KE_OK);
    return vm.reschedule && !vm.in_interrupt ? Outcome::Yield : Outcome::Return;
}

// ReceiveMbx(&message, id): waits for one; PollMbx: KE_MBOX_NOMSG if none.
Outcome ReceiveMbx(Vm& vm, Context& c) {
    const u32 where = A(vm, c, 0);
    auto found = vm.mailboxes.find(A(vm, c, 1));
    if (found == vm.mailboxes.end()) return Ret(c, u32(KE_UNKNOWN_MBXID));
    MessageBox& box = found->second;
    if (!box.messages.empty()) {
        vm.Write(where, box.messages.front(), 4);
        box.messages.pop_front();
        return Ret(c, KE_OK);
    }
    if (!vm.Block(c, Wait::Mbx, found->first)) return Ret(c, u32(KE_CAN_NOT_WAIT));
    box.waiting.push_back({vm.current, where});
    return Outcome::Block;
}

Outcome PollMbx(Vm& vm, Context& c) {
    const u32 where = A(vm, c, 0);
    auto found = vm.mailboxes.find(A(vm, c, 1));
    if (found == vm.mailboxes.end()) return Ret(c, u32(KE_UNKNOWN_MBXID));
    MessageBox& box = found->second;
    if (box.messages.empty()) return Ret(c, u32(KE_MBOX_NOMSG));
    vm.Write(where, box.messages.front(), 4);
    box.messages.pop_front();
    return Ret(c, KE_OK);
}

// ---------------------------------------------------------------- hardware timers

constexpr s32 KE_ILLEGAL_TIMERID = -150, KE_NO_TIMER = -151;

// AllocHardTimer(source, size, prescale): an id for a timer of that clock.
Outcome AllocHardTimer(Vm& vm, Context& c) {
    if (vm.hard_timers.size() >= 4) return Ret(c, u32(KE_NO_TIMER));
    HardTimer t;
    t.source = A(vm, c, 0);
    t.prescale = std::max(1u, A(vm, c, 2));
    const u32 id = 0x100 + u32(vm.hard_timers.size());
    vm.hard_timers[id] = t;
    return Ret(c, id);
}

HardTimer* TimerOf(Vm& vm, Context& c) {
    auto found = vm.hard_timers.find(A(vm, c, 0));
    return found == vm.hard_timers.end() ? nullptr : &found->second;
}

Outcome FreeHardTimer(Vm& vm, Context& c) {
    return Ret(c, vm.hard_timers.erase(A(vm, c, 0)) ? u32(KE_OK) : u32(KE_ILLEGAL_TIMERID));
}

// SetTimerHandler(id, compare, handler, common)
Outcome SetTimerHandler(Vm& vm, Context& c) {
    HardTimer* t = TimerOf(vm, c);
    if (!t) return Ret(c, u32(KE_ILLEGAL_TIMERID));
    t->compare = A(vm, c, 1);
    t->handler = A(vm, c, 2);
    t->common = A(vm, c, 3);
    return Ret(c, KE_OK);
}

// SetupHardTimer(id, source, mode, prescale)
Outcome SetupHardTimer(Vm& vm, Context& c) {
    HardTimer* t = TimerOf(vm, c);
    if (!t) return Ret(c, u32(KE_ILLEGAL_TIMERID));
    t->source = A(vm, c, 1);
    t->prescale = std::max(1u, A(vm, c, 3));
    return Ret(c, KE_OK);
}

Outcome StartHardTimer(Vm& vm, Context& c) {
    HardTimer* t = TimerOf(vm, c);
    if (!t) return Ret(c, u32(KE_ILLEGAL_TIMERID));
    t->running = true;
    t->due_us = vm.NowUs() + HardTimerPeriodUs(*t);
    return Ret(c, KE_OK);
}

Outcome StopHardTimer(Vm& vm, Context& c) {
    HardTimer* t = TimerOf(vm, c);
    if (!t) return Ret(c, u32(KE_ILLEGAL_TIMERID));
    t->running = false;
    return Ret(c, KE_OK);
}

// Option P (ZOE PAL's IOP_MAIN.IRX, 2026-11-06): the register-level way to a
// timer. GetHardTimerIntrCode(id): its interrupt line (IOP timers 3-5 are
// 14-16; the ids AllocHardTimer hands out are taken as those).
Outcome GetHardTimerIntrCode(Vm& vm, Context& c) {
    HardTimer* t = TimerOf(vm, c);
    if (!t) return Ret(c, u32(KE_ILLEGAL_TIMERID));
    t->intr_code = 14 + (A(vm, c, 0) & 3);
    return Ret(c, t->intr_code);
}

// SetTimerMode(id, mode): TMR_MODE - bit 4 interrupt at the compare value,
// bit 6 repeat, bits 13-14 the prescaler (1, 8, 16, 256). Writing the mode
// starts counting. Counted at the system clock: ZOE's IOP_MAIN sets mode 0x158
// with compare 0x2D000 - 5 ms at 36.864 MHz, its sound tick; bit 8 read as the
// horizontal blank made that 11.7 s and the driver never answered.
Outcome SetTimerMode(Vm& vm, Context& c) {
    HardTimer* t = TimerOf(vm, c);
    if (!t) return Ret(c, u32(KE_ILLEGAL_TIMERID));
    const u32 mode = A(vm, c, 1);
    static const u32 kPrescale[4] = {1, 8, 16, 256};
    t->source = 1;
    t->prescale = kPrescale[(mode >> 13) & 3];
    t->repeat = (mode & 0x40) != 0;
    t->via_intr = true;
    if (!t->intr_code) t->intr_code = 14 + (A(vm, c, 0) & 3);
    t->running = (mode & 0x10) != 0 && t->compare != 0;
    if (t->running) t->due_us = vm.NowUs() + HardTimerPeriodUs(*t);
    return Ret(c, KE_OK);
}

// SetTimerCompare(id, compare)
Outcome SetTimerCompare(Vm& vm, Context& c) {
    HardTimer* t = TimerOf(vm, c);
    if (!t) return Ret(c, u32(KE_ILLEGAL_TIMERID));
    t->compare = A(vm, c, 1);
    if (t->via_intr && t->compare && !t->running) {
        t->running = true;
        t->due_us = vm.NowUs() + HardTimerPeriodUs(*t);
    }
    return Ret(c, KE_OK);
}

// RegisterIntrHandler(intr, mode, handler, arg) / ReleaseIntrHandler(intr):
// kept for the timers above (other lines' handlers are not raised yet).
Outcome RegisterIntrHandler(Vm& vm, Context& c) {
    vm.intr_handlers[A(vm, c, 0)] = {A(vm, c, 2), A(vm, c, 3)};
    return Ret(c, KE_OK);
}
Outcome ReleaseIntrHandler(Vm& vm, Context& c) {
    vm.intr_handlers.erase(A(vm, c, 0));
    return Ret(c, KE_OK);
}

// sceSifGetOtherData(receive data, EE source, IOP destination, size, mode):
// EE memory read into IOP memory; done at once.
Outcome SifGetOtherData(Vm& vm, Context& c) {
    const u32 source = A(vm, c, 1), dest = A(vm, c, 2), size = A(vm, c, 3);
    Memory& ee = GuestMemory();
    for (u32 i = 0; i < size; ++i) vm.Write(dest + i, u32(ee.Read(source + i, 1)), 1);
    return Ret(c, 0);
}

// ---------------------------------------------------------------- semaphores

Outcome CreateSema(Vm& vm, Context& c) {
    const u32 p = A(vm, c, 0);           // iop_sema_t: attr, option, initial, max
    Semaphore s;
    s.attr = vm.Read(p, 4);
    s.count = s32(vm.Read(p + 8, 4));
    s.max = s32(vm.Read(p + 12, 4));
    const u32 id = vm.next_id++;
    vm.semaphores[id] = s;
    return Ret(c, id);
}

Outcome DeleteSema(Vm& vm, Context& c) {
    auto found = vm.semaphores.find(A(vm, c, 0));
    if (found == vm.semaphores.end()) return Ret(c, u32(KE_UNKNOWN_SEMID));
    for (u32 id : found->second.waiting) {
        Thread& t = vm.threads[id];
        t.c.r[2] = u32(-425);                        // KE_WAIT_DELETE
        vm.MakeReady(t);
    }
    vm.semaphores.erase(found);
    return Ret(c, KE_OK);
}

Outcome SignalSema(Vm& vm, Context& c) {
    auto found = vm.semaphores.find(A(vm, c, 0));
    if (found == vm.semaphores.end()) return Ret(c, u32(KE_UNKNOWN_SEMID));
    Semaphore& s = found->second;
    if (!s.waiting.empty()) {
        Thread& t = vm.threads[s.waiting.front()];
        s.waiting.pop_front();
        t.c.r[2] = KE_OK;
        vm.MakeReady(t);
    } else if (s.count < s.max || s.max <= 0) {
        ++s.count;
    }
    Return(c, KE_OK);
    return vm.reschedule && !vm.in_interrupt ? Outcome::Yield : Outcome::Return;
}

Outcome WaitSema(Vm& vm, Context& c) {
    auto found = vm.semaphores.find(A(vm, c, 0));
    if (found == vm.semaphores.end()) return Ret(c, u32(KE_UNKNOWN_SEMID));
    Semaphore& s = found->second;
    if (s.count > 0) {
        --s.count;
        return Ret(c, KE_OK);
    }
    if (!vm.Block(c, Wait::Sema, found->first)) return Ret(c, u32(KE_CAN_NOT_WAIT));
    s.waiting.push_back(vm.current);
    return Outcome::Block;
}

Outcome PollSema(Vm& vm, Context& c) {
    auto found = vm.semaphores.find(A(vm, c, 0));
    if (found == vm.semaphores.end()) return Ret(c, u32(KE_UNKNOWN_SEMID));
    if (found->second.count <= 0) return Ret(c, u32(KE_SEMA_ZERO));
    --found->second.count;
    return Ret(c, KE_OK);
}

Outcome ReferSemaStatus(Vm& vm, Context& c) {
    auto found = vm.semaphores.find(A(vm, c, 0));
    if (found == vm.semaphores.end()) return Ret(c, u32(KE_UNKNOWN_SEMID));
    const u32 p = A(vm, c, 1);           // attr, option, initial, max, current, waiting, ...
    const Semaphore& s = found->second;
    vm.Write(p, s.attr, 4);
    vm.Write(p + 4, 0, 4);
    vm.Write(p + 8, 0, 4);
    vm.Write(p + 12, u32(s.max), 4);
    vm.Write(p + 16, u32(s.count), 4);
    vm.Write(p + 20, u32(s.waiting.size()), 4);
    return Ret(c, KE_OK);
}

// ---------------------------------------------------------------- event flags

bool Satisfied(u32 bits, u32 want, u32 mode) {
    return (mode & WEF_OR) ? (bits & want) != 0 : (bits & want) == want;
}

// Wakes the threads whose wait an event flag's new bits satisfy.
void CheckWaiters(Vm& vm, u32 id) {
    EventFlag& e = vm.events[id];
    for (auto& [tid, t] : vm.threads) {
        if (t.ready || t.wait != Wait::Event || t.object != id) continue;
        if (!Satisfied(e.bits, t.event_bits, t.event_mode)) continue;
        if (t.event_result) vm.Write(t.event_result, e.bits, 4);
        if (t.event_mode & WEF_CLEAR) e.bits &= ~t.event_bits;
        t.c.r[2] = KE_OK;
        vm.MakeReady(t);
    }
}

Outcome CreateEventFlag(Vm& vm, Context& c) {
    const u32 p = A(vm, c, 0);           // iop_event_t: attr, option, bits
    EventFlag e;
    e.attr = vm.Read(p, 4);
    e.bits = vm.Read(p + 8, 4);
    const u32 id = vm.next_id++;
    vm.events[id] = e;
    return Ret(c, id);
}

Outcome DeleteEventFlag(Vm& vm, Context& c) {
    vm.events.erase(A(vm, c, 0));
    return Ret(c, KE_OK);
}

Outcome SetEventFlag(Vm& vm, Context& c) {
    const u32 id = A(vm, c, 0);
    if (!vm.events.count(id)) return Ret(c, u32(-409));     // KE_UNKNOWN_EVFID
    vm.events[id].bits |= A(vm, c, 1);
    CheckWaiters(vm, id);
    Return(c, KE_OK);
    return vm.reschedule && !vm.in_interrupt ? Outcome::Yield : Outcome::Return;
}

Outcome ClearEventFlag(Vm& vm, Context& c) {
    const u32 id = A(vm, c, 0);
    if (!vm.events.count(id)) return Ret(c, u32(-409));
    vm.events[id].bits &= A(vm, c, 1);
    return Ret(c, KE_OK);
}

Outcome WaitEventFlag(Vm& vm, Context& c) {
    const u32 id = A(vm, c, 0), want = A(vm, c, 1), mode = A(vm, c, 2), result = A(vm, c, 3);
    if (!vm.events.count(id)) return Ret(c, u32(-409));
    EventFlag& e = vm.events[id];
    if (Satisfied(e.bits, want, mode)) {
        if (result) vm.Write(result, e.bits, 4);
        if (mode & WEF_CLEAR) e.bits &= ~want;
        return Ret(c, KE_OK);
    }
    if (!vm.Block(c, Wait::Event, id)) return Ret(c, u32(KE_CAN_NOT_WAIT));
    Thread* t = vm.Current();
    t->event_bits = want;
    t->event_mode = mode;
    t->event_result = result;
    return Outcome::Block;
}

Outcome PollEventFlag(Vm& vm, Context& c) {
    const u32 id = A(vm, c, 0), want = A(vm, c, 1), mode = A(vm, c, 2), result = A(vm, c, 3);
    if (!vm.events.count(id)) return Ret(c, u32(-409));
    EventFlag& e = vm.events[id];
    if (!Satisfied(e.bits, want, mode)) return Ret(c, u32(KE_EVF_COND));
    if (result) vm.Write(result, e.bits, 4);
    if (mode & WEF_CLEAR) e.bits &= ~want;
    return Ret(c, KE_OK);
}

Outcome ReferEventFlagStatus(Vm& vm, Context& c) {
    const u32 id = A(vm, c, 0), p = A(vm, c, 1);    // attr, option, initBits, currBits, numThreads
    if (!vm.events.count(id)) return Ret(c, u32(-409));
    const EventFlag& e = vm.events[id];
    vm.Write(p, e.attr, 4);
    vm.Write(p + 4, 0, 4);
    vm.Write(p + 8, 0, 4);
    vm.Write(p + 12, e.bits, 4);
    vm.Write(p + 16, 0, 4);
    return Ret(c, KE_OK);
}

// ---------------------------------------------------------------- memory, C library

Outcome AllocSysMemory(Vm& vm, Context& c) { return Ret(c, vm.Allocate(A(vm, c, 1))); }
Outcome FreeSysMemory(Vm& vm, Context& c) { vm.Free(A(vm, c, 0)); return Ret(c, KE_OK); }
Outcome QueryMemSize(Vm&, Context& c) { return Ret(c, kRamSize); }
Outcome QueryMaxFreeMemSize(Vm& vm, Context& c) { return Ret(c, vm.LargestFree()); }

Outcome Memcpy(Vm& vm, Context& c) {
    const u32 d = A(vm, c, 0), s = A(vm, c, 1), n = A(vm, c, 2);
    if (n) std::memmove(vm.At(d, n), vm.At(s, n), n);
    return Ret(c, d);
}

Outcome Bcopy(Vm& vm, Context& c) {
    const u32 s = A(vm, c, 0), d = A(vm, c, 1), n = A(vm, c, 2);
    if (n) std::memmove(vm.At(d, n), vm.At(s, n), n);
    return Ret(c, 0);
}

Outcome Memset(Vm& vm, Context& c) {
    const u32 d = A(vm, c, 0), n = A(vm, c, 2);
    if (n) std::memset(vm.At(d, n), int(A(vm, c, 1) & 0xFF), n);
    return Ret(c, d);
}

Outcome Bzero(Vm& vm, Context& c) {
    const u32 d = A(vm, c, 0), n = A(vm, c, 1);
    if (n) std::memset(vm.At(d, n), 0, n);
    return Ret(c, 0);
}

Outcome Memcmp(Vm& vm, Context& c) {
    const u32 n = A(vm, c, 2);
    return Ret(c, n ? u32(std::memcmp(vm.At(A(vm, c, 0), n), vm.At(A(vm, c, 1), n), n)) : 0);
}

Outcome Strlen(Vm& vm, Context& c) { return Ret(c, u32(vm.String(A(vm, c, 0), 1u << 20).size())); }

Outcome Strcpy(Vm& vm, Context& c) {
    const std::string s = vm.String(A(vm, c, 1), 1u << 20);
    std::memcpy(vm.At(A(vm, c, 0), u32(s.size()) + 1), s.c_str(), s.size() + 1);
    return Ret(c, A(vm, c, 0));
}

Outcome Strncpy(Vm& vm, Context& c) {
    const u32 d = A(vm, c, 0), n = A(vm, c, 2);
    const std::string s = vm.String(A(vm, c, 1), n);
    for (u32 i = 0; i < n; ++i) vm.Write(d + i, i < s.size() ? u8(s[i]) : 0, 1);
    return Ret(c, d);
}

Outcome Strcmp(Vm& vm, Context& c) {
    return Ret(c, u32(std::strcmp(vm.String(A(vm, c, 0), 1u << 20).c_str(),
                                  vm.String(A(vm, c, 1), 1u << 20).c_str())));
}

Outcome Strncmp(Vm& vm, Context& c) {
    const u32 n = A(vm, c, 2);
    return Ret(c, u32(std::strncmp(vm.String(A(vm, c, 0), n).c_str(),
                                   vm.String(A(vm, c, 1), n).c_str(), n)));
}

Outcome Strcat(Vm& vm, Context& c) {
    const u32 d = A(vm, c, 0);
    const std::string joined = vm.String(d, 1u << 20) + vm.String(A(vm, c, 1), 1u << 20);
    std::memcpy(vm.At(d, u32(joined.size()) + 1), joined.c_str(), joined.size() + 1);
    return Ret(c, d);
}

Outcome Strchr(Vm& vm, Context& c) {
    const u32 s = A(vm, c, 0);
    const char want = char(A(vm, c, 1));
    const std::string text = vm.String(s, 1u << 20);
    if (!want) return Ret(c, s + u32(text.size()));
    const std::size_t at = text.find(want);
    return Ret(c, at == std::string::npos ? 0 : s + u32(at));
}

Outcome Strrchr(Vm& vm, Context& c) {
    const u32 s = A(vm, c, 0);
    const std::string text = vm.String(s, 1u << 20);
    const std::size_t at = text.rfind(char(A(vm, c, 1)));
    return Ret(c, at == std::string::npos ? 0 : s + u32(at));
}

Outcome Tolower(Vm& vm, Context& c) { (void)vm; return Ret(c, u32(std::tolower(int(c.r[4] & 0xFF)))); }
Outcome Toupper(Vm& vm, Context& c) { (void)vm; return Ret(c, u32(std::toupper(int(c.r[4] & 0xFF)))); }

Outcome Strtol(Vm& vm, Context& c) {
    const u32 s = A(vm, c, 0), end = A(vm, c, 1);
    const std::string text = vm.String(s, 256);
    char* stop = nullptr;
    const long value = std::strtol(text.c_str(), &stop, int(A(vm, c, 2)));
    if (end) vm.Write(end, s + u32(stop - text.c_str()), 4);
    return Ret(c, u32(value));
}

Outcome Strtoul(Vm& vm, Context& c) {
    const u32 s = A(vm, c, 0), end = A(vm, c, 1);
    const std::string text = vm.String(s, 256);
    char* stop = nullptr;
    const unsigned long value = std::strtoul(text.c_str(), &stop, int(A(vm, c, 2)));
    if (end) vm.Write(end, s + u32(stop - text.c_str()), 4);
    return Ret(c, u32(value));
}

// strtok(s, delimiters) (sysclib #35): God of War II's SMPD.IRX splits its start arguments with it. The C library's
// own: from s (or, s null, where the last call stopped) past the delimiters, the token ended by a 0 written over the
// next delimiter; null when none is left. One saved place for the whole IOP, as the module library has.
Outcome Strtok(Vm& vm, Context& c) {
    static u32 next = 0;
    u32 s = A(vm, c, 0);
    if (!s) s = next;
    if (!s) return Ret(c, 0);
    const std::string delimiters = vm.String(A(vm, c, 1), 1u << 16);
    const std::string text = vm.String(s, 1u << 20);
    const std::size_t begin = text.find_first_not_of(delimiters);
    if (begin == std::string::npos) {
        next = 0;
        return Ret(c, 0);
    }
    const std::size_t end = text.find_first_of(delimiters, begin);
    if (end == std::string::npos) {
        next = 0;
    } else {
        vm.Write(s + u32(end), 0, 1);
        next = s + u32(end) + 1;
    }
    return Ret(c, s + u32(begin));
}

Outcome Strstr(Vm& vm, Context& c) {
    const u32 s = A(vm, c, 0);
    const std::string text = vm.String(s, 1u << 20);
    const std::size_t at = text.find(vm.String(A(vm, c, 1), 1u << 20));
    return Ret(c, at == std::string::npos ? 0 : s + u32(at));
}

// Arguments of a variadic call: from argument `first` on.
std::function<u32()> Varargs(Vm& vm, Context& c, int first) {
    auto index = std::make_shared<int>(first);
    return [&vm, &c, index]() { return Arg(vm, c, (*index)++); };
}

// Arguments from a va_list: on the IOP, a pointer to consecutive words.
std::function<u32()> VaList(Vm& vm, u32 list) {
    auto at = std::make_shared<u32>(list);
    return [&vm, at]() { const u32 v = vm.Read(*at, 4); *at += 4; return v; };
}

Outcome Sprintf(Vm& vm, Context& c) {
    const std::string text = Format(vm, A(vm, c, 1), Varargs(vm, c, 2));
    std::memcpy(vm.At(A(vm, c, 0), u32(text.size()) + 1), text.c_str(), text.size() + 1);
    return Ret(c, u32(text.size()));
}

Outcome Vsprintf(Vm& vm, Context& c) {
    const std::string text = Format(vm, A(vm, c, 1), VaList(vm, A(vm, c, 2)));
    std::memcpy(vm.At(A(vm, c, 0), u32(text.size()) + 1), text.c_str(), text.size() + 1);
    return Ret(c, u32(text.size()));
}

Outcome Printf(Vm& vm, Context& c) {
    const std::string text = Format(vm, A(vm, c, 0), Varargs(vm, c, 1));
    Log(text);
    return Ret(c, u32(text.size()));
}

Outcome Puts(Vm& vm, Context& c) {
    Log(vm.String(A(vm, c, 0)));
    return Ret(c, 0);
}

// ---------------------------------------------------------------- interrupts

Outcome CpuSuspendIntr(Vm& vm, Context& c) {
    if (const u32 state = A(vm, c, 0)) vm.Write(state, 0, 4);
    return Ret(c, KE_OK);
}

Outcome Succeed(Vm&, Context& c) { return Ret(c, KE_OK); }

Outcome QueryIntrContext(Vm& vm, Context& c) { return Ret(c, vm.in_interrupt ? 1 : 0); }

// ---------------------------------------------------------------- SIF

// sceSifSetCmdBuffer(table, entries): where a module's own command handlers are
// listed. The host keeps handlers itself (command_handlers), so only the
// previous table is answered.
Outcome SetCmdBuffer(Vm& vm, Context& c) {
    const u32 previous = vm.handler_table;
    vm.handler_table = A(vm, c, 0);
    return Ret(c, previous);
}

Outcome AddCmdHandler(Vm& vm, Context& c) {
    vm.command_handlers[A(vm, c, 0)] = {A(vm, c, 1), A(vm, c, 2)};
    return Ret(c, KE_OK);
}

Outcome RemoveCmdHandler(Vm& vm, Context& c) {
    vm.command_handlers.erase(A(vm, c, 0));
    return Ret(c, KE_OK);
}

// sceSifSendCmd(command, packet, packet_size, src, dest, size): the packet goes
// to the EE's receive buffer and `size` bytes from IOP `src` to EE `dest`.
Outcome SendCmd(Vm& vm, Context& c) {
    const u32 command = A(vm, c, 0), packet = A(vm, c, 1), psize = A(vm, c, 2);
    const u32 src = A(vm, c, 3), dest = A(vm, c, 4), size = A(vm, c, 5);
    Memory& ee = GuestMemory();
    for (u32 i = 0; i < size; ++i) ee.Write(dest + i, vm.Read(src + i, 1), 1);
    vm.Write(packet, (psize & 0xFF) | (size << 8), 4);
    vm.Write(packet + 4, dest, 4);
    vm.Write(packet + 8, command, 4);
    std::vector<u8> bytes(psize);
    std::memcpy(bytes.data(), vm.At(packet, psize), psize);
    if (vm.trace) {
        std::string words;
        for (u32 i = 16; i + 4 <= psize && i < 48; i += 4) {
            char w[12];
            std::snprintf(w, sizeof w, " %08X", unsigned(vm.Read(packet + i, 4)));
            words += w;
        }
        std::fprintf(stderr, "[iop] to the EE: command %u,%s\n", unsigned(command), words.c_str());
    }
    QueueIopPacket(std::move(bytes));
    // From an interrupt handler (sceSifSendCmd in one: Burnout 3's B3ROUTE
    // sends each capture of the player's engine so, every 256 samples): the
    // EE's handler runs now, as on the console. Its answer - the processed
    // sound, DMA'd back - is there for the handler 128 samples on, not one
    // frame on (the input ring played stale pieces: crackle).
    if (vm.current == 0 && !(command & 0x80000000u)) ps2host::DeliverIopPacketNow();
    return Ret(c, 1);
}

// sceSifSetDma(transfers, count): IOP memory to EE memory, each
// { src, dest, size, attr }; done at once.
Outcome SetDma(Vm& vm, Context& c) {
    const u32 list = A(vm, c, 0), count = A(vm, c, 1);
    Memory& ee = GuestMemory();
    for (u32 k = 0; k < count; ++k) {
        const u32 src = vm.Read(list + 16 * k, 4), dest = vm.Read(list + 16 * k + 4, 4);
        const u32 size = vm.Read(list + 16 * k + 8, 4);
        if (const char* sif_log = std::getenv("PS2HOST_SIF_LOG")) {
            std::fprintf(stderr, "[sif] IOP 0x%08X -> EE 0x%08X, %u bytes: %08X %08X %08X %08X\n",
                         unsigned(src), unsigned(dest), unsigned(size), unsigned(vm.Read(src, 4)),
                         unsigned(vm.Read(src + 4, 4)), unsigned(vm.Read(src + 8, 4)), unsigned(vm.Read(src + 12, 4)));
            // PS2HOST_SIF_LOG=2: the words that changed since the last transfer to the same place (a module's
            // status block sent every frame - God of War II's 989snd/SMPD 1472 bytes: its streams' states; the
            // first word, a counter, left out).
            if (sif_log[0] == '2' && size <= 4096) {
                static std::map<u32, std::vector<u32>> last;
                std::vector<u32>& was = last[dest];
                std::string changed;
                int shown = 0;
                for (u32 w = 1; w < size / 4; ++w) {
                    const u32 now = vm.Read(src + 4 * w, 4);
                    if (w < was.size() && was[w] == now) continue;
                    if (shown++ < 48) {
                        char one[24];
                        std::snprintf(one, sizeof one, " +%03X=%08X", unsigned(4 * w), unsigned(now));
                        changed += one;
                    }
                }
                was.resize(size / 4);
                for (u32 w = 0; w < size / 4; ++w) was[w] = vm.Read(src + 4 * w, 4);
                if (!changed.empty()) std::fprintf(stderr, "[sif]   changed (%d):%s\n", shown, changed.c_str());
            }
        }
        for (u32 i = 0; i < size; ++i) ee.Write(dest + i, vm.Read(src + i, 1), 1);
    }
    return Ret(c, 1);
}

// sceSifSetRpcQueue(queue, thread): the thread that serves the queue.
Outcome SetRpcQueue(Vm& vm, Context& c) {
    vm.rpc_queues[A(vm, c, 0)] = A(vm, c, 1);
    return Ret(c, KE_OK);
}

// sceSifRegisterRpc(server, sid, function, buffer, cfunction, cbuffer, queue)
Outcome RegisterRpc(Vm& vm, Context& c) {
    RpcServerEntry e;
    e.server = A(vm, c, 0);
    e.sid = A(vm, c, 1);
    e.function = A(vm, c, 2);
    e.buffer = A(vm, c, 3);
    e.cfunction = A(vm, c, 4);
    e.cbuffer = A(vm, c, 5);
    e.queue = A(vm, c, 6);
    vm.rpc_servers[e.server] = e;
    char text[128];
    std::snprintf(text, sizeof text, "IOP: a module serves RPC 0x%08X (function 0x%08X)",
                  unsigned(e.sid), unsigned(e.function));
    Note("iop rpc " + std::to_string(e.sid), text);
    return Ret(c, KE_OK);
}

// sceSifRpcLoop(queue): the thread serves requests for ever. It waits here;
// each request runs the server's function in it (ServeNext), and returning
// from that sends the answer and waits for the next (iop_vm.cpp).
Outcome RpcLoop(Vm& vm, Context& c) {
    Thread* t = vm.Current();
    if (!t) return Ret(c, u32(KE_CAN_NOT_WAIT));
    t->rpc_queue = A(vm, c, 0);
    vm.rpc_queues[t->rpc_queue] = t->id;
    vm.Block(c, Wait::Rpc, t->rpc_queue);
    return Outcome::Block;          // the scheduler starts serving (ServeNext)
}

// sceSifSetDmaIntr(transfers, count, callback, data): sceSifSetDma, then the
// callback once the transfer is done - as an interrupt, after this returns.
Outcome SetDmaIntr(Vm& vm, Context& c) {
    const u32 callback = A(vm, c, 2), data = A(vm, c, 3);
    SetDma(vm, c);
    if (callback) vm.completions.push_back({callback, data});
    return Ret(c, 1);
}

Outcome DmaStat(Vm&, Context& c) { return Ret(c, u32(-1)); }    // < 0: finished

// ---------------------------------------------------------------- speech
// A port's speech files (SetSpeechFiles: God of War II's .VAG/.VA1-5 dialogue and its VPK's .VP1-5, the maintainer
// 2026-12-10's voice slider): the disc's sectors they hold; IOP memory a read of them filled, tagged (a byte each
// 64 bytes); a voice transfer from tagged memory tags SPU RAM (Spu2::TagSpeech), whose voices SetSpeechVolume
// scales. A read of anything else into the same memory clears its tag.
struct Speech {
    std::vector<std::string> extensions;            // upper case, no dot
    std::vector<std::pair<u32, u32>> ranges;        // SetSpeechSectors' (files inside a game's own archives)
    std::vector<std::pair<u32, u32>> sectors;       // [first, end) of each speech file, sorted, merged
    bool listed = false;                            // sectors worked out from the disc (on the first read after)
    std::vector<u8> iop = std::vector<u8>((2u << 20) >> 6);
    u64 tagged_reads = 0, tagged_bytes = 0;         // PS2HOST_SPEECH_LOG
    bool On() const { return !extensions.empty() || !ranges.empty(); }
};
Speech& TheSpeech() {
    static Speech s;
    return s;
}
bool SpeechSectors(u32 lsn, u32 count) {
    Speech& s = TheSpeech();
    if (!s.On()) return false;
    if (!s.listed) {
        s.listed = true;
        s.sectors = s.ranges;
        // PS2HOST_SPEECH_SECTORS=first-end,...: more runs (a test: a stream the route plays taken as speech).
        if (const char* extra = std::getenv("PS2HOST_SPEECH_SECTORS"))
            for (std::istringstream in(extra); in;) {
                unsigned long first = 0, end = 0;
                char dash = 0, comma = 0;
                if (!(in >> first >> dash >> end) || dash != '-') break;
                if (end > first) s.sectors.push_back({u32(first), u32(end)});
                in >> comma;
            }
        if (GuestDisc().IsOpen() && !s.extensions.empty())
            for (const Disc::IsoFile& f : GuestDisc().Files()) {
                const std::size_t dot = f.path.rfind('.');
                if (dot == std::string::npos) continue;
                std::string ext = f.path.substr(dot + 1);
                for (char& ch : ext) ch = char(std::toupper(static_cast<unsigned char>(ch)));
                if (std::find(s.extensions.begin(), s.extensions.end(), ext) != s.extensions.end())
                    s.sectors.push_back({f.lsn, f.lsn + (f.size + kSectorSize - 1) / kSectorSize});
            }
        std::sort(s.sectors.begin(), s.sectors.end());
        std::vector<std::pair<u32, u32>> merged;        // (overlapping or touching runs one: the lookup's order)
        for (const auto& r : s.sectors)
            if (!merged.empty() && r.first <= merged.back().second) merged.back().second = std::max(merged.back().second, r.second);
            else merged.push_back(r);
        if (std::getenv("PS2HOST_SPEECH_LOG"))
            std::fprintf(stderr, "[speech] %zu speech files on the disc (%zu given as sectors), %zu runs\n",
                         s.sectors.size(), s.ranges.size(), merged.size());
        s.sectors = std::move(merged);
    }
    auto it = std::upper_bound(s.sectors.begin(), s.sectors.end(), std::make_pair(lsn, ~0u));
    if (it != s.sectors.begin() && std::prev(it)->second > lsn) return true;
    return it != s.sectors.end() && it->first < lsn + count;
}
void TagIopSpeech(u32 address, u32 size, bool speech) {
    Speech& s = TheSpeech();
    if (!s.On() || !size) return;
    if (speech) ++s.tagged_reads, s.tagged_bytes += size;
    for (u32 at = address & ~63u; at < address + size; at += 64) s.iop[(at & ((2u << 20) - 1)) >> 6] = speech ? 1 : 0;
}
bool IopSpeech(u32 address) { return TheSpeech().iop[(address & ((2u << 20) - 1)) >> 6] != 0; }

// By content (the fight route 2026-12-11: SMPD reads a bark into its disc buffer, 00094AD0, and transfers it to
// SPU RAM from its stream buffers, 0004B1D0 ...: copied - the address tag never reaches the transfer). A speech
// read's 16-byte ADPCM frames (a file's are 16-aligned from its sector) are remembered by hash; a transfer's
// frames found among them are speech wherever they were copied to. Silent frames (all data bytes one value) are
// left out - music has them too. At ~1M frames (16 MB of speech) forgotten and begun again.
u64 SpeechFrameHash(const u8* frame) {
    u64 a, b;
    std::memcpy(&a, frame, 8);
    std::memcpy(&b, frame + 8, 8);
    u64 h = a * 0x9E3779B97F4A7C15ull ^ (b + 0x632BE59BD9B4E019ull) * 0xC2B2AE3D27D4EB4Full;
    return h ^ (h >> 29);
}
bool SilentFrame(const u8* frame) {
    for (int i = 3; i < 16; ++i)
        if (frame[i] != frame[2]) return false;
    return true;
}
std::unordered_set<u64>& SpeechFrames() {
    static std::unordered_set<u64> frames;
    return frames;
}
void RememberSpeechFrames(const u8* data, u32 size) {
    auto& frames = SpeechFrames();
    if (frames.size() > (1u << 20)) frames.clear();
    for (u32 at = 0; at + 16 <= size; at += 16)
        if (!SilentFrame(data + at)) frames.insert(SpeechFrameHash(data + at));
}
// A 64-byte block of a transfer: speech when its sounding frames are (at least one, and half or more).
bool SpeechBlock(const u8* data, u32 size) {
    const auto& frames = SpeechFrames();
    if (frames.empty()) return false;
    u32 sounding = 0, found = 0;
    for (u32 at = 0; at + 16 <= size; at += 16)
        if (!SilentFrame(data + at)) ++sounding, found += frames.count(SpeechFrameHash(data + at)) ? 1 : 0;
    return found && found * 2 >= sounding;
}

// ---------------------------------------------------------------- cdvdman
// The disc, read from the user's image. Reads finish at once.

// sceCdRead(lsn, sectors, buffer, mode): mode points at sceCdRMode
// { u8 trycount, spindlctrl, datapattern, pad }; the pattern picks 2048, 2328
// or 2340 bytes a sector.
Outcome CdRead(Vm& vm, Context& c) {
    const u32 lsn = A(vm, c, 0), sectors = A(vm, c, 1), buffer = A(vm, c, 2), mode = A(vm, c, 3);
    const u32 pattern = mode ? *vm.At(mode + 2, 1) : 0;
    // PS2HOST_CD_LOG=1: each read (the first 20000) with the game's pictures so far and the clock (s) - which file
    // a module streams (God of War II's SMPD reads its music by LSN; the TOC names it, 2026-12-01).
    // P1 2026-12-06 (the music stream's read repeating for ever): also the pattern, the IOP caller and whether it read.
    static const bool log = std::getenv("PS2HOST_CD_LOG") != nullptr;
    static unsigned logged = 0;
    std::vector<u8> data(std::size_t(sectors) * Disc::PatternSize(pattern));
    const bool read = GuestDisc().IsOpen() && GuestDisc().ReadPattern(lsn, sectors, pattern, data.data());
    if (log && logged < 60000) {
        ++logged;
        std::fprintf(stderr, "[cdread] picture %llu t %.2f lsn %u sectors %u -> %08X pattern %u ra %08X %s\n",
                     (unsigned long long)GamePictures(), double(ClockNs()) / 1e9, unsigned(lsn), unsigned(sectors),
                     unsigned(buffer), unsigned(pattern), unsigned(c.r[31]), read ? "read" : "FAILED");
    }
    if (!read) return Ret(c, 0);
    std::memcpy(vm.At(buffer, u32(data.size())), data.data(), data.size());
    const bool speech = SpeechSectors(lsn, sectors);
    TagIopSpeech(buffer, u32(data.size()), speech);
    if (speech && pattern == 0)                         // (each speech sector's frames, not a neighbour's)
        for (u32 i = 0; i < sectors; ++i)
            if (SpeechSectors(lsn + i, 1)) RememberSpeechFrames(data.data() + std::size_t(i) * kSectorSize, kSectorSize);
    return Ret(c, 1);
}

Outcome CdSync(Vm&, Context& c) { return Ret(c, 0); }              // done
Outcome CdGetError(Vm&, Context& c) { return Ret(c, 0); }          // SCECdErNO
Outcome CdGetDiskType(Vm&, Context& c) {                          // SCECdPS2CD, SCECdPS2DVD
    return Ret(c, GuestDisc().IsCd() ? 0x12 : 0x14);
}
Outcome CdDiskReady(Vm&, Context& c) { return Ret(c, 2); }         // SCECdComplete

// Option P (ZOE PAL's CDBIOS.IRX, 2026-11-06): the rest a disc driver module
// of its own asks cdvdman for.
// sceCdSearchFile(sceCdlFILE* fp, const char* name): fp = { u32 lsn, u32 size,
// char name[16], u8 date[8] }; 1 when found.
Outcome CdSearchFile(Vm& vm, Context& c) {
    const u32 fp = A(vm, c, 0), name = A(vm, c, 1);
    const std::string path = vm.String(name, 256);
    Disc::File file;
    if (!GuestDisc().IsOpen() || !GuestDisc().Find(path, &file)) return Ret(c, 0);
    u8* out = vm.At(fp, 32);
    std::memset(out, 0, 32);
    std::memcpy(out, &file.lsn, 4);
    std::memcpy(out + 4, &file.size, 4);
    const std::size_t slash = path.find_last_of("\\/");
    const std::string base = slash == std::string::npos ? path : path.substr(slash + 1);
    std::memcpy(out + 8, base.data(), base.size() < 15 ? base.size() : 15);
    return Ret(c, 1);
}
// sceCdReadClock(sceCdCLOCK*): { stat, second, minute, hour, pad, day, month,
// year }, BCD, the console's clock (Japan's time, as cdvd.cpp's); 1 = read.
Outcome CdReadClock(Vm& vm, Context& c) {
    const std::time_t now = std::time(nullptr);
    const std::tm local = ps2platform::ConsoleTime(now);
    auto bcd = [](int v) { return u8(((v / 10) << 4) | (v % 10)); };
    u8* out = vm.At(A(vm, c, 0), 8);
    out[0] = 0;
    out[1] = bcd(local.tm_sec);
    out[2] = bcd(local.tm_min);
    out[3] = bcd(local.tm_hour);
    out[4] = 0;
    out[5] = bcd(local.tm_mday);
    out[6] = bcd(local.tm_mon + 1);
    out[7] = bcd(local.tm_year % 100);
    return Ret(c, 1);
}
Outcome CdStatus(Vm&, Context& c) { return Ret(c, 0x0A); }         // SCECdStatPause: spinning, idle
// sceCdCallback(function): the function cdvdman calls when a command ends;
// returns the one before. Reads finish at once here, so it is called (as an
// interrupt, after the read returns) with SCECdFuncRead.
u32& CdCallbackFunction() {
    static u32 function = 0;
    return function;
}
Outcome CdCallback(Vm& vm, Context& c) {
    const u32 before = CdCallbackFunction();
    CdCallbackFunction() = A(vm, c, 0);
    return Ret(c, before);
}
Outcome CdReadWithCallback(Vm& vm, Context& c) {
    const Outcome outcome = CdRead(vm, c);
    if (c.r[2] == 1 && CdCallbackFunction()) vm.completions.push_back({CdCallbackFunction(), 1});
    return outcome;
}
Outcome CdBreak(Vm&, Context& c) { return Ret(c, 1); }
Outcome CdMmode(Vm&, Context& c) { return Ret(c, 1); }
Outcome CdStop(Vm&, Context& c) { return Ret(c, 1); }             // sceCdStop: nothing spins here

// ---------------------------------------------------------------- ioman
// A module's own files (God of War II's SMPD.IRX reads GODOFWAR.TOC and its .VAG streams, 989NOMID its banks,
// 2026-11-24): open / close / read / lseek on the disc ("cdrom0:\\GODOFWAR.TOC;1", "cdrom:..."), read-only, from
// the user's image - both layers of a dual-layer one (Disc::Find). Any other device is not there (-ENOENT).
// Reads finish at once. The EE's own file I/O is fileio.cpp's; the two have descriptors of their own.

struct IoFile {
    Disc::File file;
    u32 position = 0;
};

std::map<s32, IoFile>& IoFiles() {
    static std::map<s32, IoFile> files;
    return files;
}

constexpr s32 kIoNoEntry = -2, kIoBadDescriptor = -9, kIoError = -5, kIoNoSpace = -24;

// open(path, flags[, mode]) -> a descriptor (>= 0), or < 0.
Outcome IoOpen(Vm& vm, Context& c) {
    const std::string path = vm.String(A(vm, c, 0), 1024);
    const u32 flags = A(vm, c, 1);
    const std::size_t colon = path.find(':');
    const std::string device = colon == std::string::npos ? "" : path.substr(0, colon);
    Disc::File file;
    if (device.rfind("cdrom", 0) != 0 || !GuestDisc().IsOpen() || !GuestDisc().Find(path.substr(colon + 1), &file)) {
        Note("iop open " + path, "IOP: ioman open " + path + " (not found)");
        return Ret(c, u32(kIoNoEntry));
    }
    if ((flags & 3) != 1) Note("iop open write " + path, "IOP: ioman open " + path + " for writing (read only here)");
    s32 fd = 0;
    while (IoFiles().count(fd)) ++fd;
    if (fd >= 32) return Ret(c, u32(kIoNoSpace));       // ioman's table holds 32
    IoFiles()[fd] = IoFile{file, 0};
    Note("iop open " + path, "IOP: ioman open " + path);
    return Ret(c, u32(fd));
}

Outcome IoClose(Vm& vm, Context& c) {
    return Ret(c, IoFiles().erase(s32(A(vm, c, 0))) ? 0 : u32(kIoBadDescriptor));
}

// read(fd, buffer, size) -> bytes read: whole sectors from the disc, the bytes asked for out of them.
Outcome IoRead(Vm& vm, Context& c) {
    auto found = IoFiles().find(s32(A(vm, c, 0)));
    if (found == IoFiles().end()) return Ret(c, u32(kIoBadDescriptor));
    IoFile& f = found->second;
    const u32 buffer = A(vm, c, 1);
    const u32 size = std::min(A(vm, c, 2), f.file.size > f.position ? f.file.size - f.position : 0u);
    if (!size) return Ret(c, 0);
    const u32 first = f.position / kSectorSize, last = u32((u64(f.position) + size + kSectorSize - 1) / kSectorSize);
    std::vector<u8> sectors(std::size_t(last - first) * kSectorSize);
    if (!GuestDisc().Read(f.file.lsn + first, last - first, sectors.data())) return Ret(c, u32(kIoError));
    std::memcpy(vm.At(buffer, size), sectors.data() + (f.position - first * kSectorSize), size);
    const bool speech = SpeechSectors(f.file.lsn + first, last - first);
    TagIopSpeech(buffer, size, speech);
    if (speech) RememberSpeechFrames(sectors.data() + (f.position - first * kSectorSize), size);
    f.position += size;
    return Ret(c, size);
}

// lseek(fd, offset, whence: 0 set, 1 current, 2 end) -> the new position.
Outcome IoLseek(Vm& vm, Context& c) {
    auto found = IoFiles().find(s32(A(vm, c, 0)));
    if (found == IoFiles().end()) return Ret(c, u32(kIoBadDescriptor));
    IoFile& f = found->second;
    const s32 offset = s32(A(vm, c, 1));
    const u32 whence = A(vm, c, 2);
    if (whence > 2) return Ret(c, u32(-22));            // EINVAL
    const s64 base = whence == 0 ? 0 : whence == 1 ? s64(f.position) : s64(f.file.size);
    const s64 position = base + offset;
    if (position < 0) return Ret(c, u32(-22));
    f.position = u32(std::min<s64>(position, 0xFFFFFFFFll));
    return Ret(c, f.position);
}

Outcome FlushDcache(Vm&, Context& c) { return Ret(c, 0); }
// RegisterLibraryEntries(table): a module offers its functions to the modules
// loaded after it (iop_vm.cpp links their imports to them).
Outcome RegisterLibraryEntries(Vm& vm, Context& c) {
    const u32 table = Arg(vm, c, 0);
    const std::string name = vm.String(table + 12, 8);
    vm.exports[name] = table;
    Note("iop exports " + name, "IOP: a module exports the library " + name);
    return Ret(c, 0);
}
Outcome CheckInit(Vm&, Context& c) { return Ret(c, 1); }
Outcome GetSreg(Vm&, Context& c) { return Ret(c, 0); }

// ---------------------------------------------------------------- libsd

struct Sound {
    Spu2 spu;
    struct Handler { u32 function = 0, arg = 0; };
    Handler transfer[2], spu2;
    // The older API (libsd 2.x): a callback per transfer channel and one for
    // the SPU2's interrupt, each called with 0 - when no handler of the newer
    // kind (sceSdSetTransIntrHandler, sceSdSetSpu2IntrHandler) is set.
    u32 transfer_callback[2] = {0, 0}, irq_callback = 0;
    struct Block {
        bool active = false;
        u32 address = 0, size = 0, half = 0;
        u64 period_us = 0, due_us = 0;
    } block[2];
    std::vector<u32> pending;       // channels whose transfer interrupt is due now
    // The IOP's instructions at the last SoundInterrupts: while the IOP
    // catches up, the sound goes no faster than they.
    u64 sound_instructions = 0;
};

Sound& S() {
    static Sound sound;
    return sound;
}

Outcome SdQuit(Vm&, Context& c) { return Ret(c, KE_OK); }

// sceSdInit: libsd leaves every voice of both cores mixed, dry and into the
// effect (VMIXL, VMIXR, VMIXEL, VMIXER all 24 bits; PCSX2's SPU2 resets so).
// A driver that only clears the effect mix and never sets the dry one -
// Mister Mosquito's SNDN2DRV - relies on it: at 0 its narration and music
// voice went nowhere.
Outcome SdInit(Vm&, Context& c) {
    for (u32 core = 0; core < 2; ++core)
        for (u32 which : {0x18u, 0x19u, 0x1Au, 0x1Bu}) S().spu.SetSwitch((which << 8) | core, 0xFFFFFF);
    return Ret(c, KE_OK);
}

// PS2HOST_SD_LOG=1: the driver's writes to the SPU2 through libsd (the first 6000), to see what a sound
// driver does - which voices it keys on, where it points them, what it transfers.
// A number above 1 is the limit instead (P1 2026-12-06: the music stream's case comes long after 6000 lines).
bool SdLogLine() {
    static const char* const value = std::getenv("PS2HOST_SD_LOG");
    static const unsigned long limit = value ? (std::strtoul(value, nullptr, 10) > 1 ? std::strtoul(value, nullptr, 10) : 6000ul) : 0ul;
    static unsigned long lines = 0;
    return lines++ < limit;
}

Outcome SdSetParam(Vm&, Context& c) {
    // Parameters: voices 16-23 only (a driver sets the others' volumes all the time).
    if (((c.r[4] >> 1) & 0x1F) >= 16 && SdLogLine())
        std::fprintf(stderr, "[sd] SetParam %04X = %04X\n", unsigned(c.r[4] & 0xFFFF), unsigned(c.r[5] & 0xFFFF));
    S().spu.SetParam(c.r[4] & 0xFFFF, c.r[5] & 0xFFFF);
    return Ret(c, 0);
}
Outcome SdGetParam(Vm&, Context& c) {
    const u32 value = S().spu.GetParam(c.r[4] & 0xFFFF);
    if (((c.r[4] >> 1) & 0x1F) >= 22 && SdLogLine())
        std::fprintf(stderr, "[sd] GetParam %04X -> %04X ra %08X\n", unsigned(c.r[4] & 0xFFFF), unsigned(value),
                     unsigned(u32(c.r[31])));
    return Ret(c, value);
}
Outcome SdSetSwitch(Vm&, Context& c) {
    if (SdLogLine())
        std::fprintf(stderr, "[sd] SetSwitch %04X = %08X ra %08X\n", unsigned(c.r[4] & 0xFFFF), unsigned(u32(c.r[5])),
                     unsigned(u32(c.r[31])));
    S().spu.SetSwitch(c.r[4] & 0xFFFF, c.r[5]);
    return Ret(c, 0);
}
Outcome SdGetSwitch(Vm&, Context& c) { return Ret(c, S().spu.GetSwitch(c.r[4] & 0xFFFF)); }
Outcome SdSetAddr(Vm&, Context& c) {
    if (SdLogLine()) std::fprintf(stderr, "[sd] SetAddr %04X = %08X\n", unsigned(c.r[4] & 0xFFFF), unsigned(u32(c.r[5])));
    S().spu.SetAddr(c.r[4] & 0xFFFF, c.r[5]);
    return Ret(c, 0);
}
Outcome SdGetAddr(Vm&, Context& c) {
    const u32 value = S().spu.GetAddr(c.r[4] & 0xFFFF);
    if (((c.r[4] >> 1) & 0x1F) >= 22 && SdLogLine())
        std::fprintf(stderr, "[sd] GetAddr %04X -> %08X\n", unsigned(c.r[4] & 0xFFFF), unsigned(value));
    return Ret(c, value);
}
Outcome SdSetCoreAttr(Vm&, Context& c) { S().spu.SetCoreAttr(c.r[4] & 0xFFFF, c.r[5] & 0xFFFF); return Ret(c, 0); }
Outcome SdGetCoreAttr(Vm&, Context& c) { return Ret(c, S().spu.GetCoreAttr(c.r[4] & 0xFFFF)); }

// Pitch: 0x1000 plays a sample at its recorded rate; a semitone is 2^(1/12).
Outcome SdNote2Pitch(Vm&, Context& c) {
    const double semitones = (double(s32(c.r[6] & 0xFFFF)) - double(c.r[4] & 0xFFFF)) +
                             (double(s16(c.r[7] & 0xFFFF)) - double(c.r[5] & 0xFFFF)) / 128.0;
    const double pitch = 4096.0 * std::pow(2.0, semitones / 12.0);
    return Ret(c, u32(pitch > 0x3FFF ? 0x3FFF : pitch));
}

Outcome SdPitch2Note(Vm&, Context& c) {
    const double pitch = double(c.r[6] & 0xFFFF);
    if (pitch <= 0) return Ret(c, 0);
    const double semitones = 12.0 * std::log2(pitch / 4096.0) + double(c.r[4] & 0xFFFF);
    const s32 note = s32(std::floor(semitones));
    const s32 fine = s32((semitones - note) * 128.0);
    return Ret(c, u32((note << 8) | (fine & 0xFF)));
}

u32 Batch(u32 func, u32 entry, u32 value) {
    Spu2& s = S().spu;
    switch (func) {
        case 0x01: s.SetParam(entry, value & 0xFFFF); return 0;
        case 0x02: s.SetSwitch(entry, value); return 0;
        case 0x03: s.SetAddr(entry, value); return 0;
        case 0x04: s.SetCoreAttr(entry, value & 0xFFFF); return 0;
        case 0x11: return s.GetParam(entry);
        case 0x12: return s.GetSwitch(entry);
        case 0x13: return s.GetAddr(entry);
        case 0x14: return s.GetCoreAttr(entry);
        default: throw Unimplemented{"IOP: sceSdProcBatch function " + std::to_string(func)};
    }
}

Outcome SdProcBatch(Vm& vm, Context& c) {
    const u32 batch = A(vm, c, 0), rets = A(vm, c, 1), count = A(vm, c, 2);
    for (u32 i = 0; i < count; ++i) {
        const u32 head = vm.Read(batch + 8 * i, 4), value = vm.Read(batch + 8 * i + 4, 4);
        if (SdLogLine()) std::fprintf(stderr, "[sd] batch func %02X entry %04X value %08X\n", head & 0xFFFF, head >> 16, value);
        const u32 result = Batch(head & 0xFFFF, head >> 16, value);
        if (rets) vm.Write(rets + 4 * i, result, 4);
    }
    return Ret(c, count);
}

Outcome SdProcBatchEx(Vm& vm, Context& c) {
    const u32 batch = A(vm, c, 0), rets = A(vm, c, 1), count = A(vm, c, 2), voices = A(vm, c, 3);
    u32 done = 0;
    for (u32 i = 0; i < count; ++i) {
        const u32 head = vm.Read(batch + 8 * i, 4), value = vm.Read(batch + 8 * i + 4, 4);
        for (u32 v = 0; v < 24; ++v) {
            if (!(voices & (1u << v))) continue;
            // The entry's voice field is the low bits of the parameter number.
            const u32 result = Batch(head & 0xFFFF, (head >> 16) | (v << 1), value);
            if (rets) vm.Write(rets + 4 * done, result, 4);
            ++done;
        }
    }
    return Ret(c, done);
}

// sceSdVoiceTrans(channel, mode, iop_address, spu_address, size): into SPU RAM
// at once; the channel's transfer interrupt follows, as the DMA's would.
Outcome SdVoiceTrans(Vm& vm, Context& c) {
    const u32 channel = c.r[4] & 1, mode = c.r[5] & 0xFFFF, iop = A(vm, c, 2), spu = A(vm, c, 3);
    const u32 size = A(vm, c, 4);
    Sound& s = S();
    if (SdLogLine())
        std::fprintf(stderr, "[sd] VoiceTrans ch %u mode %04X iop %08X spu %08X size %X\n", channel, mode, iop, spu, size);
    if ((mode & 3) == 0) {
        if (size) {
            s.spu.Write(spu, vm.At(iop, size), size);
            // (Speech: each 64 bytes tagged as the IOP memory it came from was - SetSpeechFiles.)
            if (TheSpeech().On()) {
                u32 tagged = 0;
                for (u32 at = 0; at < size; at += 64)
                    if (IopSpeech(iop + at) || SpeechBlock(vm.At(iop + at, std::min<u32>(64, size - at)), std::min<u32>(64, size - at)))
                        s.spu.TagSpeech(spu + at, std::min<u32>(64, size - at), true), ++tagged;
                // PS2HOST_SPEECH_LOG=1: each transfer that carried speech (the first 300).
                static const bool log = std::getenv("PS2HOST_SPEECH_LOG") != nullptr;
                static int lines = 0;
                if (log && tagged && lines < 300) {
                    ++lines;
                    std::fprintf(stderr, "[speech] picture %llu: %u of %u bytes speech, iop %08X -> spu %08X\n",
                                 (unsigned long long)GamePictures(), tagged * 64, size, iop, spu);
                }
            }
        }
    } else if ((mode & 3) == 1) {
        if (size) s.spu.Read(spu, vm.At(iop, size), size);
    }
    // Only a DMA transfer interrupts when done; SD_TRANS_MODE_IO (8) is the CPU
    // writing through the SPU2's registers, finished when the call returns.
    if (!(mode & 8)) s.pending.push_back(channel);
    // As libsd answers (ps2sdk voice.c): DMA the size, IO-mode writes 0.
    return Ret(c, (mode & 8) ? 0 : size);
}

Outcome SdVoiceTransStatus(Vm&, Context& c) { return Ret(c, 1); }     // complete

// sceSdBlockTrans(channel, mode, iop_address, size, ...): with SD_TRANS_LOOP,
// the hardware streams the buffer's two halves in turn and interrupts after
// each, at the output rate (48 kHz, 16-bit stereo: 192,000 bytes a second).
Outcome SdBlockTrans(Vm& vm, Context& c) {
    const u32 channel = c.r[4] & 1, mode = c.r[5] & 0xFFFF, address = A(vm, c, 2), size = A(vm, c, 3);
    Sound::Block& b = S().block[channel];
    if (SdLogLine()) std::fprintf(stderr, "[sd] BlockTrans ch %u mode %04X addr %08X size %X\n", channel, mode, address, size);
    if ((mode & 3) == 2) {                   // SD_TRANS_STOP
        b.active = false;
        S().spu.SetInput(channel, nullptr, 0);
        return Ret(c, 0);
    }
    b.active = true;
    // Written to the core (SD_TRANS_WRITE): its sound-data input plays the
    // buffer, from IOP memory, as the half-buffer interrupts below pace it.
    if ((mode & 3) == 0 && address < kRamSize && size <= kRamSize - address)
        S().spu.SetInput(channel, vm.ram + address, size);
    b.address = address;
    b.size = size;
    b.half = 0;
    const u32 bytes = (mode & 0x10) ? size / 2 : size;
    b.period_us = u64(bytes) * 1000000 / 192000;
    b.due_us = vm.NowUs() + b.period_us;
    return Ret(c, 0);
}

Outcome SdBlockTransStatus(Vm&, Context& c) {
    const u32 channel = c.r[4] & 1;
    const Sound::Block& b = S().block[channel];
    // A buffer the SPU2 plays: the half it is playing.
    const u32 half = S().spu.InputActive(channel) ? S().spu.InputHalf(channel) : b.half;
    return Ret(c, (half << 24) | ((b.address + half * (b.size / 2)) & 0xFFFFFF));
}

Outcome SdStopTrans(Vm&, Context& c) {
    S().block[c.r[4] & 1].active = false;
    S().spu.SetInput(c.r[4] & 1, nullptr, 0);
    return Ret(c, 0);
}

Outcome SdSetTransIntrHandler(Vm&, Context& c) {
    Sound::Handler& h = S().transfer[c.r[4] & 1];
    const u32 previous = h.function;
    h = {c.r[5], c.r[6]};
    return Ret(c, previous);
}

// sceSdSetTransCallback(channel, function), sceSdSetIRQCallback(function):
// the previous one back.
Outcome SdSetTransCallback(Vm&, Context& c) {
    u32& f = S().transfer_callback[c.r[4] & 1];
    const u32 previous = f;
    f = u32(c.r[5]);
    return Ret(c, previous);
}

Outcome SdSetIrqCallback(Vm&, Context& c) {
    u32& f = S().irq_callback;
    const u32 previous = f;
    f = u32(c.r[4]);
    return Ret(c, previous);
}

Outcome SdSetSpu2IntrHandler(Vm&, Context& c) {
    const u32 previous = S().spu2.function;
    S().spu2 = {c.r[4], c.r[5]};
    return Ret(c, previous);
}

Outcome SdGetTransIntrHandlerArgument(Vm&, Context& c) { return Ret(c, S().transfer[c.r[4] & 1].arg); }
Outcome SdGetSpu2IntrHandlerArgument(Vm&, Context& c) { return Ret(c, S().spu2.arg); }

// sceSdEffectAttr: int core, int mode, short depth_L, short depth_R, int delay, int feedback.
Outcome SdSetEffectAttr(Vm& vm, Context& c) {
    const u32 p = A(vm, c, 1);
    const s32 depth_left = s32(std::int16_t(vm.Read(p + 8, 2))), depth_right = s32(std::int16_t(vm.Read(p + 10, 2)));
    return Ret(c, u32(S().spu.SetEffectAttr(c.r[4] & 1, vm.Read(p + 4, 4), depth_left, depth_right,
                                            vm.Read(p + 12, 4), vm.Read(p + 16, 4))));
}

Outcome SdGetEffectAttr(Vm& vm, Context& c) {
    const u32 p = A(vm, c, 1);
    u32 mode = 0, delay = 0, feedback = 0;
    s32 depth_left = 0, depth_right = 0;
    S().spu.GetEffectAttr(c.r[4] & 1, &mode, &depth_left, &depth_right, &delay, &feedback);
    vm.Write(p, c.r[4] & 1, 4);
    vm.Write(p + 4, mode, 4);
    vm.Write(p + 8, u32(depth_left) & 0xFFFF, 2);
    vm.Write(p + 10, u32(depth_right) & 0xFFFF, 2);
    vm.Write(p + 12, delay, 4);
    vm.Write(p + 16, feedback, 4);
    return Ret(c, 0);
}

const Map& Table() {
    static const Map table = {
        {{"sysmem", 4}, AllocSysMemory}, {{"sysmem", 5}, FreeSysMemory},
        {{"sysmem", 6}, QueryMemSize}, {{"sysmem", 7}, QueryMaxFreeMemSize},
        {{"sysmem", 8}, QueryMaxFreeMemSize},
        {{"sysmem", 14}, Printf},                                    // Kprintf
        {{"stdio", 4}, Printf}, {{"stdio", 7}, Puts},
        {{"sysclib", 7}, Tolower}, {{"sysclib", 6}, Toupper},
        {{"sysclib", 11}, Memcmp}, {{"sysclib", 12}, Memcpy}, {{"sysclib", 13}, Memcpy},
        {{"sysclib", 14}, Memset}, {{"sysclib", 15}, Memcmp}, {{"sysclib", 16}, Bcopy},
        {{"sysclib", 17}, Bzero}, {{"sysclib", 19}, Sprintf}, {{"sysclib", 20}, Strcat},
        {{"sysclib", 21}, Strchr}, {{"sysclib", 22}, Strcmp}, {{"sysclib", 23}, Strcpy},
        {{"sysclib", 27}, Strlen}, {{"sysclib", 29}, Strncmp}, {{"sysclib", 30}, Strncpy},
        {{"sysclib", 32}, Strrchr}, {{"sysclib", 34}, Strstr}, {{"sysclib", 35}, Strtok},
        {{"sysclib", 36}, Strtol},
        {{"sysclib", 38}, Strtoul}, {{"sysclib", 42}, Vsprintf},
        {{"intrman", 4}, RegisterIntrHandler}, {{"intrman", 5}, ReleaseIntrHandler}, {{"intrman", 6}, Succeed},
        {{"intrman", 7}, Succeed}, {{"intrman", 8}, Succeed}, {{"intrman", 9}, Succeed},
        {{"intrman", 17}, CpuSuspendIntr}, {{"intrman", 18}, Succeed},
        {{"intrman", 23}, QueryIntrContext},
        {{"thbase", 4}, CreateThread}, {{"thbase", 5}, DeleteThread},
        {{"thbase", 6}, StartThread}, {{"thbase", 7}, StartThreadArgs},
        {{"thbase", 8}, ExitThread}, {{"thbase", 10}, TerminateThread},
        {{"thbase", 11}, TerminateThread}, {{"thbase", 14}, ChangeThreadPriority},
        {{"thbase", 15}, ChangeThreadPriority}, {{"thbase", 16}, RotateThreadReadyQueue},
        {{"thbase", 18}, ReleaseWaitThread}, {{"thbase", 19}, ReleaseWaitThread},
        {{"thbase", 20}, GetThreadId}, {{"thbase", 24}, SleepThread},
        {{"thbase", 25}, WakeupThread}, {{"thbase", 26}, WakeupThread},
        {{"thbase", 27}, CancelWakeupThread}, {{"thbase", 28}, CancelWakeupThread},
        {{"thbase", 33}, DelayThread}, {{"thbase", 34}, GetSystemTime},
        {{"thbase", 35}, SetAlarm}, {{"thbase", 36}, SetAlarm},
        {{"thbase", 37}, CancelAlarm}, {{"thbase", 38}, CancelAlarm},
        {{"thbase", 39}, USec2SysClock}, {{"thbase", 40}, SysClock2USec},
        {{"thbase", 42}, GetThreadCurrentPriority}, {{"thbase", 43}, GetSystemTimeLow},
        {{"thsemap", 4}, CreateSema}, {{"thsemap", 5}, DeleteSema},
        {{"thsemap", 6}, SignalSema}, {{"thsemap", 7}, SignalSema},
        {{"thsemap", 8}, WaitSema}, {{"thsemap", 9}, PollSema},
        {{"thsemap", 11}, ReferSemaStatus}, {{"thsemap", 12}, ReferSemaStatus},
        {{"thevent", 4}, CreateEventFlag}, {{"thevent", 5}, DeleteEventFlag},
        {{"thevent", 6}, SetEventFlag}, {{"thevent", 7}, SetEventFlag},
        {{"thevent", 8}, ClearEventFlag}, {{"thevent", 9}, ClearEventFlag},
        {{"thevent", 10}, WaitEventFlag}, {{"thevent", 11}, PollEventFlag},
        {{"thevent", 13}, ReferEventFlagStatus}, {{"thevent", 14}, ReferEventFlagStatus},
        {{"sifman", 5}, Succeed}, {{"sifman", 7}, SetDma}, {{"sifman", 8}, DmaStat},
        {{"sifman", 29}, CheckInit},
        {{"sifcmd", 4}, Succeed}, {{"sifcmd", 5}, Succeed}, {{"sifcmd", 6}, GetSreg},
        {{"sifcmd", 7}, Succeed}, {{"sifcmd", 8}, SetCmdBuffer}, {{"sifcmd", 9}, Succeed},
        {{"sifcmd", 10}, AddCmdHandler}, {{"sifcmd", 11}, RemoveCmdHandler},
        {{"sifcmd", 12}, SendCmd}, {{"sifcmd", 13}, SendCmd}, {{"sifcmd", 14}, Succeed},
        {{"sifcmd", 17}, RegisterRpc}, {{"sifcmd", 19}, SetRpcQueue}, {{"sifcmd", 22}, RpcLoop},
        {{"sifman", 32}, SetDmaIntr},
        {{"cdvdman", 4}, Succeed}, {{"cdvdman", 6}, CdReadWithCallback}, {{"cdvdman", 8}, CdGetError},
        {{"cdvdman", 11}, CdSync}, {{"cdvdman", 12}, CdGetDiskType}, {{"cdvdman", 13}, CdDiskReady},
        {{"cdvdman", 10}, CdSearchFile}, {{"cdvdman", 24}, CdReadClock}, {{"cdvdman", 28}, CdStatus},
        {{"cdvdman", 37}, CdCallback}, {{"cdvdman", 39}, CdBreak}, {{"cdvdman", 75}, CdMmode},
        {{"cdvdman", 15}, CdStop},
        {{"ioman", 4}, IoOpen}, {{"ioman", 5}, IoClose}, {{"ioman", 6}, IoRead}, {{"ioman", 8}, IoLseek},
        {{"loadcore", 5}, FlushDcache}, {{"loadcore", 6}, RegisterLibraryEntries},
        {{"thmsgbx", 4}, CreateMbx}, {{"thmsgbx", 5}, DeleteMbx},
        {{"thmsgbx", 6}, SendMbx}, {{"thmsgbx", 7}, SendMbx},
        {{"thmsgbx", 8}, ReceiveMbx}, {{"thmsgbx", 9}, PollMbx},
        {{"timrman", 4}, AllocHardTimer}, {{"timrman", 6}, FreeHardTimer},
        {{"timrman", 7}, SetTimerMode}, {{"timrman", 11}, SetTimerCompare},
        {{"timrman", 16}, GetHardTimerIntrCode},
        {{"timrman", 20}, SetTimerHandler}, {{"timrman", 22}, SetupHardTimer},
        {{"timrman", 23}, StartHardTimer}, {{"timrman", 24}, StopHardTimer},
        {{"sifcmd", 23}, SifGetOtherData},
        {{"sysclib", 8}, LookCtypeTable},
        {{"vblank", 4}, WaitVblank}, {{"vblank", 5}, WaitVblank},
        {{"libsd", 2}, SdQuit}, {{"libsd", 4}, SdInit},
        {{"libsd", 5}, SdSetParam}, {{"libsd", 6}, SdGetParam},
        {{"libsd", 7}, SdSetSwitch}, {{"libsd", 8}, SdGetSwitch},
        {{"libsd", 9}, SdSetAddr}, {{"libsd", 10}, SdGetAddr},
        {{"libsd", 11}, SdSetCoreAttr}, {{"libsd", 12}, SdGetCoreAttr},
        {{"libsd", 13}, SdNote2Pitch}, {{"libsd", 14}, SdPitch2Note},
        {{"libsd", 15}, SdProcBatch}, {{"libsd", 16}, SdProcBatchEx},
        {{"libsd", 17}, SdVoiceTrans}, {{"libsd", 18}, SdBlockTrans},
        {{"libsd", 19}, SdVoiceTransStatus}, {{"libsd", 20}, SdBlockTransStatus},
        {{"libsd", 21}, SdSetTransCallback}, {{"libsd", 22}, SdSetIrqCallback},
        {{"libsd", 23}, SdSetEffectAttr}, {{"libsd", 24}, SdGetEffectAttr},
        {{"libsd", 25}, Succeed}, {{"libsd", 26}, SdSetTransIntrHandler},
        {{"libsd", 27}, SdSetSpu2IntrHandler}, {{"libsd", 28}, SdGetTransIntrHandlerArgument},
        {{"libsd", 29}, SdGetSpu2IntrHandlerArgument}, {{"libsd", 30}, SdStopTrans},
        {{"libsd", 31}, Succeed}, {{"libsd", 32}, Succeed}, {{"libsd", 33}, Succeed},
    };
    return table;
}

std::map<std::pair<std::string, u32>, std::string> LoadNames() {
    std::map<std::pair<std::string, u32>, std::string> names;
    // engine/data/iop_exports.csv, built in (engine/host/CMakeLists.txt).
    static const char kExports[] =
#include "iop_exports.inc"
        ;
    std::istringstream in(kExports);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#' || line.rfind("library,", 0) == 0) continue;
        std::stringstream fields(line);
        std::string library, index, name;
        std::getline(fields, library, ',');
        std::getline(fields, index, ',');
        std::getline(fields, name, ',');
        names[{library, u32(std::stoul(index))}] = name;
    }
    return names;
}

}  // namespace

Library FindLibrary(const std::string& library, u32 index) {
    const auto found = Table().find({library, index});
    if (found != Table().end()) return found->second;
    const auto network = NetworkLibraries().find({library, index});
    return network == NetworkLibraries().end() ? Library() : network->second;
}

std::string ExportName(const std::string& library, u32 index) {
    static const auto names = LoadNames();
    const auto found = names.find({library, index});
    return found == names.end() ? "?" : found->second;
}

void SetPcmInputVolume(u32 core, u32 percent) { S().spu.SetInputVolume(core, percent); }

void SetSpeechFiles(const std::vector<std::string>& extensions) {
    Speech& s = TheSpeech();
    s.extensions.clear();
    for (std::string e : extensions) {
        for (char& ch : e) ch = char(std::toupper(static_cast<unsigned char>(ch)));
        if (!e.empty() && e[0] == '.') e.erase(0, 1);
        s.extensions.push_back(e);
    }
    s.sectors.clear();
    s.listed = false;
}

void SetSpeechSectors(const std::vector<std::pair<u32, u32>>& ranges) {
    Speech& s = TheSpeech();
    s.ranges.clear();
    for (const auto& r : ranges)
        if (r.second > r.first) s.ranges.push_back(r);
    s.sectors.clear();
    s.listed = false;
}

void SetSpeechVolume(u32 percent) { S().spu.SetSpeechGain(percent); }

void EnableSound() {
    S().spu.SetOutput([](const Spu2::s16* frames, u32 count) { AudioFrames(frames, count); });
}

// Due sound interrupts: a voice transfer's completion, a block transfer's
// half-buffer. Called by the interpreter's scheduler (iop_vm.cpp).
bool SoundInterrupts(Vm& vm, bool idle) {
    Sound& s = S();
    std::vector<u32> due;
    due.swap(s.pending);
    const u64 now = vm.NowUs();
    for (u32 ch = 0; ch < 2; ++ch) {
        Sound::Block& b = s.block[ch];
        // A buffer the SPU2 plays interrupts as it plays it (below).
        if (s.spu.InputActive(ch)) continue;
        if (b.active && b.period_us && now >= b.due_us) {
            b.half ^= 1;
            b.due_us += b.period_us;
            if (b.due_us < now) b.due_us = now + b.period_us;   // fell behind: don't burst
            due.push_back(ch);
        }
    }
    for (u32 ch : due) {
        if (s.transfer[ch].function) vm.Call(s.transfer[ch].function, {ch, s.transfer[ch].arg});
        else if (s.transfer_callback[ch]) vm.Call(s.transfer_callback[ch], {0});
    }
    // The SPU2 runs beside the IOP, and a stream's decoder (CRI's ADX) on the
    // IOP keeps a half of the buffer ahead of it. The IOP here runs in bursts
    // (between the EE's frames, or as it idles): through a burst the sound
    // goes on only as fast as the IOP's work (36.864 MHz, an instruction a
    // cycle), never more than 50 ms behind; once the IOP has nothing to do,
    // to the present. Each half the input begins stops it, its interrupt
    // delivered, so the decoder runs before the SPU2 reads on. Only while a
    // stream plays (a block transfer's input): otherwise to the present, the
    // sound's interrupts when the IOP's clock gives them (Burnout 3's
    // audio-paced movies are recorded so).
    const u64 executed = vm.instructions - s.sound_instructions;
    s.sound_instructions = vm.instructions;
    const u64 played = s.spu.PlayedUs();
    const bool streaming = s.spu.InputActive(0) || s.spu.InputActive(1);
    u64 to = idle || !played || !streaming ? now : std::min(now, played + executed * 1000 / 36864);
    if (to + 50'000 < now) to = now - 50'000;
    // SPEECH's volume (where a port names speech files): pc_settings.ini voice_volume, 0-10, 5 the original (P1's
    // interface, his OK 2026-12-10: gain = value / 5) - read live, every 100 ms of the clock, a menu's bar heard
    // at once.
    if (TheSpeech().On()) {
        static u64 next_us = 0;
        if (now >= next_us) {
            next_us = now + 100'000;
            const std::string v = Setting("voice_volume", "5");
            const int steps = v.empty() ? 5 : std::max(0, std::min(10, std::atoi(v.c_str())));
            s.spu.SetSpeechGain(u32(steps * 20));
        }
    }
    // The SPU2's own interrupt: playback (or a transfer) reached IRQA.
    Timed timed(Section::Spu2);
    s.spu.Advance(to, [&](u32 core) {
        if (s.spu2.function) vm.Call(s.spu2.function, {1u << core, s.spu2.arg});
        else if (s.irq_callback) vm.Call(s.irq_callback, {0});
    }, [&](u32 core) {
        Sound::Block& b = s.block[core];
        b.half = s.spu.InputHalf(core);
        if (s.transfer[core].function) vm.Call(s.transfer[core].function, {core, s.transfer[core].arg});
        else if (s.transfer_callback[core]) vm.Call(s.transfer_callback[core], {0});
    });
    return s.spu.PlayedUs() + 21 < now;     // a sample (20.8 us) or more to play
}

std::string Format(Vm& vm, u32 format, const std::function<u32()>& next) {
    const std::string f = vm.String(format, 4096);
    std::string out;
    for (std::size_t i = 0; i < f.size(); ++i) {
        if (f[i] != '%') {
            out += f[i];
            continue;
        }
        std::string spec = "%";
        ++i;
        while (i < f.size() && std::strchr("-+ #0", f[i])) spec += f[i++];
        if (i < f.size() && f[i] == '*') { spec += std::to_string(s32(next())); ++i; }
        while (i < f.size() && std::isdigit(static_cast<unsigned char>(f[i]))) spec += f[i++];
        if (i < f.size() && f[i] == '.') {
            spec += f[i++];
            if (i < f.size() && f[i] == '*') { spec += std::to_string(s32(next())); ++i; }
            while (i < f.size() && std::isdigit(static_cast<unsigned char>(f[i]))) spec += f[i++];
        }
        while (i < f.size() && std::strchr("hlLqjzt", f[i])) ++i;  // all words on the IOP
        if (i >= f.size()) break;
        const char conversion = f[i];
        char buffer[512];
        switch (conversion) {
            case 'd': case 'i':
                std::snprintf(buffer, sizeof buffer, (spec + "d").c_str(), s32(next())); break;
            case 'u': case 'x': case 'X': case 'o':
                std::snprintf(buffer, sizeof buffer, (spec + conversion).c_str(), unsigned(next())); break;
            case 'p':
                std::snprintf(buffer, sizeof buffer, "0x%08X", unsigned(next())); break;
            case 'c':
                std::snprintf(buffer, sizeof buffer, (spec + "c").c_str(), int(next() & 0xFF)); break;
            case 's':
                std::snprintf(buffer, sizeof buffer, (spec + "s").c_str(), vm.String(next(), 400).c_str()); break;
            case '%': std::snprintf(buffer, sizeof buffer, "%%"); break;
            default: std::snprintf(buffer, sizeof buffer, "%%%c", conversion); break;
        }
        out += buffer;
    }
    return out;
}

}  // namespace iop
}  // namespace ps2host
