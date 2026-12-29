// LM360 PS3: the sound mixer on an SPU (LM_SPU_AUDIO=0 in lm_env.txt: on the PPU, as before).
//
// The game mixes a frame as 7 subframes back to back and reads each voice's state (position, volume, "done")
// between them. So for every subframe the PPU copies the voice blocks into a job, then advances them itself
// without making any sound (dsp_mixer.cpp "dry": cheap). The SPU makes the sound from the copy with the same
// mixer code, so both reach the same state, and writes the samples to the game's output buffers. The PPU waits
// only if the game is about to read samples that are not there yet.
// If the SPU ever stops answering, mixing goes back to the PPU for the rest of the run.
#include "spu_mix_ppu.h"
#include "spu_mix_shared.h"

#include "../runtime/log.h"
#include "../thirdparty/sms_audio/dsp_mixer.h"

#include <stdlib.h>
#include <string.h>
#include <sys/spu_image.h>
#include <sys/spu_initialize.h>
#include <sys/spu_thread.h>
#include <sys/spu_thread_group.h>
#include <sys/sys_time.h>
#include <sys/timer.h>

extern "C" char* getenv(const char*);  // lm_env.txt
extern "C" void port_dspmix_set_dry(int dry);
extern "C" char _binary_spu_mix_elf_start[];

namespace {

LmSpuJob s_jobs[LM_SPUMIX_RING];
LmSpuTables s_tables;
LmSpuControl s_ctl;
volatile LmSpuStatus s_status;

enum State { OFF, ON, BROKEN };
State s_state = OFF;
sys_spu_thread_group_t s_group;
sys_spu_thread_t s_thread;
sys_spu_image_t s_image;
uint32_t s_head;  // jobs published
uint32_t s_generation;
uint8_t* s_voices;
const uint8_t* s_fx;
uint32_t s_nvoices;
uint32_t s_waits;
uint64_t s_waitUs, s_ppuTb;

inline uint32_t tb32() { uint32_t t; __asm__ __volatile__("mftb %0" : "=r"(t)); return t; }
inline uint32_t ea_of(const volatile void* p) { return (uint32_t)(uintptr_t)p; }

void give_up(const char* why, int code) {
    lm_log("[spu] mixer stopped: %s (%08X); mixing on the PPU from now on", why, (unsigned)code);
    lm_log_flush();
    if (s_state == ON) {
        int cause = 0, status = 0;
        sys_spu_thread_group_terminate(s_group, 0);
        sys_spu_thread_group_join(s_group, &cause, &status);
    }
    s_state = BROKEN;
    port_dspmix_set_dry(0);
}

// Waits until the SPU has finished `count` jobs.
void wait_done(uint32_t count) {
    if ((int32_t)(s_status.done - count) >= 0) return;
    s_waits++;
    const uint64_t t0 = sys_time_get_system_time();
    while ((int32_t)(s_status.done - count) < 0) {
        const uint64_t us = sys_time_get_system_time() - t0;
        if (us > 500000) {
            give_up("no answer for half a second", (int)s_status.done);
            return;
        }
        sys_timer_usleep(30);
    }
    s_waitUs += sys_time_get_system_time() - t0;
    __sync_synchronize();
}

bool start(const void* mem, uint32_t memSize, const void* aram, uint32_t aramSize) {
    s_ctl.jobs = ea_of(s_jobs);
    s_ctl.tables = ea_of(&s_tables);
    s_ctl.status = ea_of(&s_status);
    s_ctl.mem = ea_of(mem);
    s_ctl.memMask = memSize - 1;
    s_ctl.aram = ea_of(aram);
    s_ctl.aramSize = aramSize;
    __sync_synchronize();
    sys_spu_initialize(6, 0);  // fails harmlessly if already done
    int r = sys_spu_image_import(&s_image, _binary_spu_mix_elf_start, SYS_SPU_IMAGE_PROTECT);
    if (r != CELL_OK) { give_up("image import", r); return false; }
    static const char kName[] = "lm_mixer";
    sys_spu_thread_group_attribute_t ga;
    sys_spu_thread_group_attribute_initialize(ga);
    sys_spu_thread_group_attribute_name(ga, kName);
    r = sys_spu_thread_group_create(&s_group, 1, 80, &ga);
    if (r != CELL_OK) { give_up("group create", r); return false; }
    sys_spu_thread_attribute_t ta;
    sys_spu_thread_attribute_initialize(ta);
    sys_spu_thread_attribute_name(ta, kName);
    sys_spu_thread_argument_t arg;
    sys_spu_thread_argument_initialize(arg);
    arg.arg1 = (uint64_t)ea_of(&s_ctl);
    r = sys_spu_thread_initialize(&s_thread, s_group, 0, &s_image, &ta, &arg);
    if (r != CELL_OK) { give_up("thread initialize", r); return false; }
    r = sys_spu_thread_group_start(s_group);
    if (r != CELL_OK) { give_up("group start", r); return false; }
    s_state = ON;
    lm_log("[spu] sound mixer running on an SPU");
    return true;
}

void report() {
    static uint32_t lastTicks = 0, lastWaits = 0;
    static uint64_t lastWaitUs = 0;
    const uint32_t ticks = s_status.ticks;
    lm_log("[spu] 2000 subframes: PPU %u us each, SPU %u us each, %u waits (%u us)", (unsigned)(s_ppuTb / 79.8 / 2000),
           (unsigned)((ticks - lastTicks) / 79.8 / 2000), (unsigned)(s_waits - lastWaits), (unsigned)(s_waitUs - lastWaitUs));
    lastTicks = ticks;
    lastWaits = s_waits;
    lastWaitUs = s_waitUs;
    s_ppuTb = 0;
}

}  // namespace

void lm_spumix_setup(const void* mem, uint32_t memSize, const void* aram, uint32_t aramSize, uint32_t nvoices,
                     void* voices, const uint32_t* res, const uint32_t* afc, void* fx) {
    if (s_state == BROKEN) return;
    const char* e = getenv("LM_SPU_AUDIO");
    if (e && e[0] == '0') { lm_log("[spu] LM_SPU_AUDIO=0: mixing on the PPU"); return; }
    if (!voices || !aram) return;
    if (s_state == ON) wait_done(s_head);  // the tables are about to change
    if (s_state == BROKEN) return;
    memset(&s_tables, 0, sizeof s_tables);
    if (res) memcpy(s_tables.res, res, sizeof s_tables.res);
    if (afc) memcpy(s_tables.afc, afc, sizeof s_tables.afc);
    s_tables.nvoices = nvoices;
    s_tables.hasRes = res != 0;
    s_tables.hasAfc = afc != 0;
    s_tables.hasFx = fx != 0;
    s_voices = (uint8_t*)voices;
    s_nvoices = nvoices > LM_SPUMIX_VOICES ? (uint32_t)LM_SPUMIX_VOICES : nvoices;
    s_fx = (const uint8_t*)fx;
    s_generation++;
    if (s_state == OFF && !start(mem, memSize, aram, aramSize)) return;
    port_dspmix_set_dry(1);
}

bool lm_spumix_render(int16_t* outA, int16_t* outB, int n, uint16_t master) {
    if (s_state != ON) return false;
    if (n <= 0 || n > 160 || (n & 7) || (ea_of(outA) & 15) || (ea_of(outB) & 15)) {
        wait_done(s_head);
        if (s_state == ON) give_up("unexpected output buffer", n);
        return false;
    }
    for (int i = 0; s_fx && i < 4; i++) {  // an effect delay line the SPU has no room for
        const uint16_t* f = (const uint16_t*)(s_fx + i * 0x20);  // mode, length in subframes
        if (f[0] && (uint32_t)f[1] * 80 > LM_SPUMIX_FXMAX) {
            wait_done(s_head);
            if (s_state == ON) give_up("effect line too long", f[1]);
            return false;
        }
    }
    if (s_head - s_status.done >= LM_SPUMIX_RING) wait_done(s_head - LM_SPUMIX_RING + 1);
    if (s_state != ON) return false;
    const uint32_t t0 = tb32();
    LmSpuJob& j = s_jobs[s_head % LM_SPUMIX_RING];
    j.seq = 0;
    __sync_synchronize();
    j.generation = s_generation;
    j.n = (uint32_t)n;
    j.master = master;
    j.outA = ea_of(outA);
    j.outB = ea_of(outB);
    j.render[0] = j.render[1] = j.inactive[0] = j.inactive[1] = 0;
    for (uint32_t i = 0; i < s_nvoices; i++) {
        const uint8_t* v = s_voices + i * LM_SPUMIX_VOICE;
        const uint16_t* h = (const uint16_t*)v;  // enabled, done
        if (!h[0]) j.inactive[i >> 5] |= 1u << (i & 31);
        else if (!h[1]) {
            j.render[i >> 5] |= 1u << (i & 31);
            memcpy(j.voices + i * LM_SPUMIX_VOICE, v, LM_SPUMIX_VOICE);
        }
    }
    if (s_fx) memcpy(j.fx, s_fx, LM_SPUMIX_FX);
    // the game-visible side of this subframe (the output arguments are not written when dry)
    port_dspmix_render(outA, outB, n, master);
    __sync_synchronize();
    j.seq = ++s_head;
    __sync_synchronize();
    const int r = sys_spu_thread_write_snr(s_thread, 0, 1);
    s_ppuTb += tb32() - t0;
    if (r != CELL_OK) give_up("signal", r);
    if (s_head % 2000 == 0) report();
    return true;
}

void lm_spumix_wait(const void* p, uint32_t bytes) {
    if (s_state != ON) return;
    const uint32_t from = ea_of(p), to = from + bytes;
    // the newest unfinished job that writes into the range
    for (uint32_t k = s_head; (int32_t)(k - s_status.done) > 0; k--) {
        const LmSpuJob& j = s_jobs[(k - 1) % LM_SPUMIX_RING];
        const uint32_t len = j.n * 2;
        if ((j.outA < to && j.outA + len > from) || (j.outB < to && j.outB + len > from)) {
            wait_done(k);
            return;
        }
    }
}
