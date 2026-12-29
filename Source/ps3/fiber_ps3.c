// Fiber control blocks and the C side of the switch (fiber_ps3.S). PS3 port of the Win32 fiber
// calls hle_thread.cpp uses on Xbox 360 (CreateFiber/SwitchToFiber/DeleteFiber/GetCurrentFiber).
#include "lm_ps3_platform.h"
#include <stdlib.h>
#include <stddef.h>
#include <string.h>

// memalign comes with <stdlib.h> in the Cell SDK (there is no <malloc.h>); declared here too so the C file
// never falls back to an implicit int declaration.
extern void* memalign(size_t boundary, size_t size);
#include <sys/sys_time.h>
#include <sys/timer.h>

// Context byte layout shared with fiber_switch.S (CTX_* offsets there). Every context field is 64-bit and
// comes FIRST, so the offsets do not depend on the PS3's 32-bit pointers (the old layout put 4-byte
// pointers first and the asm assumed 8-byte ones: sp/lr were read from the wrong slots).
struct LmFiber {
    uint64_t sp;       // 0   CTX_SP
    uint64_t lr;       // 8   CTX_LR
    uint64_t cr;       // 16  CTX_CR
    uint64_t toc;      // 24  CTX_TOC (r2)
    uint64_t r14[18];  // 32  CTX_R14
    double f20[12];    // 176 CTX_F20
    uint8_t v20[12 * 16] __attribute__((aligned(16)));  // 272 CTX_V20
    void* stack;
    size_t stackSize;
    void (*entry)(void*);
    void* arg;
} __attribute__((aligned(16)));

// Compile-time layout check (no _Static_assert in the SDK 475 gcc).
#define LM_CHECK(name, cond) typedef char lm_check_##name[(cond) ? 1 : -1]
LM_CHECK(sp,  offsetof(struct LmFiber, sp)  == 0);
LM_CHECK(lr,  offsetof(struct LmFiber, lr)  == 8);
LM_CHECK(cr,  offsetof(struct LmFiber, cr)  == 16);
LM_CHECK(toc, offsetof(struct LmFiber, toc) == 24);
LM_CHECK(r14, offsetof(struct LmFiber, r14) == 32);
LM_CHECK(f20, offsetof(struct LmFiber, f20) == 176);
LM_CHECK(v20, offsetof(struct LmFiber, v20) == 272);

// PS3 function pointers/OPD entries are 8-byte descriptors {u32 code, u32 toc}, not code addresses.
struct LmDesc { uint32_t code; uint32_t toc; };

extern void lm_fiber_switch_asm(struct LmFiber* fromCtx, struct LmFiber* toCtx);
extern void lm_fiber_trampoline(void);

static LmFiber* s_current = 0;

const char* lm_ps3_root(void) {
    // The SELF lives in USRDIR; on CFW the game data folder next to it is writable. app_home points
    // at the same place when launched from /dev_hdd0/game, but the absolute path also works from
    // multiman-style launches copying the folder. Title id LM3600001 (9 chars, as PARAM.SFO expects).
    return "/dev_hdd0/game/LM3600001/USRDIR";
}

uint32_t lm_ms(void) { return (uint32_t)(sys_time_get_system_time() / 1000); }

void lm_sleep_ms(uint32_t ms) { sys_timer_usleep((uint64_t)ms * 1000); }

void lm_barrier(void) { __asm__ volatile("sync" ::: "memory"); }

static LmFiber* fiber_alloc(void) {
    LmFiber* f = (LmFiber*)memalign(16, sizeof(*f));  // v20..v31 are stored with stvx: 16-byte aligned
    if (f) memset(f, 0, sizeof(*f));
    return f;
}

LmFiber* lm_fiber_create(size_t stackSize, void (*entry)(void*), void* arg) {
    LmFiber* f = fiber_alloc();
    if (!f) return 0;
    void* stack = memalign(16, stackSize);
    if (!stack) { free(f); return 0; }
    f->stack = stack;
    f->stackSize = stackSize;
    f->entry = entry;
    f->arg = arg;
    // Top of the stack minus a 128-byte linkage/save area: the first callee (the trampoline's bctrl)
    // stores its lr at 16(sp), which would land just past the block with sp = top.
    uintptr_t top = ((uintptr_t)stack + stackSize) & ~(uintptr_t)15;
    uint64_t* frame = (uint64_t*)(top - 128);
    memset(frame, 0, 128);  // back chain 0 ends unwinding
    f->sp = (uint64_t)(uintptr_t)frame;
    // lm_fiber_trampoline is a C-visible symbol = its descriptor: take the code address and the TOC from it.
    const struct LmDesc* tramp = (const struct LmDesc*)(const void*)&lm_fiber_trampoline;
    f->lr = tramp->code;
    f->toc = tramp->toc;
    // r30 = arg, r31 = descriptor address of entry (a C function pointer IS the descriptor address).
    f->r14[16] = (uint64_t)(uintptr_t)arg;
    f->r14[17] = (uint64_t)(uintptr_t)entry;
    return f;  // NOTE: s_current is NOT changed: the running fiber is still the caller's
}

void lm_fiber_delete(LmFiber* f) {
    if (!f) return;
    free(f->stack);
    free(f);
}

LmFiber* lm_fiber_current_register(void) {
    LmFiber* f = fiber_alloc();
    if (f) s_current = f;
    return f;
}

LmFiber* lm_fiber_current(void) { return s_current; }

void lm_fiber_switch(LmFiber* from, LmFiber* to) {
    if (!from || !to || from == to) {
        // Switching to ourselves (boot fiber registration): still save/restore so the context is
        // captured; from == to goes through the asm and returns to the saved lr.
        if (!from || !to) return;
    }
    s_current = to;
    lm_fiber_switch_asm(from, to);
    // Resumed here when another fiber switches back to `from`.
    s_current = from;
}
