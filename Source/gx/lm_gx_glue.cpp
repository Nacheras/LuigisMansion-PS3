// LM360 glue between the recompiled game and the GX core of the Sunshine 360 port (Source/thirdparty/sms_gx).
// The game's own (translated) GX SDK writes BP/CP/XF commands through the write-gather pipe at 0xCC008000;
// mmio.cpp hands every store to lm_gx_pipe(), which feeds the core's FIFO parser. Physical addresses in the
// stream (textures, arrays, display lists, copy targets) resolve into the guest MEM1 buffer.
//
// PS3, LM_GX_THREAD=1 (or 2) in lm_env.txt: the parser and the RSX back end run on their own PPU thread (the
// PPU's second hardware thread). The game thread only copies the pipe bytes into a ring of chunks.
//   1: the game may run one frame ahead of the renderer (as the GameCube's CPU did with its GPU).
//   2: the game waits for each frame to be drawn before the next one (safer, slower).
// Without the variable everything runs on the game thread, as before.
#include <stdint.h>
#include <string.h>
#include <sms_gx/gx_pc.h>
#include <dolphin/types.h>
#if defined(LM_PS3)
#include <sys/ppu_thread.h>
#include <sys/timer.h>
#include <sys/sys_time.h>
#include "../runtime/log.h"
extern "C" char* getenv(const char* name);  // lm_env.txt (Source/ps3/lm_gx_platform_ps3.cpp)
#endif

// The core's own display-list recording (platform/gx/src/gx_api.cpp): the pipe is redirected into the list.
extern "C" void GXBeginDisplayList(void* list, u32 size);
extern "C" u32 GXEndDisplayList(void);

namespace gx {
void GXPC_SetMemBase(void* base, uint32_t size);
void memoryWritten(const void* p, size_t n);
void pipeWrite(const uint8_t* bytes, uint32_t n);  // the core's side of the pipe (gx_fifo.cpp)
void xeGameDisplayCopy();
}
extern "C" void GXPC_SetShadowPass(int on);  // Source/gxrsx
extern void (*g_wgpipeSink)(uint32_t value, int size);
extern volatile uint32_t g_lmCurFn;  // runtime/prof.cpp
extern volatile uint32_t g_lmRtFn;   // runtime/prof.cpp: what the render thread is doing

static void lm_gx_pipe(uint32_t v, int size) {
    const uint32_t fn = g_lmCurFn;
    g_lmCurFn = 4;  // [prof] 00000004: GX command parsing and vertex decoding
    if (size == 4) GXPC_Put32(v);
    else if (size == 2) GXPC_Put16((uint16_t)v);
    else GXPC_Put8((uint8_t)v);
    g_lmCurFn = fn;
}

#if defined(LM_PS3)
// ------------------------------------------------------------------ render thread
// One producer (the game's PPU thread; guest threads are fibers on it) and one consumer (the render thread).
// s_head counts published chunks, s_tail consumed ones; chunk i lives in s_ring[i % kChunks].
namespace {
const uint32_t kChunks = 256, kBytes = 4096, kCtls = 64;
enum { CTL_INVALIDATE = 1, CTL_SHADOW = 2 };
struct Ctl { uint32_t at, type; void* p; uint32_t n; };
struct Chunk {
    uint32_t len, nctl;
    Ctl ctl[kCtls];
    uint8_t data[kBytes + 4];
};
Chunk s_ring[kChunks] __attribute__((aligned(128)));
volatile uint32_t s_head = 0, s_tail = 0;
Chunk* s_cur = &s_ring[0];  // the chunk the producer is filling (slot s_head)
uint32_t s_len = 0;
int s_mode = 0;             // 0: no thread, 1: one frame ahead, 2: wait every frame
uint32_t s_frameFence = 0;
// statistics (microseconds)
volatile uint32_t s_busyUs = 0;
uint32_t s_waitUs = 0, s_drains = 0, s_frames = 0;
uint64_t s_statStart = 0;

void waitFor(uint32_t fence) {  // until the consumer has finished chunk fence - 1
    if (int32_t(s_tail - fence) >= 0) { __sync_synchronize(); return; }
    const uint64_t t0 = sys_time_get_system_time();
    const uint32_t fn = g_lmCurFn;
    g_lmCurFn = 2;  // [prof] "render wait": the game thread waits for the render thread
    int spins = 0;
    while (int32_t(s_tail - fence) < 0) {
        if (++spins > 100) sys_timer_usleep(50);
    }
    g_lmCurFn = fn;
    __sync_synchronize();
    s_waitUs += uint32_t(sys_time_get_system_time() - t0);
}

void publish() {
    if (!s_len && !s_cur->nctl) return;
    s_cur->len = s_len;
    __sync_synchronize();
    s_head = s_head + 1;
    waitFor(s_head - (kChunks - 1));  // a free slot for the next chunk
    s_cur = &s_ring[s_head % kChunks];
    s_cur->nctl = 0;
    s_len = 0;
}

void drain() {
    publish();
    s_drains++;
    waitFor(s_head);
}

void control(uint32_t type, void* p, uint32_t n) {
    if (s_cur->nctl == kCtls) publish();
    Ctl& c = s_cur->ctl[s_cur->nctl++];
    c.at = s_len;
    c.type = type;
    c.p = p;
    c.n = n;
}

void lm_gx_pipe_queued(uint32_t v, int size) {
    if (s_len + 4 > kBytes) publish();
    uint8_t* d = s_cur->data + s_len;
    if (size == 4) memcpy(d, &v, 4);
    else if (size == 2) { const uint16_t h = (uint16_t)v; memcpy(d, &h, 2); }
    else *d = (uint8_t)v;
    s_len += size == 4 ? 4 : size == 2 ? 2 : 1;
}

void renderThread(uint64_t) {
    int idle = 0;
    for (;;) {
        if (s_tail == s_head) {
            g_lmRtFn = 1;  // [prof] waiting for the game
            if (++idle > 200) sys_timer_usleep(60);
            continue;
        }
        idle = 0;
        __sync_synchronize();
        g_lmRtFn = 4;  // [prof] reading GX commands
        const uint64_t t0 = sys_time_get_system_time();
        Chunk& ch = s_ring[s_tail % kChunks];
        uint32_t done = 0;
        for (uint32_t i = 0; i < ch.nctl; i++) {
            const Ctl& c = ch.ctl[i];
            if (c.at > done) { gx::pipeWrite(ch.data + done, c.at - done); done = c.at; }
            if (c.type == CTL_INVALIDATE) {
                g_lmRtFn = 13;  // [prof] cache flushes
                GXPC_InvalidateRange(c.p, c.n);
                g_lmRtFn = 4;
            }
            else if (c.type == CTL_SHADOW) GXPC_SetShadowPass((int)c.n);
        }
        if (ch.len > done) gx::pipeWrite(ch.data + done, ch.len - done);
        s_busyUs += uint32_t(sys_time_get_system_time() - t0);
        __sync_synchronize();
        s_tail = s_tail + 1;
    }
}

// ------------------------------------------------------------------ display lists with the thread
// Recording needs nothing from the core: the pipe bytes go to the list buffer, here on the game thread.
uint8_t* s_dlBegin = 0;
uint8_t* s_dlAt = 0;
uint32_t s_dlSize = 0;

void lm_gx_pipe_list(uint32_t v, int size) {
    if (size == 4) { memcpy(s_dlAt, &v, 4); s_dlAt += 4; }
    else if (size == 2) { const uint16_t h = (uint16_t)v; memcpy(s_dlAt, &h, 2); s_dlAt += 2; }
    else *s_dlAt++ = (uint8_t)v;
}

void frameEnd() {
    if (s_mode == 2) drain();
    else {
        publish();
        waitFor(s_frameFence);  // the previous frame is drawn
        s_frameFence = s_head;
    }
    if (++s_frames >= 60) {
        const uint64_t now = sys_time_get_system_time();
        static uint32_t lastBusy = 0;
        const uint32_t busy = s_busyUs;
        if (s_statStart)
            lm_log("[gxt] per frame: %.1f ms total, render thread busy %.1f ms, game thread waited %.1f ms, %.1f waits for the GX",
                   (now - s_statStart) * 0.001f / s_frames, (busy - lastBusy) * 0.001f / s_frames,
                   s_waitUs * 0.001f / s_frames, float(s_drains) / s_frames);
        lastBusy = busy;
        s_statStart = now;
        s_frames = s_waitUs = s_drains = 0;
    }
}

void startThread() {
    const char* e = getenv("LM_GX_THREAD");
    if (!e || (e[0] != '1' && e[0] != '2')) return;
    s_cur->nctl = 0;
    s_mode = e[0] - '0';
    __sync_synchronize();
    sys_ppu_thread_t tid = 0;
    if (sys_ppu_thread_create(&tid, renderThread, 0, 1001, 1024 * 1024, 0, "lm_gx") != 0) {
        s_mode = 0;
        lm_log("[gxt] could not create the render thread: drawing on the game thread");
        return;
    }
    g_wgpipeSink = lm_gx_pipe_queued;
    lm_log("[gxt] render thread on (LM_GX_THREAD=%d)", s_mode);
}
}  // namespace
#endif

// PS3: n 32-bit words to the pipe at once (the native matrix uploads, hle/hle_perf.cpp).
void lm_gx_pipe_words(const uint32_t* w, uint32_t n) {
#if defined(LM_PS3)
    if (g_wgpipeSink == lm_gx_pipe_queued) {
        if (s_len + n * 4 > kBytes) publish();
        memcpy(s_cur->data + s_len, w, n * 4);
        s_len += n * 4;
        return;
    }
#endif
    for (uint32_t i = 0; i < n; i++) g_wgpipeSink(w[i], 4);
}

extern "C++" bool lm_gx_init(void* mem, uint32_t memSize) {
    gx::GXPC_SetMemBase(mem, memSize);
    if (!GXPC_InitAuto(1.0f)) return false;
    g_wgpipeSink = lm_gx_pipe;
#if defined(LM_PS3)
    startThread();
#endif
    return true;
}

uint32_t lm_gx_frame_count() { return GXPC_FrameCount(); }

// The game's GXBeginDisplayList/GXEndDisplayList (HLE, Source/hle/hle_gx.cpp) record through the core: on the
// GameCube the CPU FIFO is pointed at the list buffer, so the write-gather pipe bytes land in memory instead of
// being drawn. Feeding them to the parser drew the lists at build time and left the buffers empty
// ("unknown FIFO opcode" when the list was called).
void lm_gx_begin_dl(void* list, uint32_t size) {
#if defined(LM_PS3)
    if (s_mode) {
        s_dlBegin = s_dlAt = static_cast<uint8_t*>(list);
        s_dlSize = size;
        g_wgpipeSink = lm_gx_pipe_list;
        return;
    }
#endif
    GXBeginDisplayList(list, size);
}
uint32_t lm_gx_end_dl() {
#if defined(LM_PS3)
    if (s_mode) {
        g_wgpipeSink = lm_gx_pipe_queued;
        if (s_dlAt > s_dlBegin) gx::memoryWritten(s_dlBegin, size_t(s_dlAt - s_dlBegin));
        uint32_t n = uint32_t(s_dlAt - s_dlBegin);
        while (n & 31) s_dlBegin[n++] = 0;  // pad with NOPs to 32 bytes, as the core does
        if (n > s_dlSize) lm_log("[gxt] display list overflow (%u > %u)", n, s_dlSize);
        return n;
    }
#endif
    return GXEndDisplayList();
}

// GXDrawDone: the game wants every command so far executed.
void lm_gx_draw_done() {
#if defined(LM_PS3)
    if (s_mode) drain();
#endif
}

// The shadow-map pass flag (hle_widescreen.cpp), in order with the commands.
void lm_gx_shadow_pass(int on) {
#if defined(LM_PS3)
    if (s_mode) { control(CTL_SHADOW, 0, (uint32_t)on); return; }
#endif
    GXPC_SetShadowPass(on);
}

// Cache hooks: the game's DCFlushRange/DCStoreRange/DCInvalidateRange and host writes into guest memory (disc
// reads, ARAM transfers) tell the core, which caches display lists and decoded textures by address.
// Every range goes to the core, whatever its size, as the Sunshine port's os_core.cpp does: the display-list
// cache and the texture cache trust these write stamps for several frames. Dropping ranges under 256 bytes (a
// workaround from before LM-10's real cause was found) left J3D's patched lists and CPU-written vertex arrays
// stale in the list cache: wrong colours and geometry on screen (KNOWN_ISSUES LM-16).
// Cost (console log 0.2.1: the game thread went from ~60 to ~80 ms a frame in the foyer): J3D flushes thousands of
// small ranges a frame. Those under 256 bytes now only stamp the write clock, here on the game thread (atomic page
// stamps, gx_fifo.cpp's memoryWritten: the list and texture caches see them), without a queue entry each; larger
// ones still go through the queue, in order with the commands, and also drop EFB-copy textures they overlap.
void lm_gx_invalidate(void* p, uint32_t n) {
    if (!p || !n) return;
    if (n < 256) { gx::memoryWritten(p, n); return; }
#if defined(LM_PS3)
    if (s_mode) {
        gx::memoryWritten(p, n);
        control(CTL_INVALIDATE, p, n);
        return;
    }
#endif
    GXPC_InvalidateRange(p, n);
}
void lm_gx_written(void* p, uint32_t n) { if (p && n) GXPC_MemoryWritten(p, n); }

// After the game's GXCopyDisp: the frame boundary of the render thread.
void lm_gx_display_copy() {
#if defined(LM_PS3)
    if (s_mode) frameEnd();
#endif
    gx::xeGameDisplayCopy();
}
