// The vertex batch and draws of the RSX back end: primitive accumulation (the contract of
// gx_internal.h, as in xe_gx_render.cpp), the XF transform on the PPU (position/normal matrices,
// GX lighting, texgen, projection — the CPU mirror of xe_gx_hlsl.cpp's vertex shader), pipeline
// state (applyState, mirroring xe_gx_render.cpp), the uber-shader const upload, EFB copies and
// the FIFO entry points executeCopy/peekColor/peekZ.
#include "rsx_gx.h"
#include "lm_tev.h"
#include "lm_xf.h"
#include "../runtime/log.h"
#include "gx_internal.h"
#include "sms_gx/gx_pc.h"
#include <cell/gcm.h>
#include <map>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

namespace gx { namespace rsx { void blitEfbShadowZ(int x, int y, int w, int h); } }  // rsx_gx_render.cpp

using namespace cell::Gcm;
extern "C" char* getenv(const char* name);

extern volatile uint32_t g_lmRtFn;  // runtime/prof.cpp
namespace {
struct RtMark {  // [prof] what the render thread is doing
    uint32_t old;
    explicit RtMark(uint32_t v) : old(g_lmRtFn) { g_lmRtFn = v; }
    ~RtMark() { g_lmRtFn = old; }
};
}
volatile int g_lmDumpRequest = 0;  // set by hle_card_pad.cpp (R3): dump the next frame's draws

namespace gx {

namespace rsx {
bool g_xfVpDirty = true;  // another vertex program was set since gpuXfBind loaded one
namespace {

enum { kMaxBatchVerts = 60000, kChunkVerts = 65536, kChunkIdx = 262144, kChunks = 4 };
enum { kOutFloats = 44 };  // pos4 + clr0/1 (4+4) + tex0..7 (8*4)

std::vector<uint8_t> s_bdata;     // packed batch vertices
std::vector<uint16_t> s_bidx;     // batch indices
uint32_t s_bcount = 0;
uint32_t s_bfmt = 0, s_bstride = 0;
// Merging of small draws (see mergeCommit): the batch's first s_done vertices are already transformed, in s_baked.
uint32_t s_done = 0;
std::vector<float> s_baked;
uint32_t s_mergeDraws = 0, s_mergeBatches = 0, s_mergeVerts = 0, s_mergeEnd[512];
PrimClass s_bclass = PRIM_TRIS;

// Transformed-vertex ring in main memory: one chunk per in-flight draw batch.
struct Chunk {
    float* verts;      // kChunkVerts * kOutFloats
    uint16_t* idx;     // kChunkIdx
    uint32_t vertsOff, idxOff;  // GCM offsets (main)
};
// The transformed vertices and indices of every draw are carved out of two byte rings in RSX-visible main memory. The
// GPU is only waited for when a ring wraps (it may still read the oldest data); before, every draw took a whole 11 MB
// chunk and the GPU was drained every fourth draw, which serialised the CPU and the GPU.
enum { kVRingBytes = 20 * 1024 * 1024, kIRingBytes = 4 * 1024 * 1024 };
uint8_t* s_vRing = 0;
uint32_t s_vRingOff = 0;
size_t s_vRingPos = 0;
uint8_t* s_iRing = 0;
uint32_t s_iRingOff = 0;
size_t s_iRingPos = 0;
uint32_t s_ringWraps = 0;
bool s_chunksInit = false;

// LM_RSX_STATS=1: time per frame section, in timebase ticks (79.8 MHz on the PS3), logged every 120 display copies.
static inline uint64_t tbNow() { uint64_t v; __asm__ volatile("mftb %0" : "=r"(v)); return v; }
uint64_t s_tFlush = 0, s_tBind = 0, s_tXform = 0, s_tCopyTex = 0, s_tPresent = 0, s_tFinish = 0;
uint32_t s_nFlush = 0, s_nVerts = 0, s_nCopyTex = 0;
uint64_t s_tApply = 0, s_tXfs = 0, s_tBuild = 0, s_tUpload = 0, s_tIdx = 0, s_tSubmit = 0, s_tMergeBake = 0, s_tMergeSetup = 0, s_tMergeArena = 0;
// LM_RSX_STATS=1: which TEV set-ups the game uses most (by vertices), to decide which ones deserve a cheaper shader.
struct TevCfg {
    uint32_t count, verts, zmode, cmode;
    int stages, nind;
    uint32_t ce[8], ae[8], ord[8];
};
std::map<uint64_t, TevCfg> s_tevStats;
uint32_t s_zLogLeft = 0;          // draws still to log after the first depth copy (the cinematic)
uint8_t* s_copySurf = 0;         // EFB-copy readback surface (main, ow x oh RGBA rows)
uint32_t s_copySurfPitch = 0;
uint32_t s_copySurfOff = 0;

// Display-list arena: the vertices of a cached display list are stored once in RSX-visible memory and drawn from
// there on every later call, instead of being copied into the batch and again into the vertex ring each frame. A batch
// that uses it is a list of segments, in draw order: ranges of the streamed indices, and arena runs.
struct Seg {
    bool arena;
    uint32_t vbase, idxOff;  // arena run: GCM offsets of its vertices and 16-bit indices
    uint32_t first, count;   // indices (first: into s_bidx, streamed only)
    uint32_t nverts;         // arena run
};
std::vector<Seg> s_segs;
uint32_t s_arenaVerts = 0, s_arenaIdx = 0;  // in the current batch
enum { kArenaBytes = 16 * 1024 * 1024 };
uint8_t* s_arena = 0;
uint32_t s_arenaOff = 0, s_arenaUsed = 0, s_arenaGen = 1, s_arenaWraps = 0, s_arenaDrawn = 0;

bool batchEmpty() { return s_bcount == 0 && s_bidx.empty() && s_segs.empty(); }
// k indices were appended to s_bidx at `at`.
void streamed(size_t at, uint32_t k) {
    if (s_segs.empty()) return;
    if (!s_segs.back().arena) { s_segs.back().count += k; return; }
    const Seg s = {false, 0, 0, uint32_t(at), k, 0};
    s_segs.push_back(s);
}
void resetBatch() {
    s_segs.clear();
    s_arenaVerts = s_arenaIdx = 0;
    s_bdata.clear();
    s_bidx.clear();
    s_bcount = 0;
    s_done = 0;
    s_baked.clear();
}

float xff(uint32_t r) {
    float f;
    memcpy(&f, &g.xfReg[r], 4);
    return f;
}
float xfF(uint32_t w) {
    float f;
    memcpy(&f, &g.xfMem[w], 4);
    return f;
}
float sext11(uint32_t v) { return float(int32_t(v << 21) >> 21); }

// XF matrix rows — posMat at xfMem[idx*4] words, nrmMat at 0x400+idx*3, postMat at 0x500+pt*4.
// xfMem holds float bits in u32 words (big-endian target: the bits read back as the float).
inline void mat3x4(const uint32_t* mw, const float* v3, float w, float* o) {
    const float* m = reinterpret_cast<const float*>(mw);
    o[0] = m[0] * v3[0] + m[1] * v3[1] + m[2] * v3[2] + m[3] * w;
    o[1] = m[4] * v3[0] + m[5] * v3[1] + m[6] * v3[2] + m[7] * w;
    o[2] = m[8] * v3[0] + m[9] * v3[1] + m[10] * v3[2] + m[11] * w;
}
inline float dot3(const float* a, const float* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline float len3(const float* a) { return sqrtf(dot3(a, a)); }

// One GX light's rows in xfMem (light l at 0x600 + l*16 words: colour word3..., A, K, pos, dir). Decoded once per
// draw (lightCacheReset in loadXfState) instead of once per vertex and channel.
struct LightC {
    bool valid;
    float col[4], pos[3], dir[3], a[3], k[3], npos[3];  // npos: pos normalised (0 if pos is zero)
};
LightC s_lc[8];
inline void lightCacheReset() {
    for (int i = 0; i < 8; i++) s_lc[i].valid = false;
}
inline const LightC& lightGet(int l) {
    LightC& c = s_lc[l];
    if (!c.valid) {
        const uint32_t* w = &g.xfMem[0x600 + l * 16];
        c.col[0] = float((w[3] >> 24) & 255) / 255.0f;
        c.col[1] = float((w[3] >> 16) & 255) / 255.0f;
        c.col[2] = float((w[3] >> 8) & 255) / 255.0f;
        c.col[3] = float(w[3] & 255) / 255.0f;
        const float* f = reinterpret_cast<const float*>(&g.xfMem[0x600 + l * 16 + 4]);  // rows 1..4 = A, K, pos, dir
        for (int i = 0; i < 3; i++) {
            c.a[i] = f[i];
            c.k[i] = f[3 + i];
            c.pos[i] = f[6 + i];
            c.dir[i] = f[9 + i];
        }
        const float len = sqrtf(c.pos[0] * c.pos[0] + c.pos[1] * c.pos[1] + c.pos[2] * c.pos[2]);
        if (len > 0.0f) {
            const float inv = 1.0f / len;
            c.npos[0] = c.pos[0] * inv;
            c.npos[1] = c.pos[1] * inv;
            c.npos[2] = c.pos[2] * inv;
        } else {
            c.npos[0] = c.npos[1] = c.npos[2] = 0.0f;
        }
        c.valid = true;
    }
    return c;
}

// The CPU mirror of xe_gx_hlsl.cpp's emitLight: adds light l's contribution to lsum (rgb and a).
inline void emitLightCpu(uint32_t ctrl, int l, const float* N, const float* vpos, float* lsumRgb, float* lsumA) {
    const uint32_t diff = (ctrl >> 7) & 3;
    const bool attn = ((ctrl >> 9) & 1) != 0, spot = ((ctrl >> 10) & 1) != 0;
    const LightC& lc = lightGet(l);
    float L[3], dfn;
    float att = 1.0f;
    if (!attn) {
        L[0] = lc.pos[0] - vpos[0];
        L[1] = lc.pos[1] - vpos[1];
        L[2] = lc.pos[2] - vpos[2];
        const float d2 = dot3(L, L);
        if (d2 > 0.0f) {
            const float inv = 1.0f / sqrtf(d2);
            L[0] *= inv;
            L[1] *= inv;
            L[2] *= inv;
        }
        const float nl = dot3(N, L);
        dfn = diff == 0 ? 1.0f : diff == 1 ? nl : (nl > 0.0f ? nl : 0.0f);
    } else if (spot) {
        L[0] = lc.pos[0] - vpos[0];
        L[1] = lc.pos[1] - vpos[1];
        L[2] = lc.pos[2] - vpos[2];
        const float d2 = dot3(L, L);
        const float d = sqrtf(d2);
        if (d > 0.0f) {
            const float inv = 1.0f / d;
            L[0] *= inv;
            L[1] *= inv;
            L[2] *= inv;
        }
        float cs = dot3(L, lc.dir);
        if (cs < 0.0f) cs = 0.0f;
        const float atNum = lc.a[0] + lc.a[1] * cs + lc.a[2] * cs * cs;
        float den = lc.k[0] + lc.k[1] * d + lc.k[2] * d2;
        if (den < 1e-30f) den = 1e-30f;
        att = (atNum > 0.0f ? atNum : 0.0f) / den;
        const float nl = dot3(N, L);
        dfn = diff == 0 ? 1.0f : diff == 1 ? nl : (nl > 0.0f ? nl : 0.0f);
    } else {
        // Specular (GXInitSpecularDir): pos is the far-away direction to the light, dir the half angle.
        L[0] = lc.npos[0];
        L[1] = lc.npos[1];
        L[2] = lc.npos[2];
        const float nl = dot3(N, L);
        float t = 0.0f;
        if (nl > 0.0f) {
            t = dot3(N, lc.dir);
            if (t < 0.0f) t = 0.0f;
        }
        const float atNum = lc.a[0] + lc.a[1] * t + lc.a[2] * t * t;
        float den = lc.k[0] + lc.k[1] * t + lc.k[2] * t * t;
        if (den < 1e-30f) den = 1e-30f;
        att = (atNum > 0.0f ? atNum : 0.0f) / den;
        dfn = diff == 0 ? 1.0f : diff == 1 ? nl : (nl > 0.0f ? nl : 0.0f);
    }
    const float f = att * dfn;
    lsumRgb[0] += f * lc.col[0];
    lsumRgb[1] += f * lc.col[1];
    lsumRgb[2] += f * lc.col[2];
    *lsumA += f * lc.col[3];
}

inline void lightsAdd(uint32_t ctrl, const float* N, const float* vpos, float* addRgb, float* addA) {
    const uint32_t mask = ((ctrl >> 2) & 15) | ((ctrl >> 11) & 15) << 4;
    for (int l = 0; l < 8; l++)
        if (mask & (1u << l)) emitLightCpu(ctrl, l, N, vpos, addRgb, addA);
}

inline float sat01(float v) { return v > 1.0f ? 1.0f : v > 0.0f ? v : 0.0f; }

// Full lit colour for channel c (mirror of genVS's per-channel block). The colour part uses the rgb sum of the lights,
// the alpha part the alpha sum; when both controls select the same lights the sums are computed once.
inline void litChannel(int c, uint32_t cc, uint32_t ac, uint32_t numChans, const float* vertClr4, const float* N,
                       const float* vpos, const float* amb0, const float* amb1, const float* mat0,
                       const float* mat1, float* out4) {
    if (uint32_t(c) >= numChans) {
        out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
        return;
    }
    const bool litC = (cc & 2) != 0, litA = (ac & 2) != 0;
    float addC[3] = {0.0f, 0.0f, 0.0f}, addCA = 0.0f, addAA = 0.0f;
    if (litC) lightsAdd(cc, N, vpos, addC, &addCA);
    if (litA) {
        if (litC && ((cc ^ ac) & 0x7FBCu) == 0) addAA = addCA;
        else {
            float tmp[3] = {0.0f, 0.0f, 0.0f};
            lightsAdd(ac, N, vpos, tmp, &addAA);
        }
    }
    {   // colour part
        const float* mat = (cc & 1) ? vertClr4 : (c ? mat1 : mat0);
        if (litC) {
            const float* amb = (cc & 64) ? vertClr4 : (c ? amb1 : amb0);
            out4[0] = mat[0] * sat01(amb[0] + addC[0]);
            out4[1] = mat[1] * sat01(amb[1] + addC[1]);
            out4[2] = mat[2] * sat01(amb[2] + addC[2]);
        } else {
            out4[0] = mat[0];
            out4[1] = mat[1];
            out4[2] = mat[2];
        }
    }
    {   // alpha part
        const float* mat = (ac & 1) ? vertClr4 : (c ? mat1 : mat0);
        if (litA) {
            const float* amb = (ac & 64) ? vertClr4 : (c ? amb1 : amb0);
            out4[3] = mat[3] * sat01(amb[3] + addAA);
        } else {
            out4[3] = mat[3];
        }
    }
}

// ------------------------------------------------------------------ pipeline state (applyState)
static const uint32_t kCmpGcm[8] = {CELL_GCM_NEVER, CELL_GCM_LESS, CELL_GCM_EQUAL, CELL_GCM_LEQUAL,
                                    CELL_GCM_GREATER, CELL_GCM_NOTEQUAL, CELL_GCM_GEQUAL, CELL_GCM_ALWAYS};
static const uint16_t kSrcF[8] = {CELL_GCM_ZERO, CELL_GCM_ONE, CELL_GCM_DST_COLOR, CELL_GCM_ONE_MINUS_DST_COLOR,
                                  CELL_GCM_SRC_ALPHA, CELL_GCM_ONE_MINUS_SRC_ALPHA, CELL_GCM_DST_ALPHA,
                                  CELL_GCM_ONE_MINUS_DST_ALPHA};
static const uint16_t kDstF[8] = {CELL_GCM_ZERO, CELL_GCM_ONE, CELL_GCM_SRC_COLOR, CELL_GCM_ONE_MINUS_SRC_COLOR,
                                  CELL_GCM_SRC_ALPHA, CELL_GCM_ONE_MINUS_SRC_ALPHA, CELL_GCM_DST_ALPHA,
                                  CELL_GCM_ONE_MINUS_DST_ALPHA};

// Returns v if it is a plausible finite value, else the fallback. For a "scale" the magnitude must be in
// [lo,hi] (neg: value expected negative); for an offset (lo=0) the value must be within [lo,hi].
static float sanef(float v, float fallback, float lo, float hi, bool neg) {
    if (!(v == v)) return fallback;  // NaN
    if (lo > 0.0f) {
        const float a = neg ? -v : v;
        if (a < lo || a > hi) return fallback;
    } else if (v < lo || v > hi) {
        return fallback;
    }
    return v;
}

// LM_RSX_ZMODE (lm_env.txt): 0 = remap GX clip z [-1,0] to RSX [-0.998,0.998] (default), 1 = raw, 2 = z forced to 0.
static int lmZMode() {
    static int m = -1;
    if (m < 0) { const char* e = getenv("LM_RSX_ZMODE"); m = e ? atoi(e) : 0; }
    return m;
}

static uint32_t g_cullHist[4], g_zHist[32];

// Widescreen: a smaller viewport placed on the screen (E. Gadd's portrait in the Game Boy Horror during his call, the
// GBH map screen) has to move and narrow with the 2D around it (squeeze2D), or it shows beside its frame. The XF
// viewport's x scale/offset say where it is. Left alone: full-width viewports (handled by the projection / squeeze2D),
// viewports at the EFB's corner and ones taller than wide (render-to-texture passes, copied from that rectangle: the
// door knob reflection, a 140x200 view at 250,140; the on-screen views are all landscape) and the shadow map. LM_WS_PARTIAL=0 (lm_env.txt) turns it off.
static bool partialViewport() {
    static int s_on = -1;
    if (s_on < 0) { const char* e = getenv("LM_WS_PARTIAL"); s_on = (e && !atoi(e)) ? 0 : 1; }
    if (!s_on || g_widescreen <= 1.0f || g_shadowPass) return false;
    const float hw = fabsf(xff(XFR_VIEWPORT)), hh = fabsf(xff(XFR_VIEWPORT + 1));
    if (!(hw >= 8.0f && hw < 319.0f) || hh > hw) return false;
    const float left = xff(XFR_VIEWPORT + 3) - 342.0f - hw, top = xff(XFR_VIEWPORT + 4) - 342.0f - hh;
    return left > 1.0f || top > 1.0f;
}
static float squeezeX(float x) { return float(EFB_W / 2) + (x - float(EFB_W / 2)) / g_widescreen; }

static bool applyState() {
    const uint32_t tl = g.bp[BP_SCISSOR_TL], br = g.bp[BP_SCISSOR_BR];
    const int top = int(tl & 0x7FF) - 342, left = int((tl >> 12) & 0x7FF) - 342;
    const int bottom = int(br & 0x7FF) - 342, right = int((br >> 12) & 0x7FF) - 342;
    int sx0 = left < 0 ? 0 : left, sy0 = top < 0 ? 0 : top;
    int sx1 = right + 1 > EFB_W ? EFB_W : right + 1, sy1 = bottom + 1 > EFB_H ? EFB_H : bottom + 1;
    g_dbgLastTL = tl; g_dbgLastBR = br; g_dbgLastGen = g.bp[BP_GENMODE];
    {   // log the first distinct scissor register pairs the draws see (decoded)
        static uint32_t seenTL[24], seenBR[24];
        static int nSeen = 0;
        bool seen = false;
        for (int i = 0; i < nSeen; i++) if (seenTL[i] == tl && seenBR[i] == br) { seen = true; break; }
        if (!seen && nSeen < 24) {
            seenTL[nSeen] = tl; seenBR[nSeen] = br; nSeen++;
            lm_log("[rsx] scissor regs TL %08X BR %08X -> left %d top %d right %d bottom %d", tl, br, left, top, right, bottom);
        }
    }
    if (sy1 > sy0 && sx1 <= sx0) {
        // Bring-up workaround: a scissor whose WIDTH is degenerate while the height is sane (seen: BR x field 0x154 =
        // right -2 on every draw) would drop every batch; use the full width instead and count it.
        g_dbgDropScissor++;
        sx0 = 0;
        sx1 = EFB_W;
    } else if (sx1 <= sx0 || sy1 <= sy0) { g_dbgDropScissor++; return false; }
    const bool partial = partialViewport();
    if (partial) {  // the scissor follows the viewport
        sx0 = int(squeezeX(float(sx0)) + 0.5f);
        sx1 = int(squeezeX(float(sx1)) + 0.5f);
    }
    cellGcmSetScissor(uint16_t(sx0), uint16_t(sy0), uint16_t(sx1 - sx0), uint16_t(sy1 - sy0));

    uint32_t cull = (g.bp[BP_GENMODE] >> 14) & 3;
    static int s_cullDbg = -1;  // LM_RSX_CULL=1 no culling, 2 swap front/back
    if (s_cullDbg < 0) { const char* e = getenv("LM_RSX_CULL"); s_cullDbg = e ? atoi(e) : 0; }
    static int s_zDbg = -1;     // LM_RSX_NOZ=1 depth test off
    if (s_zDbg < 0) { const char* e = getenv("LM_RSX_NOZ"); s_zDbg = (e && atoi(e)) ? 1 : 0; }
    g_cullHist[cull]++;
    if (s_cullDbg == 1 && cull != 3) cull = 0;
    else if (s_cullDbg == 2 && (cull == 1 || cull == 2)) cull = 3 - cull;
    if (s_bclass == PRIM_TRIS && cull == 3) { g_dbgDropCull++; return false; }
    cellGcmSetFrontFace(CELL_GCM_CW);  // GX front faces are clockwise on screen
    if (s_bclass != PRIM_TRIS || cull == 0) {
        cellGcmSetCullFaceEnable(CELL_GCM_FALSE);
    } else {
        cellGcmSetCullFaceEnable(CELL_GCM_TRUE);
        cellGcmSetCullFace(cull == 1 ? CELL_GCM_BACK : CELL_GCM_FRONT);
    }

    uint32_t z = g.bp[BP_ZMODE];
    if (s_zDbg) z &= ~1u;
    g_zHist[z & 0x1F]++;
    cellGcmSetDepthTestEnable((z & 1) ? CELL_GCM_TRUE : CELL_GCM_FALSE);
    cellGcmSetDepthFunc(kCmpGcm[(z >> 1) & 7]);
    cellGcmSetDepthMask((z & 1) && ((z >> 4) & 1) ? CELL_GCM_TRUE : CELL_GCM_FALSE);

    const uint32_t pix = g.bp[BP_PE_CONTROL] & 7;
    const bool hasAlpha = pix == 1;
    const uint32_t cm = g.bp[BP_CMODE0], cm1 = g.bp[BP_CMODE1];
    const bool colorUpd = (cm >> 3) & 1, alphaUpd = ((cm >> 4) & 1) != 0 && hasAlpha;
    const bool dstAlpha = ((cm1 >> 8) & 1) != 0;
    uint32_t mask = 0;
    if (colorUpd) mask |= CELL_GCM_COLOR_MASK_R | CELL_GCM_COLOR_MASK_G | CELL_GCM_COLOR_MASK_B;
    if (alphaUpd || (dstAlpha && hasAlpha)) mask |= CELL_GCM_COLOR_MASK_A;
    cellGcmSetColorMask(mask);
    cellGcmSetColorMaskMrt(0);

    uint16_t aSrc = CELL_GCM_ONE, aDst = CELL_GCM_ZERO;
    bool blend = false;
    uint16_t sF = CELL_GCM_ONE, dF = CELL_GCM_ZERO;
    uint16_t eqC = CELL_GCM_FUNC_ADD, eqA = CELL_GCM_FUNC_ADD;
    if (dstAlpha) {
        const uint32_t a = cm1 & 0xFF;
        cellGcmSetBlendColor(a << 24, 0);
        aSrc = CELL_GCM_CONSTANT_ALPHA;
    }
    if (cm & 1) {
        blend = true;
        if ((cm >> 11) & 1) {  // subtract: destination minus source, factors ignored (both one)
            eqC = CELL_GCM_FUNC_REVERSE_SUBTRACT;
            sF = dF = CELL_GCM_ONE;
            if (!dstAlpha) {
                eqA = CELL_GCM_FUNC_REVERSE_SUBTRACT;
                aSrc = aDst = CELL_GCM_ONE;
            }
        } else {
            sF = kSrcF[(cm >> 8) & 7];
            dF = kDstF[(cm >> 5) & 7];
            if (!dstAlpha) {
                aSrc = sF;
                aDst = dF;
            }
        }
    } else if (dstAlpha) {
        blend = true;
    }
    if (!(cm & 1) && ((cm >> 1) & 1)) {  // logic ops: drawn as copies, logged once (as xe)
        static uint32_t seen = 0;
        const uint32_t lop = (cm >> 12) & 15;
        if (!(seen & (1u << lop))) {
            seen |= 1u << lop;
            lm_log("[rsx] logic op %u drawn as a copy (frame %u)", lop, g_displayFrames);
        }
    }
    cellGcmSetBlendEnable(blend ? CELL_GCM_TRUE : CELL_GCM_FALSE);
    if (blend) {
        cellGcmSetBlendEquation(eqC, eqA);
        cellGcmSetBlendFunc(sF, dF, aSrc, aDst);
    }

    const uint32_t lp = g.bp[BP_LPSIZE];
    float pt = float((lp >> 8) & 0xFF) / 6.0f;
    if (pt < 1.0f) pt = 1.0f;
    cellGcmSetPointSize(pt);
    uint32_t lw = lp & 0xFF;
    lw = (lw + 3) / 6;
    if (lw < 1) lw = 1;
    cellGcmSetLineWidth(lw);

    // Viewport from the XF regs (window = offset + scale * NDC, as derived from xe's VS mapping).
    float scale[4], offset[4];
    // Bring-up workaround: the game's viewport arrives as NaN / +-2e28 (bad float args reaching the
    // GX regs, same family as the broken scissor width). A bad value makes the RSX clip everything,
    // so fall back to the full 640x480 viewport per component.
    scale[0] = sanef(xff(XFR_VIEWPORT), 320.0f, 8.0f, 2048.0f, false);
    scale[1] = sanef(xff(XFR_VIEWPORT + 1), -240.0f, 8.0f, 2048.0f, true);
    scale[2] = xff(XFR_VIEWPORT + 2) / 16777215.0f;
    if (!(scale[2] == scale[2]) || scale[2] > 1.0e6f || scale[2] < -1.0e6f) scale[2] = 1.0f;
    scale[3] = 0.0f;
    offset[0] = sanef(xff(XFR_VIEWPORT + 3) - 342.0f, 320.0f, 0.0f, 4096.0f, false);
    offset[1] = sanef(xff(XFR_VIEWPORT + 4) - 342.0f, 240.0f, 0.0f, 4096.0f, false);
    offset[2] = xff(XFR_VIEWPORT + 5) / 16777215.0f;
    if (!(offset[2] == offset[2]) || offset[2] > 1.0e6f || offset[2] < -1.0e6f) offset[2] = 1.0f;
    if (lmZMode() == 0) {
        // GX depth = A + B * ndcZ (ndcZ in [-1,0]); transformVertex sends zr = 1.996 * ndcZ + 0.998 to the RSX, whose
        // viewport computes offset + scale * zr. Solve for the same depth: scale = B / 1.996, offset = A - 0.998 * scale.
        // (Using B and A directly mapped half of the depth range above 1.0, which the RSX clips: every 3D draw with
        // ndcZ above -0.5 vanished; 2D draws, near the front, survived.)
        const float B = scale[2], A = offset[2];
        scale[2] = B / 1.996f;
        offset[2] = A - 0.998f * scale[2];
    }
    offset[3] = 0.0f;
    {
        static int s_vpLog = 0;
        if (s_vpLog < 6 && (scale[0] != xff(XFR_VIEWPORT) || offset[1] != xff(XFR_VIEWPORT + 4) - 342.0f)) {
            s_vpLog++;
            lm_log("[rsx] viewport regs bad (%.1f %.1f / %.1f %.1f): using scale %.1f %.1f offset %.1f %.1f",
                   (double)xff(XFR_VIEWPORT), (double)xff(XFR_VIEWPORT + 1), (double)xff(XFR_VIEWPORT + 3),
                   (double)xff(XFR_VIEWPORT + 4), (double)scale[0], (double)scale[1], (double)offset[0],
                   (double)offset[1]);
        }
    }
    if (partial) {
        static bool s_told = false;
        if (!s_told) {
            s_told = true;
            lm_log("[ws] partial viewport moved with the 2D: centre %.0f half width %.0f", (double)offset[0], (double)scale[0]);
        }
        offset[0] = squeezeX(offset[0]);
        scale[0] /= g_widescreen;
    }
    cellGcmSetViewport(0, 0, EFB_W, EFB_H, 0.0f, 1.0f, scale, offset);
    return true;
}

// Z texture REPLACE with a uniform depth (xe's zTextureDepth): the depth every pixel gets, -1 = none.
static float zTextureDepth() {
    const uint32_t zt = g.bp[BP_ZTEX2], op = (zt >> 2) & 3, fmt = zt & 3;
    if (op == 0) return -1.0f;
    const uint32_t last = (g.bp[BP_GENMODE] >> 10) & 15;
    const uint32_t ord = (g.bp[BP_TREF + (last >> 1)] >> ((last & 1) * 12)) & 0x3FF;
    const int map = int(ord & 7);
    const uint32_t img0 = g.bp[bpTexReg(BP_TX_IMAGE0, map)];
    const uint32_t w = (img0 & 0x3FF) + 1, h = ((img0 >> 10) & 0x3FF) + 1;
    const uint8_t* p = g.texImage[map];
    if (op == 2 && fmt == 2 && ((ord >> 6) & 1) && p && (w & 3) == 0 && (h & 3) == 0 && w * h <= 64 * 64) {
        const uint32_t blocks = (w / 4) * (h / 4);
        const uint32_t v = uint32_t(p[1]) << 16 | uint32_t(p[32]) << 8 | p[33];
        bool same = true;
        for (uint32_t b = 0; b < blocks && same; b++) {
            const uint8_t* q = p + b * 64;
            for (int i = 0; i < 16 && same; i++)
                same = (uint32_t(q[2 * i + 1]) << 16 | uint32_t(q[32 + 2 * i]) << 8 | q[33 + 2 * i]) == v;
        }
        if (same) {
            const uint32_t z = (v + (g.bp[BP_ZTEX_BIAS] & 0xFFFFFF)) & 0xFFFFFF;
            return float(z) / 16777215.0f;
        }
    }
    static bool warned = false;
    if (!warned) {
        warned = true;
        lm_log("[rsx] Z texture op %u format %u not supported (drawn with its own depth)", op, fmt);
    }
    return -1.0f;
}

// ------------------------------------------------------------------ uber-shader consts
static float konstComp(int sel4, int comp) {  // konst[sel4] component (0 R,1 G,2 B,3 A), 255-space
    const uint32_t ra = g.kreg[2 * sel4], bg = g.kreg[2 * sel4 + 1];
    switch (comp) {
    case 0: return float(ra & 0xFF);
    case 1: return float((bg >> 12) & 0xFF);
    case 2: return float(bg & 0xFF);
    default: return float((ra >> 12) & 0xFF);
    }
}
static const int kKonst8[8] = {255, 223, 191, 159, 127, 95, 63, 31};
// xe's konstExpr evaluated on the CPU: rgb floats (255-space) and a.
static void konstEval(uint32_t sel, bool alpha, float* out3) {
    if (sel < 8) {
        const float v = float(kKonst8[sel]);
        out3[0] = out3[1] = out3[2] = v;  // alpha callers use out3[0]
        return;
    }
    if (!alpha && sel >= 12 && sel < 16) {
        const int k = int(sel) - 12;
        out3[0] = konstComp(k, 0);
        out3[1] = konstComp(k, 1);
        out3[2] = konstComp(k, 2);
        return;
    }
    if (sel >= 16) {
        const int comp = int((sel - 16) >> 2);
        const float v = konstComp(int(sel & 3), comp);
        out3[0] = out3[1] = out3[2] = v;
        return;
    }
    out3[0] = out3[1] = out3[2] = alpha ? 255.0f : 255.0f;
}

static float fogFl(uint32_t r) {
    uint32_t bits = ((r >> 19) & 1) << 31 | ((r >> 11) & 0xFF) << 23 | (r & 0x7FF) << 12;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// Build the packed const block for the current draw into prog->constBase.
// nstUsed: the game's real stage count; a program with more stages (5 and 7 have no variant of their own: the next
// one up runs) gets pass-through stages (result = previous result) after them.
static void buildFpConsts(FpProg& prog, const float texW[8], const float texH[8], const RsxTex* stageTex[8], int nstUsed) {
    const int stages = prog.numStages;
    float* pc = prog.constBase;
    const int konstAt = 14;
    const int cmAt = konstAt + stages;
    const int amAt = cmAt + stages * 16;
    const int tcAt = amAt + stages * 8;
    const int chanAt = tcAt + stages * 2;
    const int swAt = chanAt + stages * 2;
    const int s0At = swAt + stages;
    const int s1At = s0At + stages;
    const int cmpAt = s1At + stages;
    const int destAt = cmpAt + stages;
    const int uvsAt = destAt + stages * 2;
    const int wrpAt = uvsAt + stages;
    const int indAt = wrpAt + stages;

    // tevreg[4] (same conversion as xe's PC_TEVREG upload).
    for (int i = 0; i < 4; i++) {
        const uint32_t ra = g.bp[BP_TEV_REG + 2 * i], bg = g.bp[BP_TEV_REG + 2 * i + 1];
        float* o = pc + i * 4;
        o[0] = sext11(ra & 0x7FF);
        o[1] = sext11((bg >> 12) & 0x7FF);
        o[2] = sext11(bg & 0x7FF);
        o[3] = sext11((ra >> 12) & 0x7FF);
    }
    // fog + alpharef + compare masks.
    {
        const uint32_t f0 = g.bp[BP_FOG0], f1 = g.bp[BP_FOG1], f2 = g.bp[BP_FOG2], f3 = g.bp[BP_FOG3];
        const int bs = int(f2 & 31);
        float* o = pc + 4 * 4;
        o[0] = ldexpf(fogFl(f0), bs);
        o[1] = ldexpf(float(f1 & 0xFFFFFF) / 8388638.0f, bs - 1);
        o[2] = fogFl(f3);
        o[3] = float((f3 >> 20) & 1);
        const uint32_t fc = g.bp[BP_FOG_COLOR];
        o = pc + 5 * 4;
        o[0] = float((fc >> 16) & 255) / 255.0f;
        o[1] = float((fc >> 8) & 255) / 255.0f;
        o[2] = float(fc & 255) / 255.0f;
        o[3] = 1.0f;
        static int s_noFog = -1;  // LM_RSX_NOFOG=1: fog off (to tell a hazy picture caused by fog from other causes)
        if (s_noFog < 0) { const char* e = getenv("LM_RSX_NOFOG"); s_noFog = (e && atoi(e)) ? 1 : 0; }
        const uint32_t fogType = s_noFog ? 0u : ((f3 >> 21) & 7);
        float* fs = pc + 6 * 4;
        memset(fs, 0, 32);
        fs[fogType] = 1.0f;
        const uint32_t ac = g.bp[BP_ALPHACOMPARE];
        float* ar = pc + 8 * 4;
        ar[0] = float(ac & 0xFF);
        ar[1] = float((ac >> 8) & 0xFF);
        ar[2] = ar[3] = 0.0f;
        // Compare funcs (xe ops table: 0 never, 1 <, 2 ==, 3 <=, 4 >, 5 !=, 6 >=, 7 always):
        // mask order in the shader is (lt, eq, le, gt, ne, ge). NEVER = no masks, ALWAYS = gt
        // against ref-1 (d > 0 always).
        const uint32_t c0 = (ac >> 16) & 7, c1 = (ac >> 19) & 7, aop = (ac >> 22) & 3;
        float* acmp = pc + 9 * 4;
        memset(acmp, 0, 16 * 4);
        const int funcSlot[8] = {-1, 0, 1, 2, 3, 4, 5, -2};  // -> (lt,eq,le,gt,ne,ge) index, -1 never, -2 always
        const int f0s = funcSlot[c0], f1s = funcSlot[c1];
        if (f0s == -2) {
            ar[0] = -1000.0f;
            if (f0s == -2) acmp[3] = 1.0f;
        } else if (f0s >= 0) {
            acmp[f0s] = 1.0f;
        }
        if (f1s == -2) {
            ar[1] = -1000.0f;
            acmp[11] = 1.0f;  // gt mask of compare 1 (masks at 8..13: lt,eq,le,gt,ne,ge)
        } else if (f1s >= 0) {
            acmp[8 + f1s] = 1.0f;
        }
        float* ao = pc + 13 * 4;
        ao[0] = ao[1] = ao[2] = ao[3] = 0.0f;
        // xe: op 0 AND, 1 OR, 2 XOR(!=), 3 EQ(==); shader computes and/or/xor/eq in x/y/z/w.
        ao[aop] = 1.0f;
    }

    const uint32_t gen = g.bp[BP_GENMODE];
    const uint32_t nstReal = ((gen >> 10) & 15) + 1;
    (void)nstReal;
    for (int st = 0; st < stages; st++) {
        const bool padStage = st >= nstUsed;
        // Pass-through: colour (0 - 0) * 0 + CPREV, alpha likewise with APREV, clamped, dest = previous, no texture.
        const uint32_t ce = padStage ? 0x8FFF0u : (g.bp[BP_TEV_COLOR_ENV + 2 * st] & 0xFFFFFF);
        const uint32_t ae = padStage ? 0x8FF80u : (g.bp[BP_TEV_COLOR_ENV + 2 * st + 1] & 0xFFFFFF);
        const uint32_t ord = padStage ? 0u : ((g.bp[BP_TREF + (st >> 1)] >> ((st & 1) * 12)) & 0x3FF);
        const uint32_t ks = padStage ? 0u : g.bp[BP_TEV_KSEL + (st >> 1)];
        const uint32_t ksel = (st & 1) ? ((ks >> 14) & 0x3FF) : ((ks >> 4) & 0x3FF);
        const uint32_t map = ord & 7, coord = (ord >> 3) & 7, en = (ord >> 6) & 1, chan = (ord >> 7) & 7;
        // Swaps per xe buildKey: swap[t] from BP_TEV_KSEL rows 2t/2t+1 low nibbles.
        const uint32_t swapRas = (g.bp[BP_TEV_KSEL + 2 * (ae & 3)] & 15) | ((g.bp[BP_TEV_KSEL + 2 * (ae & 3) + 1] & 15) << 4);
        const uint32_t swapTex = (g.bp[BP_TEV_KSEL + 2 * ((ae >> 2) & 3)] & 15) | ((g.bp[BP_TEV_KSEL + 2 * ((ae >> 2) & 3) + 1] & 15) << 4);

        // konst (255-space): colour konst from ksel low 5 bits, alpha from high 5.
        {
            float kc[3], ka[3];
            konstEval(ksel & 31, false, kc);
            konstEval((ksel >> 5) & 31, true, ka);
            float* o = pc + (konstAt + st) * 4;
            o[0] = kc[0];
            o[1] = kc[1];
            o[2] = kc[2];
            o[3] = ka[0];
        }
        // Colour input masks (slots A,B,C,D = bits 12,8,4,0 of ce).
        static const int cslotBits[4] = {12, 8, 4, 0};
        for (int slot = 0; slot < 4; slot++) {
            const uint32_t sel = (ce >> cslotBits[slot]) & 15;
            float* o = pc + (cmAt + st * 16 + slot * 4) * 4;
            memset(o, 0, 64);
            o[sel] = 1.0f;
        }
        // Alpha input masks (slots A,B,C,D = bits 13,10,7,4 of ae).
        static const int aslotBits[4] = {13, 10, 7, 4};
        for (int slot = 0; slot < 4; slot++) {
            const uint32_t sel = (ae >> aslotBits[slot]) & 7;
            float* o = pc + (amAt + st * 8 + slot * 2) * 4;
            memset(o, 0, 32);
            o[sel] = 1.0f;
        }
        // Texcoord + channel one-hots.
        {
            float* o = pc + (tcAt + st * 2) * 4;
            memset(o, 0, 32);
            o[coord] = 1.0f;
            float* ch = pc + (chanAt + st * 2) * 4;
            memset(ch, 0, 32);
            if (chan < 8) ch[chan] = 1.0f;
        }
        // Swizzle packs + tex enable.
        {
            float* o = pc + (swAt + st) * 4;
            const uint32_t rs = swapRas, ts = swapTex;
            o[0] = float(rs & 0xFF);  // swz() in lm_fp.cg unpacks i0 + 4*i1 + 16*i2 + 64*i3
            o[1] = float(ts & 0xFF);
            o[2] = en ? 1.0f : 0.0f;
            o[3] = 0.0f;
        }
        // Ops.
        const uint32_t biasC = (ce >> 16) & 3, biasA = (ae >> 16) & 3;
        const uint32_t scaleC = (ce >> 20) & 3, scaleA = (ae >> 20) & 3;
        {
            float* o = pc + (s0At + st) * 4;
            o[0] = float(biasC);
            o[1] = float((ce >> 18) & 1);
            o[2] = float((ce >> 19) & 1);
            o[3] = scaleC == 1 ? 2.0f : scaleC == 2 ? 4.0f : scaleC == 3 ? 0.5f : 1.0f;
            float* oa = pc + (s1At + st) * 4;
            oa[0] = float(biasA);
            oa[1] = float((ae >> 18) & 1);
            oa[2] = float((ae >> 19) & 1);
            oa[3] = scaleA == 1 ? 2.0f : scaleA == 2 ? 4.0f : scaleA == 3 ? 0.5f : 1.0f;
            float* oc = pc + (cmpAt + st) * 4;
            oc[0] = float((scaleC << 1) | ((ce >> 18) & 1));
            oc[1] = float((scaleA << 1) | ((ae >> 18) & 1));
            oc[2] = scaleC == 3 && biasC != 3 ? 1.0f : 0.0f;
            oc[3] = scaleA == 3 && biasA != 3 ? 1.0f : 0.0f;
        }
        // Destinations.
        {
            float* o = pc + (destAt + st * 2) * 4;
            memset(o, 0, 16);
            o[(ce >> 22) & 3] = 1.0f;
            float* oa = pc + (destAt + st * 2 + 1) * 4;
            memset(oa, 0, 16);
            oa[(ae >> 22) & 3] = 1.0f;
        }
        // UV scale into the pow2 canvas + wrap modes of this stage's map.
        {
            float* o = pc + (uvsAt + st) * 4;
            const RsxTex* t = stageTex[st];
            o[0] = t && t->pow2w ? float(t->w) / float(t->pow2w) : 1.0f;
            o[1] = t && t->pow2h ? float(t->h) / float(t->pow2h) : 1.0f;
            o[2] = o[3] = 0.0f;
            const SamplerState ss = rsxSamplerState(int(map));
            float* ow = pc + (wrpAt + st) * 4;
            ow[0] = ss.wrapS == 1 || ss.wrapS == 3 ? 1.0f : ss.wrapS == 2 ? 2.0f : 0.0f;
            ow[1] = ss.wrapT == 1 || ss.wrapT == 3 ? 1.0f : ss.wrapT == 2 ? 2.0f : 0.0f;
            ow[2] = ow[3] = 0.0f;
        }
        (void)texW;
        (void)texH;
    }
    if (prog.withInd) {
        const uint32_t gen = g.bp[BP_GENMODE];
        const uint32_t numInd = (gen >> 16) & 7;
        const uint32_t iref = numInd ? g.bp[BP_RAS1_IREF] & 0xFFFFFF : 0;
        static const int fmtMod[4] = {256, 32, 16, 8};
        static const int wrapSize[8] = {0, 256, 128, 64, 32, 16, 0, 0};
        for (int st = 0; st < stages; st++) {
            const uint32_t ind = numInd && st < nstUsed ? (g.bp[BP_IND_CMD + st] & 0x1FFFFF) : 0;
            float* o0 = pc + (indAt + st * 6 + 0) * 4;
            float* o1 = pc + (indAt + st * 6 + 1) * 4;
            float* o2 = pc + (indAt + st * 6 + 2) * 4;
            float* otc = pc + (indAt + st * 6 + 3) * 4;
            float* otsz = pc + (indAt + st * 6 + 4) * 4;
            float* ob = pc + (indAt + st * 6 + 5) * 4;
            memset(o0, 0, 16);
            memset(o1, 0, 16);
            memset(o2, 0, 16);
            memset(otc, 0, 16);
            memset(otsz, 0, 16);
            memset(ob, 0, 16);
            if (!ind) continue;
            const uint32_t bt = ind & 3, ifmt = (ind >> 2) & 3, bias = (ind >> 4) & 7, bs = (ind >> 7) & 3,
                           mid = (ind >> 9) & 15, sw = (ind >> 13) & 7, tw = (ind >> 16) & 7, fb = (ind >> 20) & 1;
            const int bv = ifmt == 0 ? -128 : 1;
            o0[0] = float(fmtMod[ifmt]);
            o0[1] = (bias & 1) ? float(bv) : 0.0f;
            o0[2] = (bias & 2) ? float(bv) : 0.0f;
            o0[3] = (bias & 4) ? float(bv) : 0.0f;
            o1[0] = bs == 0 ? -1.0f : float(bs - 1);
            o1[1] = float(mid);
            o1[3] = 1.0f;
            o2[0] = sw == 6 ? -1.0f : float(wrapSize[sw]);
            o2[1] = tw == 6 ? -1.0f : float(wrapSize[tw]);
            o2[2] = float(fb);
            if (bt < 4) ob[bt] = 1.0f;
            // Indirect sample texcoord scale: 1/(1<<ss) per axis, times the ind texture's pow2 uv
            // scale (its bind is in stageTex of the ind scenarios via the ind map below).
            const uint32_t indMap = (iref >> (6 * (bt < numInd ? bt : 0))) & 7;
            const uint32_t ss0 = g.bp[BP_RAS1_SS0 + (bt < 2 ? 0 : 1)];  // xe: pair by ind index parity
            const uint32_t ssPair = (g.bp[BP_RAS1_SS0 + (bt < 2 ? 0 : 1)] >> ((bt & 1) * 8)) & 0xFF;
            (void)ss0;
            const RsxTex* indTex = stageTex[0];  // placeholder replaced by caller via indTexOf below
            (void)indTex;
            const float invx = 1.0f / float(1 << (ssPair & 15));
            const float invy = 1.0f / float(1 << ((ssPair >> 4) & 15));
            otc[0] = invx;
            otc[1] = invy;
            (void)indMap;
        }
        // indmtx[6] (xe's G_IND conversion).
        float* io = pc + (indAt + stages * 6) * 4;
        memset(io, 0, 6 * 16);
        for (int m = 0; m < 3; m++) {
            const uint32_t r0 = g.bp[BP_IND_MTX + 3 * m], r1 = g.bp[BP_IND_MTX + 3 * m + 1],
                           r2 = g.bp[BP_IND_MTX + 3 * m + 2];
            const int sc = int(((r0 >> 22) & 3) | ((r1 >> 22) & 3) << 2 | ((r2 >> 22) & 3) << 4) - 17;
            float* row0 = io + (2 * m) * 4;
            float* row1 = row0 + 4;
            row0[0] = sext11(r0 & 0x7FF) / 1024.0f;
            row1[0] = sext11((r0 >> 11) & 0x7FF) / 1024.0f;
            row0[1] = sext11(r1 & 0x7FF) / 1024.0f;
            row1[1] = sext11((r1 >> 11) & 0x7FF) / 1024.0f;
            row0[2] = sext11(r2 & 0x7FF) / 1024.0f;
            row1[2] = sext11((r2 >> 11) & 0x7FF) / 1024.0f;
            row0[3] = float(sc);
            row1[3] = 0.0f;
        }
    }
}

// ------------------------------------------------------------------ transform
struct XfState {
    uint32_t numTexGens, numChans, dualTex;
    uint32_t texgen[8], postF[8];
    float proj[7];
    bool ortho;
    float vp[6];
    float amb0[4], amb1[4], mat0[4], mat1[4];
    uint32_t chanCtrl[4];
    uint8_t defMtx[9];
    float coordScale[8];
};

// chans false (LM360 PS3, merged draws that light nothing): the ambient and material colours are left at zero.
static void loadXfState(XfState& x, const float texW[8], const float texH[8], bool chans = true) {
    memset(&x, 0, sizeof(x));
    lightCacheReset();
    x.numTexGens = g.xfReg[XFR_NUMTEXGENS] & 15;
    if (x.numTexGens > 8) x.numTexGens = 8;
    x.numChans = g.xfReg[XFR_NUMCHANS] & 3;
    x.dualTex = g.xfReg[XFR_DUALTEX] & 1;
    for (uint32_t i = 0; i < x.numTexGens; i++) {
        x.texgen[i] = g.xfReg[XFR_TEXGEN + i];
        if (x.dualTex) x.postF[i] = g.xfReg[XFR_POSTTEX + i] & 0x13F;
    }
    for (int i = 0; i < 7; i++) x.proj[i] = xff(XFR_PROJ + i);
    x.ortho = (g.xfReg[XFR_PROJ + 6] & 1) != 0;
    for (int i = 0; i < 6; i++) x.vp[i] = xff(XFR_VIEWPORT + i);
    // Widescreen Hor+: the 3D picture of the whole screen is squeezed into the EFB, which the present stretches to 16:9.
    // 2D (orthographic) draws are left as they are, and so are smaller viewports and the shadow map.
    if (g_widescreen > 1.0f && !x.ortho && !g_shadowPass && fabsf(x.vp[0]) >= 319.0f) {
        x.proj[0] /= g_widescreen;
        x.proj[1] /= g_widescreen;
    }
    x.chanCtrl[0] = g.xfReg[XFR_COLOR0CTRL] & 0x7FFF;
    x.chanCtrl[1] = g.xfReg[XFR_COLOR0CTRL + 1] & 0x7FFF;
    x.chanCtrl[2] = g.xfReg[XFR_ALPHA0CTRL] & 0x7FFF;
    x.chanCtrl[3] = g.xfReg[XFR_ALPHA0CTRL + 1] & 0x7FFF;
    const float* rows[4] = {0, 0, 0, 0};
    (void)rows;
    const uint32_t chanRegs[4] = {g.xfReg[XFR_AMB0], g.xfReg[XFR_AMB0 + 1], g.xfReg[XFR_MAT0],
                                  g.xfReg[XFR_MAT0 + 1]};
    float* dests[4] = {x.amb0, x.amb1, x.mat0, x.mat1};
    for (int i = 0; i < (chans ? 4 : 0); i++) {
        const uint32_t v = chanRegs[i];
        dests[i][0] = float((v >> 24) & 255) / 255.0f;
        dests[i][1] = float((v >> 16) & 255) / 255.0f;
        dests[i][2] = float((v >> 8) & 255) / 255.0f;
        dests[i][3] = float(v & 255) / 255.0f;
    }
    const uint32_t matA = g.xfReg[XFR_MATIDX_A], matB = g.xfReg[XFR_MATIDX_B];
    const uint32_t def[9] = {matA & 63, (matA >> 6) & 63, (matA >> 12) & 63, (matA >> 18) & 63,
                             (matA >> 24) & 63, matB & 63, (matB >> 6) & 63, (matB >> 12) & 63,
                             (matB >> 18) & 63};
    for (int i = 0; i < 9; i++) x.defMtx[i] = uint8_t(def[i]);
    // Manual texcoord scaling (xe's TEXSCALE rule, applied here: texcoords arrive scaled).
    for (int c = 0; c < 8; c++) x.coordScale[c] = 1.0f;
    const uint32_t nst = ((g.bp[BP_GENMODE] >> 10) & 15) + 1;
    for (uint32_t st = 0; st < nst; st++) {
        const uint32_t ord = (g.bp[BP_TREF + (st >> 1)] >> ((st & 1) * 12)) & 0x3FF;
        const uint32_t map = ord & 7, coord = (ord >> 3) & 7;
        if (g.tcManual[coord] && texW[map] > 0) {
            x.coordScale[coord] = float((g.bp[BP_SU_SSIZE + 2 * coord] & 0xFFFF) + 1) / texW[map];
            // y scale differs; xe packs xy separately — the transform applies xy from both regs:
            // store the y ratio in a second pass below via coordScaleY.
        }
    }
    // (coordScaleY folded into the transform via a second array computed there from the same rule.)
}

static float coordScaleYc[8];
static void computeCoordScales(const float texW[8], const float texH[8]) {
    for (int c = 0; c < 8; c++) coordScaleYc[c] = 1.0f;
    const uint32_t nst = ((g.bp[BP_GENMODE] >> 10) & 15) + 1;
    for (uint32_t st = 0; st < nst; st++) {
        const uint32_t ord = (g.bp[BP_TREF + (st >> 1)] >> ((st & 1) * 12)) & 0x3FF;
        const uint32_t map = ord & 7, coord = (ord >> 3) & 7;
        if (g.tcManual[coord] && texH[map] > 0)
            coordScaleYc[coord] = float((g.bp[BP_SU_SSIZE + 2 * coord + 1] & 0xFFFF) + 1) / texH[map];
    }
}

// Transform one packed batch vertex into the RSX layout (44 floats at `o`).
// needLit false (merged small draws only): nothing reads the lit colours, so neither they nor the normal are computed.
static void transformVertex(const XfState& x, const uint8_t* src, float* o, bool needLit) {
    HostVertex hv;
    unpackVertex(s_bfmt, src, x.defMtx, hv);
    const int pm = hv.mtx[0] & 63;
    float vpos[3];
    mat3x4(&g.xfMem[pm * 4], hv.pos, 1.0f, vpos);
    // Normal (normal matrix rows at 0x400 + pm*3 words).
    float N[3];
    if (needLit) {
        const float* nm = reinterpret_cast<const float*>(&g.xfMem[0x400 + pm * 3]);
        N[0] = nm[0] * hv.nrm[0] + nm[1] * hv.nrm[1] + nm[2] * hv.nrm[2];
        N[1] = nm[3] * hv.nrm[0] + nm[4] * hv.nrm[1] + nm[5] * hv.nrm[2];
        N[2] = nm[6] * hv.nrm[0] + nm[7] * hv.nrm[1] + nm[8] * hv.nrm[2];
        const float len = len3(N);
        if (len3(N) > 0.0f) {
            N[0] /= len;
            N[1] /= len;
            N[2] /= len;
        } else {
            N[0] = 0.0f;
            N[1] = 0.0f;
            N[2] = 1.0f;
        }
    }
    // Lit colours.
    float vc0[4] = {hv.clr[0][0] / 255.0f, hv.clr[0][1] / 255.0f, hv.clr[0][2] / 255.0f, hv.clr[0][3] / 255.0f};
    float vc1[4] = {hv.clr[1][0] / 255.0f, hv.clr[1][1] / 255.0f, hv.clr[1][2] / 255.0f, hv.clr[1][3] / 255.0f};
    float col0[4], col1[4];
    if (needLit) {
        litChannel(0, x.chanCtrl[0], x.chanCtrl[2], x.numChans, vc0, N, vpos, x.amb0, x.amb1, x.mat0, x.mat1, col0);
        litChannel(1, x.chanCtrl[1], x.chanCtrl[3], x.numChans, vc1, N, vpos, x.amb0, x.amb1, x.mat0, x.mat1, col1);
    } else {
        memcpy(col0, vc0, sizeof(col0));
        memcpy(col1, vc1, sizeof(col1));
    }
    // Texgen.
    float tcs[8][3];
    static const int miIdx[8] = {1, 2, 3, 4, 5, 6, 7, 8};  // hv.mtx[] index of texcoord i's matrix byte
    for (int i = 0; i < 8; i++) {
        if (uint32_t(i) >= x.numTexGens) {
            tcs[i][0] = hv.tex[i][0];
            tcs[i][1] = hv.tex[i][1];
            tcs[i][2] = 1.0f;
            continue;
        }
        const uint32_t tg = x.texgen[i];
        const uint32_t proj = (tg >> 1) & 1, form = (tg >> 2) & 1, type = (tg >> 4) & 7, row = (tg >> 7) & 31;
        const uint32_t embSrc = (tg >> 12) & 7;
        float sv[4];
        if (row == 0) {
            sv[0] = hv.pos[0]; sv[1] = hv.pos[1]; sv[2] = hv.pos[2]; sv[3] = 1.0f;
        } else if (row == 1) {
            sv[0] = hv.nrm[0]; sv[1] = hv.nrm[1]; sv[2] = hv.nrm[2]; sv[3] = 1.0f;
        } else if (row == 2) {
            sv[0] = vc0[0]; sv[1] = vc0[1]; sv[2] = vc0[2]; sv[3] = vc0[3];
        } else if (row == 3) {
            sv[0] = hv.bin[0]; sv[1] = hv.bin[1]; sv[2] = hv.bin[2]; sv[3] = 1.0f;
        } else if (row == 4) {
            sv[0] = hv.tan[0]; sv[1] = hv.tan[1]; sv[2] = hv.tan[2]; sv[3] = 1.0f;
        } else {
            sv[0] = hv.tex[(row - 5) & 7][0];
            sv[1] = hv.tex[(row - 5) & 7][1];
            sv[2] = 1.0f;
            sv[3] = 1.0f;
        }
        if (form == 0 && row < 5) {
            sv[2] = 1.0f;
            sv[3] = 1.0f;
        }
        float t[3];
        if (type == 0) {
            const int tm = hv.mtx[miIdx[i]] & 63;
            const float* m = reinterpret_cast<const float*>(&g.xfMem[tm * 4]);
            t[0] = m[0] * sv[0] + m[1] * sv[1] + m[2] * sv[2] + m[3] * sv[3];
            t[1] = m[4] * sv[0] + m[5] * sv[1] + m[6] * sv[2] + m[7] * sv[3];
            t[2] = proj ? (m[8] * sv[0] + m[9] * sv[1] + m[10] * sv[2] + m[11] * sv[3]) : 1.0f;
            if (x.dualTex) {
                const uint32_t pt = x.postF[i] & 63;
                const bool norm = ((x.postF[i] >> 8) & 1) != 0;
                if (norm) {
                    const float len = len3(t);
                    if (len > 0.0f) {
                        t[0] /= len;
                        t[1] /= len;
                        t[2] /= len;
                    }
                }
                const uint32_t* pm2 = &g.xfMem[0x500 + pt * 4];
                float pv[4] = {t[0], t[1], t[2], 1.0f};
                float t2[3];
                mat3x4(pm2, pv, 1.0f, t2);
                t[0] = t2[0];
                t[1] = t2[1];
                t[2] = t2[2];
            }
        } else if (type == 1) {
            const int s2 = (embSrc < uint32_t(i)) ? int(embSrc) : 0;
            t[0] = tcs[s2][0];
            t[1] = tcs[s2][1];
            t[2] = tcs[s2][2];
        } else {
            const float* cc = type == 3 ? col1 : col0;
            t[0] = cc[0];
            t[1] = cc[1];
            t[2] = 1.0f;
        }
        tcs[i][0] = t[0];
        tcs[i][1] = t[1];
        tcs[i][2] = t[2];
    }
    // Projection (xe's VS formulas) into clip space; RSX does the viewport mapping.
    float clip[4];
    if (x.ortho) {
        // xe's ortho branch: clip = (p0.x*vx + p0.y, p0.z*vy + p0.w, p1.x*vz + p1.y, 1), with
        // u_proj[0] = proj[0..3] and u_proj[1].xy = proj[4..5] as float4 rows.
        clip[0] = x.proj[0] * vpos[0] + x.proj[1];
        clip[1] = x.proj[2] * vpos[1] + x.proj[3];
        clip[2] = x.proj[4] * vpos[2] + x.proj[5];
        clip[3] = 1.0f;
    } else {
        clip[0] = x.proj[0] * vpos[0] + x.proj[1] * vpos[2];
        clip[1] = x.proj[2] * vpos[1] + x.proj[3] * vpos[2];
        clip[2] = x.proj[4] * vpos[2] + x.proj[5];
        clip[3] = -vpos[2];
    }
    const float ndcZ = clip[3] != 0.0f ? clip[2] / clip[3] : 0.0f;
    const float zw01 = (x.vp[5] + x.vp[2] * ndcZ) / 16777215.0f;
    // GX clip z/w lies in [-1, 0]; 2D draws (ortho, z = near) sit EXACTLY on -1 = the RSX near plane (clip volume
    // -w..w), where rounding decides whether the quad survives. Remap [-1, 0] to [-0.998, 0.998] (inset) before the
    // pass-through vertex shader. LM_RSX_ZMODE=1 restores the raw value, 2 forces z = 0 (bring-up switches).
    static int s_zmode = -1;
    if (s_zmode < 0) { const char* e = getenv("LM_RSX_ZMODE"); s_zmode = e ? atoi(e) : 0; if (s_zmode) lm_log("[rsx] LM_RSX_ZMODE=%d", s_zmode); }
    float zOut = clip[2];
    if (s_zmode == 0) zOut = (2.0f * (0.001f + 0.998f * (ndcZ + 1.0f)) - 1.0f) * clip[3];
    else if (s_zmode == 2) zOut = 0.0f;
    o[0] = clip[0];
    o[1] = clip[1];
    o[2] = zOut;
    o[3] = clip[3];
    o[4] = col0[0];
    o[5] = col0[1];
    o[6] = col0[2];
    o[7] = col0[3];
    o[8] = col1[0];
    o[9] = col1[1];
    o[10] = col1[2];
    o[11] = col1[3];
    for (int i = 0; i < 8; i++) {
        float* t = o + 12 + i * 4;
        t[0] = tcs[i][0] * x.coordScale[i];
        t[1] = tcs[i][1] * coordScaleYc[i];
        t[2] = tcs[i][2];
        t[3] = 0.0f;
    }
    o[12 + 3] = zw01;    // tc0.w: depth 0..1 (xe's o.pos.z)
    o[16 + 3] = clip[3]; // tc1.w: clip w (xe's fz = tc0.w / tc1.w)
}

// LM360 PS3: the same as transformVertex(x, src, o, false) for a run of merged vertices, without its per-vertex
// overhead (expanding every attribute into a HostVertex, the format lookup, eight integer-to-float divisions).
// Set-ups it does not cover return false and go through transformVertex. LM_MERGE_FAST=0 turns it off.
struct MergeGen {
    int off;              // byte offset of the source in the vertex, -1: the attribute is absent
    int n;                // 3: position, normal, binormal, tangent; 2: a texcoord
    float dz;             // z of an absent source (the normal's default is 0,0,1)
    bool z1, proj, norm;
    const float* post;    // post matrix, 0: no dual transform
};

static float s_unorm[256];

static bool transformMergedRun(const XfState& x, const uint8_t* src, uint32_t count, float* o, float alpha) {
    static int s_on = -1, s_zmode = 0;
    if (s_on < 0) {
        const char* e = getenv("LM_MERGE_FAST");
        s_on = (e && !atoi(e)) ? 0 : 1;
        e = getenv("LM_RSX_ZMODE");
        s_zmode = e ? atoi(e) : 0;
        for (int i = 0; i < 256; i++) s_unorm[i] = i / 255.0f;
    }
    if (!s_on) return false;
    const VtxFmtLayout& l = vtxFmtLayout(s_bfmt);
    const uint32_t fmt = s_bfmt;
    const int ngen = int(x.numTexGens);
    MergeGen gen[8];
    for (int i = 0; i < ngen; i++) {
        const uint32_t tg = x.texgen[i];
        const uint32_t form = (tg >> 2) & 1, type = (tg >> 4) & 7, row = (tg >> 7) & 31;
        if (type != 0 || row == 2) return false;  // from a colour or from another texcoord
        MergeGen& m = gen[i];
        m.n = 3;
        m.dz = 0.0f;
        if (row == 0) m.off = 0;
        else if (row == 1) { m.off = (fmt & VF_NRM) ? l.nrm : -1; m.dz = 1.0f; }
        else if (row == 3) m.off = (fmt & VF_NBT) ? l.nrm + 12 : -1;
        else if (row == 4) m.off = (fmt & VF_NBT) ? l.nrm + 24 : -1;
        else {
            const uint32_t t = (row - 5) & 7;
            m.off = (fmt & (VF_TEX0 << t)) ? l.tex[t] : -1;
            m.n = 2;
        }
        m.z1 = form == 0 && row < 5;
        m.proj = ((tg >> 1) & 1) != 0;
        m.norm = false;
        m.post = 0;
        if (x.dualTex) {
            m.norm = ((x.postF[i] >> 8) & 1) != 0;
            m.post = reinterpret_cast<const float*>(&g.xfMem[0x500 + (x.postF[i] & 63) * 4]);
        }
    }
    int texOff[8];
    for (int i = 0; i < 8; i++) texOff[i] = (fmt & (VF_TEX0 << i)) ? l.tex[i] : -1;
    const int clr0 = (fmt & VF_CLR0) ? l.clr[0] : -1, clr1 = (fmt & (VF_CLR0 << 1)) ? l.clr[1] : -1;
    const bool hasMtx = (fmt & VF_MTX) != 0;
    const uint32_t stride = s_bstride;
    for (uint32_t v = 0; v < count; v++, src += stride, o += kOutFloats) {
        const uint8_t* mi = hasMtx ? src + l.mtx : x.defMtx;  // position, then texcoord 0..7
        float pos[3];
        memcpy(pos, src, 12);
        float vpos[3];
        mat3x4(&g.xfMem[(mi[0] & 63) * 4], pos, 1.0f, vpos);
        if (x.ortho) {
            o[0] = x.proj[0] * vpos[0] + x.proj[1];
            o[1] = x.proj[2] * vpos[1] + x.proj[3];
        } else {
            o[0] = x.proj[0] * vpos[0] + x.proj[1] * vpos[2];
            o[1] = x.proj[2] * vpos[1] + x.proj[3] * vpos[2];
        }
        const float cz = x.proj[4] * vpos[2] + x.proj[5];
        const float cw = x.ortho ? 1.0f : -vpos[2];
        const float ndcZ = cw != 0.0f ? cz / cw : 0.0f;
        float zOut = cz;
        if (s_zmode == 0) zOut = (2.0f * (0.001f + 0.998f * (ndcZ + 1.0f)) - 1.0f) * cw;
        else if (s_zmode == 2) zOut = 0.0f;
        o[2] = zOut;
        o[3] = cw;
        if (clr0 >= 0) {
            const uint8_t* c = src + clr0;
            o[4] = s_unorm[c[0]]; o[5] = s_unorm[c[1]]; o[6] = s_unorm[c[2]];
        } else {
            o[4] = o[5] = o[6] = 1.0f;
        }
        o[7] = alpha;
        if (clr1 >= 0) {
            const uint8_t* c = src + clr1;
            o[8] = s_unorm[c[0]]; o[9] = s_unorm[c[1]]; o[10] = s_unorm[c[2]]; o[11] = s_unorm[c[3]];
        } else {
            o[8] = o[9] = o[10] = o[11] = 1.0f;
        }
        for (int i = 0; i < ngen; i++) {
            const MergeGen& m = gen[i];
            float sv[4] = {0.0f, 0.0f, m.dz, 1.0f};
            if (m.off >= 0) memcpy(sv, src + m.off, size_t(m.n) * 4);
            if (m.n == 2) sv[2] = 1.0f;
            if (m.z1) sv[2] = 1.0f;
            const float* mt = reinterpret_cast<const float*>(&g.xfMem[(mi[1 + i] & 63) * 4]);
            float t0 = mt[0] * sv[0] + mt[1] * sv[1] + mt[2] * sv[2] + mt[3] * sv[3];
            float t1 = mt[4] * sv[0] + mt[5] * sv[1] + mt[6] * sv[2] + mt[7] * sv[3];
            float t2 = m.proj ? (mt[8] * sv[0] + mt[9] * sv[1] + mt[10] * sv[2] + mt[11] * sv[3]) : 1.0f;
            if (m.post) {
                if (m.norm) {
                    const float len = sqrtf(t0 * t0 + t1 * t1 + t2 * t2);
                    if (len > 0.0f) { t0 /= len; t1 /= len; t2 /= len; }
                }
                const float* p = m.post;
                const float a = p[0] * t0 + p[1] * t1 + p[2] * t2 + p[3];
                const float b = p[4] * t0 + p[5] * t1 + p[6] * t2 + p[7];
                const float c = p[8] * t0 + p[9] * t1 + p[10] * t2 + p[11];
                t0 = a; t1 = b; t2 = c;
            }
            float* t = o + 12 + i * 4;
            t[0] = t0 * x.coordScale[i];
            t[1] = t1 * coordScaleYc[i];
            t[2] = t2;
            t[3] = 0.0f;
        }
        for (int i = ngen; i < 8; i++) {
            float uv[2] = {0.0f, 0.0f};
            if (texOff[i] >= 0) memcpy(uv, src + texOff[i], 8);
            float* t = o + 12 + i * 4;
            t[0] = uv[0] * x.coordScale[i];
            t[1] = uv[1] * coordScaleYc[i];
            t[2] = 1.0f;
            t[3] = 0.0f;
        }
        o[12 + 3] = (x.vp[5] + x.vp[2] * ndcZ) / 16777215.0f;
        o[16 + 3] = cw;
    }
    return true;
}

// ------------------------------------------------------------------ generated fragment programs
// One fragment program per distinct TEV configuration (lm_tev.cpp), assembled at run time. Draws with indirect
// texturing, and any configuration that fails to assemble, use the generic uber-shader instead.
// LM_RSX_GENFP=0 turns this off (uber-shader only).
struct GenFp {
    lmtev::Program prog;
    bool ok;
};
static std::map<lmtev::Key, GenFp*> s_genFps;
static uint8_t* s_fRing = 0;          // RSX-visible main memory: per-draw copies of the programs with their constants
static uint32_t s_fRingOff = 0;
static size_t s_fRingPos = 0;
static const size_t kFRingBytes = 8u << 20;
static uint32_t s_genDraws = 0, s_genFallbackInd = 0, s_genKilled = 0, s_genBuilt = 0, s_genFailed = 0, s_fRingWraps = 0;
static uint64_t s_tGenBuild = 0;

static bool genFpEnabled() {
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("LM_RSX_GENFP");
        on = (e && atoi(e) == 0) ? 0 : 1;
        if (!on) lm_log("[rsx] LM_RSX_GENFP=0: generated fragment programs off");
    }
    return on != 0;
}

static GenFp* genFpFor(const lmtev::Key& key) {
    std::map<lmtev::Key, GenFp*>::iterator it = s_genFps.find(key);
    if (it != s_genFps.end()) return it->second->ok ? it->second : 0;
    GenFp* gf = new GenFp();
    gf->ok = false;
    const uint64_t t0 = tbNow();
    const char* err = 0;
    gf->ok = lmtev::buildProgram(key, gf->prog, &err);
    const uint64_t dt = tbNow() - t0;
    s_tGenBuild += dt;
    if (gf->ok) {
        s_genBuilt++;
        if (s_genBuilt <= 30 || s_genBuilt % 100 == 0)
            lm_log("[rsx] generated fp #%u: %u stages, %u slots, %u regs, built in %.2f ms%s", s_genBuilt, key.w[0],
                   (unsigned)(gf->prog.fp.ucode.size() / 4), (unsigned)gf->prog.fp.numRegs, double(dt) * 1000.0 / 79800000.0,
                   gf->prog.alwaysKill ? " (alpha test never passes)" : "");
    } else {
        s_genFailed++;
        if (s_genFailed <= 3) {
            lm_log("[rsx] generated fp failed to assemble: %s", err ? err : "?");
            lm_log("%s", lmtev::lastText());
        }
    }
    s_genFps.insert(std::make_pair(key, gf));
    return gf->ok ? gf : 0;
}

// Copy the program into the ring with this draw's constants patched in and bind it.
static void genFpBind(const GenFp& gf, const float params[lmtev::NUM_PARAMS][4]) {
    const gfx::FragmentProgram& fp = gf.prog.fp;
    const size_t bytes = fp.ucode.size() * 4;
    const size_t need = (bytes + 127) & ~size_t(127);
    if (s_fRingPos + need > kFRingBytes) {
        const uint64_t t0 = tbNow();
        gpuFinish();  // wrapping: the GPU may still read the oldest programs
        s_tFinish += tbNow() - t0;
        s_fRingPos = 0;
        s_fRingWraps++;
    }
    uint8_t* dst = s_fRing + s_fRingPos;
    const uint32_t off = s_fRingOff + uint32_t(s_fRingPos);
    s_fRingPos += need;
    memcpy(dst, &fp.ucode[0], bytes);
    uint32_t* d32 = (uint32_t*)dst;
    for (size_t i = 0; i < fp.relocs.size(); i++) {
        const gfx::FragmentProgram::Reloc& r = fp.relocs[i];
        for (int k = 0; k < 4; k++) d32[r.slot * 4 + k] = gfx::fpConstantWord(params[r.index][k]);
    }
    CellCgbFragmentProgramConfiguration conf;
    memset(&conf, 0, sizeof(conf));
    conf.offset = off;
    uint32_t mask = 0;
    if (gf.prog.colorChans & 1) mask |= CELL_GCM_ATTRIB_OUTPUT_MASK_FRONTDIFFUSE;
    if (gf.prog.colorChans & 2) mask |= CELL_GCM_ATTRIB_OUTPUT_MASK_FRONTSPECULAR;
    mask |= uint32_t(fp.texcoords & 0xFF) << 14;  // TEX0..TEX7 are attribute bits 14..21
    conf.attributeInputMask = mask;
    conf.texCoordsInputMask = fp.texcoords;
    conf.texCoords2D = fp.texcoord2D;
    conf.texCoordsCentroid = 0;
    conf.registerCount = uint8_t(fp.numRegs < 2 ? 2 : fp.numRegs);
    conf.fragmentControl = fp.control;
    cellGcmSetFragmentProgramLoadLocation(&conf, CELL_GCM_LOCATION_MAIN);
}

// ------------------------------------------------------------------ ring chunks
static bool initChunks() {
    if (s_chunksInit) return true;
    s_vRing = mainAlloc(kVRingBytes, 1024, &s_vRingOff);  // RSX-visible (mapped) main memory
    s_iRing = mainAlloc(kIRingBytes, 1024, &s_iRingOff);
    s_fRing = mainAlloc(kFRingBytes, 1024, &s_fRingOff);
    if (!s_vRing || !s_iRing || !s_fRing) { lm_log("[rsx] vertex/index/program ring allocation failed"); return false; }
    // Copy readback surface (main, pitch aligned): EFB copies land here at ow x oh.
    s_copySurfPitch = (EFB_W * 4 + 63) & ~63u;
    s_copySurf = mainAlloc(size_t(s_copySurfPitch) * EFB_H, 1024, &s_copySurfOff);
    if (!s_copySurf) { lm_log("[rsx] copy surface: allocation failed"); return false; }
    s_arena = mainAlloc(kArenaBytes, 1024, &s_arenaOff);
    if (!s_arena) lm_log("[rsx] display-list arena: allocation failed, lists are copied every frame");
    s_chunksInit = true;
    return true;
}

static void ringAllocBytes(size_t vbytes, uint32_t nidx, Chunk* ch) {
    const size_t vb = (vbytes + 127) & ~size_t(127);
    const size_t ib = (size_t(nidx) * 2 + 127) & ~size_t(127);
    if (s_vRingPos + vb > size_t(kVRingBytes) || s_iRingPos + ib > size_t(kIRingBytes)) {
        const uint64_t t0 = tbNow();
        gpuFinish();  // wrapping: the GPU may still read the oldest data
        s_tFinish += tbNow() - t0;
        s_vRingPos = 0;
        s_iRingPos = 0;
        s_ringWraps++;
    }
    ch->verts = (float*)(s_vRing + s_vRingPos);
    ch->vertsOff = s_vRingOff + uint32_t(s_vRingPos);
    ch->idx = (uint16_t*)(s_iRing + s_iRingPos);
    ch->idxOff = s_iRingOff + uint32_t(s_iRingPos);
    s_vRingPos += vb;
    s_iRingPos += ib;
}

static void ringAlloc(uint32_t nverts, uint32_t nidx, Chunk* ch) {
    ringAllocBytes(size_t(nverts) * kOutFloats * 4, nidx, ch);
}

// ------------------------------------------------------------------ frame trace
// With LM_RSX_STATS=1: two busy frames (more than 350 draws: the mansion) are traced, the 3rd and the 30th one.
// One log line per draw, the EFB saved as a picture every 50 draws and at the end (dump_<frame>_<draw>.bmp next to
// the log). A traced frame takes several seconds.
static bool s_traceOn = false;
static bool s_dumpFrame = false;  // this traced frame was asked for with R3: every draw in full, with its picture
static int s_traceCount = 0, s_traceDraws = 0, s_busyFrames = 0;
static uint32_t s_frameDrawStart = 0;

static void traceDump(int draw) {
    char path[128];
    sprintf(path, "/dev_hdd0/game/LM3600001/USRDIR/dump_%d_%03d.bmp", s_traceCount, draw);
    if (!efbDumpBmp(path)) lm_log("[trace] could not write %s", path);
}

static void traceDetail(int stages, const float* v0) {
    lm_log("[trace]     cmode %06X zmode %06X alphacmp %06X genmode %06X pe %06X fog3 %06X fogcol %06X", g.bp[BP_CMODE0],
           g.bp[BP_ZMODE], g.bp[BP_ALPHACOMPARE], g.bp[BP_GENMODE], g.bp[BP_PE_CONTROL], g.bp[BP_FOG3], g.bp[BP_FOG_COLOR]);
    for (int i = 0; i < 4; i++) {
        const uint32_t ra = g.bp[BP_TEV_REG + 2 * i], bg = g.bp[BP_TEV_REG + 2 * i + 1];
        lm_log("[trace]     reg%d %.0f %.0f %.0f %.0f | konst%d %.0f %.0f %.0f %.0f", i, (double)sext11(ra & 0x7FF),
               (double)sext11((bg >> 12) & 0x7FF), (double)sext11(bg & 0x7FF), (double)sext11((ra >> 12) & 0x7FF), i,
               (double)konstComp(i, 0), (double)konstComp(i, 1), (double)konstComp(i, 2), (double)konstComp(i, 3));
    }
    for (int st = 0; st < stages; st++) {
        const uint32_t ord = (g.bp[BP_TREF + (st >> 1)] >> ((st & 1) * 12)) & 0x3FF;
        const int map = int(ord & 7);
        const uint32_t img0 = g.bp[bpTexReg(BP_TX_IMAGE0, map)];
        const uint8_t* p = g.texImage[map];
        lm_log("[trace]     st%d ce %06X ae %06X ord %03X ksel %06X ind %06X | map %d %ux%u fmt %u ptr %p copy %d bytes %02X%02X%02X%02X",
               st, g.bp[BP_TEV_COLOR_ENV + 2 * st], g.bp[BP_TEV_COLOR_ENV + 2 * st + 1], ord,
               g.bp[BP_TEV_KSEL + (st >> 1)], g.bp[BP_IND_CMD + st], map, (img0 & 0x3FF) + 1, ((img0 >> 10) & 0x3FF) + 1,
               (img0 >> 20) & 15, (const void*)p, p && rsxIsCopyTex(p) ? 1 : 0, p ? p[0] : 0, p ? p[1] : 0, p ? p[2] : 0, p ? p[3] : 0);
    }
    if (v0)
        lm_log("[trace]     v0 clip %.2f %.2f %.2f %.2f col0 %.2f %.2f %.2f %.2f col1 %.2f %.2f %.2f %.2f", (double)v0[0],
               (double)v0[1], (double)v0[2], (double)v0[3], (double)v0[4], (double)v0[5], (double)v0[6], (double)v0[7],
               (double)v0[8], (double)v0[9], (double)v0[10], (double)v0[11]);
}

// R3 capture: one short line per small draw (particles and the like), to see what changes from one to the next.
static void traceSmall(int stages, uint32_t nverts, uint32_t pieceVerts, const float* verts) {
    const uint32_t ord = g.bp[BP_TREF] & 0x3FF;
    const int map = int(ord & 7);
    const uint32_t img0 = g.bp[bpTexReg(BP_TX_IMAGE0, map)];
    const uint32_t mi = g.xfReg[XFR_MATIDX_A] & 63;
    float t[3];
    for (int i = 0; i < 3; i++) memcpy(&t[i], &g.xfMem[(mi * 4 + i * 4 + 3) & 0xFF], 4);
    uint32_t r[8], k[4];
    for (int i = 0; i < 8; i++) r[i] = g.bp[BP_TEV_REG + i] & 0xFFFFFF;
    for (int i = 0; i < 4; i++)
        k[i] = (uint32_t(konstComp(i, 0)) << 24) | (uint32_t(konstComp(i, 1)) << 16) |
               (uint32_t(konstComp(i, 2)) << 8) | uint32_t(konstComp(i, 3));
    const float* v2 = verts && pieceVerts > 2 ? verts + 2 * kOutFloats : verts;
    lm_log("[p] %d n %u st %d fmt %X cm %06X zm %02X ac %06X ce %06X ae %06X tex %p %ux%u f%u mi %u t %.1f %.1f %.1f "
           "reg %06X %06X %06X %06X %06X %06X %06X %06X k %08X %08X %08X %08X "
           "c0 %.2f %.2f %.2f %.2f c2 %.2f %.2f %.2f %.2f uv %.3f %.3f %.3f %.3f",
           s_traceDraws, nverts, stages, s_bfmt, g.bp[BP_CMODE0], g.bp[BP_ZMODE] & 31, g.bp[BP_ALPHACOMPARE],
           g.bp[BP_TEV_COLOR_ENV], g.bp[BP_TEV_COLOR_ENV + 1], (const void*)g.texImage[map], (img0 & 0x3FF) + 1,
           ((img0 >> 10) & 0x3FF) + 1, (img0 >> 20) & 15, mi, (double)t[0], (double)t[1], (double)t[2], r[0], r[1],
           r[2], r[3], r[4], r[5], r[6], r[7], k[0], k[1], k[2], k[3],
           verts ? (double)verts[4] : 0.0, verts ? (double)verts[5] : 0.0, verts ? (double)verts[6] : 0.0,
           verts ? (double)verts[7] : 0.0, v2 ? (double)v2[4] : 0.0, v2 ? (double)v2[5] : 0.0,
           v2 ? (double)v2[6] : 0.0, v2 ? (double)v2[7] : 0.0, verts ? (double)verts[12] : 0.0,
           verts ? (double)verts[13] : 0.0, v2 ? (double)v2[12] : 0.0, v2 ? (double)v2[13] : 0.0);
}

static void traceDraw(int stages, uint32_t nverts, uint32_t pieceVerts, const float* verts) {
    if (s_dumpFrame) {  // R3: no pictures and no GPU read-backs, just the small draws
        s_traceDraws++;
        if (nverts <= 8 && s_traceDraws <= 4000) traceSmall(stages, nverts, pieceVerts, verts);
        return;
    }
    uint32_t centre = 0;
    const int luma = efbBrightness(&centre);
    s_traceDraws++;
    // where the draw landed: w range, and the screen box (-1..1) of the vertices in front of the camera
    float wmin = 1e30f, wmax = -1e30f, x0 = 1e30f, x1 = -1e30f, y0 = 1e30f, y1 = -1e30f;
    for (uint32_t i = 0; verts && i < pieceVerts; i++) {
        const float* v = verts + size_t(i) * kOutFloats;
        const float w = v[3];
        if (w < wmin) wmin = w;
        if (w > wmax) wmax = w;
        if (w > 0.0f) {
            const float x = v[0] / w, y = v[1] / w;
            if (x < x0) x0 = x;
            if (x > x1) x1 = x;
            if (y < y0) y0 = y;
            if (y > y1) y1 = y;
        }
    }
    const uint32_t ord = g.bp[BP_TREF] & 0x3FF;
    const uint32_t img0 = g.bp[bpTexReg(BP_TX_IMAGE0, int(ord & 7))];
    lm_log("[trace] d %d: br %d c %08X n %u st %d gm %06X cm %06X zm %02X ce0 %06X ae0 %06X | w %.1f %.1f box %.2f %.2f %.2f %.2f | tex %ux%u f%u | col %.2f %.2f %.2f %.2f",
           s_traceDraws, luma, centre, nverts, stages, g.bp[BP_GENMODE], g.bp[BP_CMODE0], g.bp[BP_ZMODE] & 31,
           g.bp[BP_TEV_COLOR_ENV], g.bp[BP_TEV_COLOR_ENV + 1], (double)wmin, (double)wmax, (double)x0, (double)x1,
           (double)y0, (double)y1, (img0 & 0x3FF) + 1, ((img0 >> 10) & 0x3FF) + 1, (img0 >> 20) & 15,
           verts ? (double)verts[4] : 0.0, verts ? (double)verts[5] : 0.0, verts ? (double)verts[6] : 0.0,
           verts ? (double)verts[7] : 0.0);
    if (s_traceDraws == 42 || s_traceDraws == 200) traceDetail(stages, verts);
    if (s_traceDraws % 50 == 0) traceDump(s_traceDraws);
}

// Called at each display copy, after the clear.
static void traceFrameEnd(bool autoFrames) {
    const uint32_t drawsInFrame = g_dbgFlush - s_frameDrawStart;
    s_frameDrawStart = g_dbgFlush;
    if (s_traceOn) {
        s_traceOn = false;
        s_dumpFrame = false;
        lm_log("[trace] end of frame %d: %d draws", s_traceCount, s_traceDraws);
        lm_log_flush();
        return;
    }
    if (g_lmDumpRequest) {  // R3 (hle_card_pad.cpp): the next frame
        g_lmDumpRequest = 0;
        s_traceOn = s_dumpFrame = true;
        s_traceCount++;
        s_traceDraws = 0;
        lm_log("[trace] frame %d asked with R3 (%u draws in the one before)", s_traceCount, drawsInFrame);
        return;
    }
    if (!autoFrames || drawsInFrame <= 350 || s_traceCount >= 2) return;
    s_busyFrames++;
    if (s_busyFrames == 3 || s_busyFrames == 30) {
        s_traceOn = true;
        s_traceCount++;
        s_traceDraws = 0;
        lm_log("[trace] frame %d (%u draws in the one before)", s_traceCount, drawsInFrame);
    }
}

// ------------------------------------------------------------------ transform on the RSX
// lm_xf.cpp builds one vertex program per XF set-up doing what transformVertex does; the packed batch vertices then
// go to the GPU as they are. LM_RSX_GPUXF=0 (lm_env.txt) goes back to transforming on the PPU, as do set-ups
// lm_xf does not cover and traced frames.
struct GpuVp {
    gfx::VertexProgram prog;
    uint32_t* ucode;  // 16-byte aligned copy
};
static std::map<lmxf::Key, GpuVp*> s_vps;  // a null entry: this set-up failed to build
static const GpuVp* s_vpLoaded = 0;
static float s_vc[lmxf::C_COUNT][4] __attribute__((aligned(16)));  // what the RSX's constants hold
static bool s_vcValid = false;
// XF memory written since gpuXfBind last looked at it (markXfMemDirty), so a draw only rebuilds and compares what
// can have changed. LM_RSX_XFCACHE=0 (lm_env.txt) compares every row on every draw, as before.
static uint64_t s_dirtyPos = ~0ULL;  // one bit per position/texture matrix row (XF 0x000-0x0FF)
static uint32_t s_dirtyNrm = ~0u;    // one bit per normal matrix row (XF 0x400-0x45F)
static bool s_dirtyAux = true;       // post matrices and lights (XF 0x500-0x67F)
static lmxf::Setup s_lastSetup;      // the set-up the constants c[0 ..] were built from
static uint32_t s_xfGpuDraws = 0, s_xfPpuDraws = 0, s_xfBuilt = 0, s_xfFailed = 0, s_xfConstRows = 0;

static void fillXfSetup(lmxf::Setup& s, const XfState& x) {
    memset(&s, 0, sizeof(s));
    s.numTexGens = x.numTexGens;
    s.numChans = x.numChans;
    s.dualTex = x.dualTex;
    for (int i = 0; i < 8; i++) {
        s.texgen[i] = x.texgen[i];
        s.postF[i] = x.postF[i];
        s.scaleS[i] = x.coordScale[i];
        s.scaleT[i] = coordScaleYc[i];
    }
    memcpy(s.proj, x.proj, sizeof(s.proj));
    s.ortho = x.ortho;
    memcpy(s.vp, x.vp, sizeof(s.vp));
    memcpy(s.amb[0], x.amb0, 16);
    memcpy(s.amb[1], x.amb1, 16);
    memcpy(s.mat[0], x.mat0, 16);
    memcpy(s.mat[1], x.mat1, 16);
    memcpy(s.chanCtrl, x.chanCtrl, sizeof(s.chanCtrl));
    memcpy(s.defMtx, x.defMtx, 9);
}

static const GpuVp* gpuXfProgram(const lmxf::Setup& s) {
    static int s_on = -1;
    if (s_on < 0) {
        const char* e = getenv("LM_RSX_GPUXF");
        s_on = (e && !atoi(e)) ? 0 : 1;
        lm_log("[rsx] vertex transform on the %s", s_on ? "RSX" : "PPU");
    }
    if (!s_on || s_traceOn || s_bstride > 255) return 0;
    lmxf::Key key;
    if (!lmxf::makeKey(s, s_bfmt, key)) return 0;
    static lmxf::Key s_lastKey;
    static GpuVp* s_lastVp = 0;
    if (s_lastVp && !memcmp(s_lastKey.w, key.w, sizeof(key.w))) return s_lastVp;
    std::map<lmxf::Key, GpuVp*>::iterator it = s_vps.find(key);
    if (it != s_vps.end()) {
        s_lastKey = key;
        s_lastVp = it->second;
        return it->second;
    }
    GpuVp* v = new GpuVp();
    v->ucode = 0;
    const char* err = 0;
    if (lmxf::build(key, v->prog, &err)) {
        v->ucode = (uint32_t*)memalign(16, v->prog.ucode.size() * 4);
        if (v->ucode) memcpy(v->ucode, &v->prog.ucode[0], v->prog.ucode.size() * 4);
    }
    if (!v->ucode) {
        if (s_xfFailed++ < 8) lm_log("[rsx] vertex program not built (%s): this set-up stays on the PPU", err ? err : "no memory");
        delete v;
        v = 0;
    } else {
        s_xfBuilt++;
    }
    s_vps[key] = v;
    return v;
}

// Uploads the rows of src that differ from what the RSX holds.
static void xfConstants(uint32_t first, uint32_t count, const float (*src)[4]) {
    uint32_t i = 0;
    while (i < count) {
        if (s_vcValid && !memcmp(s_vc[first + i], src[i], 16)) {
            i++;
            continue;
        }
        uint32_t j = i + 1;
        while (j < count && (!s_vcValid || memcmp(s_vc[first + j], src[j], 16))) j++;
        memcpy(s_vc[first + i], src[i], (j - i) * 16);
        cellGcmSetVertexProgramParameterBlock(first + i, j - i, &s_vc[first + i][0]);
        s_xfConstRows += j - i;
        i = j;
    }
}

static void gpuXfBind(const GpuVp& v, const lmxf::Setup& s) {
    if (s_vpLoaded != &v || g_xfVpDirty) {
        CellCgbVertexProgramConfiguration conf;
        memset(&conf, 0, sizeof(conf));
        conf.instructionSlot = 0;
        conf.instructionCount = v.prog.instructions;
        conf.registerCount = v.prog.numRegs;
        conf.attributeInputMask = v.prog.inputMask;
        cellGcmSetVertexProgramLoad(&conf, v.ucode);
        cellGcmSetVertexAttribOutputMask(v.prog.outputMask);
        s_vpLoaded = &v;
        g_xfVpDirty = false;
    }
    static float setup[lmxf::C_SETUP_COUNT][4];
    static float pos[lmxf::MIRROR_ROWS][4], nrm[lmxf::MIRROR_ROWS][4];
    static int s_cache = -1;
    if (s_cache < 0) {
        const char* e = getenv("LM_RSX_XFCACHE");
        s_cache = (e && !atoi(e)) ? 0 : 1;
        lm_log("[rsx] XF constant cache %s", s_cache ? "on" : "off");
    }
    const bool all = !s_vcValid || !s_cache;
    if (all || s_dirtyAux || memcmp(&s_lastSetup, &s, sizeof(s))) {
        lmxf::setupConstants(s, g.xfMem, setup);
        xfConstants(0, lmxf::C_SETUP_COUNT, setup);
        memcpy(&s_lastSetup, &s, sizeof(s));
    }
    if (all) {
        lmxf::mirrorRows(g.xfMem, pos, nrm);
        xfConstants(lmxf::C_MIRROR, lmxf::MIRROR_ROWS, pos);
        xfConstants(lmxf::C_NMIRROR, lmxf::MIRROR_ROWS, nrm);
    } else {
        // Position rows: the constants are a straight copy of the XF words.
        for (uint32_t r = 0; s_dirtyPos && r < 64;) {
            if (!((s_dirtyPos >> r) & 1)) {
                r++;
                continue;
            }
            uint32_t e = r + 1;
            while (e < 64 && ((s_dirtyPos >> e) & 1)) e++;
            xfConstants(lmxf::C_MIRROR + r, e - r, reinterpret_cast<const float(*)[4]>(&g.xfMem[r * 4]));
            r = e;
        }
        // Normal rows: 3 words each, repeated every 32 rows (as lmxf::mirrorRows).
        for (uint32_t r = 0; s_dirtyNrm && r < lmxf::MIRROR_ROWS;) {
            if (!((s_dirtyNrm >> (r & 31)) & 1)) {
                r++;
                continue;
            }
            uint32_t e = r;
            do {
                memcpy(nrm[e], &g.xfMem[0x400 + (e & 31) * 3], 12);
                e++;
            } while (e < lmxf::MIRROR_ROWS && ((s_dirtyNrm >> (e & 31)) & 1));
            xfConstants(lmxf::C_NMIRROR + r, e - r, nrm + r);
            r = e;
        }
    }
    s_dirtyPos = 0;
    s_dirtyNrm = 0;
    s_dirtyAux = false;
    s_vcValid = true;
}

static void gpuXfDraw(const GpuVp& v, const lmxf::Setup& s, uint32_t primType) {
    const uint32_t nverts = s_bcount, nidx = uint32_t(s_bidx.size());
    const size_t bytes = size_t(nverts) * s_bstride;
    Chunk ch;
    const uint64_t tX0 = tbNow();
    memset(&ch, 0, sizeof(ch));
    if (nidx) {  // the streamed part (none when the whole batch is in the arena)
        ringAllocBytes(bytes, nidx, &ch);
        memcpy(ch.verts, &s_bdata[0], bytes);
        memcpy(ch.idx, &s_bidx[0], size_t(nidx) * 2);
    }
    gpuXfBind(v, s);
    s_tXform += tbNow() - tX0;
    s_nVerts += nverts;

    const VtxFmtLayout& l = vtxFmtLayout(s_bfmt);
    uint32_t off[16];
    uint8_t size[16], type[16];
    memset(size, 0, sizeof(size));
    memset(off, 0, sizeof(off));
    memset(type, CELL_GCM_VERTEX_F, sizeof(type));
    size[lmxf::A_POS] = 3;
    if (s_bfmt & VF_NRM) size[lmxf::A_NRM] = 3, off[lmxf::A_NRM] = l.nrm;
    for (int c = 0; c < 2; c++)
        if (s_bfmt & (VF_CLR0 << c))
            size[lmxf::A_CLR0 + c] = 4, off[lmxf::A_CLR0 + c] = l.clr[c], type[lmxf::A_CLR0 + c] = CELL_GCM_VERTEX_UB;
    if (s_bfmt & VF_MTX) {
        const int slot[3] = {lmxf::A_MTXA, lmxf::A_MTXB, lmxf::A_MTXC};
        for (int k = 0; k < 3; k++) size[slot[k]] = 4, off[slot[k]] = l.mtx + 4 * k, type[slot[k]] = CELL_GCM_VERTEX_UB;
    }
    for (int t = 0; t < 8; t++)
        if (s_bfmt & (VF_TEX0 << t)) size[lmxf::A_TEX0 + t] = 2, off[lmxf::A_TEX0 + t] = l.tex[t];

    const uint64_t tSb0 = tbNow();
    cellGcmSetInvalidateVertexCache();
    for (int a = 0; a < 16; a++)
        if (!size[a]) cellGcmSetVertexDataArray(uint8_t(a), 0, 0, 0, CELL_GCM_VERTEX_F, CELL_GCM_LOCATION_MAIN, 0);
    Seg whole = {false, 0, 0, 0, nidx, 0};
    const size_t nsegs = s_segs.empty() ? 1 : s_segs.size();
    bool streamBound = false;
    for (size_t k = 0; k < nsegs; k++) {
        const Seg& g2 = s_segs.empty() ? whole : s_segs[k];
        if (!g2.count) continue;
        if (g2.arena || !streamBound) {
            const uint32_t base = g2.arena ? g2.vbase : ch.vertsOff;
            for (int a = 0; a < 16; a++)
                if (size[a])
                    cellGcmSetVertexDataArray(uint8_t(a), 0, uint8_t(s_bstride), size[a], type[a], CELL_GCM_LOCATION_MAIN,
                                              base + off[a]);
            streamBound = !g2.arena;
        }
        cellGcmSetDrawIndexArray(primType, g2.count, CELL_GCM_DRAW_INDEX_ARRAY_TYPE_16, CELL_GCM_LOCATION_MAIN,
                                 g2.arena ? g2.idxOff : ch.idxOff + g2.first * 2);
    }
    s_arenaDrawn += s_arenaVerts;
    s_tSubmit += tbNow() - tSb0;
    s_xfGpuDraws++;
    g_dbgDrawn++;
    bumpEfbGen();
}

// The PPU transform needs the whole batch in s_bdata: rare (a set-up without a vertex program, or a traced frame).
static void materialiseArena() {
    std::vector<uint16_t> idx;
    for (size_t k = 0; k < s_segs.size(); k++) {
        const Seg& s = s_segs[k];
        if (!s.arena) {
            idx.insert(idx.end(), s_bidx.begin() + s.first, s_bidx.begin() + s.first + s.count);
        } else if (s_bcount + s.nverts <= 65535u) {
            const uint8_t* src = s_arena + (s.vbase - s_arenaOff);
            const uint16_t* si = (const uint16_t*)(s_arena + (s.idxOff - s_arenaOff));
            s_bdata.insert(s_bdata.end(), src, src + size_t(s.nverts) * s_bstride);
            for (uint32_t i = 0; i < s.count; i++) idx.push_back(uint16_t(si[i] + s_bcount));
            s_bcount += s.nverts;
        }
    }
    s_bidx.swap(idx);
    s_segs.clear();
    s_arenaVerts = s_arenaIdx = 0;
}

// ------------------------------------------------------------------ 2D in widescreen
// The present stretches the 640x480 EFB to 16:9. The 3D picture is corrected in loadXfState; here 2D (orthographic,
// full-width viewport) draws are squeezed into the centred 4:3 area, so menus, text and HUD keep their shape.
// A draw that spans the whole width (fades, backdrops, screen effects, videos) is left filling the screen.
// LM_2D_STRETCH=1 (lm_env.txt) turns this off.
static bool squeeze2D(XfState& x) {
    static int s_off = -1;
    if (s_off < 0) { const char* e = getenv("LM_2D_STRETCH"); s_off = (e && atoi(e)) ? 1 : 0; }
    if (s_off || g_widescreen <= 1.0f || !x.ortho || g_shadowPass || fabsf(x.vp[0]) < 319.0f) return false;
    if (!s_segs.empty()) materialiseArena();  // the positions are needed here
    if (!s_bcount) return false;
    const float centre = x.vp[3] - 342.0f;
    float lo = 1e30f, hi = -1e30f, ylo = 1e30f, yhi = -1e30f;
    for (uint32_t i = 0; i < s_bcount; i++) {
        HostVertex hv;
        unpackVertex(s_bfmt, &s_bdata[size_t(i) * s_bstride], x.defMtx, hv);
        float vpos[3];
        mat3x4(&g.xfMem[(hv.mtx[0] & 63) * 4], hv.pos, 1.0f, vpos);
        const float px = centre + x.vp[0] * (x.proj[0] * vpos[0] + x.proj[1]);
        if (px < lo) lo = px;
        if (px > hi) hi = px;
        const float py = x.vp[1] * (x.proj[2] * vpos[1] + x.proj[3]);  // from the viewport's centre
        if (py < ylo) ylo = py;
        if (py > yhi) yhi = py;
    }
    // Spanning the whole width: plain fills (fades, cinema bars) and pictures that also cover the height (backdrops,
    // videos, screen effects) fill the screen. A textured strip that only spans the width is art with transparent
    // margins (the top of the Game Boy Horror) and is squeezed with the rest of it.
    if (lo <= 8.0f && hi >= float(EFB_W) - 8.0f && (!x.numTexGens || yhi - ylo >= fabsf(x.vp[1]))) return false;
    const float k = 1.0f / g_widescreen;
    x.proj[0] *= k;
    x.proj[1] = x.proj[1] * k + (centre - float(EFB_W / 2)) * (k - 1.0f) / x.vp[0];
    // The scissor is squeezed the same way: what 4:3 would leave off screen stays hidden.
    const uint32_t tl = g.bp[BP_SCISSOR_TL], br = g.bp[BP_SCISSOR_BR];
    const int top = int(tl & 0x7FF) - 342, left = int((tl >> 12) & 0x7FF) - 342;
    const int bottom = int(br & 0x7FF) - 342, right = int((br >> 12) & 0x7FF) - 342;
    int sx0 = left < 0 ? 0 : left, sy0 = top < 0 ? 0 : top;
    int sx1 = right + 1 > EFB_W ? EFB_W : right + 1, sy1 = bottom + 1 > EFB_H ? EFB_H : bottom + 1;
    if (sx1 <= sx0) { sx0 = 0; sx1 = EFB_W; }  // same bring-up workaround as applyState
    if (sy1 <= sy0) return true;
    const float mid = float(EFB_W / 2);
    const int nx0 = int(mid + (float(sx0) - mid) * k + 0.5f), nx1 = int(mid + (float(sx1) - mid) * k + 0.5f);
    cellGcmSetScissor(uint16_t(nx0), uint16_t(sy0), uint16_t(nx1 - nx0), uint16_t(sy1 - sy0));
    return true;
}

// ------------------------------------------------------------------ merging small draws
// Particles are hundreds of separate quads that differ only in their matrices and in the alpha of TEV register C0.
// Instead of drawing the batch when one of those changes, the vertices collected so far are transformed here, with
// the values still in force and C0's alpha written into COLOR0's alpha, and the batch stays open. The whole batch is
// then one draw, whose fragment program reads C0's alpha from COLOR0 (lm_tev.cpp, key bit 16). Only for one-stage
// set-ups that do not use the rasterised colour, so COLOR0 is free. LM_RSX_MERGE=0 (lm_env.txt) turns it off.
enum { kMergeVerts = 8, kMergeMax = 4096 };

static bool mergeEligible() {
    if (s_bclass != PRIM_TRIS || !deviceReady() || !genFpEnabled()) return false;
    const uint32_t gen = g.bp[BP_GENMODE];
    if (((gen >> 10) & 15) != 0 || ((gen >> 16) & 7) != 0) return false;
    if (g.bp[BP_IND_CMD] & 0x1FFFFF) return false;
    const uint32_t ce = g.bp[BP_TEV_COLOR_ENV], ae = g.bp[BP_TEV_COLOR_ENV + 1];
    for (int k = 0; k < 4; k++) {
        const uint32_t c = (ce >> (4 * k)) & 15;
        if (c == 10 || c == 11) return false;  // RASC, RASA
        if (((ae >> (4 + 3 * k)) & 7) == 5) return false;  // RASA
    }
    return ((g.bp[BP_TEV_REG + 2] >> 12) & 0x7FF) <= 255;
}

// Transforms the batch's vertices from s_done on into s_baked, with the current XF state.
static void mergeBake() {
    RtMark mark(5);
    const uint64_t tMb0 = tbNow();
    if (!s_segs.empty()) materialiseArena();
    const uint64_t tMb1 = tbNow();
    s_tMergeArena += tMb1 - tMb0;
    if (s_bcount <= s_done) return;
    float texW[8] = {0}, texH[8] = {0};
    const uint32_t ord = g.bp[BP_TREF] & 0x3FF;
    const uint32_t img0 = g.bp[bpTexReg(BP_TX_IMAGE0, int(ord & 7))];
    texW[ord & 7] = float((img0 & 0x3FF) + 1);
    texH[ord & 7] = float(((img0 >> 10) & 0x3FF) + 1);
    computeCoordScales(texW, texH);
    // A merged draw's fragment program does not use the rasterised colour (mergeEligible); the lit colours are only
    // needed when a texture coordinate is generated from them.
    bool needLit = false;
    for (uint32_t i = 0; i < (g.xfReg[XFR_NUMTEXGENS] & 15) && i < 8; i++)
        if (((g.xfReg[XFR_TEXGEN + i] >> 4) & 7) >= 2) needLit = true;
    XfState xf;
    loadXfState(xf, texW, texH, needLit);
    const float alpha = float((g.bp[BP_TEV_REG + 2] >> 12) & 0x7FF) / 255.0f;
    s_baked.resize(size_t(s_bcount) * kOutFloats);
    s_tMergeSetup += tbNow() - tMb1;
    if (needLit || !transformMergedRun(xf, &s_bdata[size_t(s_done) * s_bstride], s_bcount - s_done,
                                       &s_baked[size_t(s_done) * kOutFloats], alpha))
        for (uint32_t i = s_done; i < s_bcount; i++) {
            float* o = &s_baked[size_t(i) * kOutFloats];
            transformVertex(xf, &s_bdata[size_t(i) * s_bstride], o, needLit);
            o[7] = alpha;
        }
    s_done = s_bcount;
    s_tMergeBake += tbNow() - tMb0;
}

// A vertex-only value is about to change: true if the batch can stay open.
static bool mergeCommit() {
    static int s_on = -1;
    if (s_on < 0) {
        const char* e = getenv("LM_RSX_MERGE");
        s_on = (e && !atoi(e)) ? 0 : 1;
        lm_log("[rsx] merging of small draws %s", s_on ? "on" : "off");
    }
    if (!s_on || s_traceOn) return false;
    const uint32_t have = s_bcount + s_arenaVerts;
    const uint32_t pending = have - s_done;
    if (!pending) return s_done != 0;
    if (pending > kMergeVerts || have > kMergeMax || s_bstride > 255) return false;
    if (!s_done && !mergeEligible()) return false;
    if (g_widescreen > 1.0f && (g.xfReg[XFR_PROJ + 6] & 1)) return false;  // 2D: squeeze2D needs it unmerged
    mergeBake();
    s_mergeDraws++;
    return true;
}

// ------------------------------------------------------------------ flushBatch
static void flushBatchInner() {
    if (!batchEmpty()) g_dbgFlush++;
    if (batchEmpty() || !deviceReady() || !initChunks()) {
        resetBatch();
        return;
    }
    const bool baked = s_done != 0;
    if (baked) {
        mergeBake();  // what was added since the last change
        s_mergeBatches++;
        s_mergeVerts += s_bcount;
    }
    const uint64_t tAp0 = tbNow();
    const bool stateOk = applyState();
    s_tApply += tbNow() - tAp0;
    if (!stateOk) {
        g_dbgDropped++;
        resetBatch();
        return;
    }
    const uint32_t gen = g.bp[BP_GENMODE];
    const uint32_t nstReal = ((gen >> 10) & 15) + 1;
    const uint32_t nind = (gen >> 16) & 7;
    int stages = int(nstReal);
    if (stages > 8) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            lm_log("[rsx] %u TEV stages: executing the first 8 (later stages dropped)", nstReal);
        }
        stages = 8;
    }
    // Generated per-configuration program when no stage uses indirect texturing (fog is handled by it too).
    bool usesInd = false;
    for (int st = 0; st < stages && !usesInd; st++)
        if (g.bp[BP_IND_CMD + st] & 0x1FFFFF) usesInd = true;
    GenFp* gfp = 0;
    if (genFpEnabled()) {
        if (usesInd) {
            s_genFallbackInd++;
        } else {
            unsigned char ws[8], wt[8];
            for (int st = 0; st < 8; st++) {
                ws[st] = wt[st] = 0;
                if (st >= stages) continue;
                const uint32_t ord = (g.bp[BP_TREF + (st >> 1)] >> ((st & 1) * 12)) & 0x3FF;
                const SamplerState ss = rsxSamplerState(int(ord & 7));
                ws[st] = ss.wrapS == 1 || ss.wrapS == 3 ? 1 : ss.wrapS == 2 ? 2 : 0;
                wt[st] = ss.wrapT == 1 || ss.wrapT == 3 ? 1 : ss.wrapT == 2 ? 2 : 0;
            }
            static int s_noFogG = -1;
            if (s_noFogG < 0) { const char* e = getenv("LM_RSX_NOFOG"); s_noFogG = (e && atoi(e)) ? 1 : 0; }
            const uint32_t f3 = g.bp[BP_FOG3];
            const uint32_t fogType = s_noFogG ? 0u : ((f3 >> 21) & 7);
            lmtev::Key gkey;
            lmtev::makeKey(g.bp, stages, ws, wt, fogType, ((f3 >> 20) & 1) != 0, gkey);
            if (baked) gkey.w[27] |= 16;  // C0's alpha is in the vertices
            gfp = genFpFor(gkey);
            if (gfp && gfp->prog.alwaysKill) {
                s_genKilled++;
                resetBatch();
                return;
            }
        }
    }
    const bool withInd = !gfp && nind > 0 && stages <= 4;
    int progStages = stages;
    FpProg* prog = 0;
    if (!gfp) {
        prog = g_fpProgFor(progStages, withInd);
        while (!prog && progStages < 8) prog = g_fpProgFor(++progStages, withInd);
        if (!prog) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                lm_log("[rsx] no FP variant for %d stages (ind %d): batch dropped", stages, withInd ? 1 : 0);
            }
            resetBatch();
            return;
        }
    } else {
        s_genDraws++;
    }
    {   // TEV set-up statistics
        uint64_t key = 1469598103934665603ull ^ uint64_t(stages) ^ (uint64_t(nind) << 8);
        TevCfg c;
        memset(&c, 0, sizeof(c));
        c.stages = stages;
        c.nind = int(nind);
        for (int st = 0; st < stages; st++) {
            c.ce[st] = g.bp[BP_TEV_COLOR_ENV + 2 * st] & 0xFFFFFF;
            c.ae[st] = g.bp[BP_TEV_COLOR_ENV + 2 * st + 1] & 0xFFFFFF;
            c.ord[st] = (g.bp[BP_TREF + (st >> 1)] >> ((st & 1) * 12)) & 0x3FF;
            key = (key ^ c.ce[st]) * 1099511628211ull;
            key = (key ^ c.ae[st]) * 1099511628211ull;
            key = (key ^ (c.ord[st] & 0x40)) * 1099511628211ull;
        }
        std::map<uint64_t, TevCfg>::iterator it = s_tevStats.find(key);
        if (it == s_tevStats.end() && s_tevStats.size() < 512) {
            c.zmode = g.bp[BP_ZMODE];
            c.cmode = g.bp[BP_CMODE0];
            it = s_tevStats.insert(std::make_pair(key, c)).first;
        }
        if (it != s_tevStats.end()) {
            it->second.count++;
            it->second.verts += s_bcount + s_arenaVerts;
        }
    }
    // Bind textures: stage maps to stage units, indirect maps to the ind units.
    float texW[8] = {0}, texH[8] = {0};
    const RsxTex* stageTex[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    RsxTex* indTex[4] = {0, 0, 0, 0};
    uint32_t usedMaps = 0;
    for (uint32_t st = 0; st < nstReal && st < 16; st++) {
        const uint32_t ord = (g.bp[BP_TREF + (st >> 1)] >> ((st & 1) * 12)) & 0x3FF;
        if ((ord >> 6) & 1) usedMaps |= 1u << (ord & 7);
    }
    for (uint32_t i = 0; i < nind && i < 4; i++) usedMaps |= 1u << ((g.bp[BP_RAS1_IREF] >> (6 * i)) & 7);
    const uint64_t tBind0 = tbNow();
    for (int st = 0; st < stages; st++) {
        const uint32_t ord = (g.bp[BP_TREF + (st >> 1)] >> ((st & 1) * 12)) & 0x3FF;
        const int map = int(ord & 7);
        stageTex[st] = rsxBindMap(map, gfp ? st : prog->texUnit[st], &texW[map], &texH[map]);
    }
    if (withInd) {
        for (uint32_t i = 0; i < nind && i < 4; i++) {
            const int map = int((g.bp[BP_RAS1_IREF] >> (6 * i)) & 7);
            float iw = 0, ih = 0;
            indTex[i] = rsxBindMap(map, prog->indUnit[i], &iw, &ih);
            if (!texW[map]) {
                texW[map] = iw;
                texH[map] = ih;
            }
        }
    }
    s_tBind += tbNow() - tBind0;
    (void)usedMaps;
    // Indirect per-stage tex sizes + uv scales into the pow2 canvases (folded into the consts by
    // buildFpConsts via indTex/stageTex; the tsz/indtc slots are patched after the generic build).
    const uint64_t tBu0 = tbNow();
    if (prog) buildFpConsts(*prog, texW, texH, stageTex, stages);
    s_tBuild += tbNow() - tBu0;
    if (!gfp && nind > 0 && !withInd) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            lm_log("[rsx] indirect texturing with %d stages: drawn without distortion (ind variants cover <=4 stages)", stages);
        }
    }
    if (!gfp && withInd) {
        const int indAt = 14 + progStages * 37;
        for (int st = 0; st < stages; st++) {
            const uint32_t ind = g.bp[BP_IND_CMD + st] & 0x1FFFFF;
            if (!ind) continue;
            const uint32_t bt = ind & 3;
            const uint32_t ssPair = (g.bp[BP_RAS1_SS0 + (bt < 2 ? 0 : 1)] >> ((bt & 1) * 8)) & 0xFF;
            const RsxTex* it = bt < 4 ? indTex[bt] : 0;
            const float usx = it && it->pow2w ? float(it->w) / float(it->pow2w) : 1.0f;
            const float usy = it && it->pow2h ? float(it->h) / float(it->pow2h) : 1.0f;
            float* otc = prog->constBase + (indAt + st * 6 + 3) * 4;
            otc[0] = (1.0f / float(1 << (ssPair & 15))) * usx;
            otc[1] = (1.0f / float(1 << ((ssPair >> 4) & 15))) * usy;
            const uint32_t ord = (g.bp[BP_TREF + (st >> 1)] >> ((st & 1) * 12)) & 0x3FF;
            const int map = int(ord & 7);
            float* otsz = prog->constBase + (indAt + st * 6 + 4) * 4;
            otsz[0] = texW[map];
            otsz[1] = texH[map];
        }
    }
    const uint64_t tUp0 = tbNow();
    if (prog) uploadFpConsts(*prog);
    s_tUpload += tbNow() - tUp0;

    const uint64_t tXf0 = tbNow();
    computeCoordScales(texW, texH);
    XfState xf;
    loadXfState(xf, texW, texH);
    if (!baked) squeeze2D(xf);
    s_tXfs += tbNow() - tXf0;

    // Programs + state that depends on the variant.
    lmxf::Setup xfSetup;
    fillXfSetup(xfSetup, xf);
    const GpuVp* gvp = baked ? 0 : gpuXfProgram(xfSetup);
    if (!gvp) {
        cellGcmSetVertexProgram(g_vsProg, g_vsUcode);
        g_xfVpDirty = true;
    }
    if (gfp) {
        const uint64_t tGb0 = tbNow();
        float gp[lmtev::NUM_PARAMS][4];
        memset(gp, 0, sizeof(gp));
        for (int i = 0; i < 4; i++) {
            const uint32_t ra = g.bp[BP_TEV_REG + 2 * i], bg = g.bp[BP_TEV_REG + 2 * i + 1];
            gp[lmtev::P_TEVREG + i][0] = sext11(ra & 0x7FF) / 255.0f;
            gp[lmtev::P_TEVREG + i][1] = sext11((bg >> 12) & 0x7FF) / 255.0f;
            gp[lmtev::P_TEVREG + i][2] = sext11(bg & 0x7FF) / 255.0f;
            gp[lmtev::P_TEVREG + i][3] = sext11((ra >> 12) & 0x7FF) / 255.0f;
            for (int c = 0; c < 4; c++) gp[lmtev::P_KONST + i][c] = konstComp(i, c) / 255.0f;
        }
        const uint32_t ac = g.bp[BP_ALPHACOMPARE];
        gp[lmtev::P_AREF][0] = float(ac & 0xFF);
        gp[lmtev::P_AREF][1] = float((ac >> 8) & 0xFF);
        for (int st = 0; st < stages; st++) {
            const RsxTex* t = stageTex[st];
            gp[lmtev::P_UVS + st][0] = t && t->pow2w ? float(t->w) / float(t->pow2w) : 1.0f;
            gp[lmtev::P_UVS + st][1] = t && t->pow2h ? float(t->h) / float(t->pow2h) : 1.0f;
        }
        {
            const uint32_t f0 = g.bp[BP_FOG0], f1 = g.bp[BP_FOG1], f2 = g.bp[BP_FOG2], f3 = g.bp[BP_FOG3];
            const int bs = int(f2 & 31);
            gp[lmtev::P_FOG][0] = ldexpf(fogFl(f0), bs);
            gp[lmtev::P_FOG][1] = ldexpf(float(f1 & 0xFFFFFF) / 8388638.0f, bs - 1);
            gp[lmtev::P_FOG][2] = fogFl(f3);
            const uint32_t fc = g.bp[BP_FOG_COLOR];
            gp[lmtev::P_FOGCOL][0] = float((fc >> 16) & 255) / 255.0f;
            gp[lmtev::P_FOGCOL][1] = float((fc >> 8) & 255) / 255.0f;
            gp[lmtev::P_FOGCOL][2] = float(fc & 255) / 255.0f;
        }
        genFpBind(*gfp, gp);
        s_tUpload += tbNow() - tGb0;
    } else {
        cellGcmSetFragmentProgram(prog->prog, prog->ucodeOffset);
    }
    const float zt = zTextureDepth();
    if (zt >= 0.0f) {
        float scale[4] = {sanef(xf.vp[0], 320.0f, 8.0f, 2048.0f, false), sanef(xf.vp[1], -240.0f, 8.0f, 2048.0f, true), 0.0f, 0.0f};
        float offset[4] = {sanef(xf.vp[3] - 342.0f, 320.0f, 0.0f, 4096.0f, false),
                           sanef(xf.vp[4] - 342.0f, 240.0f, 0.0f, 4096.0f, false), zt, 0.0f};
        if (partialViewport()) {
            offset[0] = squeezeX(offset[0]);
            scale[0] /= g_widescreen;
        }
        cellGcmSetViewport(0, 0, EFB_W, EFB_H, 0.0f, 1.0f, scale, offset);
    }

    const uint32_t primType = s_bclass == PRIM_TRIS ? CELL_GCM_PRIMITIVE_TRIANGLES
                              : s_bclass == PRIM_LINES ? CELL_GCM_PRIMITIVE_LINES
                                                       : CELL_GCM_PRIMITIVE_POINTS;
    if (!gvp && !s_segs.empty()) materialiseArena();
    const uint32_t nverts = s_bcount + s_arenaVerts;
    const uint32_t nidx = uint32_t(s_bidx.size()) + s_arenaIdx;
    if (nidx == 0 || nverts == 0) {
        resetBatch();
        return;
    }
    if (gvp) {
        gpuXfDraw(*gvp, xfSetup, primType);
        resetBatch();
        return;
    }
    s_xfPpuDraws++;
    // Transform into ring chunks (a batch larger than a chunk is drawn in vertex-range pieces;
    // indices crossing a piece boundary are dropped with a log — primitives stay far below this).
    if (nverts > kChunkVerts) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            lm_log("[rsx] batch of %u verts exceeds chunk %d: drawn in pieces", nverts, kChunkVerts);
        }
    }
    const float* lastVerts = 0;
    uint32_t lastPiece = 0;
    for (uint32_t baseV = 0; baseV < nverts; baseV += kChunkVerts) {
        const uint32_t pieceVerts = nverts - baseV > kChunkVerts ? kChunkVerts : nverts - baseV;
        Chunk chunkTmp;
        Chunk* ch = &chunkTmp;
        ringAlloc(pieceVerts, nidx, ch);
        const uint8_t* srcBase = &s_bdata[size_t(baseV) * s_bstride];
        const uint64_t tX0 = tbNow();
        if (baked)
            memcpy(ch->verts, &s_baked[size_t(baseV) * kOutFloats], size_t(pieceVerts) * kOutFloats * 4);
        else
            for (uint32_t i = 0; i < pieceVerts; i++)
                transformVertex(xf, srcBase + size_t(i) * s_bstride, ch->verts + size_t(i) * kOutFloats, true);
        s_tXform += tbNow() - tX0;
        s_nVerts += pieceVerts;
        const uint64_t tIx0 = tbNow();
        // Indices for this piece (rebased to the piece).
        uint32_t* pieceIdxCount = 0;
        (void)pieceIdxCount;
        static uint32_t s_pieceIdx[3 * kChunkVerts];
        uint32_t pc = 0;
        for (uint32_t i = 0; i < nidx; i++) {
            const uint32_t vi = s_bidx[i];
            if (vi >= baseV && vi < baseV + pieceVerts && pc < kChunkIdx) s_pieceIdx[pc++] = vi - baseV;
        }
        for (uint32_t i = 0; i < pc; i++) ch->idx[i] = uint16_t(s_pieceIdx[i]);
        s_tIdx += tbNow() - tIx0;
        if (s_bclass == PRIM_LINES && nidx > 0) {
            // Lines/points draw from the vertex array directly handled below via index array too.
        }
        if (g_dbgDrawn < 8 || (g_dbgDrawn >= 300 && g_dbgDrawn < 306) || s_zLogLeft > 0) {
            if (s_zLogLeft > 0) s_zLogLeft--;
            const float* v0 = ch->verts;
            lm_log("[rsx] draw #%u: verts %u idx %u stages %d ind %d zmode %08X cmode0 %08X pe %08X | vp %.1f %.1f %.1f %.1f %.1f %.1f | v0 clip %.3f %.3f %.3f %.3f col0 %.2f %.2f %.2f %.2f tc0 %.3f %.3f | tex0 %dx%d off %08X",
                   g_dbgDrawn, nverts, nidx, stages, withInd ? 1 : 0, g.bp[BP_ZMODE], g.bp[BP_CMODE0], g.bp[BP_PE_CONTROL],
                   (double)xf.vp[0], (double)xf.vp[1], (double)xf.vp[2], (double)xf.vp[3], (double)xf.vp[4], (double)xf.vp[5],
                   (double)v0[0], (double)v0[1], (double)v0[2], (double)v0[3], (double)v0[4], (double)v0[5], (double)v0[6],
                   (double)v0[7], (double)v0[12], (double)v0[13],
                   stageTex[0] ? stageTex[0]->w : -1, stageTex[0] ? stageTex[0]->h : -1, stageTex[0] ? stageTex[0]->offset : 0u);
        }
        if (dbgDrawMode()) dbgSolidFragment();
        const uint64_t tSb0 = tbNow();
        cellGcmSetInvalidateVertexCache();  // the PPU rewrote this ring chunk since the GPU last read it
        // Vertex arrays: ATTR0 pos, ATTR1/2 colours, ATTR3..10 texcoords (interleaved 44 floats).
        const uint32_t stride = kOutFloats * 4;
        cellGcmSetVertexDataArray(0, 0, stride, 4, CELL_GCM_VERTEX_F, CELL_GCM_LOCATION_MAIN, ch->vertsOff);
        cellGcmSetVertexDataArray(1, 0, stride, 4, CELL_GCM_VERTEX_F, CELL_GCM_LOCATION_MAIN, ch->vertsOff + 16);
        cellGcmSetVertexDataArray(2, 0, stride, 4, CELL_GCM_VERTEX_F, CELL_GCM_LOCATION_MAIN, ch->vertsOff + 32);
        for (int t = 0; t < 8; t++)
            cellGcmSetVertexDataArray(uint32_t(3 + t), 0, stride, 4, CELL_GCM_VERTEX_F, CELL_GCM_LOCATION_MAIN,
                                      ch->vertsOff + uint32_t((12 + t * 4) * 4));
        cellGcmSetDrawIndexArray(primType, pc, CELL_GCM_DRAW_INDEX_ARRAY_TYPE_16,
                                 CELL_GCM_LOCATION_MAIN, ch->idxOff);
        s_tSubmit += tbNow() - tSb0;
        g_dbgDrawn++;
        bumpEfbGen();
        lastVerts = ch->verts;
        lastPiece = pieceVerts;
    }
    if (s_traceOn) traceDraw(stages, nverts, lastPiece, lastVerts);
    resetBatch();
}

static void flushBatchImpl() {
    const bool had = !batchEmpty();
    const uint64_t t0 = tbNow();
    const uint32_t fn = g_lmRtFn;
    g_lmRtFn = 3;  // [prof] the back end submitting a batch
    flushBatchInner();
    g_lmRtFn = fn;
    if (had) { s_tFlush += tbNow() - t0; s_nFlush++; }
}

// ------------------------------------------------------------------ EFB copies
static void copyEfbTexture(uint32_t ctrl) {
    struct Mark {
        uint32_t old;
        Mark() : old(g_lmRtFn) { g_lmRtFn = 14; }
        ~Mark() { g_lmRtFn = old; }
    } mark;
    if (!initChunks()) return;
    const uint32_t src = g.bp[BP_COPY_SRC_TL], size = g.bp[BP_COPY_SRC_WH];
    int x = int(src & 0x3FF), y = int((src >> 10) & 0x3FF);
    int w = int(size & 0x3FF) + 1, h = int((size >> 10) & 0x3FF) + 1;
    const void* dest = g.copyDest;
    if (x + w > EFB_W) w = EFB_W - x;
    if (y + h > EFB_H) h = EFB_H - y;
    if (w < 1 || h < 1) return;
    const uint32_t fmt = ((ctrl >> 3) & 1) << 3 | ((ctrl >> 4) & 7);
    const bool zcopy = (g.bp[BP_PE_CONTROL] & 7) == 3;
    const bool half = (ctrl >> 9) & 1;
    int ow = half ? w / 2 : w, oh = half ? h / 2 : h;
    if (ow < 1) ow = 1;
    if (oh < 1) oh = 1;
    const uint32_t layout = copyLayout(fmt, zcopy);
    // Blit the EFB rectangle into the main-memory readback surface at native size.
    const uint32_t pitch = (uint32_t(ow) * 4 + 63) & ~63u;
    // The game's only depth copy is its shadow map (Z16 read as IA8): it is drawn on the GPU straight from the depth
    // buffer. LM_SHADOWS=0 (lm_env.txt) goes back to no shadows (every texel "far").
    static int s_shadows = -1;
    if (s_shadows < 0) {
        const char* e = getenv("LM_SHADOWS");
        s_shadows = (e && !atoi(e)) ? 0 : 1;
        lm_log("[rsx] shadows %s", s_shadows ? "on" : "off");
    }
    const bool shadowMap = zcopy && layout == 3 && s_shadows;
    static uint32_t s_copyLogs = 0;
    const bool gpuCopy = !zcopy;
    if (s_copyLogs < 12) {
        s_copyLogs++;
        lm_log("[rsx] copy tex #%u: rect %d,%d %dx%d -> %dx%d fmt %u layout %u z %d half %d dest %p gpu %d", s_copyLogs, x, y, w, h,
               ow, oh, fmt, layout, zcopy ? 1 : 0, half ? 1 : 0, dest, gpuCopy || shadowMap ? 1 : 0);
        lm_log_flush();  // if the GPU hangs below, the log shows the last copy
    }
    // Colour copies are drawn straight into a texture, and a skipped depth copy is a cleared one: no read-back, no
    // re-encoding into guest memory, no upload. LM_RSX_COPYRAM=1 (lm_env.txt) goes back to the old path.
    static int s_copyRam = -1;
    if (s_copyRam < 0) { const char* e = getenv("LM_RSX_COPYRAM"); s_copyRam = (e && atoi(e)) ? 1 : 0; }
    if (!s_copyRam) {
        static int s_zfill = -1;
        if (s_zfill < 0) { const char* e = getenv("LM_RSX_ZFILL"); s_zfill = e ? int(strtol(e, 0, 16) & 0xFF) : 0xFF; }
        uint32_t off = 0, tpitch = 0;
        bool needFill = false;
        if (rsxCopyTarget(dest, ow, oh, layout, zcopy && !shadowMap ? s_zfill : -1, &off, &tpitch, &needFill)) {
            if (!zcopy || needFill) {
                cellGcmSetWaitForIdle();  // earlier draws may still sample the previous copy
                setBlitSurface(off, tpitch, uint32_t(ow), uint32_t(oh), false, false);
                setViewportFull(uint32_t(ow), uint32_t(oh));
                if (shadowMap) {
                    blitEfbShadowZ(x, y, w, h);
                } else if (zcopy) {
                    cellGcmSetColorMask(CELL_GCM_COLOR_MASK_R | CELL_GCM_COLOR_MASK_G | CELL_GCM_COLOR_MASK_B | CELL_GCM_COLOR_MASK_A);
                    cellGcmSetClearColor(uint32_t(s_zfill) * 0x01010101u);
                    cellGcmSetClearSurface(CELL_GCM_CLEAR_R | CELL_GCM_CLEAR_G | CELL_GCM_CLEAR_B | CELL_GCM_CLEAR_A);
                } else {
                    cellGcmSetInvalidateTextureCache(CELL_GCM_INVALIDATE_TEXTURE);  // the EFB was just drawn to
                    blitEfbRect(x, y, w, h, false, true);
                    if (fmt == 4) {
                        // An RGB565 copy stores no alpha: sampled, it reads as 1. The copy here is A8R8G8B8 and took
                        // the EFB's alpha with it, which the mirrors use (TEXA picks texture or plain blue): the torch
                        // and the vacuum showed in them as flat blue shapes.
                        cellGcmSetColorMask(CELL_GCM_COLOR_MASK_A);
                        cellGcmSetClearColor(0xFF000000u);
                        cellGcmSetClearSurface(CELL_GCM_CLEAR_A);
                    }
                }
                setEfbSurface();
                cellGcmSetInvalidateTextureCache(CELL_GCM_INVALIDATE_TEXTURE);
            }
            bumpEfbGen();
            return;
        }
    }
    if (gpuCopy) {
        setBlitSurface(s_copySurfOff, pitch, uint32_t(ow), uint32_t(oh), false, true);
        setViewportFull(uint32_t(ow), uint32_t(oh));
        blitEfbRect(x, y, w, h, false, true);
        const uint64_t tF0 = tbNow();
        gpuFinish();
        s_tFinish += tbNow() - tF0;
        cacheInvalidate(s_copySurf, size_t(pitch) * oh);
        setEfbSurface();
    } else {
        static int s_zfill = -1;  // LM_RSX_ZFILL=00 (hex byte): what a skipped depth copy reads as (default FF = far)
        if (s_zfill < 0) { const char* e = getenv("LM_RSX_ZFILL"); s_zfill = e ? int(strtol(e, 0, 16) & 0xFF) : 0xFF; lm_log("[rsx] depth copy fill %02X", s_zfill); }
        if (s_copyLogs <= 3 && s_zLogLeft == 0) s_zLogLeft = 40;  // log the draws that use the depth copy
        memset(s_copySurf, s_zfill, size_t(pitch) * oh);
    }
    // Compact rows and encode into guest RAM (the always-write-back v1 path; the Xbox back end
    // defers this — see the note in rsx_gx.h).
    static uint8_t* rgba = 0;
    static size_t rgbaCap = 0;
    const size_t need = size_t(ow) * oh * 4;
    if (need > rgbaCap) {
        free(rgba);
        rgba = (uint8_t*)malloc(need);
        rgbaCap = need;
    }
    if (!rgba) return;
    if (pitch == uint32_t(ow) * 4) {
        memcpy(rgba, s_copySurf, need);
    } else {
        for (int row = 0; row < oh; row++)
            memcpy(rgba + size_t(row) * ow * 4, s_copySurf + size_t(row) * pitch, size_t(ow) * 4);
    }
    // The surface holds A,R,G,B bytes; the encoder and rsxRegisterCopy take R,G,B,A.
    for (size_t i = 0; i < size_t(ow) * oh; i++) {
        uint8_t* p = rgba + i * 4;
        const uint8_t a = p[0];
        p[0] = p[1];
        p[1] = p[2];
        p[2] = p[3];
        p[3] = a;
    }
    if (half) {
        // The blit sampled the full rectangle into ow x oh with point sampling at texel centres:
        // a half copy takes every second texel — the nearest blit above already stepped by the
        // surface size, so texels are the even ones picked by centre alignment; nothing to redo.
    }
    if (zcopy && layout == 3) {
        // Depth IA8 (Z16): encode<3> stores (A, R) from the texel; the depth words are
        // (I = z>>8, A = z&255): with our packed RGB (r=z>>16, g=z>>8&255), set A := g here
        // (R already holds z>>16 = the Z16 intensity's top byte).
        for (size_t i = 0; i < size_t(ow) * oh; i++) rgba[i * 4 + 3] = rgba[i * 4 + 1];
    }
    encodeTexture(rgba, layout, uint32_t(ow), uint32_t(oh), (uint8_t*)dest);
    rsxRegisterCopy(dest, rgba, ow, oh, layout);
    bumpEfbGen();
}

}  // namespace

}  // namespace rsx

// ------------------------------------------------------------------ batch contract (gx_internal.h)
using namespace rsx;  // flushBatchImpl and friends (the anonymous-namespace helpers above)
int g_lmHardReg = 0x1FF;  // gx_fifo.cpp: the register whose change is being reported (for the [perf] line)

void onStateChange() {
    RtMark mark(15);
    if (!batchEmpty()) {
        if (s_done) s_mergeEnd[g_lmHardReg & 0x1FF]++;
        flushBatchImpl();
    }
    g_lmHardReg = 0x1FF;
}

// A change that only affects the vertex transform, or C0's alpha (gx_fifo.cpp).
void onVertexStateChange() {
    RtMark mark(15);
    if (!batchEmpty() && !mergeCommit()) flushBatchImpl();
}

PrimClass primClass(uint8_t op) { return op >= 0xB8 ? PRIM_POINTS : op >= 0xA8 ? PRIM_LINES : PRIM_TRIS; }

uint8_t* primitiveBegin(uint8_t op, uint32_t n, uint32_t fmt, uint32_t stride) {
    const PrimClass cls = primClass(op);
    if (!batchEmpty() && (cls != s_bclass || fmt != s_bfmt || s_bcount + n > kMaxBatchVerts || (s_done && n > kMergeVerts)))
        flushBatchImpl();
    s_bclass = cls;
    s_bfmt = fmt;
    s_bstride = stride;
    s_bdata.resize(size_t(s_bcount + n) * stride);
    return &s_bdata[size_t(s_bcount) * stride];
}

uint32_t primitiveIndices(uint8_t op, uint32_t n, uint32_t base, uint32_t* w) {
    uint32_t* const w0 = w;
    switch (op & 0xF8) {
    case 0x80:
    case 0x88:  // quads
        for (uint32_t i = 0; i + 3 < n; i += 4) {
            *w++ = base + i;
            *w++ = base + i + 1;
            *w++ = base + i + 2;
            *w++ = base + i;
            *w++ = base + i + 2;
            *w++ = base + i + 3;
        }
        break;
    case 0x90:
        for (uint32_t i = 0; i + 2 < n; i += 3) {
            *w++ = base + i;
            *w++ = base + i + 1;
            *w++ = base + i + 2;
        }
        break;
    case 0x98:
        for (uint32_t i = 2; i < n; i++) {
            if (i & 1) {
                *w++ = base + i - 1;
                *w++ = base + i - 2;
            } else {
                *w++ = base + i - 2;
                *w++ = base + i - 1;
            }
            *w++ = base + i;
        }
        break;
    case 0xA0:
        for (uint32_t i = 2; i < n; i++) {
            *w++ = base;
            *w++ = base + i - 1;
            *w++ = base + i;
        }
        break;
    case 0xA8:
        for (uint32_t i = 0; i + 1 < n; i += 2) {
            *w++ = base + i;
            *w++ = base + i + 1;
        }
        break;
    case 0xB0:
        for (uint32_t i = 1; i < n; i++) {
            *w++ = base + i - 1;
            *w++ = base + i;
        }
        break;
    default:
        for (uint32_t i = 0; i < n; i++) *w++ = base + i;
        break;
    }
    return uint32_t(w - w0);
}

void primitiveEnd(uint8_t op, uint32_t n) {
    RtMark mark(12);
    if (!deviceReady() || n == 0) return;
    const uint32_t base = s_bcount;
    s_bcount += n;
    static std::vector<uint32_t> tmpIdx;
    tmpIdx.resize(size_t(n) * 3);
    const uint32_t k = primitiveIndices(op, n, base, tmpIdx.empty() ? (uint32_t*)0 : &tmpIdx[0]);
    const size_t at = s_bidx.size();
    s_bidx.resize(at + k);
    for (uint32_t i = 0; i < k; i++) s_bidx[at + i] = uint16_t(tmpIdx[i]);
    streamed(at, k);
}

void appendDecoded(PrimClass cls, uint32_t fmt, uint32_t stride, const uint8_t* verts, uint32_t n, const uint32_t* idx,
                   uint32_t nidx) {
    RtMark mark(12);
    if (!batchEmpty() && (cls != s_bclass || fmt != s_bfmt || s_bcount + n > kMaxBatchVerts || (s_done && n > kMergeVerts)))
        flushBatchImpl();
    s_bclass = cls;
    s_bfmt = fmt;
    s_bstride = stride;
    if (!deviceReady() || n == 0 || n > kMaxBatchVerts) return;
    const uint32_t base = s_bcount;
    s_bdata.resize(size_t(base + n) * stride);
    memcpy(&s_bdata[size_t(base) * stride], verts, size_t(n) * stride);
    s_bcount += n;
    const size_t at = s_bidx.size();
    s_bidx.resize(at + nidx);
    for (uint32_t i = 0; i < nidx; i++) s_bidx[at + i] = uint16_t(idx[i] + base);
    streamed(at, nidx);
}

bool arenaEnabled() {
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("LM_RSX_ARENA");
        const char* x = getenv("LM_RSX_GPUXF");
        on = ((e && !atoi(e)) || (x && !atoi(x))) ? 0 : 1;
    }
    return on && deviceReady() && initChunks() && s_arena;
}
uint32_t arenaGeneration() { return s_arenaGen; }
bool batchUsesArena() { return s_arenaIdx != 0; }

bool arenaUpload(const uint8_t* verts, uint32_t n, uint32_t stride, const uint32_t* idx, uint32_t nidx, ArenaRef& out) {
    if (!s_arena || !n || n > 65535u || !stride || stride > 255) return false;
    const uint32_t vb = (n * stride + 127) & ~127u, need = vb + ((nidx * 2 + 127) & ~127u);
    if (need > kArenaBytes / 8) return false;
    if (s_arenaUsed + need > uint32_t(kArenaBytes)) {  // full: start over once the RSX is done with it
        if (!batchEmpty()) flushBatchImpl();
        gpuFinish();
        s_arenaUsed = 0;
        s_arenaGen++;
        s_arenaWraps++;
    }
    memcpy(s_arena + s_arenaUsed, verts, size_t(n) * stride);
    uint16_t* o = (uint16_t*)(s_arena + s_arenaUsed + vb);
    for (uint32_t i = 0; i < nidx; i++) o[i] = uint16_t(idx[i]);
    out.gen = s_arenaGen;
    out.baseVertex = int32_t(s_arenaOff + s_arenaUsed);
    out.iOff = s_arenaOff + s_arenaUsed + vb;
    s_arenaUsed += need;
    return true;
}

void appendArena(PrimClass cls, uint32_t fmt, uint32_t stride, const ArenaRef& ref, uint32_t n, uint32_t nidx,
                 const uint8_t*) {
    RtMark mark(12);
    if (!batchEmpty() && (cls != s_bclass || fmt != s_bfmt || (s_done && n > kMergeVerts))) flushBatchImpl();
    s_bclass = cls;
    s_bfmt = fmt;
    s_bstride = stride;
    if (!deviceReady() || !n || !nidx) return;
    if (s_segs.empty() && !s_bidx.empty()) {
        const Seg first = {false, 0, 0, 0, uint32_t(s_bidx.size()), 0};
        s_segs.push_back(first);
    }
    const Seg s = {true, uint32_t(ref.baseVertex), uint32_t(ref.iOff), 0, nidx, n};
    s_segs.push_back(s);
    s_arenaVerts += n;
    s_arenaIdx += nidx;
}

// The CPU transform reads xfMem at flush time; the RSX transform keeps a copy in its constants (gpuXfBind).
void markXfMemDirty(uint32_t addr) {
    if (addr < 0x100)
        s_dirtyPos |= 1ULL << (addr >> 2);
    else if (addr - 0x400u < 0x60u)
        s_dirtyNrm |= 1u << ((addr - 0x400u) / 3);
    else if (addr >= 0x500)
        s_dirtyAux = true;
}

void flushBatch() { flushBatchImpl(); }

// ------------------------------------------------------------------ copies / peeks
void executeCopy(uint32_t ctrl) {
    if (!deviceReady()) {
        if ((ctrl >> 14) & 1) g_displayFrames++;
        return;
    }
    flushBatchImpl();
    const uint32_t src = g.bp[BP_COPY_SRC_TL], size = g.bp[BP_COPY_SRC_WH];
    int x = int(src & 0x3FF), y = int((src >> 10) & 0x3FF);
    int w = int(size & 0x3FF) + 1, h = int((size >> 10) & 0x3FF) + 1;
    const bool disp = (ctrl >> 14) & 1;
    const bool clear = (ctrl >> 11) & 1;
    if (x + w > EFB_W) w = EFB_W - x;
    if (y + h > EFB_H) h = EFB_H - y;
    if (w < 1 || h < 1) {
        if (disp) g_displayFrames++;
        return;
    }
    if (s_traceOn && !disp)
        lm_log("[trace] EFB copy after draw %d: rect %d,%d %dx%d ctrl %06X clear %d dest %p pe %06X", s_traceDraws, x, y, w, h,
               ctrl, clear ? 1 : 0, g.copyDest, g.bp[BP_PE_CONTROL]);
    if (disp) {
        const uint64_t tP0 = tbNow();
        const uint32_t rtMark = g_lmRtFn;
        g_lmRtFn = 16;  // [prof] present
        static int s_traceEnv = -1;
        if (s_traceEnv < 0) { const char* e = getenv("LM_RSX_TRACE"); s_traceEnv = (e && atoi(e)) ? 1 : 0; }
        if (s_traceOn) {  // the finished picture, before the clear
            efbBrightness(0);
            traceDump(999);
        }
        rsx::presentEfb(x, y, w, h);
        if (clear) rsx::clearRect(x, y, w, h);
        traceFrameEnd(s_traceEnv != 0);
        s_tPresent += tbNow() - tP0;
        g_lmRtFn = rtMark;
        g_displayFrames++;
        static int s_perfOn = -1;
        if (s_perfOn < 0) { const char* e = getenv("LM_RSX_STATS"); s_perfOn = (e && atoi(e)) ? 1 : 0; }
        static uint64_t s_perfLast = 0;
        if (s_perfOn && s_perfLast == 0) s_perfLast = tbNow();
        if (s_perfOn && (g_displayFrames % 120 == 0 || tbNow() - s_perfLast > 8ull * 79800000ull)) {
            static uint32_t s_perfFrame = 0;
            static uint64_t s_perfTime = 0;
            s_perfLast = tbNow();
            if (s_perfTime)
                lm_log("[perf] %.1f fps (%u frames in %.1f s) | transform: %u draws on the RSX, %u on the PPU, %u programs, %u failed, %u constant rows",
                       (double)(g_displayFrames - s_perfFrame) * 79800000.0 / (double)(s_perfLast - s_perfTime),
                       (unsigned)(g_displayFrames - s_perfFrame), (double)(s_perfLast - s_perfTime) / 79800000.0,
                       s_xfGpuDraws, s_xfPpuDraws, s_xfBuilt, s_xfFailed, s_xfConstRows);
            lm_log("[perf] arena: %u vertices drawn in place, %u KiB used, %u wraps", s_arenaDrawn, s_arenaUsed >> 10,
                   s_arenaWraps);
            s_arenaDrawn = 0;
            s_perfTime = s_perfLast;
            s_perfFrame = g_displayFrames;
            s_xfGpuDraws = s_xfPpuDraws = s_xfConstRows = 0;
            lm_log("[perf] report at display frame %u", (unsigned)g_displayFrames);
            const double ms = 1000.0 / 79800000.0;
            lm_log("[perf] ring wraps %u; last 120 frames, ms total: flush %.0f (transform %.0f, texture bind %.0f; %u flushes, %u verts) copyTex %.0f (%u, gpu wait %.0f) present %.0f",
                   s_ringWraps, (double)s_tFlush * ms, (double)s_tXform * ms, (double)s_tBind * ms, s_nFlush, s_nVerts, (double)s_tCopyTex * ms, s_nCopyTex,
                   (double)s_tFinish * ms, (double)s_tPresent * ms);
            lm_log("[perf]   cull modes (0 none,1 back,2 front,3 all) %u %u %u %u | zmode low5 bits: 01:%u 03:%u 05:%u 07:%u 09:%u 0B:%u 0D:%u 0F:%u 11:%u 13:%u 15:%u 17:%u 00:%u 10:%u",
                   g_cullHist[0], g_cullHist[1], g_cullHist[2], g_cullHist[3], g_zHist[1], g_zHist[3], g_zHist[5], g_zHist[7], g_zHist[9], g_zHist[0xB], g_zHist[0xD], g_zHist[0xF], g_zHist[0x11], g_zHist[0x13], g_zHist[0x15], g_zHist[0x17], g_zHist[0], g_zHist[0x10]);
            {
                uint32_t top[3] = {0, 0, 0};
                int at[3] = {0x1FF, 0x1FF, 0x1FF};
                for (int r = 0; r < 512; r++) {
                    uint32_t n = s_mergeEnd[r];
                    int reg = r;
                    for (int j = 0; j < 3; j++)
                        if (n > top[j]) {
                            const uint32_t tn = top[j];
                            const int tr = at[j];
                            top[j] = n;
                            at[j] = reg;
                            n = tn;
                            reg = tr;
                        }
                }
                lm_log("[perf]   merged: %u small draws into %u batches (%u verts); batches ended by register %03X:%u %03X:%u %03X:%u",
                       s_mergeDraws, s_mergeBatches, s_mergeVerts, at[0], top[0], at[1], top[1], at[2], top[2]);
                s_mergeDraws = s_mergeBatches = s_mergeVerts = 0;
                memset(s_mergeEnd, 0, sizeof(s_mergeEnd));
            }
            for (int i = 0; i < 4; i++) g_cullHist[i] = 0;
            for (int i = 0; i < 32; i++) g_zHist[i] = 0;
            lm_log("[perf]   generated fp: %u draws, %u programs built (%.0f ms), %u failed, %u killed by alpha test, %u uber draws for indirect texturing, program ring wraps %u",
                   s_genDraws, s_genBuilt, (double)s_tGenBuild * ms, s_genFailed, s_genKilled, s_genFallbackInd, s_fRingWraps);
            lm_log("[perf]   flush parts: applyState %.0f, tex bind %.0f, fp consts build %.0f upload %.0f, xf state %.0f, indices %.0f, submit %.0f | merged-draw transform %.0f (of which arena %.0f, setup %.0f)",
                   (double)s_tApply * ms, (double)s_tBind * ms, (double)s_tBuild * ms, (double)s_tUpload * ms, (double)s_tXfs * ms,
                   (double)s_tIdx * ms, (double)s_tSubmit * ms, (double)s_tMergeBake * ms,
                   (double)s_tMergeArena * ms, (double)s_tMergeSetup * ms);
            s_tApply = s_tXfs = s_tBuild = s_tUpload = s_tIdx = s_tSubmit = s_tMergeBake = s_tMergeSetup = s_tMergeArena = 0;
            for (int rank = 0; rank < 6; rank++) {
                std::map<uint64_t, TevCfg>::iterator best = s_tevStats.end();
                for (std::map<uint64_t, TevCfg>::iterator it = s_tevStats.begin(); it != s_tevStats.end(); ++it)
                    if (it->second.verts && (best == s_tevStats.end() || it->second.verts > best->second.verts)) best = it;
                if (best == s_tevStats.end()) break;
                const TevCfg& c = best->second;
                lm_log("[perf]   tev #%d: %u draws %u verts, %d stages, ind %d, z %05X cmode %05X |", rank + 1, c.count, c.verts, c.stages, c.nind,
                       c.zmode & 0xFFFFF, c.cmode & 0xFFFFF);
                for (int st = 0; st < c.stages && st < 8; st++) lm_log("[perf]        st%d ce %06X ae %06X ord %03X", st, c.ce[st], c.ae[st], c.ord[st]);
                best->second.verts = 0;
            }
            s_tevStats.clear();
            s_tFlush = s_tBind = s_tXform = s_tCopyTex = s_tPresent = s_tFinish = 0;
            s_nFlush = s_nVerts = s_nCopyTex = 0;
        }
        return;
    }
    const uint64_t tC0 = tbNow();
    rsx::copyEfbTexture(ctrl);
    s_tCopyTex += tbNow() - tC0;
    s_nCopyTex++;
    if (clear) rsx::clearRect(x, y, w, h);
}

uint32_t peekColor(int x, int y) { return rsx::peekColorImpl(x, y); }
uint32_t peekZ(int x, int y) { return rsx::peekZImpl(x, y); }

}  // namespace gx

// lm_gx_init lives in Source/gx/lm_gx_glue.cpp (shared with the Xbox 360 build): it calls
// gx::GXPC_SetMemBase and GXPC_InitAuto, both provided by rsx_gx_render.cpp.
