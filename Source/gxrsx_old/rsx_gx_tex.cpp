// RSX textures: GX textures decoded (gx::decodeTexture, xe_gx_codec.cpp) into an edge-extended
// pow2 RGBA canvas in main memory and converted to RSX swizzled layout in local memory with
// cellGcmSetConvertSwizzleFormat. Only level 0 is uploaded (v1: mipmapped GX textures sample
// without mips; see the stage sampler state below). EFB copies register their read-back RGBA
// here (rsxRegisterCopy) and serve exact-layout binds, as the Xbox back end's copy textures do.
#include "rsx_gx.h"
#include "../runtime/log.h"
#include "gx_internal.h"
#include <map>
#include <stdlib.h>
#include <string.h>

using namespace cell::Gcm;  // the implicit-context C++ cellGcm* functions, as in the SDK samples

namespace gx {
namespace rsx {

int nextPow2(int v) {
    int p = 1;
    while (p < v) p <<= 1;
    return p < 4 ? 4 : p;
}

// ------------------------------------------------------------------ cache
struct TexKey {
    const void* ptr;
    uint32_t fmt, w, h, tlutName, tlutFmt;
    bool operator<(const TexKey& o) const {
        if (ptr != o.ptr) return ptr < o.ptr;
        if (fmt != o.fmt) return fmt < o.fmt;
        if (w != o.w) return w < o.w;
        if (h != o.h) return h < o.h;
        if (tlutName != o.tlutName) return tlutName < o.tlutName;
        return tlutFmt < o.tlutFmt;
    }
    bool operator==(const TexKey& o) const {
        return ptr == o.ptr && fmt == o.fmt && w == o.w && h == o.h && tlutName == o.tlutName && tlutFmt == o.tlutFmt;
    }
};

struct TexEntry {
    RsxTex tex;
    uint64_t dataHash, tlutHash;
    uint32_t checkedClock;
    uint32_t checkedFrame;
    uint32_t bytes;  // RAM span of level 0 (+ tlut span handled at check time)
    bool hashAlways;
    TexEntry() : dataHash(0), tlutHash(0), checkedClock(0), checkedFrame(0), bytes(0), hashAlways(false) {}
};

static std::map<TexKey, TexEntry> s_cache;
static uint32_t s_gen = 1;
static uint32_t s_fmtUploads[16];  // textures decoded and uploaded, by GX format (logged from rsxTexInvalidateAll)
static uint32_t s_uploadsTotal = 0, s_invalidateCalls = 0;

// EFB-copy registry: guest destination -> uploaded copy texture + its GX layout/size.
struct CopyEntry {
    RsxTex tex;
    uint32_t layout, gw, gh, span;
    CopyEntry() : layout(0xFFFFFFFFu), gw(0), gh(0), span(0) {}
};
static std::map<const void*, CopyEntry> s_copies;

static RsxTex s_white;
static bool s_whiteReady = false;

static uint32_t tlutSpan(uint32_t fmt) { return fmt == 8 ? 32 : fmt == 9 ? 512 : fmt == 10 ? 0x8000 : 0; }

// Edge-extend the decoded w*h RGBA image into a pow2w*pow2h canvas (malloc'ed, caller frees):
// rows replicated right, then bottom rows replicated down. GX CLAMP then reads the real edge.
static uint8_t* makeCanvas(const uint8_t* rgba, int w, int h, int pow2w, int pow2h) {
    uint8_t* c = (uint8_t*)malloc(size_t(pow2w) * pow2h * 4);
    if (!c) return 0;
    for (int y = 0; y < pow2h; y++) {
        const uint8_t* srcRow = rgba + size_t(y < h ? y : h - 1) * w * 4;
        uint8_t* dstRow = c + size_t(y) * pow2w * 4;
        memcpy(dstRow, srcRow, size_t(w) * 4);
        for (int x = w; x < pow2w; x++) memcpy(dstRow + size_t(x) * 4, srcRow + size_t(w - 1) * 4, 4);
    }
    return c;
}

// Upload an edge-extended pow2 RGBA canvas (main memory) to a swizzled RSX local texture.
static bool uploadSwizzled(const uint8_t* canvas, int pow2w, int pow2h, RsxTex& out) {
    const uint32_t size = uint32_t(size_t(pow2w) * pow2h * 4);
    void* cpuPtr = 0;
    const uint32_t dstOff = allocLocal(size, 256, &cpuPtr);
    if (!dstOff || !cpuPtr) return false;
    // The GPU can only read main memory that is mapped: copy the canvas into the mapped staging buffer, queue the
    // transfer, and wait for it so the buffer (and the caller's canvas) can be reused at once.
    enum { kStageBytes = 4 * 1024 * 1024 };  // 1024x1024 RGBA, the largest GX texture
    static uint8_t* s_stage = 0;
    static uint32_t s_stageOff = 0;
    if (!s_stage) {
        s_stage = mainAlloc(kStageBytes, 1024, &s_stageOff);
        if (!s_stage) { texFailLog("[rsx] texture staging buffer allocation failed"); return false; }
    }
    if (size > uint32_t(kStageBytes)) { texFailLog("[rsx] texture %dx%d larger than the staging buffer", pow2w, pow2h); return false; }
    memcpy(s_stage, canvas, size);
    cellGcmSetConvertSwizzleFormat(dstOff, uint32_t(pow2w), uint32_t(pow2h), 0, 0,
                                   s_stageOff, uint32_t(pow2w * 4), 0, 0,
                                   uint32_t(pow2w), uint32_t(pow2h), 4,
                                   CELL_GCM_TRANSFER_MAIN_TO_LOCAL);
    gpuFinish();  // no-op while the device is still initialising: its last step drains the queue
    out.offset = dstOff;
    out.pow2w = pow2w;
    out.pow2h = pow2h;
    out.size = size;
    return true;
}

static void bindTextureUnit(int unit, const RsxTex& tex, const SamplerState& ss) {
    CellGcmTexture t;
    memset(&t, 0, sizeof(t));
    t.format = CELL_GCM_TEXTURE_A8R8G8B8 | CELL_GCM_TEXTURE_SZ | CELL_GCM_TEXTURE_NR;
    t.mipmap = 1;
    t.dimension = CELL_GCM_TEXTURE_DIMENSION_2;
    t.cubemap = CELL_GCM_FALSE;
    t.remap = CELL_GCM_REMAP_MODE(CELL_GCM_TEXTURE_REMAP_ORDER_XYXY,
                                  CELL_GCM_TEXTURE_REMAP_FROM_A, CELL_GCM_TEXTURE_REMAP_FROM_R,
                                  CELL_GCM_TEXTURE_REMAP_FROM_G, CELL_GCM_TEXTURE_REMAP_FROM_B,
                                  CELL_GCM_TEXTURE_REMAP_REMAP, CELL_GCM_TEXTURE_REMAP_REMAP,
                                  CELL_GCM_TEXTURE_REMAP_REMAP, CELL_GCM_TEXTURE_REMAP_REMAP);
    t.width = uint32_t(tex.pow2w);
    t.height = uint32_t(tex.pow2h);
    t.depth = 1;
    t.pitch = 0;
    t.location = CELL_GCM_LOCATION_LOCAL;
    t.offset = tex.offset;
    cellGcmSetTexture(uint32_t(unit), &t);
    cellGcmSetTextureControl(uint32_t(unit), CELL_GCM_TRUE, 0, 0, CELL_GCM_TEXTURE_MAX_ANISO_1);
    // The uber-shader does GX wrap (repeat/mirror in real uv, clamp via the canvas), so every
    // stage sampler clamps at the pow2 canvas edge.
    cellGcmSetTextureAddress(uint32_t(unit),
                             CELL_GCM_TEXTURE_CLAMP_TO_EDGE, CELL_GCM_TEXTURE_CLAMP_TO_EDGE,
                             CELL_GCM_TEXTURE_CLAMP_TO_EDGE,
                             CELL_GCM_TEXTURE_UNSIGNED_REMAP_NORMAL,
                             CELL_GCM_TEXTURE_ZFUNC_LESS, 0);
    cellGcmSetTextureFilter(uint32_t(unit), 0,
                            ss.minKind ? CELL_GCM_TEXTURE_LINEAR : CELL_GCM_TEXTURE_NEAREST,
                            ss.magLinear ? CELL_GCM_TEXTURE_LINEAR : CELL_GCM_TEXTURE_NEAREST,
                            CELL_GCM_TEXTURE_CONVOLUTION_QUINCUNX);
}

SamplerState rsxSamplerState(int map) {
    const uint32_t mode0 = g.bp[bpTexReg(BP_TX_MODE0, map)];
    SamplerState ss;
    ss.wrapS = int(mode0 & 3);
    ss.wrapT = int((mode0 >> 2) & 3);
    ss.magLinear = ((mode0 >> 4) & 1) != 0;
    const uint32_t mf = (mode0 >> 5) & 7;
    ss.minKind = (mf & 4) ? 1 : 0;  // GX mip bits: linear min filter (no mips uploaded in v1)
    ss.lodBias = float(int8_t((mode0 >> 9) & 0xFF)) / 32.0f;
    return ss;
}

RsxTex* rsxWhiteTex() {
    if (!s_whiteReady) {
        const uint8_t px[4] = {255, 255, 255, 255};
        uint8_t* canvas = makeCanvas(px, 1, 1, 4, 4);
        if (canvas) {
            s_white.w = s_white.h = 1;
            if (uploadSwizzled(canvas, 4, 4, s_white)) s_whiteReady = true;
            free(canvas);
        }
        if (!s_whiteReady) {
            // Last resort: a zero offset (binds whatever is at local 0); logged by the caller paths.
            s_white.offset = 0;
            s_white.pow2w = s_white.pow2h = 4;
            s_whiteReady = true;
        }
    }
    return &s_white;
}

RsxTex* rsxBindMap(int map, int unit, float* outW, float* outH) {
    const uint32_t mode0 = g.bp[bpTexReg(BP_TX_MODE0, map)];
    const uint32_t mode1 = g.bp[bpTexReg(BP_TX_MODE1, map)];
    const uint32_t img0 = g.bp[bpTexReg(BP_TX_IMAGE0, map)];
    const uint32_t tlutReg = g.bp[bpTexReg(BP_TX_TLUT, map)];
    const uint32_t w = (img0 & 0x3FF) + 1, h = ((img0 >> 10) & 0x3FF) + 1, fmt = (img0 >> 20) & 15;
    const uint8_t* ptr = g.texImage[map];
    *outW = float(w);
    *outH = float(h);
    const SamplerState ss = rsxSamplerState(map);
    (void)mode1;

    if (!ptr) {
        static int nNoImg = 0;
        if (nNoImg < 6) { nNoImg++; lm_log("[tex] map %d has no image (white bound), fmt %u %ux%u", map, fmt, w, h); }
        bindTextureUnit(unit, *rsxWhiteTex(), ss);
        return rsxWhiteTex();
    }

    // EFB copy? An exact layout/size read of a copy the back end wrote back serves its texture.
    std::map<const void*, CopyEntry>::iterator ct = s_copies.find(ptr);
    if (ct != s_copies.end() && ct->second.tex.offset && fmt == ct->second.layout && w == ct->second.gw &&
        h == ct->second.gh) {
        bindTextureUnit(unit, ct->second.tex, ss);
        return &ct->second.tex;
    }

    const bool ci = fmt == 8 || fmt == 9 || fmt == 10;
    TexKey key;
    key.ptr = ptr;
    key.fmt = fmt;
    key.w = w;
    key.h = h;
    key.tlutName = ci ? (tlutReg & 0x3FF) : 0;
    key.tlutFmt = ci ? ((tlutReg >> 10) & 3) : 0;
    const uint8_t* tlut = ci ? g.tlutMem + ((tlutReg & 0x3FF) << 9) : (const uint8_t*)0;
    uint32_t tlutBytes = tlutSpan(fmt);
    if (tlut && ((tlutReg & 0x3FF) << 9) + tlutBytes > TMEM_TLUT_SIZE)
        tlutBytes = TMEM_TLUT_SIZE - ((tlutReg & 0x3FF) << 9);

    TexEntry& e = s_cache[key];
    const uint32_t total = texLevelBytes(fmt, w, h);
    bool upload = e.tex.offset == 0;
    if (!upload) {
        const uint32_t now = g_displayFrames;
        const bool fresh = trustWriteStamps() && !e.hashAlways && unwrittenSince(ptr, total, e.checkedClock) &&
                           now - e.checkedFrame < kRecheckFrames &&
                           (tlut ? hashBytes(tlut, tlutBytes) : 0) == e.tlutHash;
        if (!fresh) {
            const uint64_t dh = hashBytes(ptr, total);
            const uint64_t th = tlut ? hashBytes(tlut, tlutBytes) : 0;
            if (dh != e.dataHash || th != e.tlutHash) {
                upload = true;
                if (trustWriteStamps() && !e.hashAlways && unwrittenSince(ptr, total, e.checkedClock))
                    e.hashAlways = true;  // changed with no stamp: always hash from now on
            }
            e.dataHash = dh;
            e.tlutHash = th;
            e.checkedClock = writeClock();
            e.checkedFrame = now;
            e.bytes = total;
        }
    }
    if (upload) {
        s_fmtUploads[fmt & 15]++;
        s_uploadsTotal++;
        const int pow2w = nextPow2((int)w), pow2h = nextPow2((int)h);
        uint8_t* rgba = (uint8_t*)malloc(size_t(w) * h * 4);
        if (rgba) decodeTexture(ptr, fmt, w, h, tlut, key.tlutFmt, rgba);
        {
            static int nUp = 0;
            if (rgba && nUp < 24) {
                nUp++;
                unsigned nz = 0, na = 0;
                const unsigned total = w * h;
                const unsigned step = total > 256 ? total / 256 : 1;
                for (unsigned i = 0; i < total; i += step) {
                    const uint8_t* p = rgba + size_t(i) * 4;
                    if (p[0] | p[1] | p[2]) nz++;
                    if (p[3]) na++;
                }
                const uint8_t* c = rgba + (size_t(h / 2) * w + w / 2) * 4;
                lm_log("[tex] upload map %d %ux%u fmt %u ptr %p src[0..3] %02X%02X%02X%02X | rgba[0] %02X%02X%02X%02X centre %02X%02X%02X%02X | sampled non-black %u alpha>0 %u of %u",
                       map, w, h, fmt, (const void*)ptr, ptr[0], ptr[1], ptr[2], ptr[3], rgba[0], rgba[1], rgba[2], rgba[3],
                       c[0], c[1], c[2], c[3], nz, na, (total + step - 1) / step);
            }
        }
        uint8_t* canvas = rgba ? makeCanvas(rgba, (int)w, (int)h, pow2w, pow2h) : 0;
        RsxTex tex;
        tex.w = (int)w;
        tex.h = (int)h;
        bool ok = canvas && uploadSwizzled(canvas, pow2w, pow2h, tex);
        free(rgba);
        free(canvas);
        if (!ok) {
            lm_log("[tex] upload %ux%u fmt %u failed (white)", w, h, fmt);
            bindTextureUnit(unit, *rsxWhiteTex(), ss);
            return rsxWhiteTex();
        }
        e.tex = tex;
        e.dataHash = hashBytes(ptr, total);
        e.tlutHash = tlut ? hashBytes(tlut, tlutBytes) : 0;
        e.checkedClock = writeClock();
        e.checkedFrame = g_displayFrames;
        e.bytes = total;
        e.hashAlways = false;
    }
    bindTextureUnit(unit, e.tex, ss);
    return &e.tex;
}

void rsxRegisterCopy(const void* dest, const uint8_t* rgba, int w, int h, uint32_t layout) {
    const int pow2w = nextPow2(w), pow2h = nextPow2(h);
    uint8_t* canvas = makeCanvas(rgba, w, h, pow2w, pow2h);
    if (!canvas) return;
    RsxTex tex;
    tex.w = w;
    tex.h = h;
    const bool ok = uploadSwizzled(canvas, pow2w, pow2h, tex);
    free(canvas);
    if (!ok) return;
    CopyEntry& c = s_copies[dest];
    c.tex = tex;
    c.layout = layout;
    c.gw = uint32_t(w);
    c.gh = uint32_t(h);
    c.span = texLevelBytes(layout, uint32_t(w), uint32_t(h));
}

bool rsxIsCopyTex(const void* addr) { return s_copies.find(addr) != s_copies.end(); }

void rsxTexInvalidateAll() {
    // The game calls GXInvalidateTexAll every frame; on the GameCube it only invalidates the GPU's texture cache, the
    // texture data stays in RAM. Dropping every decoded texture each time re-decoded and re-uploaded all of them each
    // frame (70% of the frame time). Now the cache stays: each entry is re-checked by content hash on its next bind
    // (as the header of gx_pc.h describes), and everything is dropped only when texture memory runs low.
    // EFB copies are kept too: CPU writes to their memory still invalidate them (rsxTexInvalidateRange).
    static uint32_t s_lastLogged = 0, s_logLines = 0;
    if (++s_invalidateCalls % 120 == 0 && s_uploadsTotal != s_lastLogged && s_logLines < 60) {
        s_lastLogged = s_uploadsTotal;
        s_logLines++;
        lm_log("[tex] %u uploads so far, by GX format 0-15: %u %u %u %u %u %u %u %u %u %u %u %u %u %u %u %u; %u KiB local free", s_uploadsTotal,
               s_fmtUploads[0], s_fmtUploads[1], s_fmtUploads[2], s_fmtUploads[3], s_fmtUploads[4], s_fmtUploads[5], s_fmtUploads[6],
               s_fmtUploads[7], s_fmtUploads[8], s_fmtUploads[9], s_fmtUploads[10], s_fmtUploads[11], s_fmtUploads[12],
               s_fmtUploads[13], s_fmtUploads[14], s_fmtUploads[15], localTexFreeBytes() >> 10);
    }
    enum { kMinFreeBytes = 40 * 1024 * 1024 };
    if (localTexFreeBytes() < uint32_t(kMinFreeBytes)) {
        static uint32_t s_resets = 0;
        if (s_resets++ < 8) lm_log("[tex] texture memory low (%u KiB free): cache dropped (#%u)", localTexFreeBytes() >> 10, s_resets);
        s_gen++;
        s_cache.clear();
        s_copies.clear();
        // The caller (textureInvalidateAll in the render back end) drained the GPU before this.
        localResetTextures();
        return;
    }
    for (std::map<TexKey, TexEntry>::iterator it = s_cache.begin(); it != s_cache.end(); ++it)
        it->second.checkedFrame = g_displayFrames - uint32_t(kRecheckFrames);  // forces the hash re-check on the next bind
}

void rsxTexInvalidateRange(const void* p, uint32_t n) {
    const uint8_t* lo = (const uint8_t*)p;
    const uint8_t* hi = lo + n;
    for (std::map<TexKey, TexEntry>::iterator it = s_cache.begin(); it != s_cache.end();) {
        const uint8_t* a = (const uint8_t*)it->first.ptr;
        if (a < hi && a + it->second.bytes > lo)
            it = s_cache.erase(it);
        else
            ++it;
    }
    for (std::map<const void*, CopyEntry>::iterator it = s_copies.begin(); it != s_copies.end();) {
        const uint8_t* a = (const uint8_t*)it->first;
        if (a < hi && a + it->second.span > lo)
            it = s_copies.erase(it);
        else
            ++it;
    }
}

void rsxTexInit() {
    s_cache.clear();
    s_copies.clear();
    s_whiteReady = false;
    s_gen = 1;
}

}  // namespace rsx
}  // namespace gx
