// Native versions of the game's hottest functions (the sampling profiler, runtime/prof.cpp). Same logic as the
// translated code, instruction by instruction; native C++ avoids the translated code's per-instruction costs on the
// Xenon (registers kept in the Ctx, condition-register bytes, interrupt checks), which make it several times slower
// than the GameCube for loops like these (knowledge base MC3-40: rewrite hot functions natively).
// LuigisMansion-X360, own code.
#include "../runtime/runtime.h"
#include "../runtime/log.h"

// Koga::ToolData::searchItemInfo(this, key) (PAL 800C01A8): the field whose name hash matches, or -1.
// Hash as the PAL code computes it: for each signed char, h = ((h << 8) + c) mod 33554393 (unsigned; the code does
// the modulo with a multiply-high by 4993 and the add fix-up, exact for every u32). Fields: 12 bytes from data+0x10,
// the hash first; the field count at data+4. Profile (Xenia, hall): ~19% of the game's code time with getValue.
// PS3: the answers are remembered per (table, key). The same few names are asked of the same tables thousands of
// times a frame (the ladder look-ups), and hashing a name costs a modulo per character. An entry is used only if the
// key's bytes, the table's field count and the hash at the remembered field are still the same.
namespace {
struct ToolHit {
    u32 data, key, n, h;
    s32 idx;
    u32 len;      // bytes compared, the final 0 included
    u8 name[24];
};
ToolHit s_toolHits[256];
}  // namespace
static s32 tooldata_search(u32 self, u32 key) {
    const u32 data = rd32(self + 4);
    const s32 n = (s32)rd32(data + 4);
    const bool cacheable = key >= 0x80000000u && key <= 0x81800000u - 24u;
    ToolHit& hit = s_toolHits[((data >> 5) ^ (key >> 2) ^ (key >> 10)) & 255u];
    if (cacheable && hit.data == data && hit.key == key && hit.n == (u32)n && memcmp(hostp(key), hit.name, hit.len) == 0 &&
        rd32(data + 16 + (u32)hit.idx * 12) == hit.h)
        return hit.idx;
    u32 h = 0;
    for (u32 p = key;; p++) {
        const s32 ch = (s32)(s8)rd8(p);
        if (!ch) break;
        h = (h << 8) + (u32)ch;
        h %= 33554393u;
    }
    for (s32 i = 0; i < n; i++)
        if (rd32(data + 16 + (u32)i * 12) == h) {
            if (cacheable) {
                const u8* k = hostp(key);
                u32 len = 0;
                while (len < 24 && k[len]) len++;
                if (len < 24) {
                    hit.data = data, hit.key = key, hit.n = (u32)n, hit.h = h, hit.idx = i, hit.len = len + 1;
                    memcpy(hit.name, k, len + 1);
                }
            }
            return i;
        }
    return -1;
}
HLE_FUNC(searchItemInfo__Q24Koga8ToolDataCFPCc) { c.r[3] = (u32)tooldata_search(c.r[3], c.r[4]); }

// Koga::ToolData::getValue(this, entry, key, u32* out) (PAL 800BFED4): the field's word of that entry, masked and
// shifted (a shift of 32 or more gives 0, as srw does); returns 1, or 0 when the field does not exist. Its callers
// were 5.8% of the game's time on the console (0.2.4 profile).
HLE_FUNC(getValue__Q24Koga8ToolDataCFiPCcPUl) {
    const u32 self = c.r[3], entry = c.r[4], out = c.r[6];
    const s32 idx = tooldata_search(self, c.r[5]);
    if (idx < 0) { c.r[3] = 0; return; }
    const u32 data = rd32(self + 4);
    const u32 field = data + 16 + (u32)idx * 12;
    const u32 word = rd32(data + rd32(data + 8) + (u32)((s32)entry * (s32)rd32(data + 12)) + rd16(field + 8));
    const u32 sh = rd8(field + 10) & 63;
    wr32(out, sh & 32 ? 0u : (word & rd32(field + 4)) >> sh);
    c.r[3] = 1;
}

// The object-list search at PAL 8009AEA4 (no name in the matched symbols): gets the enemy manager's list
// (Koga::EnManager::fn_800E98E0, PAL 800ECD0C, writes begin/end into an 8-byte struct) and walks its 16-byte entries:
// the first of type 2 (+4) whose object (+0) has `obj` at +0x808 (unkEnManager1::fn_800E9C5C, PAL 800ED088);
// returns that entry's object, or 0. Called for many objects every frame: ~19% of the game's code time (Xenia, hall).
// LM360 (0.3.12): 0.3.11 console profile, 5-7% of the game thread here (counted under 800ECD0C, the last function this
// HLE entered). The list getter is inlined: 800ECD0C loads the manager (r13 + 3368) and its list (+8) and 800E8E50
// writes begin = list + 4, end = list + 2052 (128 entries). Their only other effect is stack below sp, which nothing
// reads after the original returns. In MEM1 the entries are read straight from host memory.
HLE_FUNC(fn_8009AEA4) {
    const u32 obj = c.r[3];
    const u32 list = rd32(rd32(c.r[13] + 3368u) + 8u);
    const u32 begin = list + 4u, end = list + 2052u;
    if (begin >= 0x80000000u && end <= 0x81800000u && end > begin) {
        const u8* q = hostp(begin);
        const u8* const qe = q + (end - begin);
        for (; q != qe; q += 16) {
            if (LM_BE32(*(const u32*)(q + 4)) != 2) continue;
            const u32 e = LM_BE32(*(const u32*)q);
            if ((e ? rd32(e + 2056) : 0u) == obj) break;
        }
        c.r[3] = q != qe ? LM_BE32(*(const u32*)q) : 0u;
        return;
    }
    u32 p = begin;
    for (; p != end; p += 16) {
        if (rd32(p + 4) != 2) continue;
        const u32 e = rd32(p);
        if ((e ? rd32(e + 2056) : 0u) == obj) break;
    }
    c.r[3] = p != end ? rd32(p) : 0u;
}

// JKRArchive::CArcName::store(name) / store(name, endChar) (PAL 801D72EC / 801D738C): the archive path lookups
// (getResource by name) lower-case every name with MSL tolower, ~4% of the game's code time after the two above.
// Same logic as the Sunshine decomp's JKRArchivePri.cpp (knowledge base, sms-xenon-languages) and the PAL code:
// u16 hash @0 = tolower(c) + hash * 3, u16 length @2, up to 32 characters from +4 then a 0. MSL tolower: -1 stays -1,
// else the byte from its table at 8021CAA0 (indexed by c & 0xFF).
static u32 lm_tolower(s32 ch) { return ch == -1 ? 0xFFFFFFFFu : rd8(0x8021CAA0u + ((u32)ch & 0xFF)); }
static u32 arcname_store(u32 self, u32 name, bool stopAt, s32 endChar) {
    u32 hash = 0, len = 0;
    for (;; name++) {
        const s32 ch = (s32)(s8)rd8(name);
        if (!ch || (stopAt && ch == endChar)) break;
        const u32 lc = lm_tolower(ch);
        hash = (lc + hash * 3) & 0xFFFF;
        if ((s32)len < 32) { wr8(self + 4 + len, (u32)(s32)(s8)lc); len++; }
    }
    wr16(self, hash);
    wr16(self + 2, len);
    wr8(self + 4 + len, 0);
    return name;
}
HLE_FUNC(store__Q210JKRArchive8CArcNameFPCc) { arcname_store(c.r[3], c.r[4], false, 0); }
HLE_FUNC(store__Q210JKRArchive8CArcNameFPCcc) {
    const u32 end = arcname_store(c.r[3], c.r[4], true, (s32)(s8)c.r[5]);
    c.r[3] = rd8(end) ? end + 1 : 0u;
}

// JKRArchive::findTypeResource(this, type, name) (PAL 801D6FD4): the archive's directory node of that type (16-byte
// nodes; the count at info+0), then its 20-byte file entries: the first whose u16 hash (+2) equals the lower-cased
// name's and whose string (string table + (word@+4 & 0xFFFFFF)) equals it. Same as the Sunshine decomp's
// JKRArchivePri.cpp and the PAL code (isSameName: hash, then strcmp == 0). 4.8% of the console's game time (0.2.4).
HLE_FUNC(findTypeResource__10JKRArchiveCFUlPCc) {
    const u32 self = c.r[3], type = c.r[4], name = c.r[5];
    c.r[3] = 0;
    if (!type) return;
    char str[33];
    u32 hash = 0, len = 0;
    for (u32 p = name;; p++) {
        const s32 ch = (s32)(s8)rd8(p);
        if (!ch) break;
        const u32 lc = lm_tolower(ch);
        hash = (lc + hash * 3) & 0xFFFF;
        if ((s32)len < 32) str[len++] = (char)(s8)lc;
    }
    str[len] = 0;
    const u32 info = rd32(self + 68), dirs = rd32(self + 72);
    const u32 n = rd32(info);
    u32 node = 0;
    for (u32 i = 0; i < n; i++)
        if (rd32(dirs + i * 16) == type) { node = dirs + i * 16; break; }
    if (!node) return;
    const u32 strtab = rd32(self + 80);
    const s32 num = (s32)rd16(node + 10);
    u32 e = rd32(self + 76) + rd32(node + 12) * 20;
    for (s32 i = 0; i < num; i++, e += 20) {
        if (rd16(e + 2) != hash) continue;
        u32 q = strtab + (rd32(e + 4) & 0xFFFFFF);
        u32 k = 0;
        for (;; k++) {
            const u32 a = rd8(q + k), b = (u8)str[k];
            if (a != b) break;
            if (!a) { c.r[3] = e; return; }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// PS3: the matrix functions the profiler shows in the mansion (PSMTXConcat, and WriteMTXPS*, which send a matrix
// to the write-gather pipe one translated paired-single store at a time, each through five calls).
//
// Each one is checked on the console against its translated body for its first calls; the translated result is the
// one used while checking, and a real difference turns the native version off (a "[mtx]" line in lm360.log).
// LM_NATIVE_MTX=0 in lm_env.txt: translated code only.
#if defined(LM_PS3)
extern "C" char* getenv(const char*);
#endif
extern void (*g_wgpipeSink)(u32 value, int size);       // runtime/mmio.cpp
void lm_gx_pipe_words(const u32* w, u32 n);             // gx/lm_gx_glue.cpp
u8* lm_locked_cache();                                   // runtime/ppc_runtime.cpp

namespace {
enum { kChecks = 1000, kReport = 500000 };
struct Native {
    const char* name;
    u32 calls;
    u32 differ;  // checked calls whose result differed at all (rounding)
    u32 locked;  // calls with a matrix in the locked cache
    int hook;    // index in the hook table, -1 until looked up
    bool off;
};

bool native_enabled() {
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("LM_NATIVE_MTX");
        on = !(e && e[0] == '0');
    }
    return on != 0;
}

// The translated body. NOT hook_call_original: that one finds the hook by name (hundreds of strcmp) on every call,
// which made the first native version slower than no native version at all.
void original(Ctx& c, Native& f) {
    if (f.hook < 0) {
        for (u32 i = 0; i < g_hookCount; i++)
            if (strcmp(g_hookTable[i].name, f.name) == 0) {
                f.hook = (int)i;
                break;
            }
        if (f.hook < 0) lm_fatal("[mtx] no hook %s", f.name);
    }
    const u8 was = g_hookBusy[f.hook];
    g_hookBusy[f.hook] = 1;
    guest_call(c, g_hookTable[f.hook].addr);
    g_hookBusy[f.hook] = was;
}

// Host pointer to `bytes` of guest memory, big-endian as the guest sees it: MEM1, or the locked cache at 0xE0000000
// (the game builds most of its matrices there). 0: anything else.
LM_INLINE u8* span(u32 a, u32 bytes) {
    if (a & 3u) return 0;
    if (!is_slow(a)) return hostp(a);
    const u32 at = a & (kLockedCacheSize - 1);
    if ((a >> 28) == 0xE && at + bytes <= (u32)kLockedCacheSize) return lm_locked_cache() + at;
    return 0;
}

void counted(Native& f, bool locked) {
    f.calls++;
    if (locked) f.locked++;
    if (f.calls == kChecks && !f.off)
        lm_log("[mtx] %s: %u calls checked against the translated code, %u with rounding differences: native", f.name,
               (u32)kChecks, f.differ);
    if (f.calls % kReport == 0)
        lm_log("[mtx] %s: %u calls, %u with a matrix in the locked cache", f.name, f.calls, f.locked);
}

// a, b, ab: 3x4 row-major. The fused single-precision operations of the SDK's PSMTXConcat, in its order.
void concat(const float* a, const float* b, float* ab) {
    float r[12];
    for (int i = 0; i < 3; i++) {
        const float a0 = a[i * 4], a1 = a[i * 4 + 1], a2 = a[i * 4 + 2], a3 = a[i * 4 + 3];
        for (int j = 0; j < 4; j++) {
            float t = b[j] * a0;
            t = __builtin_fmaf(b[4 + j], a1, t);  // explicit: which product is fused matters
            t = __builtin_fmaf(b[8 + j], a2, t);
            r[i * 4 + j] = t;
        }
        r[i * 4 + 2] = __builtin_fmaf(0.0f, a3, r[i * 4 + 2]);
        r[i * 4 + 3] = r[i * 4 + 3] + a3;
    }
    for (int k = 0; k < 12; k++) ab[k] = r[k];
}

u32 s_capture[16], s_captured = 0;
void capture_pipe(u32 v, int size) {
    if (size == 4 && s_captured < 16) s_capture[s_captured] = v;
    s_captured++;
}

// WriteMTXPS*: `n` words from src (each offs[k] words in) to the pipe at dst.
void write_mtx(Ctx& c, Native& f, const u8* offs, u32 n) {
    const u32 src = c.r[3], dst = c.r[4];
    const u32* p = (const u32*)span(src, (offs[n - 1] + 1) * 4u);
    if (f.off || !p || !native_enabled() || (c.gqr[0] & 0x00070007u) || dst - 0xCC008000u >= 32u || !g_wgpipeSink) {
        original(c, f);
        return;
    }
    u32 w[16];
    for (u32 k = 0; k < n; k++) w[k] = p[offs[k]];
    if (f.calls >= kChecks) {
        lm_gx_pipe_words(w, n);
        counted(f, is_slow(src));
        return;
    }
    void (*const sink)(u32, int) = g_wgpipeSink;
    s_captured = 0;
    g_wgpipeSink = capture_pipe;
    original(c, f);
    g_wgpipeSink = sink;
    bool same = s_captured == n;
    for (u32 k = 0; same && k < n; k++) same = s_capture[k] == w[k];
    if (!same) {
        f.off = true;
        lm_log("[mtx] %s: the translated code wrote %u words, not the native %u (call %u): native off", f.name, s_captured, n,
               f.calls);
    }
    for (u32 k = 0; k < s_captured && k < 16; k++) sink(s_capture[k], 4);
    counted(f, is_slow(src));
}

const u8 kRows3x4[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};  // also 3x3 (first 9) and 4x2 (first 8)
const u8 k3x3from3x4[9] = {0, 1, 2, 4, 5, 6, 8, 9, 10};
Native s_concat = {"PSMTXConcat", 0, 0, 0, -1, false}, s_w43 = {"WriteMTXPS4x3", 0, 0, 0, -1, false},
       s_w33f = {"WriteMTXPS3x3from3x4", 0, 0, 0, -1, false}, s_w33 = {"WriteMTXPS3x3", 0, 0, 0, -1, false},
       s_w42 = {"WriteMTXPS4x2", 0, 0, 0, -1, false};
}  // namespace

HLE_FUNC(PSMTXConcat) {
    const u32 pa = c.r[3], pb = c.r[4], pab = c.r[5];
    Native& f = s_concat;
    const float* a = (const float*)span(pa, 48);
    const float* b = (const float*)span(pb, 48);
    float* ab = (float*)span(pab, 48);
    if (f.off || !a || !b || !ab || !native_enabled() || (c.gqr[0] & 0x00070007u)) {
        original(c, f);
        return;
    }
    const bool locked = is_slow(pa) || is_slow(pb) || is_slow(pab);
    if (f.calls >= kChecks) {
        concat(a, b, ab);
        counted(f, locked);
        return;
    }
    float mine[12];
    concat(a, b, mine);
    original(c, f);
    if (memcmp(mine, ab, sizeof mine) != 0) {
        f.differ++;
        for (int k = 0; k < 12; k++) {
            const float x = mine[k], y = ab[k];
            if (x != x && y != y) continue;
            if (!(fabsf(x - y) <= 1e-4f * (fabsf(x) + fabsf(y)) + 1e-3f) && !f.off) {
                f.off = true;
                lm_log("[mtx] PSMTXConcat: element %d is %g, the translated code gives %g (call %u): native off", k, x, y,
                       f.calls);
            }
        }
    }
    counted(f, locked);
}
HLE_FUNC(WriteMTXPS4x3) { write_mtx(c, s_w43, kRows3x4, 12); }
HLE_FUNC(WriteMTXPS3x3from3x4) { write_mtx(c, s_w33f, k3x3from3x4, 9); }
HLE_FUNC(WriteMTXPS3x3) { write_mtx(c, s_w33, kRows3x4, 9); }
HLE_FUNC(WriteMTXPS4x2) { write_mtx(c, s_w42, kRows3x4, 8); }
