// See lm_xf.h. The arithmetic follows transformVertex / litChannel / emitLightCpu step by step.
#include "lm_xf.h"

#include <math.h>
#include <string.h>

namespace lmxf {

using namespace gfx::vp;

bool Key::operator<(const Key& o) const { return memcmp(w, o.w, sizeof(w)) < 0; }

// key words
enum { K_FMT = 0, K_COUNTS = 1, K_CHAN = 2 /* 4 words */, K_GEN = 6 /* 8 words */, K_NORM = 14 };

bool makeKey(const Setup& s, uint32_t fmt, Key& key) {
    memset(&key, 0, sizeof(key));
    key.w[K_FMT] = fmt;
    key.w[K_COUNTS] = s.numTexGens | (s.numChans << 4) | (s.dualTex << 8);
    for (int i = 0; i < 4; i++) {
        const uint32_t c = uint32_t(i & 1);
        key.w[K_CHAN + i] = c < s.numChans ? s.chanCtrl[i] : 0;
    }
    for (uint32_t i = 0; i < s.numTexGens && i < 8; i++) {
        const uint32_t tg = s.texgen[i];
        const uint32_t type = (tg >> 4) & 7, row = (tg >> 7) & 31;
        if (type == 0 && (row == 3 || row == 4)) return false;
        key.w[K_GEN + i] = tg & 0x7FFF;
        if (s.dualTex && type == 0 && ((s.postF[i] >> 8) & 1)) key.w[K_NORM] |= 1u << i;
    }
    return true;
}

namespace {

// temporaries
enum {
    R_IDX_A = 0, R_IDX_B = 1, R_IDX_C = 2, R_VIEW = 3, R_MODEL = 4, R_NRM = 5, R_ACC = 6,
    R_CHAN0 = 7, /* 8 */
    R_FACTOR0 = 9, R_FACTOR_END = 17, R_FACTOR_SPARE = 17,
    R_S0 = 18, R_S1 = 19, R_S2 = 20, R_S3 = 21, R_SRC = 22, R_TPOST = 23,
    R_TC0 = 24 /* .. 31 */
};

struct Gen {
    Builder b;
    int factorReg[8][16];
    int nextFactor;
    Gen() : nextFactor(R_FACTOR0) { memset(factorReg, 0, sizeof(factorReg)); }

    // num / max(den, 1e-30) with num clamped to >= 0, from R_S2.x and R_S2.y into rf.x
    void attenuate(int rf) {
        b.max(DT(R_S2, M_Y), T(R_S2)("y"), C(C_MISC1)("x"));
        b.rcp(DT(R_S2, M_Y), T(R_S2)("y"));
        b.max(DT(R_S2, M_X), T(R_S2)("x"), C(C_MISC0)("x"));
        b.mul(DT(rf, M_X), T(R_S2)("x"), T(R_S2)("y"));
    }

    // attenuation x diffuse term of light l for one control word, in some temporary's x
    Src factor(int l, uint32_t ctrl) {
        const int diff = int((ctrl >> 7) & 3);
        const bool attn = ((ctrl >> 9) & 1) != 0, spot = ((ctrl >> 10) & 1) != 0;
        const int mode = (attn ? 1 : 0) | (spot && attn ? 2 : 0) | (diff << 2);
        if (factorReg[l][mode]) return T(factorReg[l][mode])("x");
        int rf = R_FACTOR_SPARE;
        if (nextFactor < R_FACTOR_END) {
            rf = nextFactor++;
            factorReg[l][mode] = rf;
        }
        const int L = C_LIGHTS + l * 6;
        const Src zero = C(C_MISC0)("x"), one = C(C_MISC0)("y");
        Src dir;
        if (attn && !spot) { // specular: towards the light's position; attenuation from N . half angle (its dir)
            b.dp3(DT(R_S0, M_X), T(R_NRM), C(L + 5));
            b.dp3(DT(R_S0, M_Y), T(R_NRM), C(L + 4));
            b.max(DT(R_S0, M_Y), T(R_S0)("y"), zero);
            b.slt(DT(R_S0, M_Z), zero, T(R_S0)("x"));
            b.mul(DT(R_S0, M_W), T(R_S0)("y"), T(R_S0)("z"));
            b.mov(DT(R_S1, M_X), one);
            b.mov(DT(R_S1, M_Y), T(R_S0)("w"));
            b.mul(DT(R_S1, M_Z), T(R_S0)("w"), T(R_S0)("w"));
            b.dp3(DT(R_S2, M_X), T(R_S1), C(L + 1));
            b.dp3(DT(R_S2, M_Y), T(R_S1), C(L + 2));
            attenuate(rf);
            dir = C(L + 5);
        } else {
            b.add(DT(R_S3, M_XYZ), C(L + 3), -T(R_VIEW));
            b.dp3(DT(R_S0, M_X), T(R_S3), T(R_S3)); // d^2
            b.max(DT(R_S0, M_Y), T(R_S0)("x"), C(C_MISC1)("x"));
            b.rsq(DT(R_S0, M_Y), T(R_S0)("y"));
            b.mul(DT(R_S3, M_XYZ), T(R_S3), T(R_S0)("y"));
            dir = T(R_S3);
            if (attn) { // spot
                b.mul(DT(R_S0, M_Z), T(R_S0)("x"), T(R_S0)("y")); // d
                b.dp3(DT(R_S0, M_W), T(R_S3), C(L + 4));
                b.max(DT(R_S0, M_W), T(R_S0)("w"), zero);
                b.mov(DT(R_S1, M_X), one);
                b.mov(DT(R_S1, M_Y), T(R_S0)("w"));
                b.mul(DT(R_S1, M_Z), T(R_S0)("w"), T(R_S0)("w"));
                b.dp3(DT(R_S2, M_X), T(R_S1), C(L + 1));
                b.mov(DT(R_S1, M_Y), T(R_S0)("z"));
                b.mov(DT(R_S1, M_Z), T(R_S0)("x"));
                b.dp3(DT(R_S2, M_Y), T(R_S1), C(L + 2));
                attenuate(rf);
            } else {
                b.mov(DT(rf, M_X), one);
            }
        }
        if (diff) {
            b.dp3(DT(R_S0, M_X), T(R_NRM), dir);
            if (diff != 1) b.max(DT(R_S0, M_X), T(R_S0)("x"), zero);
            b.mul(DT(rf, M_X), T(rf)("x"), T(R_S0)("x"));
        }
        return T(rf)("x");
    }
};

const char* const kComp[4] = {"x", "y", "z", "w"};

} // namespace

bool build(const Key& key, gfx::VertexProgram& out, const char** error) {
    const uint32_t fmt = key.w[K_FMT];
    const uint32_t numTexGens = key.w[K_COUNTS] & 15;
    const uint32_t numChans = (key.w[K_COUNTS] >> 4) & 15;
    const bool dual = ((key.w[K_COUNTS] >> 8) & 1) != 0;
    const bool hasNrm = (fmt & F_NRM) != 0;

    Gen g;
    Builder& b = g.b;
    const Src zero = C(C_MISC0)("x"), one = C(C_MISC0)("y");

    // matrix indices: bytes read as 0-1 (* 255 + 0.5), or the XF defaults
    const int idxReg[3] = {R_IDX_A, R_IDX_B, R_IDX_C};
    const int idxAttr[3] = {A_MTXA, A_MTXB, A_MTXC};
    for (int i = 0; i < 3; i++) {
        if (i == 1 && numTexGens <= 3) break;
        if (i == 2 && numTexGens <= 7) break;
        if (fmt & F_MTX) b.mad(DT(idxReg[i]), V(idxAttr[i]), C(C_MISC0)("w"), C(C_MISC0)("z"));
        else b.mov(DT(idxReg[i]), C(C_DEFIDX + i));
    }

    // position
    b.mov(DT(R_MODEL, M_XYZ), V(A_POS));
    b.mov(DT(R_MODEL, M_W), one);
    b.arl(T(R_IDX_A)("x"));
    b.dp4(DT(R_VIEW, M_X), CRel(C_MIRROR + 0), T(R_MODEL));
    b.dp4(DT(R_VIEW, M_Y), CRel(C_MIRROR + 1), T(R_MODEL));
    b.dp4(DT(R_VIEW, M_Z), CRel(C_MIRROR + 2), T(R_MODEL));
    b.mov(DT(R_VIEW, M_W), one);

    // normal, normalised; (0, 0, 1) if it comes out zero
    if (hasNrm) b.mov(DT(R_S3, M_XYZ), V(A_NRM));
    else b.mov(DT(R_S3, M_XYZ), C(C_MISC1)("zzw"));
    b.dp3(DT(R_NRM, M_X), CRel(C_NMIRROR + 0), T(R_S3));
    b.dp3(DT(R_NRM, M_Y), CRel(C_NMIRROR + 1), T(R_S3));
    b.dp3(DT(R_NRM, M_Z), CRel(C_NMIRROR + 2), T(R_S3));
    b.dp3(DT(R_S0, M_X), T(R_NRM), T(R_NRM));
    b.max(DT(R_S0, M_Y), T(R_S0)("x"), C(C_MISC1)("x"));
    b.rsq(DT(R_S0, M_Y), T(R_S0)("y"));
    b.mul(DT(R_NRM, M_XYZ), T(R_NRM), T(R_S0)("y"));
    b.sge(DT(R_S0, M_Z), zero, T(R_S0)("x"));
    b.add(DT(R_NRM, M_Z), T(R_NRM)("z"), T(R_S0)("z"));

    for (int c = 0; c < 4; c++) b.dp4(DO(O_HPOS, 8 >> c), C(C_PROJ + c), T(R_VIEW));
    // tc0.w = depth 0..1, tc1.w = clip w
    b.dp4(DT(R_S0, M_X), C(C_ZRAW), T(R_VIEW));
    b.dp4(DT(R_S0, M_Y), C(C_PROJ + 3), T(R_VIEW));
    b.mov(DO(O_TEX0 + 1, M_W), T(R_S0)("y"));
    b.seq(DT(R_S0, M_Z), T(R_S0)("y"), zero);
    b.add(DT(R_S0, M_W), T(R_S0)("y"), T(R_S0)("z"));
    b.rcp(DT(R_S0, M_W), T(R_S0)("w"));
    b.sne(DT(R_S0, M_Z), T(R_S0)("y"), zero);
    b.mul(DT(R_S0, M_X), T(R_S0)("x"), T(R_S0)("w"));
    b.mul(DT(R_S0, M_X), T(R_S0)("x"), T(R_S0)("z"));
    b.mad(DT(R_S0, M_X), T(R_S0)("x"), C(C_ZW)("y"), C(C_ZW)("x"));
    b.mov(DO(O_TEX0 + 0, M_W), T(R_S0)("x"));

    // colour channels
    for (uint32_t c = 0; c < 2; c++) {
        const Src vtx = (fmt & (F_CLR0 << c)) ? V(A_CLR0 + int(c)) : C(C_MISC0)("yyyy");
        if (c >= numChans) {
            b.mov(DT(R_CHAN0 + c), C(C_MISC0)("xxxx"));
        } else {
            for (int part = 0; part < 2; part++) {
                const uint32_t ctrl = key.w[K_CHAN + part * 2 + c];
                const int mask = part ? M_W : M_XYZ;
                const Src mat = (ctrl & 1) ? vtx : C(C_CHAN + 2 + int(c));
                if (!(ctrl & 2)) {
                    b.mov(DT(R_CHAN0 + c, mask), mat);
                    continue;
                }
                b.mov(DT(R_ACC, mask), (ctrl & 64) ? vtx : C(C_CHAN + int(c)));
                const uint32_t lights = ((ctrl >> 2) & 15) | (((ctrl >> 11) & 15) << 4);
                for (int l = 0; l < 8; l++) {
                    if (!(lights & (1u << l))) continue;
                    const Src f = g.factor(l, ctrl);
                    b.mad(DT(R_ACC, mask), f, C(C_LIGHTS + l * 6), T(R_ACC));
                }
                b.mov(DT(R_ACC, mask), T(R_ACC), true);
                b.mul(DT(R_CHAN0 + c, mask), mat, T(R_ACC));
            }
        }
        b.mov(DO(O_COL0 + c), T(R_CHAN0 + c));
    }

    // texture coordinates
    for (uint32_t i = 0; i < 8; i++) {
        const int tc = R_TC0 + int(i);
        const bool hasTex = (fmt & (F_TEX0 << i)) != 0;
        if (i >= numTexGens) {
            if (hasTex) b.mov(DT(tc, M_XY), V(A_TEX0 + int(i)));
            else b.mov(DT(tc, M_XY), zero);
            b.mov(DT(tc, M_Z), one);
        } else {
            const uint32_t tg = key.w[K_GEN + i];
            const uint32_t proj = (tg >> 1) & 1, form = (tg >> 2) & 1, type = (tg >> 4) & 7, row = (tg >> 7) & 31;
            const uint32_t embSrc = (tg >> 12) & 7;
            if (type == 0) {
                if (row == 0) {
                    b.mov(DT(R_SRC), T(R_MODEL));
                } else if (row == 1) {
                    if (hasNrm) {
                        b.mov(DT(R_SRC, M_XYZ), V(A_NRM));
                        b.mov(DT(R_SRC, M_W), one);
                    } else {
                        b.mov(DT(R_SRC), C(C_MISC1)("zzww"));
                    }
                } else if (row == 2) {
                    b.mov(DT(R_SRC), (fmt & F_CLR0) ? V(A_CLR0) : C(C_MISC0)("yyyy"));
                } else {
                    const uint32_t j = (row - 5) & 7;
                    if (fmt & (F_TEX0 << j)) {
                        b.mov(DT(R_SRC, M_XY), V(A_TEX0 + int(j)));
                        b.mov(DT(R_SRC, M_Z | M_W), one);
                    } else {
                        b.mov(DT(R_SRC), C(C_MISC1)("zzww"));
                    }
                }
                if (form == 0 && row < 5) b.mov(DT(R_SRC, M_Z | M_W), one);
                const uint32_t m = i + 1; // byte of the vertex's matrix indices
                const int reg = m < 4 ? R_IDX_A : m < 8 ? R_IDX_B : R_IDX_C;
                b.arl(T(reg)(kComp[m & 3]));
                b.dp4(DT(tc, M_X), CRel(C_MIRROR + 0), T(R_SRC));
                b.dp4(DT(tc, M_Y), CRel(C_MIRROR + 1), T(R_SRC));
                if (proj) b.dp4(DT(tc, M_Z), CRel(C_MIRROR + 2), T(R_SRC));
                else b.mov(DT(tc, M_Z), one);
                if (dual) {
                    if ((key.w[K_NORM] >> i) & 1) {
                        b.dp3(DT(R_S0, M_X), T(tc), T(tc));
                        b.max(DT(R_S0, M_X), T(R_S0)("x"), C(C_MISC1)("x"));
                        b.rsq(DT(R_S0, M_X), T(R_S0)("x"));
                        b.mul(DT(tc, M_XYZ), T(tc), T(R_S0)("x"));
                    }
                    b.mov(DT(tc, M_W), one);
                    const int P = C_POST + int(i) * 3;
                    b.dp4(DT(R_TPOST, M_X), C(P), T(tc));
                    b.dp4(DT(R_TPOST, M_Y), C(P + 1), T(tc));
                    b.dp4(DT(R_TPOST, M_Z), C(P + 2), T(tc));
                    b.mov(DT(tc, M_XYZ), T(R_TPOST));
                }
            } else if (type == 1) { // emboss: as the CPU path, a copy of the source coordinate
                if (i == 0) {
                    b.mov(DT(tc), C(C_MISC1)("zzww"));
                } else {
                    const uint32_t s2 = embSrc < i ? embSrc : 0;
                    b.mov(DT(tc, M_XYZ), T(R_TC0 + int(s2)));
                }
            } else {
                b.mov(DT(tc, M_XY), T(type == 3 ? R_CHAN0 + 1 : R_CHAN0));
                b.mov(DT(tc, M_Z), one);
            }
        }
        // (i < 2: .w already written)
        b.mul(DO(O_TEX0 + int(i), i < 2 ? M_XYZ : M_XYZW), T(tc), C(C_SCALE + int(i)));
    }
    return b.finish(out, error);
}

void setupConstants(const Setup& s, const uint32_t* xfMem, float out[C_SETUP_COUNT][4]) {
    memset(out, 0, sizeof(float) * 4 * C_SETUP_COUNT);
    out[C_MISC0][1] = 1.0f, out[C_MISC0][2] = 0.5f, out[C_MISC0][3] = 255.0f;
    out[C_MISC1][0] = 1e-30f, out[C_MISC1][3] = 1.0f;
    float rz[4] = {0, 0, 0, 0}, rw[4] = {0, 0, 0, 0};
    const float* p = s.proj;
    if (s.ortho) {
        out[C_PROJ][0] = p[0], out[C_PROJ][3] = p[1];
        out[C_PROJ + 1][1] = p[2], out[C_PROJ + 1][3] = p[3];
        rz[2] = p[4], rz[3] = p[5];
        rw[3] = 1.0f;
    } else {
        out[C_PROJ][0] = p[0], out[C_PROJ][2] = p[1];
        out[C_PROJ + 1][1] = p[2], out[C_PROJ + 1][2] = p[3];
        rz[2] = p[4], rz[3] = p[5];
        rw[2] = -1.0f;
    }
    // zOut = (2 * (0.001 + 0.998 * (ndc + 1)) - 1) * w = 1.996 * z + 0.998 * w
    for (int i = 0; i < 4; i++) {
        out[C_PROJ + 2][i] = 1.996f * rz[i] + 0.998f * rw[i];
        out[C_PROJ + 3][i] = rw[i];
        out[C_ZRAW][i] = rz[i];
    }
    out[C_ZW][0] = s.vp[5] / 16777215.0f;
    out[C_ZW][1] = s.vp[2] / 16777215.0f;
    for (int c = 0; c < 2; c++) {
        memcpy(out[C_CHAN + c], s.amb[c], 16);
        memcpy(out[C_CHAN + 2 + c], s.mat[c], 16);
    }
    for (int i = 0; i < 9; i++) out[C_DEFIDX + i / 4][i % 4] = float(s.defMtx[i]);
    for (int i = 0; i < 8; i++) {
        out[C_SCALE + i][0] = s.scaleS[i];
        out[C_SCALE + i][1] = s.scaleT[i];
        out[C_SCALE + i][2] = 1.0f;
    }
    uint32_t lights = 0;
    for (int i = 0; i < 4; i++)
        if (uint32_t(i & 1) < s.numChans && (s.chanCtrl[i] & 2))
            lights |= ((s.chanCtrl[i] >> 2) & 15) | (((s.chanCtrl[i] >> 11) & 15) << 4);
    for (int l = 0; l < 8; l++) {
        if (!(lights & (1u << l))) continue;
        float(*o)[4] = out + C_LIGHTS + l * 6;
        const uint32_t col = xfMem[0x600 + l * 16 + 3];
        o[0][0] = float((col >> 24) & 255) / 255.0f;
        o[0][1] = float((col >> 16) & 255) / 255.0f;
        o[0][2] = float((col >> 8) & 255) / 255.0f;
        o[0][3] = float(col & 255) / 255.0f;
        const float* f = reinterpret_cast<const float*>(&xfMem[0x600 + l * 16 + 4]); // A, K, position, direction
        for (int r = 0; r < 4; r++)
            for (int i = 0; i < 3; i++) o[1 + r][i] = f[r * 3 + i];
        const float len = sqrtf(f[6] * f[6] + f[7] * f[7] + f[8] * f[8]);
        if (len > 0.0f)
            for (int i = 0; i < 3; i++) o[5][i] = f[6 + i] / len;
    }
    for (uint32_t i = 0; i < s.numTexGens && i < 8; i++)
        if (s.dualTex) memcpy(out[C_POST + i * 3], &xfMem[0x500 + (s.postF[i] & 63) * 4], 48);
}

void mirrorRows(const uint32_t* xfMem, float pos[MIRROR_ROWS][4], float nrm[MIRROR_ROWS][4]) {
    memcpy(pos, xfMem, 64 * 16);
    memset(pos[64], 0, 2 * 16);
    for (int j = 0; j < MIRROR_ROWS; j++) {
        memcpy(nrm[j], &xfMem[0x400 + (j & 31) * 3], 12);
        nrm[j][3] = 0.0f;
    }
}

} // namespace lmxf
