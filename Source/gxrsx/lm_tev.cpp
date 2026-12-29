// See lm_tev.h. C++98.
//
// Registers of the generated programs:
//   R0-R3  the TEV registers PREV, C0, C1, C2
//   R4     constants (0, 128/255, 1, 0.5): ZERO, HALF(bias), ONE, 0.5
//   R5     the stage's constant (KONST) colour / alpha
//   R6     the stage's texture colour (after the swap table)
//   R7     the stage's rasterised colour (after the swap table)
//   R8     the stage's result (colour xyz, alpha w)
//   R9-R11 clamped copies of inputs, comparison work; between stages' inputs: texture coordinate (R9) and scratch (R10);
//          the alpha test reuses R9 (fewer registers = faster: the RSX runs more fragments in flight)
// An instruction reads at most one constant c[n] (hardware limit).

#include "lm_tev.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <string>

namespace lmtev {

static inline u32 bits(u32 v, u32 shift, u32 count) { return (v >> shift) & ((1u << count) - 1); }

// BP register numbers (GX).
enum { BP_TREF = 0x28, BP_TEV_COLOR_ENV = 0xC0, BP_ALPHACOMPARE = 0xF3, BP_TEV_KSEL = 0xF6 };

// Key layout: w[0] stage count; w[1+3s] colour env, w[2+3s] alpha env, w[3+3s] = tref(10) | ksel(10) << 10 |
// wrapS << 20 | wrapT << 22; w[25] swap tables (4 x 8 bits); w[26] alpha compare functions; w[27] fog type | ortho << 3.
void makeKey(const u32* bp, int stages, const unsigned char* wrapS, const unsigned char* wrapT, u32 fogType, bool fogOrtho, Key& k) {
    memset(k.w, 0, sizeof(k.w));
    if (stages < 1) stages = 1;
    if (stages > 8) stages = 8;
    k.w[0] = u32(stages);
    for (int s = 0; s < stages; s++) {
        const u32 ce = bp[BP_TEV_COLOR_ENV + s * 2] & 0xFFFFFF;
        const u32 ae = bp[BP_TEV_COLOR_ENV + s * 2 + 1] & 0xFFFFFF;
        const u32 tref = (bp[BP_TREF + (s >> 1)] >> ((s & 1) * 12)) & 0x3FF;
        const u32 ks = bp[BP_TEV_KSEL + (s >> 1)];
        const u32 ksel = (s & 1) ? ((ks >> 14) & 0x3FF) : ((ks >> 4) & 0x3FF);
        k.w[1 + s * 3] = ce;
        k.w[2 + s * 3] = ae;
        k.w[3 + s * 3] = tref | (ksel << 10) | (u32(wrapS[s] & 3) << 20) | (u32(wrapT[s] & 3) << 22);
    }
    for (int t = 0; t < 4; t++) {
        const u32 sw = (bp[BP_TEV_KSEL + 2 * t] & 15) | ((bp[BP_TEV_KSEL + 2 * t + 1] & 15) << 4);
        k.w[25] |= sw << (t * 8);
    }
    k.w[26] = (bp[BP_ALPHACOMPARE] >> 16) & 0xFF;
    k.w[27] = (fogType & 7) | (fogType && fogOrtho ? 8u : 0u);
}

namespace {

static std::string g_lastText;

const char kSwz[] = "xyzw";
// KCSEL/KASEL 0..7 fixed fractions, as the generic back end uses them (kKonst8).
const int kFixed[8] = {255, 223, 191, 159, 127, 95, 63, 31};

// Immediate constants (after the parameters c[0..18]).
enum { IMM_R4 = 24, IMM_MATH = 25, IMM_FOG = 26, IMM_FIXED = 28 };

struct Gen {
    std::string text;
    const Key& key;
    u32 params;
    u32 fixedUsed;
    u32 colorChans;
    bool regRead[4];
    bool outFromR8;
    u32 outCd, outAd;
    u32 curColorEnv;

    explicit Gen(const Key& k) : key(k), params(0), fixedUsed(0), colorChans(0), outFromR8(true), outCd(0), outAd(0), curColorEnv(0) {
        regRead[0] = regRead[1] = regRead[2] = regRead[3] = false;
    }

    void line(const char* fmt, ...) {
        char buf[512];
        va_list args;
        va_start(args, fmt);
        vsnprintf(buf, sizeof(buf), fmt, args);
        va_end(args);
        text += buf;
        text += '\n';
    }

    u32 stages() const { return key.w[0]; }
    u32 cenv(u32 s) const { return key.w[1 + s * 3]; }
    u32 aenv(u32 s) const { return key.w[2 + s * 3]; }
    u32 tref(u32 s) const { return key.w[3 + s * 3] & 0x3FF; }
    u32 ksel(u32 s) const { return (key.w[3 + s * 3] >> 10) & 0x3FF; }
    u32 wrapS(u32 s) const { return (key.w[3 + s * 3] >> 20) & 3; }
    u32 wrapT(u32 s) const { return (key.w[3 + s * 3] >> 22) & 3; }
    // The source channel for channel c (0-3) of swap table t.
    u32 swapTable(u32 t, u32 c) const { return (key.w[25] >> (t * 8 + c * 2)) & 3; }
    std::string swizzle(u32 t) const {
        std::string s(".");
        for (u32 c = 0; c < 4; c++) s += kSwz[swapTable(t, c)];
        return s;
    }

    static bool colorIsRegister(u32 in) { return in < 8; }
    static bool alphaIsRegister(u32 in) { return in < 4; }

    std::string colorOperand(u32 in) const {
        static const char* const ops[16] = {"R0", "R0.wwww", "R1", "R1.wwww", "R2", "R2.wwww", "R3", "R3.wwww",
                                            "R6", "R6.wwww", "R7", "R7.wwww", "R4.zzzz", "R4.yyyy", "R5", "R4.xxxx"};
        return ops[in & 15];
    }
    std::string alphaOperand(u32 in) const {
        static const char* const ops[8] = {"R0", "R1", "R2", "R3", "R6", "R7", "R5", "R4.xxxx"};
        return ops[in & 7];
    }

    void noteColorInput(u32 in, bool& tex, bool& ras, bool& konst) {
        if (in < 8) regRead[in / 2] = true;
        else if (in == 8 || in == 9) tex = true;
        else if (in == 10 || in == 11) ras = true;
        else if (in == 14) konst = true;
    }
    void noteAlphaInput(u32 in, bool& tex, bool& ras, bool& konst) {
        if (in < 4) regRead[in] = true;
        else if (in == 4) tex = true;
        else if (in == 5) ras = true;
        else if (in == 6) konst = true;
    }

    // A constant's components for KCSEL/KASEL.
    std::string konstLoad(u32 sel, bool alpha) {
        const char* mask = alpha ? ".w" : ".xyz";
        char buf[96];
        if (sel < 8) {
            fixedUsed |= 1u << sel;
            sprintf(buf, "MOVR R5%s, c[%d];", mask, int(IMM_FIXED + sel));
            return buf;
        }
        if (!alpha && sel >= 12 && sel < 16) {
            const u32 reg = sel - 12;
            params |= 1u << (P_KONST + reg);
            sprintf(buf, "MOVR R5.xyz, c[%u];", P_KONST + reg);
            return buf;
        }
        if (sel >= 16) {
            const u32 comp = (sel - 16) / 4, reg = (sel - 16) % 4;
            params |= 1u << (P_KONST + reg);
            sprintf(buf, "MOVR R5%s, c[%u].%c%c%c%c;", mask, P_KONST + reg, kSwz[comp], kSwz[comp], kSwz[comp], kSwz[comp]);
            return buf;
        }
        sprintf(buf, "MOVR R5%s, R4.zzzz;", mask);  // invalid selects read as 1.0 (the generic shader's 255)
        return buf;
    }

    // a, b and c take 8 bits of their input: register values (which may be out of range) are clamped.
    std::string clampedOperand(const std::string& op, bool isRegister, int scratch, const char* mask) {
        if (!isRegister) return op;
        line("MOVR_SAT R%d%s, %s;", scratch, mask, op.c_str());
        char buf[16];
        sprintf(buf, "R%d", scratch);
        return buf;
    }

    // One combiner (colour: mask ".xyz", alpha: mask ".w") into R8.
    void combiner(u32 env, bool alpha) {
        const char* m = alpha ? ".w" : ".xyz";
        u32 ia, ib, ic, id;
        if (alpha) {
            ia = bits(env, 13, 3), ib = bits(env, 10, 3), ic = bits(env, 7, 3), id = bits(env, 4, 3);
        } else {
            ia = bits(env, 12, 4), ib = bits(env, 8, 4), ic = bits(env, 4, 4), id = bits(env, 0, 4);
        }
        const u32 bias = bits(env, 16, 2), sub = bits(env, 18, 1), scale = bits(env, 20, 2);
        const u32 zero = alpha ? 7 : 15;
        const u32 one = alpha ? 99 : 12;  // (alpha has no ONE input)
        std::string A = alpha ? alphaOperand(ia) : colorOperand(ia);
        std::string B = alpha ? alphaOperand(ib) : colorOperand(ib);
        std::string C = alpha ? alphaOperand(ic) : colorOperand(ic);
        std::string D = alpha ? alphaOperand(id) : colorOperand(id);
        const bool aReg = alpha ? alphaIsRegister(ia) : colorIsRegister(ia);
        const bool bReg = alpha ? alphaIsRegister(ib) : colorIsRegister(ib);
        const bool cReg = alpha ? alphaIsRegister(ic) : colorIsRegister(ic);

        if (bias == 3) {
            compare(env, alpha, m, A, B, C, D, aReg, bReg, cReg);
            return;
        }

        // lerp = a + c * (b - a)
        std::string lerp;  // operand holding it ("" = zero)
        if (ic == zero) {
            lerp = ia == zero ? "" : A;
        } else if (ic == one) {
            lerp = ib == zero ? "" : B;
        } else if (ia == zero && ib == zero) {
            lerp = "";
        } else {
            std::string Cc = clampedOperand(C, cReg, 9, m);
            if (ia == zero) {
                std::string Bc = clampedOperand(B, bReg, 10, m);
                line("MULR R8%s, %s, %s;", m, Bc.c_str(), Cc.c_str());
            } else if (ib == zero) {
                std::string Ac = clampedOperand(A, aReg, 10, m);
                line("MADR R8%s, -%s, %s, %s;", m, Ac.c_str(), Cc.c_str(), Ac.c_str());
            } else {
                std::string Ac = clampedOperand(A, aReg, 10, m);
                std::string Bc = clampedOperand(B, bReg, 11, m);
                line("ADDR R8%s, %s, -%s;", m, Bc.c_str(), Ac.c_str());
                line("MADR R8%s, R8, %s, %s;", m, Cc.c_str(), Ac.c_str());
            }
            lerp = "R8";
        }
        if (!lerp.empty() && lerp != "R8") {
            // (a or b alone: still clamped)
            const bool reg = lerp == A ? aReg : bReg;
            if (reg) {
                line("MOVR_SAT R8%s, %s;", m, lerp.c_str());
                lerp = "R8";
            }
        }
        // d +/- lerp
        if (lerp.empty()) {
            if (id == zero) line("MOVR R8%s, R4.xxxx;", m);
            else line("MOVR R8%s, %s;", m, D.c_str());
        } else if (id == zero) {
            if (sub) line("MOVR R8%s, -%s;", m, lerp.c_str());
            else if (lerp != "R8") line("MOVR R8%s, %s;", m, lerp.c_str());
        } else {
            line("ADDR R8%s, %s, %s%s;", m, D.c_str(), sub ? "-" : "", lerp.c_str());
        }
        if (bias == 1) line("ADDR R8%s, R8, R4.yyyy;", m);
        else if (bias == 2) line("ADDR R8%s, R8, -R4.yyyy;", m);
        if (scale == 1) {
            line("ADDR R8%s, R8, R8;", m);
        } else if (scale == 2) {
            line("ADDR R8%s, R8, R8;", m);
            line("ADDR R8%s, R8, R8;", m);
        } else if (scale == 3) {
            line("MULR R8%s, R8, R4.wwww;", m);
        }
    }

    // Compare modes: d + (a > b or a == b ? c : 0), comparing one channel (R8), two (GR16), three (BGR24) as one
    // number, or each channel (RGB8 / A8). Values are compared as 8-bit integers.
    void compare(u32 env, bool alpha, const char* m, const std::string& A, const std::string& B, const std::string& C,
                 const std::string& D, bool aReg, bool bReg, bool cReg) {
        const u32 sub = bits(env, 18, 1), scale = bits(env, 20, 2);
        const u32 mode = scale;  // 0 R8, 1 GR16, 2 BGR24, 3 RGB8 (alpha: A8)
        const bool eq = sub != 0;
        // The R8 / GR16 / BGR24 modes compare the COLOUR combiner's A and B inputs, also in the alpha combiner
        // (only A8 compares the alpha inputs).
        std::string Aa = A, Bb = B;
        if (alpha && mode != 3) {
            const u32 ce = curColorEnv;
            const u32 ia = bits(ce, 12, 4), ib = bits(ce, 8, 4);
            Aa = colorOperand(ia);
            Bb = colorOperand(ib);
            aReg = colorIsRegister(ia);
            bReg = colorIsRegister(ib);
        }
        const bool perChannel = mode == 3;
        const char* cmpMask = alpha && perChannel ? ".w" : ".xyzw";
        std::string Ac = clampedOperand(Aa, aReg, 9, cmpMask);
        line("MADR R9, %s, c[%d].xxxx, R4.wwww;", Ac.c_str(), int(IMM_MATH));
        line("FLRR R9, R9;");
        std::string Bc = clampedOperand(Bb, bReg, 10, cmpMask);
        line("MADR R10, %s, c[%d].xxxx, R4.wwww;", Bc.c_str(), int(IMM_MATH));
        line("FLRR R10, R10;");
        const char* op = eq ? "SEQR" : "SGTR";
        std::string sel;
        if (perChannel) {
            line("%s R9%s, R9, R10;", op, m);
            sel = "R9";
        } else {
            if (mode >= 1) {  // pack: x + 256 y (+ 65536 z)
                if (mode == 2) {
                    line("MADR R9.z, R9.zzzz, c[%d].yyyy, R9.yyyy;", int(IMM_MATH));
                    line("MADR R9.x, R9.zzzz, c[%d].yyyy, R9.xxxx;", int(IMM_MATH));
                    line("MADR R10.z, R10.zzzz, c[%d].yyyy, R10.yyyy;", int(IMM_MATH));
                    line("MADR R10.x, R10.zzzz, c[%d].yyyy, R10.xxxx;", int(IMM_MATH));
                } else {
                    line("MADR R9.x, R9.yyyy, c[%d].yyyy, R9.xxxx;", int(IMM_MATH));
                    line("MADR R10.x, R10.yyyy, c[%d].yyyy, R10.xxxx;", int(IMM_MATH));
                }
            }
            line("%s R9.x, R9.xxxx, R10.xxxx;", op);
            sel = "R9.xxxx";
        }
        std::string Cc = clampedOperand(C, cReg, 11, m);
        line("MADR R8%s, %s, %s, %s;", m, sel.c_str(), Cc.c_str(), D.c_str());
    }

    // R9 = the stage's texture coordinate: projected, wrapped, scaled into the canvas (xy).
    void texCoord(u32 s, u32 coord) {
        line("MOVR R9, f[TEX%u];", coord);
        // z == 0 counts as 1: xy / (z + (z == 0))
        line("SEQR R10.x, R9.zzzz, R4.xxxx;");
        line("ADDR R10.x, R9.zzzz, R10.xxxx;");
        line("RCPR R10.x, R10.xxxx;");
        line("MULR R9.xy, R9, R10.xxxx;");
        for (int axis = 0; axis < 2; axis++) {
            const char c = axis ? 'y' : 'x';
            const u32 wm = axis ? wrapT(s) : wrapS(s);
            if (wm == 1) {
                line("FRCR R9.%c, R9.%c%c%c%c;", c, c, c, c, c);
            } else if (wm == 2) {
                line("MULR R10.x, R9.%c%c%c%c, R4.wwww;", c, c, c, c);
                line("FRCR R10.x, R10.xxxx;");
                line("ADDR R10.x, R10.xxxx, R10.xxxx;");
                line("ADDR R10.x, R10.xxxx, -R4.zzzz;");
                line("MOVR R10.x, |R10.xxxx|;");  // (the assembler has no ABS: it drops it silently)
                line("ADDR R9.%c, R4.zzzz, -R10.xxxx;", c);
            }
        }
        params |= 1u << (P_UVS + s);
        line("MULR R9.xy, R9, c[%u];", P_UVS + s);
    }

    void stage(u32 s, bool last) {
        const u32 ce = cenv(s), ae = aenv(s), tr = tref(s);
        bool tex = false, ras = false, konstC = false, konstA = false;
        noteColorInput(bits(ce, 12, 4), tex, ras, konstC);
        noteColorInput(bits(ce, 8, 4), tex, ras, konstC);
        noteColorInput(bits(ce, 4, 4), tex, ras, konstC);
        noteColorInput(bits(ce, 0, 4), tex, ras, konstC);
        noteAlphaInput(bits(ae, 13, 3), tex, ras, konstA);
        noteAlphaInput(bits(ae, 10, 3), tex, ras, konstA);
        noteAlphaInput(bits(ae, 7, 3), tex, ras, konstA);
        noteAlphaInput(bits(ae, 4, 3), tex, ras, konstA);

        line("# stage %u", s);
        if (tex) {
            if (bits(tr, 6, 1)) {
                const u32 coord = bits(tr, 3, 3);
                texCoord(s, coord);
                line("TEXR R6, R9, texture[%u], 2D;", s);
                const std::string sw = swizzle(bits(ae, 2, 2));
                if (sw != ".xyzw") line("MOVR R6, R6%s;", sw.c_str());
            } else {
                line("MOVR R6, R4.zzzz;");  // (no texture: white)
            }
        }
        if (ras) {
            const u32 chan = bits(tr, 7, 3);
            if (chan == 0 || chan == 1) {
                colorChans |= 1u << chan;
                line("MOVR R7, f[COL%u]%s;", chan, swizzle(bits(ae, 0, 2)).c_str());
            } else {
                line("MOVR R7, R4.xxxx;");
            }
        }
        const u32 ks = ksel(s);
        // ksel: colour select in the low 5 bits, alpha select in the high 5 bits
        if (konstC) line("%s", konstLoad(ks & 31, false).c_str());
        if (konstA) line("%s", konstLoad((ks >> 5) & 31, true).c_str());
        curColorEnv = ce;
        combiner(ce, false);
        combiner(ae, true);
        const u32 cdest = bits(ce, 22, 2), adest = bits(ae, 22, 2);
        const bool cclamp = bits(ce, 19, 1) != 0, aclamp = bits(ae, 19, 1) != 0;
        if (last && cdest == 0 && adest == 0) {
            outFromR8 = true;  // the usual case: the result of the last stage is the output
            return;
        }
        if (last) {
            outFromR8 = false;
            outCd = cdest;
            outAd = adest;
            regRead[cdest] = true;  // (the colour / alpha the last stage leaves alone come from the register's start value)
            regRead[adest] = true;
        }
        line("MOVR%s R%u.xyz, R8;", cclamp ? "_SAT" : "", cdest);
        line("MOVR%s R%u.w, R8;", aclamp ? "_SAT" : "", adest);
    }

    // Fog (as the generic shader): fz = depth 0..1 from TEXCOORD0.w; ze = ortho ? A * fz : A / (B - fz); f = sat(ze - C);
    // types 1..3 ramp f, 4: 1 - 2^(-8f), 5: 1 - 2^(-8f^2), 6: 2^(-8(1-f)), 7: 2^(-8(1-f)^2); colour = lerp(colour, fog, ft).
    void fog() {
        const u32 type = key.w[27] & 7;
        if (!type) return;
        const bool ortho = (key.w[27] & 8) != 0;
        params |= (1u << P_FOG) | (1u << P_FOGCOL);
        line("# fog");
        line("MOVR R9.x, f[TEX0].wwww;");
        if (ortho) {
            line("MULR R9.y, R9.xxxx, c[%d].xxxx;", int(P_FOG));
        } else {
            line("ADDR R9.y, c[%d].yyyy, -R9.xxxx;", int(P_FOG));                       // B - fz
            line("SEQR R9.z, R9.yyyy, R4.xxxx;");                                         // guard a zero denominator
            line("MADR R9.y, R9.zzzz, c[%d].yyyy, R9.yyyy;", int(IMM_FOG));
            line("RCPR R9.y, R9.yyyy;");
            line("MULR R9.y, R9.yyyy, c[%d].xxxx;", int(P_FOG));                         // A / (B - fz)
        }
        line("ADDR_SAT R9.y, R9.yyyy, -c[%d].zzzz;", int(P_FOG));                        // f
        if (type >= 4) {
            if (type == 5 || type == 7) {
                if (type == 5) line("MULR R9.z, R9.yyyy, R9.yyyy;");
                else {
                    line("ADDR R9.z, R4.zzzz, -R9.yyyy;");
                    line("MULR R9.z, R9.zzzz, R9.zzzz;");
                }
            } else if (type == 6) {
                line("ADDR R9.z, R4.zzzz, -R9.yyyy;");
            } else {
                line("MOVR R9.z, R9.yyyy;");
            }
            line("MULR R9.z, R9.zzzz, c[%d].xxxx;", int(IMM_FOG + 1));                  // * -8
            line("EX2R R9.z, R9.zzzz;");
            if (type == 4 || type == 5) line("ADDR R9.y, R4.zzzz, -R9.zzzz;");
            else line("MOVR R9.y, R9.zzzz;");
        }
        line("ADDR R10.xyz, c[%d], -R8;", int(P_FOGCOL));
        line("MOVR_SAT R9.z, R9.yyyy;");                                                 // sat(ft)
        line("MADR R8.xyz, R10, R9.zzzz, R8;");
    }

    // Alpha test (BP_ALPHACOMPARE): comparison results as 0 or 1 for each possible outcome.
    static int compareConst(u32 func) { return func == 0 ? 0 : func == 7 ? 1 : -1; }
    static bool logic(u32 op, bool x, bool y) { return op == 0 ? (x && y) : op == 1 ? (x || y) : op == 2 ? (x != y) : (x == y); }

    void alphaTest(bool& alwaysKill) {
        const u32 at = key.w[26];
        const u32 f0 = bits(at, 0, 3), f1 = bits(at, 3, 3), op = bits(at, 6, 2);
        bool canPass = false, canFail = false;
        for (int x = 0; x < 2; x++) {
            for (int y = 0; y < 2; y++) {
                const int c0 = compareConst(f0), c1 = compareConst(f1);
                if ((c0 >= 0 && c0 != x) || (c1 >= 0 && c1 != y)) continue;
                if (logic(op, x != 0, y != 0)) canPass = true;
                else canFail = true;
            }
        }
        alwaysKill = !canPass;
        if (!canFail) return;
        line("# alpha test");
        if (!canPass) {
            line("MOVRC RC.x, R4.x;");
            line("KIL EQ.x;");
            return;
        }
        params |= 1u << P_AREF;
        line("MADR R9.x, R8.wwww, c[%d].xxxx, R4.wwww;", int(IMM_MATH));
        line("FLRR R9.x, R9.xxxx;");
        static const char* const kSet[8] = {NULL, "SLTR", "SEQR", "SLER", "SGTR", "SNER", "SGER", NULL};
        for (int i = 0; i < 2; i++) {
            const u32 f = i ? f1 : f0;
            const char c = i ? 'z' : 'y';
            if (f == 0 || f == 7) {
                line("MOVR R9.%c, R4.%s;", c, f == 0 ? "xxxx" : "zzzz");
            } else {
                line("%s R9.%c, R9.xxxx, c[%d].%s;", kSet[f], c, int(P_AREF), i ? "yyyy" : "xxxx");
            }
        }
        static const char* const kLogic[4] = {"MULR", "MAXR", "SNER", "SEQR"};
        line("%s R9.w, R9.yyyy, R9.zzzz;", kLogic[op]);
        line("MOVRC RC.x, R9.wwww;");
        line("KIL EQ.x;");
    }

    std::string generate(bool& alwaysKill) {
        const u32 n = stages();
        for (u32 s = 0; s < n; s++) stage(s, s + 1 == n);
        if (!outFromR8) {
            line("MOVR R8.xyz, R%u;", outCd);
            line("MOVR R8.w, R%u.wwww;", outAd);
        }
        line("MOVR_SAT R8, R8;");
        fog();
        alphaTest(alwaysKill);
        line("MOVR o[COLR], R8;");
        line("END");
        std::string stagesText;
        stagesText.swap(text);

        line("!!FP2.0");
        for (u32 r = 0; r < 4; r++)
            if (regRead[r]) params |= 1u << (P_TEVREG + r);
        for (u32 i = 0; i < NUM_PARAMS; i++)
            if (params & (1u << i)) line("#var float4 p%u :  : c[%u] : 1 : 1", i, i);
        line("#const c[%d] = 0 0.501960784 1 0.5", int(IMM_R4));
        line("#const c[%d] = 255 256 0 0", int(IMM_MATH));
        if (key.w[27] & 7) line("#const c[%d] = 0.000001 0 0 0", int(IMM_FOG));
        if (key.w[27] & 7) line("#const c[%d] = -8 0 0 0", int(IMM_FOG + 1));
        for (u32 k = 0; k < 8; k++) {
            if (fixedUsed & (1u << k)) {
                const float v = kFixed[k] / 255.0f;
                line("#const c[%d] = %.9g %.9g %.9g %.9g", int(IMM_FIXED + k), double(v), double(v), double(v), double(v));
            }
        }
        line("MOVR R4, c[%d];", int(IMM_R4));
        for (u32 r = 0; r < 4; r++)
            if (params & (1u << (P_TEVREG + r))) line("MOVR R%u, c[%u];", r, P_TEVREG + r);
        // bit 16: merged small draws (rsx_gx_vertices.cpp) carry C0's alpha in COLOR0's
        if ((key.w[27] & 16) && (params & (1u << (P_TEVREG + 1)))) {
            line("MOVR R1.w, f[COL0].wwww;");
            colorChans |= 1u;
        }
        return text + stagesText;
    }
};

}  // namespace

bool buildProgram(const Key& key, Program& out, const char** error) {
    Gen g(key);
    bool alwaysKill = false;
    g_lastText = g.generate(alwaysKill);
    out.params = g.params;
    out.alwaysKill = alwaysKill;
    out.colorChans = g.colorChans;
    out.usesFog = (key.w[27] & 7) != 0;
    return gfx::assembleFragmentProgram(g_lastText.c_str(), out.fp, error);
}

const char* lastText() { return g_lastText.c_str(); }

}  // namespace lmtev
