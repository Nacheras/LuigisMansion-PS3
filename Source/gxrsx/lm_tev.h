// Luigi's Mansion PS3 port: GX TEV configurations as RSX fragment programs generated at run time.
//
// Derived from the Pikmin PS3 port's tev_program (MIT-style PSL1GHT cgcomp assembler in fpasm/), rewritten for this
// port's conventions (C++98, GCC 4.1.1) and for what lm_fp.cg does per stage before the TEV math:
//   * the stage's texture is sampled from texture unit <stage> (the back end binds stage s's map there),
//   * texcoord <coord> is projected (xy / z, z == 0 counts as 1), wrapped per axis (clamp / repeat / mirror)
//     and scaled into the texture's power-of-two canvas,
//   * swap tables, constants (KSEL), tev registers, alpha compare.
// Fog follows the generic shader (depth 0..1 comes in TEXCOORD0.w). Not handled here (the back end falls back to the
// generic uber-shader for those draws): indirect texturing.
//
// Parameters, as c[index] (float4), filled per draw by the back end (see LmTevParams):
//   c[0]..c[3]  PREV, C0, C1, C2 initial values / 255 (signed)
//   c[4]..c[7]  K0..K3 / 255
//   c[8]        alpha compare references (0..255) in x and y
//   c[9]..c[16] per stage: canvas scale (w / pow2w, h / pow2h) in xy
//   c[17]       fog A, B, C (as the generic shader's u_fog x, y, z)     c[18]  fog colour rgb (0..1)
#ifndef LM_TEV_H
#define LM_TEV_H

#include "fp_assembler.h"

namespace lmtev {

typedef gfx::u32 u32;

enum { P_TEVREG = 0, P_KONST = 4, P_AREF = 8, P_UVS = 9, P_FOG = 17, P_FOGCOL = 18, NUM_PARAMS = 19 };

struct Key {
    enum { WORDS = 28 };
    u32 w[WORDS];
    bool operator==(const Key& o) const {
        for (int i = 0; i < WORDS; i++)
            if (w[i] != o.w[i]) return false;
        return true;
    }
    bool operator<(const Key& o) const {
        for (int i = 0; i < WORDS; i++)
            if (w[i] != o.w[i]) return w[i] < o.w[i];
        return false;
    }
};

// bp: the 256 BP registers; stages: TEV stage count (1..8); wrapS/wrapT: per stage, 0 clamp, 1 repeat, 2 mirror;
// fogType: BP fog type 0..7 (0 none); fogOrtho: orthographic fog flag.
void makeKey(const u32* bp, int stages, const unsigned char* wrapS, const unsigned char* wrapT, u32 fogType, bool fogOrtho, Key& key);

struct Program {
    gfx::FragmentProgram fp;
    u32 params;      // bit per parameter c[index] the program reads
    bool alwaysKill; // the alpha compare can never pass: the draw can be skipped
    u32 colorChans;  // bit 0: COLOR0 read, bit 1: COLOR1 read
    bool usesFog;    // reads TEXCOORD0.w (fog depth)
};

// False (with a message) if the generated text does not assemble.
bool buildProgram(const Key& key, Program& out, const char** error);

// The generated assembly text of the last buildProgram call (for logging failures).
const char* lastText();

} // namespace lmtev

#endif
