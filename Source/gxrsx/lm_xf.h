// GameCube transform unit (XF) on the RSX: one vertex program per XF set-up (lm_xf.cpp), doing what
// transformVertex (rsx_gx_vertices.cpp) does on the PPU. Method and microcode builder from the Pikmin PS3 port
// (platform/ps3/rsx/xf_program.cpp, vp_builder.cpp). Portable C++98: checked on a PC against the CPU path.
#ifndef LM_XF_H
#define LM_XF_H

#include "vp_builder.h"
#include <stdint.h>

namespace lmxf {

// vertex format bits (the same values as gx::VF_* in gx_internal.h)
enum { F_NRM = 1u << 0, F_NBT = 1u << 1, F_CLR0 = 1u << 2, F_TEX0 = 1u << 4, F_MTX = 1u << 12 };
// attribute slots
enum { A_POS = 0, A_MTXA = 1, A_NRM = 2, A_CLR0 = 3, A_CLR1 = 4, A_MTXB = 6, A_MTXC = 7, A_TEX0 = 8 };
// constants
enum {
    C_MISC0 = 0,   // (0, 1, 0.5, 255)
    C_MISC1 = 1,   // (1e-30, 0, 0, 1)
    C_PROJ = 2,    // 4 rows: clip x, y, remapped z, w
    C_ZRAW = 6,    // the clip z row before the remap
    C_ZW = 7,      // depth 0..1 = x + y * ndc z
    C_CHAN = 8,    // ambient 0, 1, material 0, 1
    C_DEFIDX = 12, // default matrix indices: 3 rows
    C_SCALE = 15,  // 8 rows: texcoord scale (s, t, 1, 0)
    C_LIGHTS = 24, // 8 x 6 rows: colour, A, K, position, direction, normalised direction
    C_POST = 72,   // 8 x 3 rows
    C_SETUP_COUNT = 96,
    C_MIRROR = 96,   // XF position/texture matrix rows 0-63 (+2 zero rows)
    C_NMIRROR = 162, // normal matrix rows 0-31, repeated to 65
    MIRROR_ROWS = 66,
    C_COUNT = C_NMIRROR + MIRROR_ROWS
};

struct Setup {
    uint32_t numTexGens, numChans, dualTex;
    uint32_t texgen[8], postF[8];
    float proj[6];
    bool ortho;
    float vp[6];
    float amb[2][4], mat[2][4];
    uint32_t chanCtrl[4]; // colour 0, colour 1, alpha 0, alpha 1
    uint8_t defMtx[9];
    float scaleS[8], scaleT[8];
};

enum { KEY_WORDS = 24 };
struct Key {
    uint32_t w[KEY_WORDS];
    bool operator<(const Key& o) const;
};

// False: this set-up stays on the PPU (texture coordinates generated from binormals or tangents).
bool makeKey(const Setup& s, uint32_t fmt, Key& key);
bool build(const Key& key, gfx::VertexProgram& out, const char** error);
// Constants c[0 .. C_SETUP_COUNT - 1]; xfMem is the XF memory (lights at 0x600, post matrices at 0x500).
void setupConstants(const Setup& s, const uint32_t* xfMem, float out[C_SETUP_COUNT][4]);
// Matrix memory copies, c[C_MIRROR ..] and c[C_NMIRROR ..].
void mirrorRows(const uint32_t* xfMem, float pos[MIRROR_ROWS][4], float nrm[MIRROR_ROWS][4]);

} // namespace lmxf

#endif
