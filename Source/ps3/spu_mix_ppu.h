// LM360 PS3: the PPU side of the SPU sound mixer (spu_mix_ppu.cpp). Used by hle/hle_audio.cpp.
#ifndef LM_SPU_MIX_PPU_H
#define LM_SPU_MIX_PPU_H
#include <stdint.h>

// After every port_dspmix_setup. Starts the SPU the first time.
void lm_spumix_setup(const void* mem, uint32_t memSize, const void* aram, uint32_t aramSize, uint32_t nvoices,
                     void* voices, const uint32_t* res, const uint32_t* afc, void* fx);
// Instead of port_dspmix_render. false: not running (the caller mixes on the PPU).
bool lm_spumix_render(int16_t* outA, int16_t* outB, int n, uint16_t master);
// Before the CPU reads output samples: waits until the SPU has written those bytes.
void lm_spumix_wait(const void* p, uint32_t bytes);
#endif
