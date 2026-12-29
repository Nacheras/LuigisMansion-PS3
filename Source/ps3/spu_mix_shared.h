// LM360 PS3: the sound mixer on an SPU. What the PPU (spu_mix_ppu.cpp) and the SPU program (spu/spu_mix.cpp) share.
// Both are big-endian with 32-bit effective addresses; every block here is copied by DMA.
#ifndef LM_SPU_MIX_SHARED_H
#define LM_SPU_MIX_SHARED_H
#include <stdint.h>

enum { LM_SPUMIX_RING = 16, LM_SPUMIX_VOICES = 64, LM_SPUMIX_VOICE = 0x180, LM_SPUMIX_FX = 4 * 0x20,
       LM_SPUMIX_FXMAX = 16384 /* samples of one effect delay line */ };

struct LmSpuJob {  // one subframe
    uint32_t seq;         // written last: job number + 1
    uint32_t generation;  // of the tables (a new DSP setup)
    uint32_t n, master;
    uint32_t outA, outB;  // where the two output buffers go (16-byte aligned)
    uint32_t pad[2];
    uint32_t render[2];   // bit per voice (word 0: voices 0..31): its block is in voices[]
    uint32_t inactive[2]; // bit per voice: not enabled (the decoder forgets it)
    uint8_t fx[LM_SPUMIX_FX];
    uint8_t voices[LM_SPUMIX_VOICES * LM_SPUMIX_VOICE];  // as they were before the PPU advanced them
} __attribute__((aligned(128)));

struct LmSpuTables {
    uint32_t res[256];  // the game's resampling and oscillator table
    uint32_t afc[16];   // the ADPCM predictor table
    uint32_t nvoices, hasRes, hasAfc, hasFx;
} __attribute__((aligned(128)));

struct LmSpuStatus {  // written by the SPU
    uint32_t done;    // jobs finished
    uint32_t ticks;   // SPU decrementer ticks spent on them (79.8 MHz)
    uint32_t pad[2];
} __attribute__((aligned(16)));

struct LmSpuControl {
    uint32_t jobs, tables, status;  // effective addresses
    uint32_t mem, memMask;          // guest main memory: host base and address mask
    uint32_t aram, aramSize;
    uint32_t pad;
} __attribute__((aligned(128)));
#endif
