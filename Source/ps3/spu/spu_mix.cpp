// LM360 PS3: the sound mixer on an SPU. It runs the same dsp_mixer.cpp as the PPU did, on copies of the voice
// blocks, reading ARAM and main memory by DMA through a small cache. See ps3/spu_mix_ppu.cpp for the protocol.
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <spu_intrinsics.h>
#include <spu_mfcio.h>

#include "../spu_mix_shared.h"

// No environment and no console here.
#define getenv(name) ((char*)0)
#define fprintf(...) ((void)0)
#define static_assert(cond, msg) typedef char lm_static_assert_line_##__LINE__[(cond) ? 1 : -1]
#include "../../thirdparty/sms_audio/dsp_mixer.cpp"

namespace {

enum { TAG = 3 };
LmSpuControl s_ctl;
LmSpuTables s_tables __attribute__((aligned(128)));
LmSpuJob s_job;
LmSpuStatus s_status;
uint32_t s_generation, s_next;

void dma_wait()
{
	mfc_write_tag_mask(1u << TAG);
	mfc_read_tag_status_all();
}

// ls, ea and size are multiples of 16.
void dma_get(void* ls, uint32_t ea, uint32_t size)
{
	uint8_t* p = (uint8_t*)ls;
	while (size) {
		const uint32_t c = size > 16384 ? 16384 : size;
		mfc_get(p, ea, c, TAG, 0, 0);
		p += c, ea += c, size -= c;
	}
	dma_wait();
}
void dma_put(const void* ls, uint32_t ea, uint32_t size)
{
	mfc_put((void*)ls, ea, size, TAG, 0, 0);
	dma_wait();
}

// ---- read cache (emptied for every job) ------------------------------------
enum { LINE = 512, LINES = 64, SPARE = 16 };
uint8_t s_line[LINES][LINE + SPARE] __attribute__((aligned(128)));
uint32_t s_tag[LINES];

// A pointer to the byte at ea with at least SPARE bytes readable behind it; `end`: first address past the block.
const uint8_t* cached(uint32_t ea, uint32_t end)
{
	const uint32_t base = ea & ~(uint32_t)(LINE - 1), k = (ea >> 9) & (LINES - 1);
	if (s_tag[k] != base) {
		uint32_t size = LINE + SPARE;
		if (end - base < size)
			size = (end - base + 15) & ~15u;
		dma_get(s_line[k], base, size);
		s_tag[k] = base;
	}
	return s_line[k] + (ea - base);
}

const uint8_t* spu_aram(uint32_t addr)
{
	addr &= s_ctl.aramSize - 1;
	if (addr + 16 > s_ctl.aramSize)
		return 0;
	// aramSize is a multiple of the line: the spare bytes of the last line are not read past the block
	return cached(s_ctl.aram + addr, s_ctl.aram + s_ctl.aramSize);
}

bool guest_ea(uint32_t a, uint32_t bytes, uint32_t& ea)
{
	if (a < 0x01800000u)
		a |= 0x80000000u;
	if (!(a >= 0x80000000u && a + bytes <= 0x81800000u && a + bytes >= a))
		return false;
	ea = s_ctl.mem + (a & s_ctl.memMask);
	return true;
}

// One sample at a time (the streams' rings): a whole segment is not offered, resample_ring then asks per sample.
int16_t* spu_mram(uint32_t addr, uint32_t samples)
{
	uint32_t ea;
	if (samples != 1 || !addr || !guest_ea(addr, 4, ea))
		return 0;
	return (int16_t*)cached(ea, s_ctl.mem + s_ctl.memMask + 1);
}

// ---- effect delay lines ----------------------------------------------------
int16_t s_delay[LM_SPUMIX_FXMAX + 16] __attribute__((aligned(128)));
uint32_t s_delayShift;  // samples between s_delay[0] and the line's start (its alignment)

}  // namespace

namespace {
int16_t* lmspu_fx_get(uint32_t addr, uint32_t len)
{
	uint32_t ea;
	if (!addr || len > LM_SPUMIX_FXMAX || !guest_ea(addr, len * 2 + 2, ea) || (ea & 1))
		return 0;
	s_delayShift = (ea & 15) / 2;
	dma_get(s_delay, ea & ~15u, ((ea & 15) + len * 2 + 15) & ~15u);
	return s_delay + s_delayShift;
}

// Writes back samples pos.. (wrapping at len). Single 2-byte transfers at the unaligned ends, so that nothing
// outside the range is touched.
void put_range(uint32_t ea, const int16_t* from, uint32_t bytes)
{
	const uint8_t* p = (const uint8_t*)from;
	while (bytes && (ea & 15)) {
		dma_put(p, ea, 2);
		p += 2, ea += 2, bytes -= 2;
	}
	if (bytes & ~15u) {
		const uint32_t c = bytes & ~15u;
		dma_put(p, ea, c);
		p += c, ea += c, bytes -= c;
	}
	while (bytes) {
		dma_put(p, ea, 2);
		p += 2, ea += 2, bytes -= 2;
	}
}

void lmspu_fx_put(uint32_t addr, const int16_t* delay, uint32_t pos, uint32_t n, uint32_t len)
{
	uint32_t ea;
	if (!guest_ea(addr, len * 2 + 2, ea))
		return;
	while (n) {
		const uint32_t m = n < len - pos ? n : len - pos;
		put_range(ea + pos * 2, delay + pos, m * 2);
		n -= m;
		pos = 0;
	}
}
}  // namespace

namespace {

// The filter histories live in the voice blocks, which the PPU no longer filters: they are carried over here.
int16_t s_lp[LM_SPUMIX_VOICES][2], s_iir[LM_SPUMIX_VOICES][4];
int16_t s_out[2][160] __attribute__((aligned(128)));

bool bit(const uint32_t* m, int i) { return (m[i >> 5] >> (i & 31)) & 1; }

// The next job, if the PPU has published it.
bool step()
{
	static uint32_t head[4] __attribute__((aligned(16)));
	const uint32_t ea = s_ctl.jobs + (s_next % LM_SPUMIX_RING) * (uint32_t)sizeof(LmSpuJob);
	dma_get(head, ea, 16);
	if (head[0] != s_next + 1)
		return false;
	const uint32_t t0 = spu_readch(SPU_RdDec);
	const uint32_t fixed = (uint32_t)offsetof(LmSpuJob, voices);
	dma_get(&s_job, ea, fixed);
	for (int i = 0; i < LM_SPUMIX_VOICES; i++)
		if (bit(s_job.render, i)) {
			const uint32_t at = fixed + i * LM_SPUMIX_VOICE;
			mfc_get(s_job.voices + i * LM_SPUMIX_VOICE, ea + at, LM_SPUMIX_VOICE, TAG, 0, 0);
		}
	dma_wait();
	if (s_generation != s_job.generation) {
		s_generation = s_job.generation;
		dma_get(&s_tables, s_ctl.tables, sizeof s_tables);
		port_dspmix_setup(s_tables.nvoices, s_job.voices, s_tables.hasRes ? s_tables.res : 0,
		                  s_tables.hasAfc ? s_tables.afc : 0, s_tables.hasFx ? s_job.fx : 0);
	}
	memset(s_tag, 0xFF, sizeof s_tag);
	for (int i = 0; i < LM_SPUMIX_VOICES; i++) {
		Voice& v = ((Voice*)s_job.voices)[i];
		g.dec[i].frame = 0;  // its cached frame pointer is from the last job
		if (bit(s_job.render, i)) {
			if (!v.resetVpb) {
				memcpy(v.lpHist, s_lp[i], sizeof v.lpHist);
				memcpy(v.iirHist, s_iir[i], sizeof v.iirHist);
			}
		} else {
			v.enabled = bit(s_job.inactive, i) ? 0 : 1;
			v.done    = 1;
		}
	}
	port_dspmix_render(s_out[0], s_out[1], (int)s_job.n, (uint16_t)s_job.master);
	for (int i = 0; i < LM_SPUMIX_VOICES; i++)
		if (bit(s_job.render, i)) {
			const Voice& v = ((const Voice*)s_job.voices)[i];
			memcpy(s_lp[i], v.lpHist, sizeof v.lpHist);
			memcpy(s_iir[i], v.iirHist, sizeof v.iirHist);
		}
	dma_put(s_out[0], s_job.outA, s_job.n * 2);
	dma_put(s_out[1], s_job.outB, s_job.n * 2);
	s_next++;
	s_status.done = s_next;
	s_status.ticks += t0 - spu_readch(SPU_RdDec);  // the decrementer counts down
	dma_put(&s_status, s_ctl.status, 16);
	return true;
}

void init(uint32_t control_ea)
{
	dma_get(&s_ctl, control_ea, sizeof s_ctl);
	spu_writech(SPU_WrDec, 0xFFFFFFFFu);
	port_dspmix_set_aram(spu_aram);
	port_dspmix_set_mram(spu_mram);
}

}  // namespace

extern "C" void lmspu_run(uint32_t control_ea)
{
	init(control_ea);
	for (;;)
		if (!step())
			spu_read_signal1();  // sleeps until the PPU publishes another job
}
