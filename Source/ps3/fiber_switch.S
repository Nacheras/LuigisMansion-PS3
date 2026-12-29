/* Fiber context switch for the PS3 PPU (Cell LV2 ABI: 64-bit regs, 32-bit pointers, 8-byte function
 * descriptors {u32 code, u32 toc}). Saves the callee-saved set (r2, r14-r31, f20-f31, v20-v31, lr, cr, sp)
 * of `from` (r3) and restores `to` (r4), then branches to to's lr on to's stack.
 * ALL context fields are 64-bit so the layout does not depend on pointer size (fiber_ps3.c checks it):
 *   0 sp, 8 lr, 16 cr, 24 r2(toc), 32 r14..r31 (18*8), 176 f20..f31 (12*8), 272 v20..v31 (12*16)
 * v20 is at 272 = 16*17: 16-byte aligned as long as the LmFiber base is (stvx/lvx ignore the low 4 bits). */
	.section ".text"
#define CTX_SP 0
#define CTX_LR 8
#define CTX_CR 16
#define CTX_TOC 24
#define CTX_R14 32
#define CTX_F20 176
#define CTX_V20 272

	.section ".opd","aw"
	.align 2
	.globl lm_fiber_switch_asm
lm_fiber_switch_asm:
	.long .lm_fiber_switch_asm,.TOC.@tocbase32
	.size lm_fiber_switch_asm,.-lm_fiber_switch_asm
	.previous
	.type .lm_fiber_switch_asm,@function
	.globl .lm_fiber_switch_asm
	.section ".text"
.lm_fiber_switch_asm:
	/* r3 = from*, r4 = to* */
	mr	9,3
	mr	10,4
	/* save from */
	mflr	0
	std	0, CTX_LR(9)
	mfcr	0
	std	0, CTX_CR(9)
	std	1, CTX_SP(9)
	std	2, CTX_TOC(9)
	std	14, CTX_R14+0(9)
	std	15, CTX_R14+8(9)
	std	16, CTX_R14+16(9)
	std	17, CTX_R14+24(9)
	std	18, CTX_R14+32(9)
	std	19, CTX_R14+40(9)
	std	20, CTX_R14+48(9)
	std	21, CTX_R14+56(9)
	std	22, CTX_R14+64(9)
	std	23, CTX_R14+72(9)
	std	24, CTX_R14+80(9)
	std	25, CTX_R14+88(9)
	std	26, CTX_R14+96(9)
	std	27, CTX_R14+104(9)
	std	28, CTX_R14+112(9)
	std	29, CTX_R14+120(9)
	std	30, CTX_R14+128(9)
	std	31, CTX_R14+136(9)
	stfd	20, CTX_F20+0(9)
	stfd	21, CTX_F20+8(9)
	stfd	22, CTX_F20+16(9)
	stfd	23, CTX_F20+24(9)
	stfd	24, CTX_F20+32(9)
	stfd	25, CTX_F20+40(9)
	stfd	26, CTX_F20+48(9)
	stfd	27, CTX_F20+56(9)
	stfd	28, CTX_F20+64(9)
	stfd	29, CTX_F20+72(9)
	stfd	30, CTX_F20+80(9)
	stfd	31, CTX_F20+88(9)
	addi	11,9,CTX_V20
	stvx	20,0,11
	addi	11,9,CTX_V20+16
	stvx	21,0,11
	addi	11,9,CTX_V20+32
	stvx	22,0,11
	addi	11,9,CTX_V20+48
	stvx	23,0,11
	addi	11,9,CTX_V20+64
	stvx	24,0,11
	addi	11,9,CTX_V20+80
	stvx	25,0,11
	addi	11,9,CTX_V20+96
	stvx	26,0,11
	addi	11,9,CTX_V20+112
	stvx	27,0,11
	addi	11,9,CTX_V20+128
	stvx	28,0,11
	addi	11,9,CTX_V20+144
	stvx	29,0,11
	addi	11,9,CTX_V20+160
	stvx	30,0,11
	addi	11,9,CTX_V20+176
	stvx	31,0,11
	/* restore to */
	ld	0, CTX_CR(10)
	mtcr	0
	ld	2, CTX_TOC(10)
	ld	14, CTX_R14+0(10)
	ld	15, CTX_R14+8(10)
	ld	16, CTX_R14+16(10)
	ld	17, CTX_R14+24(10)
	ld	18, CTX_R14+32(10)
	ld	19, CTX_R14+40(10)
	ld	20, CTX_R14+48(10)
	ld	21, CTX_R14+56(10)
	ld	22, CTX_R14+64(10)
	ld	23, CTX_R14+72(10)
	ld	24, CTX_R14+80(10)
	ld	25, CTX_R14+88(10)
	ld	26, CTX_R14+96(10)
	ld	27, CTX_R14+104(10)
	ld	28, CTX_R14+112(10)
	ld	29, CTX_R14+120(10)
	ld	30, CTX_R14+128(10)
	ld	31, CTX_R14+136(10)
	lfd	20, CTX_F20+0(10)
	lfd	21, CTX_F20+8(10)
	lfd	22, CTX_F20+16(10)
	lfd	23, CTX_F20+24(10)
	lfd	24, CTX_F20+32(10)
	lfd	25, CTX_F20+40(10)
	lfd	26, CTX_F20+48(10)
	lfd	27, CTX_F20+56(10)
	lfd	28, CTX_F20+64(10)
	lfd	29, CTX_F20+72(10)
	lfd	30, CTX_F20+80(10)
	lfd	31, CTX_F20+88(10)
	addi	11,10,CTX_V20
	lvx	20,0,11
	addi	11,10,CTX_V20+16
	lvx	21,0,11
	addi	11,10,CTX_V20+32
	lvx	22,0,11
	addi	11,10,CTX_V20+48
	lvx	23,0,11
	addi	11,10,CTX_V20+64
	lvx	24,0,11
	addi	11,10,CTX_V20+80
	lvx	25,0,11
	addi	11,10,CTX_V20+96
	lvx	26,0,11
	addi	11,10,CTX_V20+112
	lvx	27,0,11
	addi	11,10,CTX_V20+128
	lvx	28,0,11
	addi	11,10,CTX_V20+144
	lvx	29,0,11
	addi	11,10,CTX_V20+160
	lvx	30,0,11
	addi	11,10,CTX_V20+176
	lvx	31,0,11
	ld	0, CTX_LR(10)
	mtlr	0
	ld	1, CTX_SP(10)
	blr

/* First entry of a created fiber: r30 = arg, r31 = ADDRESS OF entry's FUNCTION DESCRIPTOR (set by
 * lm_fiber_create). A C function pointer on the PS3 points to {u32 code, u32 toc}, not to code: load both. */
	.section ".opd","aw"
	.align 2
	.globl lm_fiber_trampoline
lm_fiber_trampoline:
	.long .lm_fiber_trampoline,.TOC.@tocbase32
	.size lm_fiber_trampoline,.-lm_fiber_trampoline
	.previous
	.type .lm_fiber_trampoline,@function
	.globl .lm_fiber_trampoline
	.section ".text"
.lm_fiber_trampoline:
	mr	3,30
	lwz	0,0(31)
	lwz	2,4(31)
	mtctr	0
	bctrl
.Lpark:
	b	.Lpark
