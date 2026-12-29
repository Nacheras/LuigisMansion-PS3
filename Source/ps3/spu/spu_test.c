/* SPU toolchain test (step 1 of moving the sound mixer to an SPU): reads 16 bytes of main memory by DMA,
 * writes back the first word plus one, and ends. Started by Source/ps3/audio_ps3.cpp. */
#include <spu_intrinsics.h>
#include <spu_mfcio.h>
#include <sys/spu_thread.h>
#include <stdint.h>

static volatile uint32_t io[4] __attribute__((aligned(16)));

int main(uint64_t ea)
{
    mfc_get(io, ea, 16, 1, 0, 0);
    mfc_write_tag_mask(1u << 1);
    mfc_read_tag_status_all();
    io[1] = io[0] + 1;
    mfc_put(io, ea, 16, 1, 0, 0);
    mfc_read_tag_status_all();
    sys_spu_thread_exit(0);
    return 0;
}
