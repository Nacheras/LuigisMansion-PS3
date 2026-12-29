/* SPU thread entry of the sound mixer (the mixer itself is C++: spu_mix.cpp). */
#include <stdint.h>
#include <sys/spu_thread.h>

void lmspu_run(uint32_t control_ea);

int main(uint64_t control_ea)
{
    lmspu_run((uint32_t)control_ea);
    sys_spu_thread_exit(0);
    return 0;
}
