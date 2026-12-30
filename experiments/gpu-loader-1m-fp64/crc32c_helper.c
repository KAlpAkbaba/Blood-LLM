#include <stdint.h>
#include <stddef.h>
#include <nmmintrin.h>
#include <intrin.h>
#include <string.h>
__declspec(dllexport) int crc32c_available(void) { int cpu[4]; __cpuid(cpu,1); return (cpu[2] & (1<<20)) != 0; }
__declspec(dllexport) uint32_t crc32c_file_bytes(const uint8_t *p, size_t n) {
    uint64_t v=UINT32_C(0xffffffff);
    while(n>=8) {uint64_t x; memcpy(&x,p,8); v=_mm_crc32_u64(v,x);p+=8;n-=8;}
    while(n--) v=_mm_crc32_u8((uint32_t)v,*p++);
    return (uint32_t)v ^ UINT32_C(0xffffffff);
}
