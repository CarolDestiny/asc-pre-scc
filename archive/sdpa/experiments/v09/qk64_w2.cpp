// qk64_w2: one head, D=64 only. Q/K already packed as FP64 [panel,64,6/8],
// zero-padded rows; packed buffers must be 32-byte aligned. Full contiguous FP64 output.
// All bilinear transforms and workspaces are per call. No score/operand caching.
// Rank-7 split along global panel halves. Leaves go to L1/L2 scratch in contiguous planes.
// Phase clocks optional; no cross-call data. Packed inputs as in v08 (6/8). D=64.
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <chrono>
#include <memory>
#include <immintrin.h>
using I=std::ptrdiff_t;
using clk=std::chrono::steady_clock;
static long long ns(){return std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count();}
template<int M,int N,int D,int U,bool NT>inline void micro(const double*,const double*,double*,I);
template<> __attribute__((always_inline)) inline void micro<6,8,64,8,false>(const double* q,const double* k,double* o,I stride) { I count=8; asm volatile(
"vxorpd %%ymm0,%%ymm0,%%ymm0\n\t"
"vxorpd %%ymm1,%%ymm1,%%ymm1\n\t"
"vxorpd %%ymm2,%%ymm2,%%ymm2\n\t"
"vxorpd %%ymm3,%%ymm3,%%ymm3\n\t"
"vxorpd %%ymm4,%%ymm4,%%ymm4\n\t"
"vxorpd %%ymm5,%%ymm5,%%ymm5\n\t"
"vxorpd %%ymm6,%%ymm6,%%ymm6\n\t"
"vxorpd %%ymm7,%%ymm7,%%ymm7\n\t"
"vxorpd %%ymm8,%%ymm8,%%ymm8\n\t"
"vxorpd %%ymm9,%%ymm9,%%ymm9\n\t"
"vxorpd %%ymm10,%%ymm10,%%ymm10\n\t"
"vxorpd %%ymm11,%%ymm11,%%ymm11\n\t"
".p2align 5\n\t"
"1:\n\t"
"vmovupd 0(%[k]),%%ymm12\n\t"
"vmovupd 32(%[k]),%%ymm13\n\t"
"vbroadcastsd 0(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm0\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm1\n\t"
"vbroadcastsd 8(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm2\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm3\n\t"
"vbroadcastsd 16(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm4\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm5\n\t"
"vbroadcastsd 24(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm6\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm7\n\t"
"vbroadcastsd 32(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm8\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm9\n\t"
"vbroadcastsd 40(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm10\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm11\n\t"
"vmovupd 64(%[k]),%%ymm12\n\t"
"vmovupd 96(%[k]),%%ymm13\n\t"
"vbroadcastsd 48(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm0\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm1\n\t"
"vbroadcastsd 56(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm2\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm3\n\t"
"vbroadcastsd 64(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm4\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm5\n\t"
"vbroadcastsd 72(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm6\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm7\n\t"
"vbroadcastsd 80(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm8\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm9\n\t"
"vbroadcastsd 88(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm10\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm11\n\t"
"vmovupd 128(%[k]),%%ymm12\n\t"
"vmovupd 160(%[k]),%%ymm13\n\t"
"vbroadcastsd 96(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm0\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm1\n\t"
"vbroadcastsd 104(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm2\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm3\n\t"
"vbroadcastsd 112(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm4\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm5\n\t"
"vbroadcastsd 120(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm6\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm7\n\t"
"vbroadcastsd 128(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm8\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm9\n\t"
"vbroadcastsd 136(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm10\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm11\n\t"
"vmovupd 192(%[k]),%%ymm12\n\t"
"vmovupd 224(%[k]),%%ymm13\n\t"
"vbroadcastsd 144(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm0\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm1\n\t"
"vbroadcastsd 152(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm2\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm3\n\t"
"vbroadcastsd 160(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm4\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm5\n\t"
"vbroadcastsd 168(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm6\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm7\n\t"
"vbroadcastsd 176(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm8\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm9\n\t"
"vbroadcastsd 184(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm10\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm11\n\t"
"vmovupd 256(%[k]),%%ymm12\n\t"
"vmovupd 288(%[k]),%%ymm13\n\t"
"vbroadcastsd 192(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm0\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm1\n\t"
"vbroadcastsd 200(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm2\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm3\n\t"
"vbroadcastsd 208(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm4\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm5\n\t"
"vbroadcastsd 216(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm6\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm7\n\t"
"vbroadcastsd 224(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm8\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm9\n\t"
"vbroadcastsd 232(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm10\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm11\n\t"
"vmovupd 320(%[k]),%%ymm12\n\t"
"vmovupd 352(%[k]),%%ymm13\n\t"
"vbroadcastsd 240(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm0\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm1\n\t"
"vbroadcastsd 248(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm2\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm3\n\t"
"vbroadcastsd 256(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm4\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm5\n\t"
"vbroadcastsd 264(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm6\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm7\n\t"
"vbroadcastsd 272(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm8\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm9\n\t"
"vbroadcastsd 280(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm10\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm11\n\t"
"vmovupd 384(%[k]),%%ymm12\n\t"
"vmovupd 416(%[k]),%%ymm13\n\t"
"vbroadcastsd 288(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm0\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm1\n\t"
"vbroadcastsd 296(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm2\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm3\n\t"
"vbroadcastsd 304(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm4\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm5\n\t"
"vbroadcastsd 312(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm6\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm7\n\t"
"vbroadcastsd 320(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm8\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm9\n\t"
"vbroadcastsd 328(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm10\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm11\n\t"
"vmovupd 448(%[k]),%%ymm12\n\t"
"vmovupd 480(%[k]),%%ymm13\n\t"
"vbroadcastsd 336(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm0\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm1\n\t"
"vbroadcastsd 344(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm2\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm3\n\t"
"vbroadcastsd 352(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm4\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm5\n\t"
"vbroadcastsd 360(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm6\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm7\n\t"
"vbroadcastsd 368(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm8\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm9\n\t"
"vbroadcastsd 376(%[q]),%%ymm15\n\t"
"vfmadd231pd %%ymm12,%%ymm15,%%ymm10\n\t"
"vfmadd231pd %%ymm13,%%ymm15,%%ymm11\n\t"
"add $384,%[q]\n\t"
"add $512,%[k]\n\t"
"dec %[count]\n\t"
"jnz 1b\n\t"
"vmovupd %%ymm0,0(%[o])\n\t"
"vmovupd %%ymm1,32(%[o])\n\t"
"add %[stride],%[o]\n\t"
"vmovupd %%ymm2,0(%[o])\n\t"
"vmovupd %%ymm3,32(%[o])\n\t"
"add %[stride],%[o]\n\t"
"vmovupd %%ymm4,0(%[o])\n\t"
"vmovupd %%ymm5,32(%[o])\n\t"
"add %[stride],%[o]\n\t"
"vmovupd %%ymm6,0(%[o])\n\t"
"vmovupd %%ymm7,32(%[o])\n\t"
"add %[stride],%[o]\n\t"
"vmovupd %%ymm8,0(%[o])\n\t"
"vmovupd %%ymm9,32(%[o])\n\t"
"add %[stride],%[o]\n\t"
"vmovupd %%ymm10,0(%[o])\n\t"
"vmovupd %%ymm11,32(%[o])\n\t"
: [q] "+&r"(q),[k] "+&r"(k),[o] "+&r"(o),[count] "+&r"(count) : [stride] "r"(stride) : "cc","memory","ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15"); }

struct Buf{double* x;explicit Buf(I n):x(static_cast<double*>(_mm_malloc(n*8,64))){}~Buf(){_mm_free(x);}Buf(const Buf&)=delete;};
#include <immintrin.h>
struct V12 { __m256d a[12]; };
inline __attribute__((always_inline)) void d16_plus(const double* q,const double* k,V12& v){I cnt=4;
register __m256d a0 asm("ymm0")=v.a[0];
register __m256d a1 asm("ymm1")=v.a[1];
register __m256d a2 asm("ymm2")=v.a[2];
register __m256d a3 asm("ymm3")=v.a[3];
register __m256d a4 asm("ymm4")=v.a[4];
register __m256d a5 asm("ymm5")=v.a[5];
register __m256d a6 asm("ymm6")=v.a[6];
register __m256d a7 asm("ymm7")=v.a[7];
register __m256d a8 asm("ymm8")=v.a[8];
register __m256d a9 asm("ymm9")=v.a[9];
register __m256d a10 asm("ymm10")=v.a[10];
register __m256d a11 asm("ymm11")=v.a[11];
asm volatile(
".p2align 5\n\t"
"1:\n\t"
"vmovupd 0(%[k]),%%ymm12\n\t"
"vmovupd 32(%[k]),%%ymm13\n\t"
"vbroadcastsd 0(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm0\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm1\n\t"
"vbroadcastsd 8(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm2\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm3\n\t"
"vbroadcastsd 16(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm4\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm5\n\t"
"vbroadcastsd 24(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm6\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm7\n\t"
"vbroadcastsd 32(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm8\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm9\n\t"
"vbroadcastsd 40(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm10\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm11\n\t"
"vmovupd 64(%[k]),%%ymm12\n\t"
"vmovupd 96(%[k]),%%ymm13\n\t"
"vbroadcastsd 48(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm0\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm1\n\t"
"vbroadcastsd 56(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm2\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm3\n\t"
"vbroadcastsd 64(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm4\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm5\n\t"
"vbroadcastsd 72(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm6\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm7\n\t"
"vbroadcastsd 80(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm8\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm9\n\t"
"vbroadcastsd 88(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm10\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm11\n\t"
"vmovupd 128(%[k]),%%ymm12\n\t"
"vmovupd 160(%[k]),%%ymm13\n\t"
"vbroadcastsd 96(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm0\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm1\n\t"
"vbroadcastsd 104(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm2\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm3\n\t"
"vbroadcastsd 112(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm4\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm5\n\t"
"vbroadcastsd 120(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm6\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm7\n\t"
"vbroadcastsd 128(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm8\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm9\n\t"
"vbroadcastsd 136(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm10\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm11\n\t"
"vmovupd 192(%[k]),%%ymm12\n\t"
"vmovupd 224(%[k]),%%ymm13\n\t"
"vbroadcastsd 144(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm0\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm1\n\t"
"vbroadcastsd 152(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm2\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm3\n\t"
"vbroadcastsd 160(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm4\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm5\n\t"
"vbroadcastsd 168(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm6\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm7\n\t"
"vbroadcastsd 176(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm8\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm9\n\t"
"vbroadcastsd 184(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm10\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm11\n\t"
"add $192,%[q]\n\t"
"add $256,%[k]\n\t"
"dec %[cnt]\n\t"
"jnz 1b\n\t"
: "+x"(a0),"+x"(a1),"+x"(a2),"+x"(a3),"+x"(a4),"+x"(a5),"+x"(a6),"+x"(a7),"+x"(a8),"+x"(a9),"+x"(a10),"+x"(a11), [q]"+&r"(q),[k]"+&r"(k),[cnt]"+&r"(cnt)::"cc","memory","ymm12","ymm13","ymm14");
v.a[0]=a0;v.a[1]=a1;v.a[2]=a2;v.a[3]=a3;v.a[4]=a4;v.a[5]=a5;v.a[6]=a6;v.a[7]=a7;v.a[8]=a8;v.a[9]=a9;v.a[10]=a10;v.a[11]=a11;}
inline __attribute__((always_inline)) void d16_new(const double* q,const double* k,V12& v){I cnt=4;
register __m256d a0 asm("ymm0");
register __m256d a1 asm("ymm1");
register __m256d a2 asm("ymm2");
register __m256d a3 asm("ymm3");
register __m256d a4 asm("ymm4");
register __m256d a5 asm("ymm5");
register __m256d a6 asm("ymm6");
register __m256d a7 asm("ymm7");
register __m256d a8 asm("ymm8");
register __m256d a9 asm("ymm9");
register __m256d a10 asm("ymm10");
register __m256d a11 asm("ymm11");
asm volatile(
"vxorpd %%ymm0,%%ymm0,%%ymm0\n\t"
"vxorpd %%ymm1,%%ymm1,%%ymm1\n\t"
"vxorpd %%ymm2,%%ymm2,%%ymm2\n\t"
"vxorpd %%ymm3,%%ymm3,%%ymm3\n\t"
"vxorpd %%ymm4,%%ymm4,%%ymm4\n\t"
"vxorpd %%ymm5,%%ymm5,%%ymm5\n\t"
"vxorpd %%ymm6,%%ymm6,%%ymm6\n\t"
"vxorpd %%ymm7,%%ymm7,%%ymm7\n\t"
"vxorpd %%ymm8,%%ymm8,%%ymm8\n\t"
"vxorpd %%ymm9,%%ymm9,%%ymm9\n\t"
"vxorpd %%ymm10,%%ymm10,%%ymm10\n\t"
"vxorpd %%ymm11,%%ymm11,%%ymm11\n\t"
".p2align 5\n\t"
"1:\n\t"
"vmovupd 0(%[k]),%%ymm12\n\t"
"vmovupd 32(%[k]),%%ymm13\n\t"
"vbroadcastsd 0(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm0\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm1\n\t"
"vbroadcastsd 8(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm2\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm3\n\t"
"vbroadcastsd 16(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm4\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm5\n\t"
"vbroadcastsd 24(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm6\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm7\n\t"
"vbroadcastsd 32(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm8\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm9\n\t"
"vbroadcastsd 40(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm10\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm11\n\t"
"vmovupd 64(%[k]),%%ymm12\n\t"
"vmovupd 96(%[k]),%%ymm13\n\t"
"vbroadcastsd 48(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm0\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm1\n\t"
"vbroadcastsd 56(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm2\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm3\n\t"
"vbroadcastsd 64(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm4\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm5\n\t"
"vbroadcastsd 72(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm6\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm7\n\t"
"vbroadcastsd 80(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm8\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm9\n\t"
"vbroadcastsd 88(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm10\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm11\n\t"
"vmovupd 128(%[k]),%%ymm12\n\t"
"vmovupd 160(%[k]),%%ymm13\n\t"
"vbroadcastsd 96(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm0\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm1\n\t"
"vbroadcastsd 104(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm2\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm3\n\t"
"vbroadcastsd 112(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm4\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm5\n\t"
"vbroadcastsd 120(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm6\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm7\n\t"
"vbroadcastsd 128(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm8\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm9\n\t"
"vbroadcastsd 136(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm10\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm11\n\t"
"vmovupd 192(%[k]),%%ymm12\n\t"
"vmovupd 224(%[k]),%%ymm13\n\t"
"vbroadcastsd 144(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm0\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm1\n\t"
"vbroadcastsd 152(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm2\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm3\n\t"
"vbroadcastsd 160(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm4\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm5\n\t"
"vbroadcastsd 168(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm6\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm7\n\t"
"vbroadcastsd 176(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm8\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm9\n\t"
"vbroadcastsd 184(%[q]),%%ymm14\n\t"
"vfmadd231pd %%ymm12,%%ymm14,%%ymm10\n\t"
"vfmadd231pd %%ymm13,%%ymm14,%%ymm11\n\t"
"add $192,%[q]\n\t"
"add $256,%[k]\n\t"
"dec %[cnt]\n\t"
"jnz 1b\n\t"
: "=x"(a0),"=x"(a1),"=x"(a2),"=x"(a3),"=x"(a4),"=x"(a5),"=x"(a6),"=x"(a7),"=x"(a8),"=x"(a9),"=x"(a10),"=x"(a11), [q]"+&r"(q),[k]"+&r"(k),[cnt]"+&r"(cnt)::"cc","memory","ymm12","ymm13","ymm14");
v.a[0]=a0;v.a[1]=a1;v.a[2]=a2;v.a[3]=a3;v.a[4]=a4;v.a[5]=a5;v.a[6]=a6;v.a[7]=a7;v.a[8]=a8;v.a[9]=a9;v.a[10]=a10;v.a[11]=a11;}
inline __attribute__((always_inline)) void d16_minus(const double* q,const double* k,V12& v){I cnt=4;
register __m256d a0 asm("ymm0")=v.a[0];
register __m256d a1 asm("ymm1")=v.a[1];
register __m256d a2 asm("ymm2")=v.a[2];
register __m256d a3 asm("ymm3")=v.a[3];
register __m256d a4 asm("ymm4")=v.a[4];
register __m256d a5 asm("ymm5")=v.a[5];
register __m256d a6 asm("ymm6")=v.a[6];
register __m256d a7 asm("ymm7")=v.a[7];
register __m256d a8 asm("ymm8")=v.a[8];
register __m256d a9 asm("ymm9")=v.a[9];
register __m256d a10 asm("ymm10")=v.a[10];
register __m256d a11 asm("ymm11")=v.a[11];
asm volatile(
".p2align 5\n\t"
"1:\n\t"
"vmovupd 0(%[k]),%%ymm12\n\t"
"vmovupd 32(%[k]),%%ymm13\n\t"
"vbroadcastsd 0(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm0\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm1\n\t"
"vbroadcastsd 8(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm2\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm3\n\t"
"vbroadcastsd 16(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm4\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm5\n\t"
"vbroadcastsd 24(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm6\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm7\n\t"
"vbroadcastsd 32(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm8\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm9\n\t"
"vbroadcastsd 40(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm10\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm11\n\t"
"vmovupd 64(%[k]),%%ymm12\n\t"
"vmovupd 96(%[k]),%%ymm13\n\t"
"vbroadcastsd 48(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm0\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm1\n\t"
"vbroadcastsd 56(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm2\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm3\n\t"
"vbroadcastsd 64(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm4\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm5\n\t"
"vbroadcastsd 72(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm6\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm7\n\t"
"vbroadcastsd 80(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm8\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm9\n\t"
"vbroadcastsd 88(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm10\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm11\n\t"
"vmovupd 128(%[k]),%%ymm12\n\t"
"vmovupd 160(%[k]),%%ymm13\n\t"
"vbroadcastsd 96(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm0\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm1\n\t"
"vbroadcastsd 104(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm2\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm3\n\t"
"vbroadcastsd 112(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm4\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm5\n\t"
"vbroadcastsd 120(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm6\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm7\n\t"
"vbroadcastsd 128(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm8\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm9\n\t"
"vbroadcastsd 136(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm10\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm11\n\t"
"vmovupd 192(%[k]),%%ymm12\n\t"
"vmovupd 224(%[k]),%%ymm13\n\t"
"vbroadcastsd 144(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm0\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm1\n\t"
"vbroadcastsd 152(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm2\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm3\n\t"
"vbroadcastsd 160(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm4\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm5\n\t"
"vbroadcastsd 168(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm6\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm7\n\t"
"vbroadcastsd 176(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm8\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm9\n\t"
"vbroadcastsd 184(%[q]),%%ymm14\n\t"
"vfnmadd231pd %%ymm12,%%ymm14,%%ymm10\n\t"
"vfnmadd231pd %%ymm13,%%ymm14,%%ymm11\n\t"
"add $192,%[q]\n\t"
"add $256,%[k]\n\t"
"dec %[cnt]\n\t"
"jnz 1b\n\t"
: "+x"(a0),"+x"(a1),"+x"(a2),"+x"(a3),"+x"(a4),"+x"(a5),"+x"(a6),"+x"(a7),"+x"(a8),"+x"(a9),"+x"(a10),"+x"(a11), [q]"+&r"(q),[k]"+&r"(k),[cnt]"+&r"(cnt)::"cc","memory","ymm12","ymm13","ymm14");
v.a[0]=a0;v.a[1]=a1;v.a[2]=a2;v.a[3]=a3;v.a[4]=a4;v.a[5]=a5;v.a[6]=a6;v.a[7]=a7;v.a[8]=a8;v.a[9]=a9;v.a[10]=a10;v.a[11]=a11;}

// For B the packed source is transposed, i.e. [B11,B21,B12,B22].
template<bool Q>inline void form7(double a,double b,double c,double d,double (&v)[7]){
    if constexpr(Q){double s1=c+d,s2=s1-a;v[0]=a;v[1]=b;v[2]=s2;v[3]=a-c;v[4]=s1;v[5]=-d;v[6]=b-s2;}
    else {double t1=c-a,t2=d-t1;v[0]=a;v[1]=b;v[2]=t2;v[3]=d-c;v[4]=t1;v[5]=t2-b;v[6]=d;}
}
template<int W,int Block,bool Q>void doublepack(const double* x,I mp,I valid,double* out){
    // Block -> outer term -> inner term -> microtile -> D16. Fold signs of both negative products into Q.
    alignas(64) double z[64*W]{};constexpr I h=16*W;
    for(I i=0;i<mp;++i){double* base=out+((i/Block)*49*Block+i%Block)*h;auto st=Block*h;
        const double* row[4];for(int r=0;r<4;++r)row[r]=r*mp+i<valid?x+(r*mp+i)*64*W:z;
        for(int f=0;f<h;++f){double v[4][7];for(int r=0;r<2;++r)for(int d=0;d<2;++d)form7<Q>(row[r][f+d*h],row[r][f+(d+2)*h],row[2+r][f+d*h],row[2+r][f+(d+2)*h],v[2*r+d]);
            for(int t=0;t<7;++t){double inner[7];form7<Q>(v[0][t],v[1][t],v[2][t],v[3][t],inner);for(int u=0;u<7;++u)base[(t*7+u)*st+f]=inner[u];}}}
}
inline __attribute__((always_inline)) V12 read12(const double* p){V12 v;for(int i=0;i<12;++i)v.a[i]=_mm256_load_pd(p+4*i);return v;}
inline __attribute__((always_inline)) void write12(double* p,const V12& v){for(int i=0;i<12;++i)_mm256_store_pd(p+4*i,v.a[i]);}
template<int T>inline __attribute__((always_inline)) void finish1(int i,__m256d z,double* tmp0,double* tmp1,double* out,I stride,I dy,I dx){
    {if constexpr(T!=0 && T!=4)z=_mm256_add_pd(z,_mm256_load_pd((T==5?tmp1:tmp0)+4*i));
        if constexpr(T==0||T==2)_mm256_store_pd(tmp0+i*4,z);
        else if constexpr(T==3)_mm256_store_pd(tmp1+i*4,z);
        else {auto dst=out+(i/2)*stride+(i%2)*4;
            if constexpr(T==4){_mm256_store_pd(tmp0+i*4,_mm256_add_pd(z,_mm256_load_pd(tmp0+i*4)));_mm256_stream_pd(dst+dy+dx,_mm256_add_pd(z,_mm256_load_pd(tmp1+i*4)));}
            else _mm256_stream_pd(dst+(T==5?dy:T==6?dx:0),z);}}
}
template<int T>inline __attribute__((always_inline)) void finish(const V12& v,double* tmp0,double* tmp1,double* out,I stride,I dy,I dx){for(int i=0;i<12;++i)finish1<T>(i,v.a[i],tmp0,tmp1,out,stride,dy,dx);}
template<int T,int G,int R,int S>__attribute__((noinline)) void sweep(const double* q,const double* k,double* cpp,I stride,I dq,I dk,double* inner,double* outer){
    constexpr I iq=R*16*6,ik=S*16*8,els=R*S*48;constexpr I quad=G==0?0:G==1?2:1;
    for(int i=0;i<R;++i)for(int j=0;j<S;++j){auto a=q+i*16*6,b=k+j*16*8;auto c=cpp+i*6*stride+j*8;I off=(i*S+j)*48;auto s=inner+off,h=s+els;
        V12 v;if constexpr(G==0){d16_new(a,b,v);write12(s,v);d16_plus(a+iq,b+ik,v);}else if constexpr(G==1){v=read12(s);d16_plus(a+2*iq,b+2*ik,v);write12(s,v);d16_plus(a+3*iq,b+3*ik,v);write12(h,v);d16_plus(a+5*iq,b+5*ik,v);}else{
            d16_new(a+4*iq,b+4*ik,v);for(int ix=0;ix<12;++ix){auto z=_mm256_add_pd(v.a[ix],_mm256_load_pd(h+4*ix));finish1<T>(ix,z,outer+3*els+off,outer+7*els+off,c+dq+dk,stride,2*dq,2*dk);v.a[ix]=_mm256_add_pd(v.a[ix],_mm256_load_pd(s+4*ix));}
d16_plus(a+6*iq,b+6*ik,v);}
        finish<T>(v,outer+quad*els+off,outer+(quad+4)*els+off,c+(quad/2)*dq+(quad%2)*dk,stride,2*dq,2*dk);}
}
template<bool Q>inline void form7v(__m256d a,__m256d b,__m256d c,__m256d d,__m256d (&v)[7]){
    if constexpr(Q){auto s=_mm256_add_pd(c,d),t=_mm256_sub_pd(s,a);v[0]=a;v[1]=b;v[2]=t;v[3]=_mm256_sub_pd(a,c);v[4]=s;v[5]=_mm256_xor_pd(d,_mm256_set1_pd(-0.0));v[6]=_mm256_sub_pd(b,t);}
    else{auto s=_mm256_sub_pd(c,a),t=_mm256_sub_pd(d,s);v[0]=a;v[1]=b;v[2]=t;v[3]=_mm256_sub_pd(d,c);v[4]=s;v[5]=_mm256_sub_pd(t,b);v[6]=d;}}
template<int W,int Block,bool Q>void fastpack(const double* x,I mp,I valid,double* out,I first=0,I last=-1){
    constexpr I h=16*W;alignas(64)double zero[64*W]{},mid[7][4][h];if(last<0)last=mp;
    for(I i=first;i<last;++i){const double* src[4];for(int r=0;r<4;++r)src[r]=r*mp+i<valid?x+(r*mp+i)*64*W:zero;
        auto dest=out+(((i-first)/Block)*49*Block+(i-first)%Block)*h;
        for(int r=0;r<2;++r)for(int d=0;d<2;++d)for(int f=0;f<h;f+=4){auto a=src[r]+d*h+f,b=src[2+r]+d*h+f;__m256d v[7];form7v<Q>(_mm256_load_pd(a),_mm256_load_pd(a+2*h),_mm256_load_pd(b),_mm256_load_pd(b+2*h),v);for(int t=0;t<7;++t)_mm256_store_pd(mid[t][2*r+d]+f,v[t]);}
        for(int t=0;t<7;++t)for(int f=0;f<h;f+=4){__m256d v[7];form7v<Q>(_mm256_load_pd(mid[t][0]+f),_mm256_load_pd(mid[t][1]+f),_mm256_load_pd(mid[t][2]+f),_mm256_load_pd(mid[t][3]+f),v);for(int u=0;u<7;++u)_mm256_store_pd(dest+(t*7+u)*Block*h+f,v[u]);}}
}

template<int R,int S,bool Instrument,int Packing=0>int twolevel(const double* q,const double* k,double* o,I nr,I nc,long long* ph){
    I m=(nr+5)/6,n=(nc+7)/8,mp=(m+3)/4,np=(n+3)/4,qb=(mp+R-1)/R,kb=(np+S-1)/S;
    auto st=Instrument?ns():0;Buf aq((Packing==2?1:qb)*49*R*16*6),bk(kb*49*S*16*8),work(10*R*S*48);if(!aq.x||!bk.x||!work.x)return 1;
    if constexpr(Packing==0){doublepack<6,R,true>(q,mp,m,aq.x);doublepack<8,S,false>(k,np,n,bk.x);}else {if constexpr(Packing==1)fastpack<6,R,true>(q,mp,m,aq.x);fastpack<8,S,false>(k,np,n,bk.x);}auto prep=Instrument?ns()-st:0;
    I nm=std::max<I>(0,nr/6-3*mp),nn=std::max<I>(0,nc/8-3*np),im=nm/R*R,jn=nn/S*S;if(nc%4 || (reinterpret_cast<std::uintptr_t>(o)&31))im=jn=0;
    for(I si=0;si<im;si+=R){if constexpr(Packing==2){auto t=Instrument?ns():0;fastpack<6,R,true>(q,mp,m,aq.x,si,si+R);if constexpr(Instrument)prep+=ns()-t;}for(I sj=0;sj<jn;sj+=S){const double* a=aq.x+(Packing==2?0:si)*49*16*6,*b=bk.x+sj*49*16*8;auto c=o+si*6*nc+sj*8;auto in=work.x,outer=in+2*R*S*48;
#define INNER(t,g) sweep<t,g,R,S>(a+(t)*7*R*16*6,b+(t)*7*S*16*8,c,nc,mp*6*nc,np*8,in,outer);
#define OUTER(t) INNER(t,0) INNER(t,1) INNER(t,2)
        OUTER(0) OUTER(1) OUTER(2) OUTER(3) OUTER(4) OUTER(5) OUTER(6)
#undef INNER
#undef OUTER
    }}
    alignas(64)double local[48];auto edge=[&](I i,I j){for(int a=0;a<4;++a)for(int b=0;b<4;++b){I ri=(i+a*mp)*6,cj=(j+b*np)*8;if(ri>=nr||cj>=nc)continue;micro<6,8,64,8,false>(q+ri*64,k+cj*64,local,64);for(I r=0;r<std::min<I>(6,nr-ri);++r)std::copy_n(local+r*8,std::min<I>(8,nc-cj),o+(ri+r)*nc+cj);}};
    for(I i=0;i<im;++i)for(I j=jn;j<np;++j)edge(i,j);for(I i=im;i<mp;++i)for(I j=0;j<np;++j)edge(i,j);_mm_sfence();if constexpr(Instrument){auto t=ns()-st;ph[0]=prep;ph[1]=t-prep;ph[2]=0;ph[3]=t;}return 0;
}

extern "C" __declspec(dllexport) int qk64_w2(const double* q,const double* k,double* o,I nr,I nc){
    if(!q||!k||!o||nr<=0||nc<=0||((reinterpret_cast<std::uintptr_t>(q)|reinterpret_cast<std::uintptr_t>(k))&31))return 2;
    return twolevel<12,4,false,2>(q,k,o,nr,nc,nullptr);
}
