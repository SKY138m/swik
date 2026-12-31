// CPU stand-in for the HIP device API: every GPU thread is a fiber, waves of 32
// run in lockstep at shuffles, workgroups run one after another.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>
#include <algorithm>
#include <math.h>
#include <sched.h>
#define EMU 1
#define __HIP_PLATFORM_AMD__ 1
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline __attribute__((always_inline))
#define __launch_bounds__(...)
#define __constant__
#define __shared__ static thread_local
#define __managed__
typedef _Float16 __half; struct __half2{_Float16 x,y;};
inline __half2 __floats2half2_rn(float a,float b){return {(_Float16)a,(_Float16)b};}
struct float2{float x,y;}; struct float4{float x,y,z,w;}; struct int2{int x,y;}; struct int4{int x,y,z,w;};
struct uint2{unsigned x,y;}; struct uint4{unsigned x,y,z,w;}; struct double2{double x,y;};
inline float4 make_float4(float a,float b,float c,float d){return {a,b,c,d};}
struct dim3{unsigned x,y,z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}};
typedef int hipError_t; typedef void* hipStream_t;
enum{hipSuccess=0,hipErrorInvalidValue=1};
inline hipError_t hipGetLastError(){return 0;}
namespace emu{
enum{RUN,WAVE,BAR,DONE};
struct Fiber{void*sp;char*stk;int st;dim3 t;unsigned seq;uint64_t v[2];};
extern thread_local Fiber*cur;extern thread_local dim3 g_block,g_grid,g_dim;extern thread_local std::vector<Fiber>fb;extern thread_local void*main_sp;
extern "C" void emu_switch(void**from,void*to);
void run(dim3 grid,dim3 block,std::function<void()>*f);void flush();
// Runs on a host thread of its own, beside everything else.
void run_apart(dim3 grid,dim3 block,void*stream,std::function<void()>f);
// Set by hip/launch.h before each launch that can start beside earlier ones.
extern thread_local bool beside_aware;
inline void yield(int st){Fiber*c=cur;c->st=st;emu_switch(&c->sp,main_sp);}
template<class T>inline T shf(T v,int src){static_assert(sizeof(T)<=8);Fiber*c=cur;int me=c->t.x;int p=c->seq&1;c->v[p]=0;memcpy(&c->v[p],&v,sizeof v);c->seq++;yield(WAVE);
 int base=me&~31;src&=31;T r;if((size_t)(base+src)>=fb.size())return v;memcpy(&r,&fb[base+src].v[p],sizeof r);return r;}
inline int ln(){return cur->t.x&31;}
}
#define threadIdx (emu::cur->t)
#define blockIdx (emu::g_block)
#define blockDim (emu::g_dim)
#define gridDim (emu::g_grid)
#define __syncthreads() emu::yield(emu::BAR)
#define __builtin_amdgcn_s_barrier() emu::yield(emu::BAR)
#define __builtin_amdgcn_fence(...) ((void)0)
#define __builtin_trap() abort()
template<class T>inline T __shfl(T v,int s){return emu::shf(v,s);}
template<class T>inline T __shfl_xor(T v,int s){return emu::shf(v,emu::ln()^s);}
template<class T>inline T __shfl_down(T v,int s){int l=emu::ln();return emu::shf(v,l+s<32?l+s:l);}
template<class T>inline T __shfl_up(T v,int s){int l=emu::ln();return emu::shf(v,l-s>=0?l-s:l);}
inline unsigned __builtin_amdgcn_mov_dpp8(unsigned v,unsigned sel){int l=emu::ln();return emu::shf(v,(l&~7)+((sel>>(3*(l&7)))&7));}
inline unsigned emu_readlane(unsigned v,unsigned l){return emu::shf(v,l);}
#define __builtin_amdgcn_readlane emu_readlane
#define __builtin_amdgcn_readfirstlane(v) emu::shf((v),0)
inline unsigned __builtin_amdgcn_permlane16(unsigned old,unsigned v,unsigned lo,unsigned hi,bool,bool){int l=emu::ln();unsigned s=(l&8)?hi:lo;return emu::shf(v,(l&16)+((s>>(4*(l&7)))&15));}
inline unsigned __builtin_amdgcn_permlanex16(unsigned old,unsigned v,unsigned lo,unsigned hi,bool,bool){int l=emu::ln();unsigned s=(l&8)?hi:lo;return emu::shf(v,((l&16)^16)+((s>>(4*(l&7)))&15));}
inline unsigned __builtin_amdgcn_perm(unsigned a,unsigned b,unsigned s){uint64_t d=((uint64_t)a<<32)|b;unsigned r=0;for(int i=0;i<4;i++){unsigned k=(s>>(8*i))&255,x;
 if(k>=13)x=255;else if(k==12)x=0;else if(k>=8){int bit=k==8?15:k==9?31:k==10?47:63;x=((d>>bit)&1)?255:0;}else x=(d>>(8*k))&255;r|=x<<(8*i);}return r;}
inline int emu_sudot4(bool sa,unsigned a,bool sb,unsigned b,int c,bool){for(int i=0;i<4;i++){int x=(a>>(8*i))&255,y=(b>>(8*i))&255;if(sa)x=(int8_t)x;if(sb)y=(int8_t)y;c+=x*y;}return c;}
#define __builtin_amdgcn_sudot4 emu_sudot4
inline float __fmul_rn(float a,float b){return a*b;} inline float __fadd_rn(float a,float b){return a+b;}
inline float __fsub_rn(float a,float b){return a-b;} inline float __fdiv_rn(float a,float b){return a/b;}
inline float __half2float(__half h){return (float)h;} inline __half __float2half_rn(float f){return (__half)f;} inline __half __float2half(float f){return (__half)f;}
inline int __float2int_rn(float f){return (int)rintf(f);}
inline float __uint_as_float(uint32_t u){float f;memcpy(&f,&u,4);return f;} inline uint32_t __float_as_uint(float f){uint32_t u;memcpy(&u,&f,4);return u;}
inline float __int_as_float(int32_t u){float f;memcpy(&f,&u,4);return f;} inline int32_t __float_as_int(float f){int32_t u;memcpy(&u,&f,4);return u;}
inline int __popcll(unsigned long long v){return __builtin_popcountll(v);}
inline float rsqrtf(float x){return 1.0f/sqrtf(x);}
inline int __builtin_amdgcn_mul_i24(int a,int b){auto x=[](int v){return (int)((unsigned)v<<8)>>8;};return x(a)*x(b);}
#define __threadfence_system() ((void)0)
#define __hip_atomic_store(p,v,o,s) __atomic_store_n(p,v,__ATOMIC_SEQ_CST)
#define __hip_atomic_load(p,o,s) __atomic_load_n(p,__ATOMIC_SEQ_CST)
using std::min; using std::max;
template<class F,class...A>void emu_launch(F k,dim3 g,dim3 b,size_t,hipStream_t,A...a){std::function<void()>f=[=]{k(a...);};emu::run(g,b,&f);}
#define hipLaunchKernelGGL(...) emu_launch(__VA_ARGS__)
template<class F,class...A>void emu_launch_apart(F k,dim3 g,dim3 b,hipStream_t s,A...a){emu::run_apart(g,b,s,[=]{k(a...);});}
#define __builtin_amdgcn_s_sleep(n) sched_yield()
#define __threadfence() ((void)0)
#undef __hip_atomic_fetch_add
#define __hip_atomic_fetch_add(p,v,o,s) __atomic_fetch_add(p,v,__ATOMIC_SEQ_CST)
#undef __ballot
inline unsigned emu_ballot(bool b){unsigned m=0;for(int i=0;i<32;i++)m|=(unsigned)(emu::shf((int)b,i)!=0)<<i;return m;}
#define __ballot emu_ballot

template<class T,class U>inline T atomicAdd(T*p,U v){T o=*p;*p=(T)(o+v);return o;}
template<class T,class U>inline T atomicMax(T*p,U v){T o=*p;if((T)v>o)*p=(T)v;return o;}
template<class T,class U>inline T atomicMin(T*p,U v){T o=*p;if((T)v<o)*p=(T)v;return o;}
template<class T,class U>inline T atomicOr(T*p,U v){T o=*p;*p=o|(T)v;return o;}
template<class T,class A,class B>inline T atomicCAS(T*p,A c,B v){T o=*p;if(o==(T)c)*p=(T)v;return o;}
static const int warpSize=32;
template<class T>inline T __shfl_xor_sync(unsigned,T v,int s){return __shfl_xor(v,s);}
template<class T>inline T __shfl_sync(unsigned,T v,int s){return __shfl(v,s);}
inline int __clz(int v){return v?__builtin_clz(v):32;}
inline int __popc(unsigned v){return __builtin_popcount(v);}
enum{hipHostMallocMapped=2,hipHostMallocWriteCombined=4,hipHostMallocPortable=1};
inline int hipHostMalloc(void**p,size_t b,unsigned=0){*p=aligned_alloc(4096,(b+4095)&~(size_t)4095);return 0;}
inline int hipHostFree(void*p){emu::flush();free(p);return 0;}
// SWIK_EMU_UNMAPPED=1: a system that grants no host memory to the GPU.
inline int hipHostGetDevicePointer(void**d,void*h,unsigned){if(getenv("SWIK_EMU_UNMAPPED"))return 801;*d=h;return 0;}
inline uint4 make_uint4(unsigned a,unsigned b,unsigned c,unsigned d){return {a,b,c,d};}
template<class T>inline T __ldg(const T*p){return *p;}
#include <type_traits>
// C[t][c] += sum_k A[t][k] * B[k][c]; lane = 16*h + c holds A[c][8h+e], B[8h+e][c], C[8h+e][c].
template<class A,class B,class C,class G>inline C emu_wmma(A a,B b,C c,G conv){struct P{const void*a,*b;};A la=a;B lb=b;uint64_t pa=(uint64_t)&la,pb=(uint64_t)&lb;
 emu::Fiber*q=emu::cur;int me=q->t.x,base=me&~31,l=me&31,cc=l&15,h=l>>4;q->v[0]=pa;q->v[1]=pb;emu::yield(emu::WAVE);
 for(int e=0;e<8;e++){int t=h*8+e;for(int k=0;k<16;k++){const A&x=*(const A*)emu::fb[base+t+16*(k>>3)].v[0];const B&y=*(const B*)emu::fb[base+cc+16*(k>>3)].v[1];c[e]+=conv(x[k&7],y[k&7]);}}
 emu::yield(emu::WAVE);return c;}
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a,b,c) emu_wmma(a,b,c,[](auto x,auto y){return (float)x*(float)y;})
#define __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(sa,a,sb,b,c,cl) emu_wmma(a,b,c,[=](auto x,auto y){return (int)(sa?(int)(int8_t)x:(int)(uint8_t)x)*(sb?(int)(int8_t)y:(int)(uint8_t)y);})
inline float2 __half22float2(__half2 h){return {(float)h.x,(float)h.y};} inline __half2 __ldg(const __half2*p){return *p;}
struct hipDeviceProp_t{char gcnArchName[256]="gfx1201";int computeUnits=64;int warpSize=32;}; inline int hipGetDevice(int*d){*d=0;return 0;} inline int hipGetDeviceProperties(hipDeviceProp_t*p,int){return 0;}
#define __builtin_amdgcn_wave_barrier() emu::yield(emu::WAVE)
