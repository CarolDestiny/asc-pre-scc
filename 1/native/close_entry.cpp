// Isolated candidate: fallback calls the exact already-tested worker binaries.
#include "pe.cpp"
#define sdpa_batch close_fallback
#include "r5_dispatch.cpp"
#undef sdpa_batch
#include "close_head.hpp"
#include "compact_bias.hpp"
#ifdef CLOSE_TINY
#include "close_tiny.hpp"
#include "promote_heads.hpp"
#include "close_decode.hpp"
#include "close_decode2.hpp"
#ifdef USE_MICROHEADS
#include "close_microheads.hpp"
#endif
#endif
extern "C" __declspec(dllexport) int sdpa_batch(const View* a,const I* sz,int kind,int causal,double scale,float* out,Dgemm gemm) noexcept{try{
#ifdef EXPERIMENT_COMPACT_BIAS
 if(causal && (kind==4||kind==8)){int rc=compact_bias(a,sz,kind,causal,scale,out,gemm);if(rc>=0)return rc;}
#endif
 if(!kind && !causal && sz[4]==64 && sz[5]==64 && std::isfinite(scale) && std::abs(scale)<=10 && _MM_GET_ROUNDING_MODE()==_MM_ROUND_NEAREST){
    const I b=sz[0],h=sz[1],m=sz[2],n=sz[3];auto simple=[&](int t,I rows){return !(uintptr_t(a[t].data)&3) && a[t].s[3]==4 && (rows==1||a[t].s[2]==256) && (h==1||a[t].s[1]==256*rows) && (b==1||a[t].s[0]==256*rows*h);};
    if(simple(0,m)&&simple(1,n)&&simple(2,n)){auto q=(const float*)a[0].data,k=(const float*)a[1].data,v=(const float*)a[2].data;
     if(b*h==1 && m>=128 && m<=512 && n>=128 && n<=512 && m%8==0 && n%32==0 && close_head(q,k,v,int(m),int(n),scale,out))return 0;
#ifdef CLOSE_TINY
     if(b*h==1 && m==1 && n>=4096 && n<INT_MAX-64 && close_decode2(q,k,v,int(n),scale,out))return 0;
     // Experimental split/stream decode did not consistently beat the checked CV kernel.
#ifdef EXPERIMENT_STREAM_DECODE
     if(b*h==1 && m==1 && n>=4096 && n<INT_MAX-64 && close_decode(q,k,v,int(n),scale,out))return 0;
#endif
#ifdef USE_MICROHEADS
     if(m==4 && n==8 && close_microheads::try_batch(q,k,v,b*h,scale,out))return 0;
#endif
     if(m==4 && n==8 && b*h>=2 && b*h<=1024 && promote_heads(q,k,v,b*h,scale,out))return 0;
     int rc=close_tiny::try_batch(a,sz,kind,causal,scale,out);if(rc!=close_tiny::miss)return rc;
#endif
    }
 }
 return close_fallback(a,sz,kind,causal,scale,out,gemm);
 }catch(const std::bad_alloc&){return 4;}catch(...){return 5;}}
