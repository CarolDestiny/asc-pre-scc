// Compiled with pe.cpp and its CV pool via build_native_batch.py, in a temporary directory.
#include "pe.cpp"
#include "general_compute.hpp"
#include "dynamic4.hpp"
#include <bit>
#include <memory>
#include <vector>
using I = int64_t;
struct View { const char* data; I s[4]; };
using Dgemm = void (*)(int,int,int,I,I,I,double,const double*,I,const double*,I,double,double*,I);

#include "r4_metrics.hpp"

template<class T> static T read_at(const char* p) { T x; std::memcpy(&x,p,sizeof(T)); return x; }
static double mask_value(const char* p,int kind) {
    if(kind==1) return *p ? 0. : neg_inf;
    switch(kind){
    case 8: return read_at<double>(p); case 4: return read_at<float>(p);
    case -8: return std::bit_cast<double>(__builtin_bswap64(read_at<uint64_t>(p)));
    case -4: return std::bit_cast<float>(__builtin_bswap32(read_at<uint32_t>(p)));
    default: {uint16_t bits=read_at<uint16_t>(p);if(kind<0)bits=__builtin_bswap16(bits);
        int e=(bits>>10)&31, f=bits&1023; double x=e==31 ? (f ? NAN : INFINITY) : std::ldexp(double(e?1024+f:f),e?e-25:-24);
        return bits&32768 ? -x : x;}
    }
}
#include "prepared_mask.hpp"
static bool contiguous(const View& a,I b,I h,I m,I d){
    return (d==1||a.s[3]==4)&&(m==1||a.s[2]==4*d)&&(h==1||a.s[1]==4*d*m)&&(b==1||a.s[0]==4*d*m*h)&&!(uintptr_t(a.data)&3);
}
static bool pack(const char* p,const View& a,I m,I d,double* dst){
    for(I i=0;i<m;++i){const char* row=p+i*a.s[2]; I j=0;
        if(a.s[3]==4){auto ok=_mm256_castsi256_ps(_mm256_set1_epi32(-1));
            for(;j+8<=d;j+=8){auto x=_mm256_loadu_ps(reinterpret_cast<const float*>(row+4*j));
                ok=_mm256_and_ps(ok,_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f),x),_mm256_set1_ps(std::numeric_limits<float>::max()),_CMP_LE_OQ));
                _mm256_storeu_pd(dst+j,_mm256_cvtps_pd(_mm256_castps256_ps128(x)));_mm256_storeu_pd(dst+j+4,_mm256_cvtps_pd(_mm256_extractf128_ps(x,1)));}
            if(_mm256_movemask_ps(ok)!=255)return false;}
        for(;j<d;++j){float x=read_at<float>(row+j*a.s[3]);if(!std::isfinite(x))return false;dst[j]=x;}dst+=d;
    }return true;
}
// Causal suffixes are not consumed, but invalid values there must still fail.
static bool finite_rows(const char* p,const View& a,I begin,I end,I d){
    const auto sign=_mm256_set1_ps(-0.f),limit=_mm256_set1_ps(std::numeric_limits<float>::max());
    for(I i=begin;i<end;++i){const char* row=p+i*a.s[2];I t=0;
        if(a.s[3]==4){auto ok=_mm256_castsi256_ps(_mm256_set1_epi32(-1));
            for(;t+8<=d;t+=8){auto x=_mm256_loadu_ps(reinterpret_cast<const float*>(row+4*t));
                ok=_mm256_and_ps(ok,_mm256_cmp_ps(_mm256_andnot_ps(sign,x),limit,_CMP_LE_OQ));}
            if(_mm256_movemask_ps(ok)!=255)return false;}
        for(;t<d;++t)if(!std::isfinite(read_at<float>(row+t*a.s[3])))return false;
    }return true;
}
// Widen four adjacent features in four source rows, transpose into key lanes.
static bool pack_keys(const char* p,const View& a,I n,I keys,I d,double* dst){
    const __m128 sign=_mm_set1_ps(-0.f), limit=_mm_set1_ps(std::numeric_limits<float>::max());
    for(I j=0;j<n;j+=8){
        I t=0, lanes=std::min<I>(8,n-j);
        if(a.s[3]==4 && j+8<=keys){
            __m128 ok=_mm_castsi128_ps(_mm_set1_epi32(-1));
            for(;t+4<=d;t+=4)for(int half=0;half<8;half+=4){
                const char* base=p+(j+half)*a.s[2]+4*t;
                auto load=[&](int row){auto x=_mm_loadu_ps(reinterpret_cast<const float*>(base+row*a.s[2]));
                    ok=_mm_and_ps(ok,_mm_cmple_ps(_mm_andnot_ps(sign,x),limit));return x;};
                auto x=load(0),y=load(1),z=load(2),w=load(3);
                _MM_TRANSPOSE4_PS(x,y,z,w);
                auto out=dst+j*d+t*8+half;
                _mm256_storeu_pd(out,_mm256_cvtps_pd(x));_mm256_storeu_pd(out+8,_mm256_cvtps_pd(y));
                _mm256_storeu_pd(out+16,_mm256_cvtps_pd(z));_mm256_storeu_pd(out+24,_mm256_cvtps_pd(w));
            }
            if(_mm_movemask_ps(ok)!=15)return false;
        }
        for(;t<d;++t)for(int l=0;l<lanes;++l){float x=read_at<float>(p+(j+l)*a.s[2]+t*a.s[3]);
            if(!std::isfinite(x))return false;if(j+l<keys)dst[j*d+t*8+l]=x;}
    }return true;
}
#include "r5_dense.hpp"
#include "r4_split.hpp"
#include "r5_workspace.hpp"
#ifdef R5_SHORT_PANELS
#include "r5_short_mask.hpp"
#ifdef R5_WINDOWS
#include "r5_sparse_runs.hpp"
#endif
#endif
// One bounded coordinator slot plus up to 64 per-worker slots. Contention falls back to private storage.
static r5_workspace::Slot r5_slots[65];
#include "r4_wide.hpp"
extern "C" __declspec(dllexport) int sdpa_batch(const View* a,const I* sizes,int kind,int causal,double scale,float* out,Dgemm blas) noexcept {
    try {
        const I B=sizes[0],H=sizes[1],M=sizes[2],N=sizes[3],D=sizes[4],V=sizes[5], heads=B*H;
        if(!std::isfinite(scale)||std::abs(scale)>10)return 1;
        PreparedMask prepared{a[3],kind};
        {R4_TIMER(0);if(!prepared.validate(sizes))return 3;}
        auto gemm=[&](bool tr,I m,I n,I k,const double* x,const double* y,double* z){blas(101,111,tr?112:111,m,n,k,1.,x,k,y,tr?k:n,0.,z,n);};
        // Use the same width-independent fused kernel on ordinary dense inputs,
        // including 64/64. Keep pre-existing cooperative decode, tiny multihead,
        // and mask-specific pruning routes. No shape needs BLAS for correctness.
        const bool tiny_decode=M==1 || (heads>1 && M<=32 && N<=64);
        const bool small_dense=!kind && !causal && heads>1 && M<=128 && N<=128;
        bool fast=(small_dense || tiny_decode || kind!=0 || causal) && D==64 && V==64 && kind<=1 && kind>=0 && M<INT_MAX-32 && N<INT_MAX-32 && heads<=INT_MAX &&
            contiguous(a[0],B,H,M,D)&&contiguous(a[1],B,H,N,D)&&contiguous(a[2],B,H,N,V);
        const I keys=causal?std::min(M,N):N;
        auto q=reinterpret_cast<const float*>(a[0].data), k=reinterpret_cast<const float*>(a[1].data), v=reinterpret_cast<const float*>(a[2].data);
        auto mask=reinterpret_cast<const uint8_t*>(a[3].data);const I* ms=a[3].s;
        if(fast && ((heads==1 && M==1)||(heads>1 && M<=32 && N<=64))){
            R4_TIMER(8);
            // Medium tiny-head batches remain serial: waking the team lost the paired trial.
            int rc=pe_keys_heads(q,k,v,mask,ms[0],ms[1],ms[2],ms[3],int(B),int(H),int(M),int(N),scale,causal,out);
            if(rc==1)return 0;if(rc<0)return 5;
        }
        if(keys==1){
            // Exactly one visible candidate: finite bias => probability one, -inf => empty.
            // Still validate every supplied K/V, including any causal suffix.
            for(I id=0;id<heads;++id){I b=id/H,h=id%H;auto ptr=[&](int t){return a[t].data+b*a[t].s[0]+h*a[t].s[1];};
                if(!finite_rows(ptr(0),a[0],0,M,D)||!finite_rows(ptr(1),a[1],0,N,D)||!finite_rows(ptr(2),a[2],0,N,V))return 2;
                auto bias=prepared.head(b,h);for(I i=0;i<M;++i){auto dst=out+(id*M+i)*V;
                    if(kind && bias(i,0)==neg_inf)std::fill_n(dst,V,0.f);
                    else for(I t=0;t<V;++t)dst[t]=read_at<float>(ptr(2)+t*a[2].s[3]);}
            }return 0;
        }
        if(r4_split::preferred(sizes)){R4_TIMER(6);return r4_split::batch(a,sizes,prepared,causal!=0,scale,out);}
#ifdef R5_SHORT_PANELS
        if(fast && heads>=2 && heads<=8 && (kind || causal) && M>=32 && M<=512 && N<=512 && !(M%8) && !(keys%32)){
#ifdef R5_WINDOWS
            if(!causal && sparse_windows64(q,k,v,mask,ms,B,H,M,N,scale,out))return 0;
#endif
            if(short_mask_heads(q,k,v,mask,ms,B,H,M,N,scale,causal,out))return 0;
        }
#endif
        if(fast && M%8==0 && keys%32==0){
            // Short multi-head calls: validate within the same dispatch as packing/compute.
            // If finite values exceed the narrower fast-kernel bound, fall through to general.
            const bool local_check=heads>1 && M*N<=65536 && (kind || causal);
            std::atomic<bool> retry{false};
            int rc=local_check?1:pe_validate(q,heads*M*64,k,v,heads*N*64);if(rc<0)return 5;
            if(rc==1){
                // Multi-head calls parallelise across heads without nested BLAS/pools.
                if(heads==1 && M*N>65536){rc=pe_queries(q,k,v,mask,ms[2],ms[3],int(M),int(N),scale,causal,out);if(rc==1)return 0;if(rc<0)return 5;}
                auto one=[&](I id){
                    auto qp=q+id*M*64,kp=k+id*N*64,vp=v+id*N*64;auto dst=out+id*M*64;
                    if(local_check && !(pe_in_range(qp,M*64)&&pe_in_range(kp,N*64)&&pe_in_range(vp,N*64))){retry.store(true);return;}
                    std::vector<double> packed(keys*64), query(M*64);
                    for(I i=0;i<M*64;i++)query[i]=qp[i];
                    for(I j=0;j<keys;j+=4)for(int t=0;t<64;t++)for(int l=0;l<4;l++)packed[j*64+t*4+l]=kp[(j+l)*64+t];
                    auto mp=mask?mask+(id/H)*ms[0]+(id%H)*ms[1]:nullptr;
                    if(!mask && !causal && _MM_GET_ROUNDING_MODE()==_MM_ROUND_NEAREST)dense<3>(query.data(),packed.data(),vp,int(M),int(keys),scale,dst);
                    else fused_head(query.data(),packed.data(),vp,mp,ms[2],ms[3],int(M),int(keys),scale,causal,12,dst);
                };
                if(heads>1 && heads*M*N>=131072){auto& pool=pe::pool();auto slices=pool.boundaries(int(heads),nullptr);std::atomic<int> error{0};
                    pool.run([&](int w){try{auto s=slices[w];for(int id=s.begin;id<s.end;id+=s.step)one(id);}catch(...){error.store(4);}});if(error.load())return error.load();}
                else for(I id=0;id<heads;id++)one(id);
                if(!retry.load())return 0;
            }
        }
        // Very large, high arithmetic-intensity reductions can use the wide BLAS panel.
        // Unlike the fused loop this policy depends on tile work and packing footprint.
        const bool panel=!kind && !causal && D>=1024 && std::min(M,N)>=1024 && V<=D/8;
        if(!panel){
            I padded_m=(M+3)/4*4, padded_n=(keys+7)/8*8;
            const I tiles=padded_m/4;
            const double work=double(M)*keys*(double(D)+V);
            // Across small heads, keep packing + all rows local to one worker;
            // cap the concurrent scratch footprint and never nest pool.run().
            const bool by_head=heads>=4 && heads<=INT_MAX && (work<=8.*1024*1024 || (heads>=32 && work<=256.*1024*1024)) &&
                work*heads>=262144 && ((double(padded_m)+padded_n)*D+double(keys)*V)*8<=4.*1024*1024;
            const bool by_query=!by_head && tiles>=4 && tiles<=INT_MAX && work>=1048576;
            std::vector<pe::Slice> query_slices;
            if(by_query){
                // A causal tile at the end of a head visits more key panels.
                std::vector<I> cost;
                if(causal){cost.resize(tiles+1);for(I u=0;u<tiles;++u)
                    cost[u+1]=cost[u]+(std::min<I>(keys,4*u+4)+15)/16;}
                query_slices=pe::pool().boundaries(int(tiles),causal?cost.data():nullptr);
            }
            using Scratch=r5_workspace::Scratch;
            auto one=[&](I id,Scratch& s)->int {
                I b=id/H,h=id%H;
                auto& qq=s.qq;auto& pk=s.pk;auto& vv=s.vv;
                {R4_TIMER(1);qq.resize(padded_m*D);pk.resize(padded_n*D);vv.resize(keys*V);}
                auto ptr=[&](int t){return a[t].data+b*a[t].s[0]+h*a[t].s[1];};
                {R4_TIMER(2);if(!pack(ptr(0),a[0],M,D,qq.data()) || !pack(ptr(2),a[2],keys,V,vv.data()) ||
                   !pack_keys(ptr(1),a[1],keys,keys,D,pk.data()) ||
                   !finite_rows(ptr(1),a[1],keys,N,D) || !finite_rows(ptr(2),a[2],keys,N,V))return 2;}
                auto bias=prepared.head(b,h);
                auto dst=out+(b*H+h)*M*V;
                auto run=[&](I begin,I end,I step,std::vector<double>& acc){acc.resize(4*V);
                    for(I u=begin;u<end;u+=step)r5_dynamic::tile(qq.data(),pk.data(),vv.data(),dst,4*u,M,keys,D,V,scale,kind,causal,bias,acc.data());};
                if(by_query){auto& pool=pe::pool();std::atomic<int> error{0};
                    std::vector<I> cost;std::vector<pe::Slice> weighted;
                    if(kind!=0 && kind!=1 && bias.lanes && prepared.has_neg_inf){auto pf=r5_workspace::query_prefix(cost,M,keys,causal,bias);if(pf)weighted=pool.boundaries(int(tiles),pf);}
                    const auto& slices=weighted.empty()?query_slices:weighted;
                    pool.run([&](int w){R5_WORKER_CLOCK;try{auto sl=slices[w];if(sl.begin<sl.end){r5_workspace::Lease lease(r5_slots[1+(w%64)]);run(sl.begin,sl.end,sl.step,lease.get().acc);}}catch(...){error.store(4);}});if(error.load())return error.load();}
                else run(0,tiles,1,s.acc);
                return 0;
            };
            if(by_head){
                auto& pool=pe::pool();auto slices=pool.boundaries(int(heads),nullptr);
                std::atomic<int> error{0};
                pool.run([&](int w){R5_WORKER_CLOCK;try{r5_workspace::Lease lease(r5_slots[1+(w%64)]);auto& scratch=lease.get();auto s=slices[w];
                    for(int id=s.begin;id<s.end;id+=s.step){int rc=one(id,scratch);if(rc){error.store(rc);break;}}
                }catch(const std::bad_alloc&){error.store(4);}catch(...){error.store(5);}});
                return error.load();
            }
            r5_workspace::Lease lease(r5_slots[0]);auto& scratch=lease.get();for(I id=0;id<heads;++id){int rc=one(id,scratch);if(rc)return rc;}return 0;
        }
        R4_TIMER(7);
        for(I b=0;b<B;++b)for(I h=0;h<H;++h){
            auto widen_panel=[&](int t,I first,I rows,double* dst){return pack(a[t].data+b*a[t].s[0]+h*a[t].s[1]+first*a[t].s[2],a[t],rows,t==2?V:D,dst);};
            int rc=r4_wide::head(r4_wide::Path::r4,M,N,D,V,scale,out+(b*H+h)*M*V,widen_panel,gemm);if(rc)return rc;
        }return 0;
    }catch(const std::bad_alloc&){return 4;}catch(...){return 5;}
}
