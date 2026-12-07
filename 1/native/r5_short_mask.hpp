#pragma once
// Small multi-head masked FP32/64-wide cases: schedule (head,8-query) jobs together.
// A causal stripe retains the absolute query offset even though fused_head sees 8 local rows.
inline int short_mask_heads(const float* q,const float* k,const float* v,const uint8_t* mask,const I* ms,I B,I H,I m,I n,double scale,bool causal,float* out){
    const I heads=B*H, keys=causal?std::min(m,n):n, tiles=m/8;
    auto& pool=pe::pool();auto slices=pool.boundaries(int(heads*tiles),nullptr);std::vector<double> pk(heads*keys*64);
    // Validate all source values, even when a causal or explicit mask hides them.
    if(!pe_in_range(q,heads*m*64)||!pe_in_range(k,heads*n*64)||!pe_in_range(v,heads*n*64))return 0;
    for(I id=0;id<heads;++id)for(I j=0;j<keys;j+=4)for(int t=0;t<64;t+=4){
        const float* p=k+(id*n+j)*64+t;__m128 x=_mm_loadu_ps(p),y=_mm_loadu_ps(p+64),z=_mm_loadu_ps(p+128),u=_mm_loadu_ps(p+192);_MM_TRANSPOSE4_PS(x,y,z,u);
        double* dst=pk.data()+(id*keys+j)*64+t*4;_mm256_storeu_pd(dst,_mm256_cvtps_pd(x));_mm256_storeu_pd(dst+4,_mm256_cvtps_pd(y));_mm256_storeu_pd(dst+8,_mm256_cvtps_pd(z));_mm256_storeu_pd(dst+12,_mm256_cvtps_pd(u));}
    pool.run([&](int w){auto s=slices[w];alignas(32) double qq[8*64];uint8_t band[8*512];
        for(int u=s.begin;u<s.end;u+=s.step){I id=u/tiles,i=(u%tiles)*8;
            const uint8_t* mp=mask?mask+(id/H)*ms[0]+(id%H)*ms[1]+i*ms[2]:nullptr;
            I end=causal?std::min(keys,((i+8+31)/32)*32):keys,rs=ms[2],ks=ms[3];
            if(causal){for(int r=0;r<8;++r)for(I j=0;j<end;++j)band[r*end+j]=j<=i+r && (!mp || mp[r*rs+j*ks]);mp=band;rs=end;ks=1;}
            I start=0;
            if(mp && !causal && ks==1){
                // Prove whole 32-key panels are absent across ALL eight rows before trimming.
                auto empty32=[&](I j){auto any=_mm256_setzero_si256();for(int r=0;r<8;++r)any=_mm256_or_si256(any,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mp+r*rs+j)));return _mm256_testz_si256(any,any)!=0;};
                while(start<end && empty32(start)) start+=32;
                while(end>start && empty32(end-32)) end-=32;
                if(start==end){std::fill_n(out+(id*m+i)*64,8*64,0.f);continue;}
                mp+=start;
            }
            for(int r=0;r<8;++r)pe_query_detail::widen(q+((id*m+i+r)*64),qq+r*64);
            fused_head(qq,pk.data()+(id*keys+start)*64,v+(id*n+start)*64,mp,rs,ks,8,int(end-start),scale,false,12,out+(id*m+i)*64);
        }});return 1;
}
