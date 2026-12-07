#pragma once
// Detect verified, shared, contiguous boolean windows in groups of eight rows.
// A false result declines optimization. No period, mask value encoding or diagonal is assumed.
inline bool sparse_windows64(const float* q,const float* k,const float* v,const uint8_t* mask,const I* ms,I B,I H,I m,I n,double scale,float* out){
    if(!mask||ms[3]!=1||(B>1&&ms[0])||(H>1&&ms[1])||n<64||m%8||n%32||_MM_GET_ROUNDING_MODE()!=_MM_ROUND_NEAREST)return false;
    struct Window{int j,end;};std::vector<Window> win(m/8);I total=0;
    for(I i=0;i<m;i+=8){auto p=mask+i*ms[2];I first=n,last=0;
        for(I j=0;j<n;j+=32){auto bits=unsigned(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+j)),_mm256_setzero_si256())));
            if(bits==~0u)continue;if(bits || (last&&last!=j))return false;first=std::min(first,j);last=j+32;}
        if(first==n)first=0;
        total+=last-first;if(total>(m/8)*n/3)return false;
        for(int r=1;r<8;++r)if(ms[2]&&std::memcmp(p,p+r*ms[2],n)!=0)return false;
        win[i/8]={int(first),int(last)};
    }
    auto heads=B*H;
    if(!pe_in_range(q,heads*m*64)||!pe_in_range(k,heads*n*64)||!pe_in_range(v,heads*n*64))return false;
    // Pack each used window lazily once per head. The common narrow-window case fits L2.
    std::vector<double> pk(n*64);std::vector<uint8_t> ready(n/32);
    for(I id=0;id<heads;++id){std::fill(ready.begin(),ready.end(),0);
        for(I i=0;i<m;i+=8){auto [j,end]=win[i/8];auto dst=out+(id*m+i)*64;
            if(j==end){std::fill_n(dst,512,0.f);continue;}
            for(int z=j;z<end;z+=32)if(!ready[z/32]){ready[z/32]=1;
                for(int l=z;l<z+32;l+=4)for(int t=0;t<64;t+=4){auto p=k+(id*n+l)*64+t;
                    auto a=_mm_loadu_ps(p),b=_mm_loadu_ps(p+64),c=_mm_loadu_ps(p+128),d=_mm_loadu_ps(p+192);_MM_TRANSPOSE4_PS(a,b,c,d);
                    auto o=pk.data()+l*64+t*4;_mm256_storeu_pd(o,_mm256_cvtps_pd(a));_mm256_storeu_pd(o+4,_mm256_cvtps_pd(b));_mm256_storeu_pd(o+8,_mm256_cvtps_pd(c));_mm256_storeu_pd(o+12,_mm256_cvtps_pd(d));}}
            alignas(32) double query[512];for(int h=0;h<8;++h)pe_query_detail::widen(q+((id*m+i+h)*64),query+h*64);
            dense<3>(query,pk.data()+j*64,v+(id*n+j)*64,8,end-j,scale,dst);
        }
    }return true;
}
