// Diagnostic dense forward pass only. Same 8x32 outer loops and 16-key softmax merges.
static inline void shared4(Row* rows, const double w[4][16], const double c[4], const float* v) {
    for (int d=0; d<64; d+=8) {
        Vec a[4][2];
        #pragma GCC unroll 4
        for (int h=0; h<4; ++h) for(int t=0;t<2;++t)
            a[h][t]=_mm256_load_pd(rows[h].value+d+4*t)*splat(c[h]);
        for (int j=0;j<16;++j) {
            Vec lo=_mm256_cvtps_pd(_mm_loadu_ps(v+64*j+d));
            Vec hi=_mm256_cvtps_pd(_mm_loadu_ps(v+64*j+d+4));
            #pragma GCC unroll 4
            for(int h=0;h<4;++h) {
                Vec weight=splat(w[h][j]);
                a[h][0]=_mm256_fmadd_pd(weight,lo,a[h][0]);
                a[h][1]=_mm256_fmadd_pd(weight,hi,a[h][1]);
            }
        }
        #pragma GCC unroll 4
        for (int h=0;h<4;++h) for(int t=0;t<2;++t)
            _mm256_store_pd(rows[h].value+d+4*t,a[h][t]);
    }
}

template<int M> static void dense(const double* q,const double* k,const float* v,
                                  int nq,int nk,double scale,float* out) {
    for(int i=0;i<nq;i+=8) {
        Row rows[8];
        for(int j=0;j<nk;j+=32) for(int r=0;r<8;r+=4) for(int s=0;s<32;s+=16) {
            const double* qa=q+(i+r)*64; const double* keys=k+(j+s)*64;
            const float* vals=v+(j+s)*64;
            Vec da[2][4], db[2][4];
            if constexpr(M==1) {
                dot12<true>(qa,keys,da); dot12<true>(qa+128,keys,db);
            } else {
                dot4q8k(qa,qa+128,keys,da,db,0);
                dot4q8k(qa,qa+128,keys+512,da,db,2);
            }
            if constexpr(M!=3) {
                consume_pair16<true,true>(rows+r,da,vals,nullptr,0,scale,true);
                consume_pair16<true,true>(rows+r+2,db,vals,nullptr,0,scale,true);
            } else {
                alignas(32) double w[4][16], correction[4];
                make_weights<true,true>(rows+r,da,scale,w,correction);
                make_weights<true,true>(rows+r+2,db,scale,w+2,correction+2);
                shared4(rows+r,w,correction,vals);
            }
        }
        for(int h=0;h<8;++h) store_normalized_row(rows[h],out+(i+h)*64);
    }
}
#define ENTRY(NAME,MODE) extern "C" __declspec(dllexport) void NAME(const double* q,const double* k,const float* v,const uint8_t* mask,ptrdiff_t,ptrdiff_t,int nq,int nk,double scale,int causal,int mode,float* out) { if(mask || causal || mode!=12 || nq%8 || nk%32 || _MM_GET_ROUNDING_MODE()!=_MM_ROUND_NEAREST) __builtin_trap(); dense<MODE>(q,k,v,nq,nk,scale,out); }
ENTRY(dense2,1)
ENTRY(dense4pair,2)
ENTRY(dense4share,3)
