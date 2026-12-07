// Probe only. Each FP64 SIMD lane is a different head. Four head-major
// feature slices are transposed at the point of consumption on every call.
namespace pe_cross_probe {
static thread_local int mode = 0; // 1: cross-head, 2: force direct, 3: force pool

static inline void load4(const float* p, int stride, Vec (&values)[4]) {
    __m128 a = _mm_loadu_ps(p), b = _mm_loadu_ps(p+stride);
    __m128 c = _mm_loadu_ps(p+2*stride), d = _mm_loadu_ps(p+3*stride);
    _MM_TRANSPOSE4_PS(a,b,c,d);
    values[0] = _mm256_cvtps_pd(a); values[1] = _mm256_cvtps_pd(b);
    values[2] = _mm256_cvtps_pd(c); values[3] = _mm256_cvtps_pd(d);
}

static bool four_heads(const float* q, const float* k, const float* v, double scale, float* out) {
    if (!(pe_in_range(q,4*4*64) && pe_in_range(k,4*8*64) && pe_in_range(v,4*8*64))) return false;
    Vec queries[4][64];
    for (int r=0; r<4; ++r) for (int d=0; d<64; d+=4) {
        Vec x[4];
        load4(q+r*64+d,4*64,x);
        for (int t=0; t<4; ++t) queries[r][d+t]=x[t];
    }
    Vec w[4][8];
    for (int j=0; j<8; ++j) {
        Vec sums[4][4]={};
        for (int d=0; d<64; d+=4) {
            Vec keys[4];
            load4(k+j*64+d,8*64,keys);
            for (int r=0; r<4; ++r) for (int t=0; t<4; ++t)
                sums[r][t]=_mm256_fmadd_pd(queries[r][d+t],keys[t],sums[r][t]);
        }
        for (int r=0; r<4; ++r)
            w[r][j]=((sums[r][0]+sums[r][1])+(sums[r][2]+sums[r][3]))*splat(scale);
    }
    Vec den[4];
    for (int r=0; r<4; ++r) {
        Vec hi=w[r][0], sum=splat(0);
        for (int j=1; j<8; ++j) hi=_mm256_max_pd(hi,w[r][j]);
        for (int j=0; j<8; ++j) { w[r][j]=exp_weight(w[r][j]-hi); sum+=w[r][j]; }
        den[r]=sum;
    }
    for (int d=0; d<64; d+=4) {
        Vec sums[4][4]={};
        for (int j=0; j<8; ++j) {
            Vec values[4];
            load4(v+j*64+d,8*64,values);
            for (int r=0; r<4; ++r) for (int t=0; t<4; ++t)
                sums[r][t]=_mm256_fmadd_pd(w[r][j],values[t],sums[r][t]);
        }
        for (int r=0; r<4; ++r) {
            __m128 a=_mm256_cvtpd_ps(sums[r][0]/den[r]), b=_mm256_cvtpd_ps(sums[r][1]/den[r]);
            __m128 c=_mm256_cvtpd_ps(sums[r][2]/den[r]), e=_mm256_cvtpd_ps(sums[r][3]/den[r]);
            _MM_TRANSPOSE4_PS(a,b,c,e);
            float* p=out+r*64+d;
            _mm_storeu_ps(p,a); _mm_storeu_ps(p+256,b); _mm_storeu_ps(p+512,c); _mm_storeu_ps(p+768,e);
        }
    }
    return true;
}

static int run(const float* q,const float* k,const float* v,int count,double scale,float* out) {
    std::atomic<bool> valid{true};
    auto range=[&](pe::Slice slice) {
        for (ptrdiff_t i=slice.begin; i<slice.end; i+=slice.step) {
            ptrdiff_t qi=i*4*4*64, ki=i*4*8*64;
            if (!four_heads(q+qi,k+ki,v+ki,scale,out+qi)) valid.store(false,std::memory_order_relaxed);
        }
    };
    if (count<=256) range({0,count/4,1});
    else {
        auto& pool=pe::pool();
        auto slices=pool.boundaries(count/4);
        pool.run([&](int w){range(slices[w]);});
    }
    return valid.load(std::memory_order_relaxed);
}
} // namespace pe_cross_probe

extern "C" __declspec(dllexport) void pe_cross_probe_mode(int value) {pe_cross_probe::mode=value;}
