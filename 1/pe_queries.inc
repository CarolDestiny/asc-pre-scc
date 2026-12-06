// Included after fused.cpp and pe_pool.hpp. The pool synchronously publishes
// completed packs before any compute worker can read another worker's K/V.
#include <memory>
#include <vector>

namespace pe_query_detail {
struct Class {
    std::vector<int> selected;   // original key positions, if compressed
    int count = 0;
    std::unique_ptr<double[]> keys;
    std::unique_ptr<float[]> values; // dense and generic paths borrow input V
    std::vector<pe::Slice> pack_slices;
};

// Four source keys x four features -> four packed FP64 vectors. Lanes
// beyond the class's last selected key use real zeros, never adjacent data.
static void pack(const float* k, const float* v, Class& c, int begin,
                 bool indexed) {
    alignas(16) static constexpr float zeros[64] = {};
    for (int j=begin; j<begin+16; j+=4) {
        const float* src[4];
        for (int h=0; h<4; ++h) {
            int x = j+h;
            if (x < c.count) {
                ptrdiff_t pos = indexed ? c.selected[x] : x;
                src[h] = k + pos*64;
                if (indexed) std::copy_n(v+pos*64,64,c.values.get()+ptrdiff_t(x)*64);
            } else {
                src[h] = zeros;
                std::fill_n(c.values.get()+ptrdiff_t(x)*64,64,0.f);
            }
        }
        double* dst = c.keys.get()+ptrdiff_t(j)*64;
        for (int d=0; d<64; d+=4) {
            __m128 a=_mm_loadu_ps(src[0]+d), b=_mm_loadu_ps(src[1]+d);
            __m128 e=_mm_loadu_ps(src[2]+d), f=_mm_loadu_ps(src[3]+d);
            _MM_TRANSPOSE4_PS(a,b,e,f);
            _mm256_storeu_pd(dst+4*d,    _mm256_cvtps_pd(a));
            _mm256_storeu_pd(dst+4*d+4,  _mm256_cvtps_pd(b));
            _mm256_storeu_pd(dst+4*d+8,  _mm256_cvtps_pd(e));
            _mm256_storeu_pd(dst+4*d+12, _mm256_cvtps_pd(f));
        }
    }
}

static inline void widen(const float* src, double* dst) {
    for (int d=0; d<64; d+=4)
        _mm256_store_pd(dst+d, _mm256_cvtps_pd(_mm_loadu_ps(src+d)));
}

// Compare each row to a cache-resident representative of its candidate class.
// The short prefix proposes periods. Acceptance always requires every byte.
static int parallel_period(const uint8_t* base, int rows, int keys) {
    auto& pool=pe::pool();
    auto slices=pool.boundaries(rows,nullptr);
    for (int period=1; period<=8; ++period) {
        bool possible=true;
        for (int r=period; r<2*period && possible; ++r)
            possible=std::memcmp(base+ptrdiff_t(r)*keys,base+ptrdiff_t(r-period)*keys,keys)==0;
        if (!possible) continue;
        std::atomic<bool> valid{true};
        auto check_rows = [&](int w) {
            const auto s=slices[w];
            for (int r=s.begin; r<s.end; r+=s.step) {
                if (r<period) continue;
                if (!valid.load(std::memory_order_relaxed)) break;
                if (std::memcmp(base+ptrdiff_t(r)*keys,base+ptrdiff_t(r%period)*keys,keys)) {
                    valid.store(false,std::memory_order_relaxed);
                    break;
                }
            }
        };
        pool.run(check_rows);
        if (valid.load(std::memory_order_relaxed)) return period;
    }
    return 0;
}

// Match candidate._repeat_plan: first-row emptiness and byte periods use
// original lk, even for rectangular causal attention. Density and selection
// use only the effective keys, interpreting *every* nonzero byte as true.
static int repeat(const uint8_t* mask, ptrdiff_t rs, ptrdiff_t ks,
                  int lq, int lk, int keys, int& start, Class* classes) {
    if (!mask || ks != 1 || std::min(lq,lk)<512) return 0;
    start = std::none_of(mask,mask+lk,[](uint8_t b){return b!=0;});
    const uint8_t* base = mask+start*rs;
    const bool large_contiguous = rs==lk && int64_t(lq-start)*lk>=(64LL<<20) && lq-start>=16;
    const char* mask_mode=std::getenv("PE_MASK_PARALLEL");
    const bool parallel=large_contiguous && (!mask_mode || std::strcmp(mask_mode,"0")!=0) && pe::pool().size()>1;
    int period = parallel ? parallel_period(base,lq-start,lk) : mask_period(base,rs,lq-start,lk);
    int64_t total = 0;
    for (int c=0; c<period; ++c) {
        const uint8_t* row = base+c*rs;
        for (int j=0; j<keys; ++j) if (row[j]) classes[c].selected.push_back(j);
        classes[c].count = int(classes[c].selected.size());
        total += classes[c].count;
    }
    return 8*total <= int64_t(7)*period*keys ? period : 0;
}

// Generic masks retain qk12_shared_round's tile order. An eight-row tile
// starts at its GLOBAL query index for both mask strides and causal clipping.
static void generic_tile(const float* q, const double* k, const float* v,
                         const uint8_t* mask, ptrdiff_t rs, ptrdiff_t ks,
                         int i, int keys, double scale, bool causal, bool nearest, float* out) {
    Row rows[8];
    alignas(32) double query[8*64];
    for (int r=0; r<8; ++r) widen(q+ptrdiff_t(i+r)*64,query+r*64);
    for (int j=0; j<keys && (!causal || j<i+8); j+=32) {
        unsigned bits[8][8], any=0;
        const uint8_t* first = mask + ptrdiff_t(i)*rs + ptrdiff_t(j)*ks;
        if (ks==1) any = contiguous_mask_bits(bits,first,rs,i-j,causal);
        else for (int r=0; r<8; ++r) for (int g=0; g<8; ++g) {
            unsigned keep=0;
            for (int h=0; h<4; ++h) {
                int lane=4*g+h;
                if ((!causal || j+lane<=i+r) && first[r*rs+lane*ks]) keep |= 1u<<h;
            }
            any |= bits[r][g]=keep;
        }
        if (!any) continue;
        ptrdiff_t offset=ptrdiff_t(j)*64;
        if (nearest) direct16<true>(query,k+offset,v+offset,rows,bits,scale,true,true,Split12Early,true);
        else direct16<false>(query,k+offset,v+offset,rows,bits,scale,true,true,Split12Early,true);
    }
    for (int r=0; r<8; ++r) store_normalized_row(rows[r],out+ptrdiff_t(i+r)*64);
}

struct Pair { int cls, row, rows; int32_t limits[2]; };

// Several query pairs consume the same packed key panel in original key order.
// Each worker retains exclusive ownership of its output rows, including tails.
template<bool Nearest>
static void panel_pairs(const float* q, float* out, const Class* classes,
                        const std::vector<Pair>& pairs, pe::Slice s, int period,
                        int batch, int panel, double scale,
                        Row* partial=nullptr, int first_row=0) {
    struct State { Row rows[2]; alignas(32) double query[128]; };
    for (int t=s.begin; t<s.end;) {
        State states[8];
        const int first=t, cls=pairs[t].cls;
        int count=0, limit=0;
        while (count<batch && t<s.end && pairs[t].cls==cls) {
            const auto& p=pairs[t];
            auto& st=states[count++];
            widen(q+ptrdiff_t(p.row)*64,st.query);
            widen(q+ptrdiff_t(p.row+(p.rows-1)*period)*64,st.query+64);
            limit=std::max(limit,p.limits[p.rows-1]);
            t+=s.step;
        }
        const auto& cl=classes[cls];
        for (int start=0; start<limit;) {
            const int panel_end=start+std::min(limit-start,panel);
            for (int n=0; n<count; ++n) {
                const auto& p=pairs[first+n*s.step];
                auto& st=states[n];
                int end=std::min(panel_end,int(p.limits[p.rows-1]));
                for (int j=start; j<end; j+=16) {
                    Vec dots[2][4];
                    dot12<true>(st.query,cl.keys.get()+ptrdiff_t(j)*64,dots);
                    const float* values=cl.values.get()+ptrdiff_t(j)*64;
                    if (j+16<=p.limits[0]) {
                        consume_pair16<Nearest,true>(st.rows,dots,values,nullptr,0,scale,true);
                    } else {
                        unsigned bits[2][8]={};
                        for (int h=0; h<2; ++h) for (int g=0; g<4; ++g) {
                            int valid=std::clamp(p.limits[std::min(h,p.rows-1)]-j-4*g,0,4);
                            bits[h][g]=(1u<<valid)-1;
                        }
                        consume_pair16<Nearest>(st.rows,dots,values,bits,0,scale,true);
                    }
                }
            }
            start=panel_end;
        }
        for (int n=0; n<count; ++n) {
            const auto& p=pairs[first+n*s.step];
            for (int h=0; h<p.rows; ++h) {
                const int row=p.row+h*period;
                if (partial) partial[row-first_row]=states[n].rows[h];
                else store_normalized_row(states[n].rows[h],out+ptrdiff_t(row)*64);
            }
        }
    }
}

static int run(const float* q, const float* k, const float* v,
               const uint8_t* mask, ptrdiff_t rs, ptrdiff_t ks,
               int lq, int lk, double scale, bool causal, float* out) {
    int keys = causal ? std::min(lq,lk) : lk;
    if (!q || !k || !v || !out || lq<=0 || keys<=0 || lq%8 || keys%32 ||
            std::max(lq,keys) >= std::numeric_limits<int>::max()-32) return 0;
    Class classes[8];
    int start=0, period=repeat(mask,rs,ks,lq,lk,keys,start,classes);
    const bool indexed=period!=0, generic=mask && !indexed;
    if (!indexed) { start=0; period=1; classes[0].count=keys; }
    auto& pool=pe::pool();
    std::vector<Pair> pairs;
    std::vector<int64_t> prefix{0};
    for (int c=0; c<period; ++c) {
        auto& cl=classes[c];
        int blocks=(cl.count+15)/16;
        if (blocks) {
            cl.keys.reset(new double[size_t(blocks)*16*64]);
            if (indexed) cl.values.reset(new float[size_t(blocks)*16*64]);
            cl.pack_slices=pool.boundaries(blocks,nullptr);
        }
        if (generic) continue;
        int seen=0;
        for (int i=start+c; i<lq; i+=2*period) {
            Pair p{c,i,i+period<lq ? 2 : 1,{0,0}};
            for (int h=0; h<p.rows; ++h) {
                int last=i+h*period;
                if (!causal) seen=cl.count;
                else if (!indexed) seen=std::min(last+1,keys);
                else while (seen<cl.count && cl.selected[seen]<=last) ++seen;
                p.limits[h]=seen;
            }
            pairs.push_back(p);
            prefix.push_back(prefix.back()+(seen+15)/16);
        }
    }
    if (generic) for (int i=0; i<lq; i+=8) {
        int64_t cost=0;
        for (int r=0; r<8; r+=2) cost+=( (causal ? std::min(i+r+2,keys) : keys)+15)/16;
        prefix.push_back(prefix.back()+cost);
    }
    if (!prefix.back()) { std::fill_n(out,size_t(lq)*64,0.f); return 1; }
    if (start) std::fill_n(out,64,0.f);
    const char* panel_mode=std::getenv("PE_QUERY_PANEL");
    int batch=indexed && causal && std::min(lq,keys)>=2048 ? 8 : 0;
    int panel=128;
    if (panel_mode) {
        batch=(panel_mode[0]=='4' || panel_mode[0]=='8') ? panel_mode[0]-'0' : 0;
        if (batch && std::strncmp(panel_mode+1,"x128",4)!=0) panel=32;
    }
    // Calibrate only the query compute phase. Packing has a different cost profile.
#ifdef PE_HAS_QUERY_WEIGHTS
    // Count compressed 2Q x 16K blocks. A period-3 causal 4096 square has
    // about 176k blocks. Small calls retain the original dispatch weights.
    const bool long_compute=indexed && causal && prefix.back()>=(1<<17) && pool.has_eight_p_three_e_clusters();
    const int e_percent = long_compute ? 29 : 40;
    auto compute=pool.boundaries(int(prefix.size()-1),prefix.data(),e_percent);
#else
    auto compute=pool.boundaries(int(prefix.size()-1),prefix.data());
#endif
    pool.run([&](int w){
        for (int c=0; c<period; ++c) if (classes[c].count) {
            auto s=classes[c].pack_slices[w];
            for (int b=s.begin; b<s.end; b+=s.step) pack(k,v,classes[c],16*b,indexed);
        }
    });
    pool.run([&](int w){
        const bool nearest=_MM_GET_ROUNDING_MODE()==_MM_ROUND_NEAREST;
        auto s=compute[w];
        if (indexed && batch>0) {
            if (nearest) panel_pairs<true>(q,out,classes,pairs,s,period,batch,panel,scale);
            else panel_pairs<false>(q,out,classes,pairs,s,period,batch,panel,scale);
        } else for (int t=s.begin; t<s.end; t+=s.step) {
            if (generic) {
                generic_tile(q,classes[0].keys.get(),v,mask,rs,ks,t*8,keys,scale,causal,nearest,out);
                continue;
            }
            const Pair& p=pairs[t];
            const Class& cl=classes[p.cls];
            alignas(32) double query[128];
            alignas(32) float result[128];
            float* dst=out+ptrdiff_t(p.row)*64;
            float* tmp=period==1 ? dst : result;
            widen(q+ptrdiff_t(p.row)*64,query);
            // Even a final single row takes the two-row dot product.
            widen(q+ptrdiff_t(p.row+(p.rows==2 ? period : 0))*64,query+64);
            const float* values=indexed ? cl.values.get() : v;
            if (nearest) compressed_rows<true>(query,cl.keys.get(),values,p.limits,p.rows,scale,tmp);
            else compressed_rows<false>(query,cl.keys.get(),values,p.limits,p.rows,scale,tmp);
            if (period!=1) for (int h=0; h<p.rows; ++h)
                std::copy_n(result+h*64,64,dst+ptrdiff_t(h*period)*64);
        }
    });
    return 1;
}
} // namespace pe_query_detail

extern "C" __declspec(dllexport) int pe_queries(const float* q, const float* k, const float* v,
        const uint8_t* mask, ptrdiff_t rs, ptrdiff_t ks, int lq, int lk, double scale,
        int causal, float* out) noexcept {
    try { return pe_query_detail::run(q,k,v,mask,rs,ks,lq,lk,scale,causal!=0,out); }
    catch (...) { return -1; }
}
