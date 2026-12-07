#pragma once

// Logical (B,H,M,N) views can have zero, negative or unaligned byte strides.
// Tables use physical axis extents (broadcast axes have extent one), never the
// expanded shape. Views passed to tiles are read-only and own no storage.
struct PreparedMask {
    View src;
    int kind;
    I sizes[4]{}, blocks=0;
    std::vector<double> decoded;
    std::vector<uint16_t> finite; // lane j%16 is set iff its bias is finite
    bool has_finite=false, has_neg_inf=false;

    // Return zero rather than multiply past the allocation budget (or overflow).
    size_t slots(I columns, size_t limit) const {
        size_t n=1;
        for (I extent : {sizes[0],sizes[1],sizes[2],columns}) {
            if (extent<=0 || size_t(extent)>limit/n) return 0;
            n*=size_t(extent);
        }
        return n;
    }

    bool validate(const I* dims) {
        if (kind==0 || kind==1) return true;
        for (int t=0;t<4;++t) sizes[t]=src.s[t] ? dims[t] : 1;
        blocks=1+(sizes[3]-1)/16;
        // Native doubles can be read directly, even from unaligned addresses.
        // Larger masks still validate in full; their original view is the
        // lossless fallback for either table independently.
        if (kind!=8 && kind!=4) decoded.resize(slots(sizes[3], (8u<<20)/sizeof(double)));
        finite.resize(slots(blocks, (4u<<20)/sizeof(uint16_t)));
        size_t vi=0, bi=0;
        for (I b=0;b<sizes[0];++b) for (I h=0;h<sizes[1];++h) for (I i=0;i<sizes[2];++i) {
            auto row=src.data+b*src.s[0]+h*src.s[1]+i*src.s[2];
            I j=0;
            while (j<sizes[3]) {
                unsigned lanes=0;
                int count=int(std::min<I>(16,sizes[3]-j));
                if(kind==4 && src.s[3]==4 && count==16){
                    for(int t=0;t<16;t+=8){auto x=_mm256_loadu_ps(reinterpret_cast<const float*>(row+4*(j+t)));
                        auto inf=_mm256_cmp_ps(x,_mm256_set1_ps(-INFINITY),_CMP_EQ_OQ);
                        auto ok=_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f),x),_mm256_set1_ps(10000.f),_CMP_LE_OQ);
                        if(_mm256_movemask_ps(_mm256_or_ps(inf,ok))!=255)return false;
                        lanes|=unsigned(_mm256_movemask_ps(ok))<<t;
                    }
                }else for (int l=0;l<count;++l) {
                    double x=mask_value(row+(j+l)*src.s[3],kind);
                    if (x!=neg_inf) {
                        if (!(x>=-1e4 && x<=1e4)) return false;
                        lanes|=1u<<l;
                    }
                    if (!decoded.empty()) decoded[vi++]=x;
                }
                has_finite |= lanes!=0;
                has_neg_inf |= lanes!=(1u<<count)-1;
                if (!finite.empty()) finite[bi++]=uint16_t(lanes);
                j+=count;
            }
        }
        return true;
    }

    struct Bias {
        const PreparedMask& mask;
        const char* raw;
        const double* values;
        const uint16_t* lanes;

        double operator()(I i,I j) const {
            if (values) return values[(mask.src.s[2] ? i : 0)*mask.sizes[3]+(mask.src.s[3] ? j : 0)];
            return mask_value(raw+i*mask.src.s[2]+j*mask.src.s[3],mask.kind);
        }

        // Additive masks only. j is 16-aligned; count (1..16) can be a
        // truncated causal/physical tail. Never infer -inf from a finite bias.
        bool all_neg_inf(I i,int rows,I j,int count) const {
            if (!mask.has_neg_inf) return false;
            if (!mask.has_finite) return true;
            if (!mask.src.s[2]) { i=0; rows=1; }
            if (!mask.src.s[3]) { j=0; count=1; }
            if (lanes) {
                const unsigned live=(1u<<count)-1;
                for (int r=0;r<rows;++r) if (lanes[(i+r)*mask.blocks+j/16]&live) return false;
            } else {
                for (int r=0;r<rows;++r) for (int l=0;l<count;++l)
                    if ((*this)(i+r,j+l)!=neg_inf) return false;
            }
            return true;
        }
    };

    Bias head(I b,I h) const {
        auto raw=kind ? src.data+b*src.s[0]+h*src.s[1] : nullptr;
        I row=0;
        if (!decoded.empty() || !finite.empty())
            row=((src.s[0] ? b : 0)*sizes[1]+(src.s[1] ? h : 0))*sizes[2];
        return {*this,raw,decoded.empty() ? nullptr : decoded.data()+row*sizes[3],
                          finite.empty() ? nullptr : finite.data()+row*blocks};
    }
};
