// Dense four-query AVX2 variant from the validated dense4q experiment.
// Included in pe_query_detail in the diagnostic source copy only.
// Two packed four-key vectors per feature. Split the first vector's dot
// into even/odd D chains for each query, leaving 12 accumulator chains.
static inline __attribute__((always_inline)) void dot4q8k(
        const double* qa, const double* qb, const double* k,
        Vec (&a)[2][4], Vec (&b)[2][4], int group) {
    Vec s[12] = {};
    for (int d=0; d<64; d+=2) {
        asm volatile(R"(
            panel4q8k_step_%=:
            vmovupd 0(%[k]), %%ymm13
            vmovupd 2048(%[k]), %%ymm14
            .macro q4_step offset, src, lo, hi
                vbroadcastsd \offset(\src), %%ymm15
                vfmadd231pd %%ymm13, %%ymm15, \lo
                vfmadd231pd %%ymm14, %%ymm15, \hi
            .endm
            q4_step 0, %[qa], %[s0], %[s1]
            q4_step 512, %[qa], %[s2], %[s3]
            q4_step 0, %[qb], %[s4], %[s5]
            q4_step 512, %[qb], %[s6], %[s7]
            vmovupd 32(%[k]), %%ymm13
            vmovupd 2080(%[k]), %%ymm14
            q4_step 8, %[qa], %[s8], %[s1]
            q4_step 520, %[qa], %[s9], %[s3]
            q4_step 8, %[qb], %[s10], %[s5]
            q4_step 520, %[qb], %[s11], %[s7]
            .purgem q4_step
        )" : [s0] "+&x"(s[0]), [s1] "+&x"(s[1]), [s2] "+&x"(s[2]), [s3] "+&x"(s[3]),
             [s4] "+&x"(s[4]), [s5] "+&x"(s[5]), [s6] "+&x"(s[6]), [s7] "+&x"(s[7]),
             [s8] "+&x"(s[8]), [s9] "+&x"(s[9]), [s10] "+&x"(s[10]), [s11] "+&x"(s[11])
           : [qa] "r"(qa+d), [qb] "r"(qb+d), [k] "r"(k+4*d)
           : "ymm13", "ymm14", "ymm15", "memory");
    }
    a[0][group] = s[0]+s[8];  a[0][group+1] = s[1];
    a[1][group] = s[2]+s[9];  a[1][group+1] = s[3];
    b[0][group] = s[4]+s[10]; b[0][group+1] = s[5];
    b[1][group] = s[6]+s[11]; b[1][group+1] = s[7];
}


template<bool SharedRound, bool AllVisible> static void make_weights(Row* rows,const Vec (&dots)[2][4],double scale,double weights[][16],double* correction) {
    Vec rem[8],multiplier[8]; double next[2];
    for (int h=0; h<2; ++h) {
        Vec scores[4], maximum = splat(rows[h].maximum);
        for (int g=0; g<4; ++g) {
            if constexpr (AllVisible) scores[g] = dots[h][g] * splat(scale);
            else static_assert(AllVisible);
            maximum = _mm256_max_pd(maximum, scores[g]);
        }
        maximum = _mm256_max_pd(maximum, _mm256_permute2f128_pd(maximum, maximum, 1));
        next[h] = _mm256_max_pd(maximum, _mm256_permute_pd(maximum, 5))[0];
        correction[h] = next[h] == rows[h].maximum ? 1.0 : exp_weight(splat(rows[h].maximum-next[h]))[0];
        for (int g=0; g<4; ++g) {
            int j = 4*h+g;
            Vec x = scores[g]-splat(next[h]);
            Vec valid = _mm256_cmp_pd(x, splat(-708), _CMP_GE_OQ);
            x = _mm256_max_pd(x, splat(-708));
            if constexpr (SharedRound) {
                shared_range(x, valid, rem[j], multiplier[j]);
                continue;
            }
            Vec n = _mm256_round_pd(x*splat(1.4426950408889634), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            Vec r = _mm256_fnmadd_pd(n, splat(0.6931471803691238), x);
            rem[j] = _mm256_fnmadd_pd(n, splat(1.9082149292705877e-10), r);
            // n is already integral in [-1021, 0]. At 1.5 * 2^52 the FP64
            // spacing is one, so the low bits of bias+n encode n exactly.
            Vec biased = n + splat(0x1.8p52);
            auto field = _mm256_slli_epi64(_mm256_castpd_si256(biased), 52);
            auto power = _mm256_add_epi64(field, _mm256_set1_epi64x(0x3ff0000000000000LL));
            multiplier[j] = _mm256_and_pd(valid, _mm256_castsi256_pd(power));
        }
    }
    Vec p[8];
    for (auto& value : p) value = splat(1./479001600);
    constexpr double coeff[] = {1./39916800,1./3628800,1./362880,1./40320,1./5040,1./720,1./120,1./24,1./6,0.5,1,1};
    #pragma GCC unroll 12
    for (double c : coeff) {
        // AT&T 132: p <- p * r + c. Early-clobber keeps all inputs live across the eight FMAs.
        asm(R"(
            vfmadd132pd %[r0], %[c], %[p0]
            vfmadd132pd %[r1], %[c], %[p1]
            vfmadd132pd %[r2], %[c], %[p2]
            vfmadd132pd %[r3], %[c], %[p3]
            vfmadd132pd %[r4], %[c], %[p4]
            vfmadd132pd %[r5], %[c], %[p5]
            vfmadd132pd %[r6], %[c], %[p6]
            vfmadd132pd %[r7], %[c], %[p7]
        )"
            : [p0] "+&x"(p[0]), [p1] "+&x"(p[1]), [p2] "+&x"(p[2]), [p3] "+&x"(p[3]),
              [p4] "+&x"(p[4]), [p5] "+&x"(p[5]), [p6] "+&x"(p[6]), [p7] "+&x"(p[7])
            : [c] "x"(splat(c)), [r0] "x"(rem[0]), [r1] "x"(rem[1]), [r2] "x"(rem[2]), [r3] "x"(rem[3]),
              [r4] "x"(rem[4]), [r5] "x"(rem[5]), [r6] "m"(rem[6]), [r7] "m"(rem[7]));
    }

    for (int h=0; h<2; ++h) {
        Vec sums = splat(0);
        for (int g=0; g<4; ++g) {
            Vec w = p[4*h+g]*multiplier[4*h+g];
            _mm256_store_pd(weights[h]+4*g,w);
            sums += w;
        }
        rows[h].sum = rows[h].sum*correction[h] + ((sums[0]+sums[1])+(sums[2]+sums[3]));
        rows[h].maximum = next[h];

    }
}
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
