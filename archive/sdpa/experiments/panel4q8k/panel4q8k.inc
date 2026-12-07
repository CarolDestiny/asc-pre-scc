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

// Invoke exactly the same two-row online update, with the same masks, as
// the stock panel. The duplicated query of a one-row Pair is never stored.
template<bool Nearest> static inline void panel_consume16(
        Row* rows, const Pair& pair, int j, const Vec (&dots)[2][4],
        const float* values, double scale) {
    if (j+16 <= pair.limits[0]) {
        consume_pair16<Nearest,true>(rows,dots,values,nullptr,0,scale,true);
        return;
    }
    unsigned bits[2][8]={};
    for (int h=0; h<2; ++h) for (int g=0; g<4; ++g) {
        int valid=std::clamp(pair.limits[std::min(h,pair.rows-1)]-j-4*g,0,4);
        bits[h][g]=(1u<<valid)-1;
    }
    consume_pair16<Nearest>(rows,dots,values,bits,0,scale,true);
}

template<bool Nearest, class State> static inline void panel_group4(
        State* states, int count, const std::vector<Pair>& pairs, int first,
        int step, const Class& cl, int start, int panel, double scale) {
    for (int n=0; n<count; n+=2) {
        int j=start;
        const auto& a=pairs[first+n*step];
        if (n+1<count) {
            const auto& b=pairs[first+(n+1)*step];
            const int end=std::min({start+panel,int(a.limits[a.rows-1]),int(b.limits[b.rows-1])});
            for (; j<end; j+=16) {
                Vec da[2][4], db[2][4];
                const double* keys=cl.keys.get()+ptrdiff_t(j)*64;
                const float* v=cl.values.get()+ptrdiff_t(j)*64;
                dot4q8k(states[n].query,states[n+1].query,keys,da,db,0);
                dot4q8k(states[n].query,states[n+1].query,keys+8*64,da,db,2);
                panel_consume16<Nearest>(states[n].rows,a,j,da,v,scale);
                panel_consume16<Nearest>(states[n+1].rows,b,j,db,v,scale);
            }
        }
        for (int m=n; m<std::min(n+2,count); ++m) {
            const auto& p=pairs[first+m*step];
            const int end=std::min(start+panel,int(p.limits[p.rows-1]));
            for (int tail=j; tail<end; tail+=16) {
                Vec dots[2][4];
                dot12<true>(states[m].query,cl.keys.get()+ptrdiff_t(tail)*64,dots);
                panel_consume16<Nearest>(states[m].rows,p,tail,dots,
                        cl.values.get()+ptrdiff_t(tail)*64,scale);
            }
        }
    }
}
