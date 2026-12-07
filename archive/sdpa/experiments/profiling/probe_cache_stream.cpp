// Windows x64: cached (write-back) AVX2 loads or stores with independent addresses.
#define NOMINMAX
#include "../../controls/pe_pool_cv.hpp"
#include <immintrin.h>
#include <cstdio>
#include <malloc.h>
#include <numeric>

static double seconds() {
    LARGE_INTEGER t,f; QueryPerformanceCounter(&t); QueryPerformanceFrequency(&f);
    return double(t.QuadPart)/f.QuadPart;
}
static void stream(char* p, size_t n, int passes, bool store) {
    for (int r=0;r<passes;++r) for (size_t j=0;j<n;j+=128) {
        if (store) {
            const __m256i val=_mm256_set1_epi32(17);
            asm volatile("vmovdqa %1,0(%0)\n\tvmovdqa %1,32(%0)\n\tvmovdqa %1,64(%0)\n\tvmovdqa %1,96(%0)" :: "r"(p+j),"x"(val):"memory");
        } else {
            asm volatile("vmovdqa 0(%0),%%ymm0\n\tvmovdqa 32(%0),%%ymm1\n\tvmovdqa 64(%0),%%ymm2\n\tvmovdqa 96(%0),%%ymm3" :: "r"(p+j):"ymm0","ymm1","ymm2","ymm3","memory");
        }
    }
    _mm_mfence();
}
int main(int argc,char**argv) {
    if(argc!=2 || !SetProcessAffinityMask(GetCurrentProcess(),strtoull(argv[1],nullptr,16)))return 1;
    auto& pool=pe::pool(); int n=pool.size(); std::vector<int> topo(n*4);pool.topology(topo.data(),4*n);
    for(int repeat=0;repeat<8;++repeat)for(int t=0;t<6;++t){
        int test=(repeat%2 ? 5-t : t);int level=test/2+1; bool store=test%2;
        std::vector<size_t> bytes(n);std::vector<char*> ptr(n);
        for(int w=0;w<n;++w){bool e=topo[4*w+3];bytes[w]=1024*(level==1 ? 16 : level==2 ? (e?384:768) : (e?1152:2688));ptr[w]=(char*)_aligned_malloc(bytes[w],64);if(!ptr[w])return 2;}
        pool.run([&](int w){memset(ptr[w],17,bytes[w]);stream(ptr[w],bytes[w],8,store);});
        // Same wall clock deadline; a faster worker can keep transferring while slower workers run.
        std::vector<uint64_t> payload(n);
        double start=seconds(), deadline=start+0.15;
        pool.run([&](int w){
            int batch=std::max(1,int((1<<20)/bytes[w])); uint64_t passes=0;
            do {stream(ptr[w],bytes[w],batch,store); passes+=batch;} while(seconds()<deadline);
            payload[w]=passes*bytes[w];
        });
        double dt=seconds()-start;size_t total=std::accumulate(bytes.begin(),bytes.end(),size_t(0));
        auto moved=std::accumulate(payload.begin(),payload.end(),uint64_t(0));
        printf("%d,%d,%d,%d,%zu,%llu,%.9f\n",repeat,level,int(store),n,total,(unsigned long long)moved,dt); fflush(stdout);
        for(char* a:ptr)_aligned_free(a);
    }
    pe_shutdown();return 0;
}
