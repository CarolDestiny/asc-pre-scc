// Correctness only. Compile into a temporary directory, never a production DLL:
// g++ -std=c++20 -O2 -mavx2 -mfma -mstackrealign -municode -static r4_wide_check.cpp -o check.exe
// check.exe <absolute path to numpy.libs/libscipy_openblas64_*.dll>
#define NOMINMAX
#include <windows.h>
#include "../../../1/fused.cpp"
#include "../../../1/native/r4_wide.hpp"
#include <array>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {
using I = r4_wide::I;
using Blas = void (*)(int,int,int,I,I,I,double,const double*,I,const double*,I,double,double*,I);
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

double check(Blas blas, I m, I n, I d, I dv, double scale, r4_wide::Tiles tiles, bool rising) {
    // Each logical matrix has negative row stride and non-unit feature stride.
    std::array<I,3> rows{m,n,n}, widths{d,d,dv};
    std::array<std::vector<float>,3> data;
    auto at = [&](int t, I i, I h) -> float& {
        return data[t][((rows[t]-1-i)*widths[t]+h)*2];
    };
    for (int t=0; t<3; ++t) {
        data[t].resize(2*rows[t]*widths[t]);
        for (I i=0; i<rows[t]; ++i) for (I h=0; h<widths[t]; ++h) {
            double x = std::sin((i+1)*(h+3+t)*0.03+t);
            if (rising && t < 2) x = h ? 0. : (t ? 2.*i : 1.);
            at(t,i,h) = static_cast<float>(x);
        }
    }
    std::vector<float> ref(m*dv), out(m*dv);
    for (I i=0; i<m; ++i) {
        std::vector<long double> scores(n), acc(dv);
        for (I j=0; j<n; ++j) {
            for (I h=0; h<d; ++h) scores[j] += (long double)at(0,i,h)*at(1,j,h);
            scores[j] *= scale;
        }
        auto mx = *std::max_element(scores.begin(),scores.end());
        long double den=0;
        for (I j=0; j<n; ++j) {
            long double w=std::exp(scores[j]-mx); den+=w;
            for (I h=0; h<dv; ++h) acc[h]+=w*at(2,j,h);
        }
        for (I h=0; h<dv; ++h) ref[i*dv+h]=static_cast<float>(acc[h]/den);
    }
    auto gemm = [&](bool tr,I a,I b,I k,const double* x,const double* y,double* z){
        blas(101,111,tr?112:111,a,b,k,1.,x,k,y,tr?k:b,0.,z,b);
    };
    double error=0;
    for (auto path : {r4_wide::Path::r3,r4_wide::Path::r4}) {
        std::array<I,3> next{}, calls{};
        auto pack = [&](int t,I first,I count,double* dst){
            require(first==next[t] && count>0 && count<=rows[t]-first,"pack overlap/gap");
            if (path==r4_wide::Path::r4 && t) require(count<=tiles.keys,"oversize K/V panel");
            next[t]+=count; ++calls[t];
            for (I i=first; i<first+count; ++i) for (I h=0; h<widths[t]; ++h) {
                float x=at(t,i,h); if (!std::isfinite(x)) return false; *dst++=x;
            }
            return true;
        };
        auto run = [&]{ next={}; calls={}; return r4_wide::head(path,m,n,d,dv,scale,out.data(),pack,gemm,tiles); };
        std::fill(out.begin(),out.end(),NAN);
        require(run()==0 && next==rows && calls[0]==1,"packing or status");
        for (std::size_t x=0; x<out.size(); ++x) {
            double diff=std::abs(double(out[x])-ref[x]);
            require(diff<=2e-6,"numeric mismatch"); error=(std::max)(error,diff);
        }
        for (int t=0; t<3; ++t) {
            float& x=at(t,rows[t]-1,widths[t]-1); float saved=x; x=INFINITY;
            require(run()==2,"missed nonfinite tail"); x=saved;
        }
    }
    return error;
}
}

int wmain(int argc, wchar_t** argv) {
    if (argc!=2) { std::fputs("supply the absolute NumPy ILP64 BLAS DLL path\n",stderr); return 2; }
    SetEnvironmentVariableW(L"OPENBLAS_NUM_THREADS",L"1");
    // Set the C runtime copy too; either may be used by the loaded BLAS.
    _putenv_s("OPENBLAS_NUM_THREADS","1");
    auto lib=LoadLibraryExW(argv[1],nullptr,LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!lib) { std::fprintf(stderr,"BLAS load error: %lu\n",GetLastError()); return 2; }
    auto blas=reinterpret_cast<Blas>(GetProcAddress(lib,"scipy_cblas_dgemm64_"));
    if (!blas) { std::fputs("missing ILP64 dgemm export\n",stderr); return 2; }
    try {
        const double e=(std::max)({
            check(blas,9,13,8193,7,-0.01,{5,4},false),
            check(blas,7,17,13,9,0.5,{4,3},true), // maxima rise across five panels
            check(blas,3,7,17,3,0.,{1,1},false),
            check(blas,2,1,37,5,10.,{},true)});
        std::printf("PASS: forced R3/R4; 4 shapes; max abs error %.9g\n",e);
    } catch (const std::exception& e) { std::fprintf(stderr,"FAIL: %s\n",e.what()); return 1; }
    return 0;
}
