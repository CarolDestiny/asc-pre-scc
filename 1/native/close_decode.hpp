#pragma once
#include "close_stream.hpp"
// Decode streams K and V in increasing address order per worker. No separate K/V scan.
inline bool close_decode(const float* q,const float* k,const float* v,int n,double scale,float* out){
 if(n%4 || !pe_in_range(q,64))return false;
 auto& pool=pe::pool();const int workers=pool.size(),units=(n-1)/128+1;auto slices=pool.boundaries(units,nullptr);std::vector<Row> partial(workers);std::atomic<bool> valid{true};
 pool.run([&](int w){Vec query[16];for(int d=0;d<64;d+=4)query[d/4]=_mm256_cvtps_pd(_mm_loadu_ps(q+d));
 int lo=0;for(int i=0;i<w;++i){auto s=slices[i];lo+=(s.end-s.begin+s.step-1)/s.step;}auto sw=slices[w];int hi=lo+(sw.end-sw.begin+sw.step-1)/sw.step;auto& row=partial[w];
 for(int u=lo;u<hi;++u){int j=u*128;if(!close_chunk(row,query,k+I(j)*64,v+I(j)*64,std::min(128,n-j),scale)){valid.store(false);break;}}
 });if(!valid.load())return false;
 Row total;for(auto& r:partial)total.maximum=std::max(total.maximum,r.maximum);for(auto& r:partial)if(r.sum){double f=std::exp(r.maximum-total.maximum);total.sum+=f*r.sum;for(int d=0;d<64;d+=4)_mm256_store_pd(total.value+d,_mm256_fmadd_pd(splat(f),_mm256_load_pd(r.value+d),_mm256_load_pd(total.value+d)));}
 store_normalized_row(total,out);return true;
}
