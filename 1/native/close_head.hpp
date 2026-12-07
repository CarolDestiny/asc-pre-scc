#pragma once
// Small single dense head: serial contiguous pack and serial fused compute; no team wakeup.
// Test avx kernels only inside the validated numeric domain and current rounding mode.
inline bool close_head(const float* q,const float* k,const float* v,int m,int n,double scale,float* out){
 if(!pe_in_range(q,int64_t(m)*64)||!pe_in_range(k,int64_t(n)*64)||!pe_in_range(v,int64_t(n)*64))return false;
 std::vector<double> pk(n*64);
 for(int j=0;j<n;j+=4)for(int t=0;t<64;t+=4){auto p=k+j*64+t;auto a=_mm_loadu_ps(p),b=_mm_loadu_ps(p+64),c=_mm_loadu_ps(p+128),d=_mm_loadu_ps(p+192);_MM_TRANSPOSE4_PS(a,b,c,d);auto o=pk.data()+j*64+t*4;_mm256_storeu_pd(o,_mm256_cvtps_pd(a));_mm256_storeu_pd(o+4,_mm256_cvtps_pd(b));_mm256_storeu_pd(o+8,_mm256_cvtps_pd(c));_mm256_storeu_pd(o+12,_mm256_cvtps_pd(d));}
 alignas(32) double query[512];for(int u=0;u<m/8;++u){for(int r=0;r<8;++r)pe_query_detail::widen(q+(u*8+r)*64,query+r*64);dense<3>(query,pk.data(),v,8,n,scale,out+u*512);}return true;
}
