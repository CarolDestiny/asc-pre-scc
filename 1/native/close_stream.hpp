#pragma once
// Dense decode: normalize a chunk of 128 keys once and scan V in two 32-channel passes.
static bool close_chunk(Row& r,const Vec* qq,const float* k,const float* v,int n,double scale){
 alignas(32) double w[128];Vec mx=splat(r.maximum);auto ok=_mm256_castsi256_ps(_mm256_set1_epi32(-1));
 for(int j=0;j<n;j+=4){Vec dots[4];for(int h=0;h<4;++h){Vec l=splat(0.),u=l;const float* p=k+64*(j+h);
  for(int d=0;d<64;d+=8){auto x=_mm256_loadu_ps(p+d);ok=_mm256_and_ps(ok,pe_kh::within_bound(x));l=_mm256_fmadd_pd(qq[d/4],_mm256_cvtps_pd(_mm256_castps256_ps128(x)),l);u=_mm256_fmadd_pd(qq[d/4+1],_mm256_cvtps_pd(_mm256_extractf128_ps(x,1)),u);}dots[h]=l+u;}
  Vec a=_mm256_hadd_pd(dots[0],dots[1]),b=_mm256_hadd_pd(dots[2],dots[3]);auto s=(_mm256_permute2f128_pd(a,b,0x20)+_mm256_permute2f128_pd(a,b,0x31))*splat(scale);mx=_mm256_max_pd(mx,s);_mm256_store_pd(w+j,s);}
 if(_mm256_movemask_ps(ok)!=255)return false;mx=_mm256_max_pd(mx,_mm256_permute2f128_pd(mx,mx,1));double next=_mm256_max_pd(mx,_mm256_permute_pd(mx,5))[0];double c=next==r.maximum?1:std::exp(r.maximum-next);r.maximum=next;Vec sum=splat(0.);
 for(int j=0;j<n;j+=4){auto weight=exp_weight(_mm256_load_pd(w+j)-splat(next));sum+=weight;_mm256_store_pd(w+j,weight);}r.sum=c*r.sum+(sum[0]+sum[1])+(sum[2]+sum[3]);
 for(int d=0;d<64;d+=32){Vec a[8];for(int i=0;i<8;++i)a[i]=_mm256_load_pd(r.value+d+4*i)*splat(c);
 for(int j=0;j<n;++j){Vec weight=splat(w[j]);for(int i=0;i<4;++i){auto x=_mm256_loadu_ps(v+64*j+d+8*i);ok=_mm256_and_ps(ok,pe_kh::within_bound(x));a[2*i]=_mm256_fmadd_pd(weight,_mm256_cvtps_pd(_mm256_castps256_ps128(x)),a[2*i]);a[2*i+1]=_mm256_fmadd_pd(weight,_mm256_cvtps_pd(_mm256_extractf128_ps(x,1)),a[2*i+1]);}}
 for(int i=0;i<8;++i)_mm256_store_pd(r.value+d+4*i,a[i]);}
 return _mm256_movemask_ps(ok)==255;
}
