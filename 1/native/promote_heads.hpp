#pragma once
// Four queries share each converted K/V. Normalize 8 weight vectors rather than dividing 64 output vectors.
static bool promote_heads(const float* q,const float* k,const float* v,I heads,double scale,float* out){
 if(!pe_in_range(q,heads*256)||!pe_in_range(k,heads*512)||!pe_in_range(v,heads*512))return false;
 for(I h=0;h<heads;++h,q+=256,k+=512,v+=512,out+=256){Vec s[8],mx=splat(neg_inf),z=splat(0.);
 for(int j=0;j<8;++j){Vec dot[1];pe_kh::dots4(k+64*j,q,4,dot);s[j]=dot[0]*splat(scale);mx=_mm256_max_pd(mx,s[j]);}
 for(int j=0;j<8;++j){s[j]=exp_weight(s[j]-mx);z+=s[j];}Vec inv=splat(1.)/z;alignas(32) double w[8][4];for(int j=0;j<8;++j)_mm256_store_pd(w[j],s[j]*inv);
 for(int d=0;d<64;d+=8){Vec a[4][2]={};for(int j=0;j<8;++j){Vec lo=_mm256_cvtps_pd(_mm_loadu_ps(v+64*j+d)),hi=_mm256_cvtps_pd(_mm_loadu_ps(v+64*j+d+4));for(int r=0;r<4;++r){auto weight=splat(w[j][r]);a[r][0]=_mm256_fmadd_pd(weight,lo,a[r][0]);a[r][1]=_mm256_fmadd_pd(weight,hi,a[r][1]);}}for(int r=0;r<4;++r){_mm_storeu_ps(out+64*r+d,_mm256_cvtpd_ps(a[r][0]));_mm_storeu_ps(out+64*r+d+4,_mm256_cvtpd_ps(a[r][1]));}}}return true;}
