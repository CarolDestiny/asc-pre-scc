#pragma once
// Small causal multi-head: validate broadcast bias once and reuse BLAS panels;
// avoid waking the SDPA worker pool for each small call. Finite logits remain exact FP64.
inline int compact_bias(const View* a,const I* sz,int kind,bool causal,double scale,float* out,Dgemm gemm){
 I b=sz[0],h=sz[1],m=sz[2],n=sz[3],d=sz[4],dv=sz[5],hn=b*h;
 if(!gemm||!causal||(kind!=4&&kind!=8)||hn<2||hn>32||m<16||m>96||n<m||n>256||d>128||dv>96||m*d*hn<1024)return -1;
 if(!std::isfinite(scale)||std::abs(scale)>10.)return 1;
 for(int i=0;i<3;++i){I w=i==2?dv:d,rows=i?n:m;if(a[i].s[3]!=4||a[i].s[2]!=4*w||(h!=1&&a[i].s[1]!=4*w*rows)||(b!=1&&a[i].s[0]!=4*w*rows*h)||uintptr_t(a[i].data)%4)return -1;}
 if((b>1&&a[3].s[0])||(h>1&&a[3].s[1])||a[3].s[2]!=n*kind||a[3].s[3]!=kind||uintptr_t(a[3].data)%kind)return -1;
 std::vector<double> bias(m*m),q(m*d),k(m*d),v(m*dv),s(m*m),y(m*dv);
 for(I i=0;i<m;++i)for(I j=0;j<n;++j){I ix=i*n+j;double x=kind==8?reinterpret_cast<const double*>(a[3].data)[ix]:reinterpret_cast<const float*>(a[3].data)[ix];if(!(x==neg_inf||(x>=-1e4&&x<=1e4)))return 3;if(j<m)bias[i*m+j]=x;}
 for(I head=0;head<hn;++head){auto Q=(const float*)a[0].data+head*m*d,K=(const float*)a[1].data+head*n*d,V=(const float*)a[2].data+head*n*dv;
 if(!pe_in_range(Q,m*d)||!pe_in_range(K,n*d)||!pe_in_range(V,n*dv))return -1;
 std::copy_n(Q,m*d,q.data());std::copy_n(K,m*d,k.data());std::copy_n(V,m*dv,v.data());
 gemm(101,111,112,m,m,d,1.,q.data(),d,k.data(),d,0.,s.data(),m);
 for(I i=0;i<m;++i){double* p=s.data()+i*m;double mx=neg_inf;for(I j=0;j<=i;++j){p[j]=p[j]*scale+bias[i*m+j];mx=std::max(mx,p[j]);}if(mx==neg_inf){std::fill_n(p,m,0.);continue;}
 double z=0;Vec sum=splat(0.);I j=0;for(;j+4<=i+1;j+=4){auto weights=exp_weight(_mm256_loadu_pd(p+j)-splat(mx));sum+=weights;_mm256_storeu_pd(p+j,weights);}z=(sum[0]+sum[1])+(sum[2]+sum[3]);for(;j<=i;++j){p[j]=std::exp(p[j]-mx);z+=p[j];}const double inv=1./z;for(I t=0;t<=i;++t)p[t]*=inv;std::fill(p+i+1,p+m,0.);}
 gemm(101,111,111,m,dv,m,1.,s.data(),m,v.data(),dv,0.,y.data(),dv);std::copy_n(y.data(),m*dv,out+head*m*dv);
 }return 0;
}
