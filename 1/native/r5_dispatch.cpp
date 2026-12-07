// ABI-only dispatcher: preserve the two measured DLL implementations without recompiling their hot loops.
// Resolve siblings by absolute path relative to this module, not via PATH or CWD.
#include <windows.h>
#include <cstdint>
#include <string>
#include <vector>
using I=int64_t;struct View{const char* data;I s[4];};using Dgemm=void (*)(int,int,int,I,I,I,double,const double*,I,const double*,I,double,double*,I);
using Fn=int (*)(const View*,const I*,int,int,double,float*,Dgemm);
static Fn sibling(const wchar_t* name){HMODULE here=nullptr;if(!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,reinterpret_cast<LPCWSTR>(&sibling),&here))return nullptr;
 std::vector<wchar_t> path(32768);DWORD n=GetModuleFileNameW(here,path.data(),DWORD(path.size()));if(!n||n>=path.size())return nullptr;std::wstring full(path.data(),n);auto pos=full.find_last_of(L"\\/");if(pos==full.npos)return nullptr;full.resize(pos+1);full+=name;HMODULE dll=LoadLibraryExW(full.c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);if(!dll)return nullptr;return reinterpret_cast<Fn>(GetProcAddress(dll,"sdpa_batch"));}
extern "C" __declspec(dllexport) int sdpa_batch(const View* a,const I* sz,int kind,int causal,double scale,float* out,Dgemm gemm) noexcept{try{
 bool probe=kind==1 && !causal && sz[0]*sz[1]>=2 && sz[0]*sz[1]<=8 && sz[4]==64 && sz[5]==64 && sz[2]>=32 && sz[2]<=512 && sz[3]>=64 && sz[3]<=512 && !(sz[2]%8) && !(sz[3]%32) && a[3].s[3]==1 && (sz[0]==1 || !a[3].s[0]) && (sz[1]==1 || !a[3].s[1]);
 if(probe){ // Cheap hint only. The selected kernel will verify every row before skipping a key.
    I visible=0;for(I j=0;j<sz[3];++j)visible+=a[3].data[j]!=0;probe=visible*3<=sz[3];}
 Fn fn;if(probe){static Fn f=sibling(L"native_batch_r5windows.dll");fn=f;}else {static Fn f=sibling(L"native_batch_r5panels.dll");fn=f;}
 return fn?fn(a,sz,kind,causal,scale,out,gemm):5;}catch(...){return 5;}}
