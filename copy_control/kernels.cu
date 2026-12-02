#include "cc_api.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "hbm_kernels.inc"
#include "babel_kernel.inc"

#define CK(call) do { auto r=(call); if(r!=cudaSuccess){fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(r));exit(2);} }while(0)
static float *src,*dst;
static unsigned *bad;
static size_t n;
static int blocks,loops,kind;
static const char *path;

void cc_bind(void *a,void *c,size_t elements){
    if(src) return;
    src=(float*)a; dst=(float*)c; n=elements;
    cudaDeviceProp prop{}; CK(cudaGetDeviceProperties(&prop,0));
    if(strcmp(prop.name,"NVIDIA H200") || n!=(1ULL<<28)) exit(2);
    blocks=4*prop.multiProcessorCount;
    loops=atoi(getenv("CC_LOOPS")); path=getenv("CC_PATH");
    kind=!strcmp(path,"vector")?0:!strcmp(path,"scalar")?1:2;
    if((kind==2 && strcmp(path,"dtod")) || (loops!=1 && loops!=32 && loops!=100)) exit(2);
    CK(cudaMalloc(&bad,sizeof(unsigned)));
}
__global__ void fill(float *a,size_t size){
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<size;i+=blockDim.x*gridDim.x)
        a[i]=source(i,20261202);
}
void cc_initialize(){fill<<<blocks,256>>>(src,n);CK(cudaDeviceSynchronize());}
void cc_prepare(){CK(cudaMemset(dst,0xff,n*sizeof(float)));CK(cudaDeviceSynchronize());}
void cc_launch_window(){
    for(int i=0;i<loops;i++){
        if(kind==0) stream<false><<<blocks,256>>>((const float4*)src,nullptr,(float4*)dst,n/4);
        else if(kind==1) copy_kernel<float><<<(n+1023)/1024,1024>>>(src,dst,n);
        else CK(cudaMemcpy(dst,src,n*sizeof(float),cudaMemcpyDeviceToDevice));
    }
    CK(cudaGetLastError());
}
void cc_result(unsigned repeat,double ms){
    CK(cudaMemset(bad,0,sizeof(unsigned)));
    validate<<<blocks,256>>>(dst,n,false,bad);
    unsigned mismatch; CK(cudaMemcpy(&mismatch,bad,sizeof(unsigned),cudaMemcpyDeviceToHost));
    if(mismatch) exit(3);
    fprintf(stderr,"MATCH %s %d %u %zu %.12g\n",path,loops,repeat,n*sizeof(float),ms);
}
