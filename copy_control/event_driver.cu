#include "cc_api.h"
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstdio>
#define CK(call) do { if ((call)!=cudaSuccess) {fprintf(stderr,"%s failed\n",#call);exit(2);} }while(0)
int main(){
    size_t bytes=1ULL<<30;
    float *src,*dst;
    CK(cudaMalloc(&src,bytes)); CK(cudaMalloc(&dst,bytes));
    cc_bind(src,dst,bytes/4);cc_initialize();cc_launch_window();
    cudaEvent_t start,end;CK(cudaEventCreate(&start));CK(cudaEventCreate(&end));
    for(unsigned rep=1;rep<=8;rep++){
        cc_prepare();
        CK(cudaEventRecord(start));cc_launch_window();CK(cudaEventRecord(end));
        CK(cudaEventSynchronize(end));float ms;CK(cudaEventElapsedTime(&ms,start,end));
        cc_result(rep,ms);
    }
}
