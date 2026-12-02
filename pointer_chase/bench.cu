#include <cuda_runtime.h>
#include <nvml.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
#include "../memory_telemetry.h"

#define GPU(call) do { cudaError_t e=(call); if(e!=cudaSuccess){fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(e));exit(1);} } while(0)

struct alignas(32) Node { unsigned next; };
static_assert(sizeof(Node)==32);
__global__ void chase(const Node *nodes, unsigned index, unsigned loads, unsigned *result) {
    for(unsigned step=0;step<loads;++step)
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(index) : "l"(&nodes[index].next) : "memory");
    *result=index;
}

int main() {
    cudaDeviceProp prop{};
    GPU(cudaGetDeviceProperties(&prop,0));
    printf("{\"gpu\":\"%s\",\"l2_bytes\":%d,\"node_bytes\":32}\n",prop.name,prop.l2CacheSize);
    nvmlDevice_t dev{};
    if(nvmlInit_v2()!=NVML_SUCCESS || nvmlDeviceGetHandleByIndex_v2(0,&dev)!=NVML_SUCCESS) return 2;
    cudaEvent_t start,end;
    GPU(cudaEventCreate(&start)); GPU(cudaEventCreate(&end));
    unsigned *result;
    GPU(cudaMalloc(&result,sizeof(unsigned)));
    for(unsigned mib : {4,16,32,48,56,60,64,72,96,128,192}) {
        unsigned count=mib*32768;
        std::vector<unsigned> order(count);
        std::iota(order.begin(),order.end(),0u);
        std::mt19937 rng(4200+mib);
        std::shuffle(order.begin(),order.end(),rng);
        std::vector<Node> host(count);
        for(unsigned i=0;i<count;++i) host[order[i]].next=order[(i+1)%count];
        Node *nodes;
        GPU(cudaMalloc(&nodes,count*sizeof(Node)));
        GPU(cudaMemcpy(nodes,host.data(),count*sizeof(Node),cudaMemcpyHostToDevice));
        for(unsigned rep=0;rep<=5;++rep) {
            unsigned offset=count/7*rep;
            unsigned expected=order[(offset+count-1)%count];
            printf("{\"mib\":%u,\"rep\":%u,\"loads\":%u,\"before\":",mib,rep,count-1);
            sensor_read(stdout,dev);
            GPU(cudaEventRecord(start));
            chase<<<1,1>>>(nodes,order[offset],count-1,result);
            GPU(cudaEventRecord(end)); GPU(cudaEventSynchronize(end));
            float ms; GPU(cudaEventElapsedTime(&ms,start,end));
            printf(",\"after\":"); sensor_read(stdout,dev);
            unsigned actual;
            GPU(cudaMemcpy(&actual,result,sizeof(actual),cudaMemcpyDeviceToHost));
            printf(",\"ms\":%.9g,\"expected\":%u,\"actual\":%u}\n",ms,expected,actual);
            if(actual!=expected) return 3;
        }
        GPU(cudaFree(nodes));
    }
    GPU(cudaFree(result)); GPU(cudaEventDestroy(start)); GPU(cudaEventDestroy(end)); nvmlShutdown();
}
