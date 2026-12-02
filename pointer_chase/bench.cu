#include <cuda_runtime.h>
#include <nvml.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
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

int main(int argc,char **argv) {
    bool paired=argc==2 && !strcmp(argv[1],"--page-local");
    bool sweep=argc==2 && !strcmp(argv[1],"--region-sweep");
    bool fine=argc==2 && !strcmp(argv[1],"--interleave-fine");
    bool interleave=fine || (argc==2 && !strcmp(argv[1],"--interleave"));
    const std::vector<unsigned> widths=fine?std::vector<unsigned>{12288,1,9216,15360,10240,16384,0,13312,8192,14336,11264}:std::vector<unsigned>{64,1,4096,8,32768,2,256,0,16,1024,4,8192,32,512,128,2048,16384};
    if(argc!=1 && !paired && !sweep && !interleave) return 2;
    cudaDeviceProp prop{};
    GPU(cudaGetDeviceProperties(&prop,0));
    printf("{\"gpu\":\"%s\",\"l2_bytes\":%d,\"node_bytes\":32}\n",prop.name,prop.l2CacheSize);
    nvmlDevice_t dev{};
    if(nvmlInit_v2()!=NVML_SUCCESS || nvmlDeviceGetHandleByIndex_v2(0,&dev)!=NVML_SUCCESS) return 2;
    cudaEvent_t start,end;
    GPU(cudaEventCreate(&start)); GPU(cudaEventCreate(&end));
    unsigned *result;
    GPU(cudaMalloc(&result,sizeof(unsigned)));
    unsigned size_index=0;
    for(unsigned mib : {4,16,32,48,56,60,64,72,96,128,192}) {
        if(interleave && mib!=128) continue;
        unsigned count=mib*32768;
        Node *nodes;
        Node *allocation;
        constexpr uintptr_t alignment=2u<<20;
        GPU(cudaMalloc(&allocation,count*sizeof(Node)+((sweep||interleave)?alignment-1:0)));
        nodes=allocation;
        if(sweep || interleave) nodes=reinterpret_cast<Node*>((reinterpret_cast<uintptr_t>(allocation)+alignment-1)&~(alignment-1));
        if(paired && reinterpret_cast<uintptr_t>(nodes)%4096) return 4;
        unsigned arms=interleave?widths.size():sweep?4:(paired?2:1);
        for(unsigned arm=0; arm<arms; ++arm) {
            unsigned k=interleave?widths[arm]:0;
            unsigned mode=interleave?(k>0):(arm+size_index)%arms;
            unsigned region_bytes[]={4096,4096,65536,2097152};
            const char *labels[]={"random","4KiB","64KiB","2MiB"};
            bool local=mode!=0;
            std::vector<unsigned> order(count);
            std::iota(order.begin(),order.end(),0u);
            std::mt19937 rng(4200+mib);
            unsigned per_page=region_bytes[mode]/sizeof(Node);
            if(local) {
                std::vector<unsigned> pages(count/per_page);
                std::iota(pages.begin(),pages.end(),0u);
                std::shuffle(pages.begin(),pages.end(),rng);
                for(unsigned i=0;i<pages.size();++i) {
                    auto first=order.begin()+i*per_page;
                    std::iota(first,first+per_page,pages[i]*per_page);
                    std::shuffle(first,first+per_page,rng);
                }
            } else {
                std::shuffle(order.begin(),order.end(),rng);
            }
            if(interleave && k>1) {
                std::vector<unsigned> striped(count);
                for(unsigned base=0;base<count;base+=k*per_page) {
                    unsigned group=std::min(k,(count-base)/per_page);
                    for(unsigned step=0;step<per_page;++step)
                        for(unsigned lane=0;lane<group;++lane)
                            striped[base+step*group+lane]=order[base+lane*per_page+step];
                }
                order.swap(striped);
            }
            unsigned reuse_matches=0;
            if(interleave && k) {
                for(unsigned i=k;i<count;++i)
                    reuse_matches+=(order[i]/per_page==order[i-k]/per_page);
            }
            std::vector<Node> host(count);
            unsigned transitions=0;
            for(unsigned i=0;i<count;++i) {
                unsigned next=order[(i+1)%count];
                host[order[i]].next=next;
                transitions+=(next/per_page!=order[i]/per_page);
            }
            GPU(cudaMemcpy(nodes,host.data(),count*sizeof(Node),cudaMemcpyHostToDevice));
            for(unsigned rep=0;rep<=(fine?12:5);++rep) {
                unsigned offset=count/(fine?14:7)*rep;
                unsigned expected=order[(offset+count-1)%count];
                if(interleave) printf("{\"pattern\":\"%s\",\"k\":%u,\"page_bytes\":4096,\"cycle_page_crossings\":%u,\"reuse_matches\":%u,",k?"interleave":"random",k,transitions,reuse_matches);
                else if(paired || sweep) printf("{\"pattern\":\"%s\",\"page_bytes\":%u,\"cycle_page_crossings\":%u,",sweep?labels[mode]:(local?"page-local":"random"),region_bytes[mode],transitions);
                else putchar('{');
                printf("\"mib\":%u,\"rep\":%u,\"loads\":%u,\"before\":",mib,rep,count-1);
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
        }
        ++size_index;
        GPU(cudaFree(allocation));
    }
    GPU(cudaFree(result)); GPU(cudaEventDestroy(start)); GPU(cudaEventDestroy(end)); nvmlShutdown();
}
