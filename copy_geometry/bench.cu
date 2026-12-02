#define main original_hbm_main
#include "../hbm_bench.cu"
#undef main
#include <cstring>
#include <memory>

template<class T>
__global__ void width_copy(const T *__restrict__ src,T *__restrict__ dst,size_t n) {
    for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(blockDim.x)*gridDim.x)
        dst[i]=src[i];
}

int main(int argc,char **argv) {
    bool crossed=argc==2 && !strcmp(argv[1],"--cross-blocks");
    bool profile=argc==3 && !strcmp(argv[1],"--profile-cell");
    int selected=profile?atoi(argv[2]):-1;
    if(profile && (selected<0 || selected>7)) return 2;
    crossed=crossed||profile;
    if(argc!=1 && !crossed) return 2;
    int cells=crossed?8:4;
    std::unique_ptr<Gpm> monitor;
    if(profile && getenv("HBM_PROFILE_GPM")) monitor=std::make_unique<Gpm>();
    int count; CUDA(cudaGetDeviceCount(&count));
    cudaDeviceProp prop{}; CUDA(cudaGetDeviceProperties(&prop,0));
    if(count!=1 || std::string(prop.name)!="NVIDIA H200") return 2;
    constexpr size_t bytes=1ULL<<30, n=bytes/sizeof(float);
    float *src,*aux,*dst;
    unsigned *bad;
    CUDA(cudaMalloc(&src,bytes)); CUDA(cudaMalloc(&aux,bytes)); CUDA(cudaMalloc(&dst,bytes));
    CUDA(cudaMalloc(&bad,sizeof(unsigned)));
    const int small=4*prop.multiProcessorCount;
    initialize<<<small,256>>>(src,aux,n);
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaFree(aux));
    cudaEvent_t start,end;
    CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&end));
    if(crossed && small!=528) return 2;
    printf("{\"cells\":%d,\"model\":\"%s\",\"sm_count\":%d,\"array_bytes\":%zu}\n",cells,prop.name,prop.multiProcessorCount,bytes);
    for(int copies : {1,32,100}) {
        if(profile && copies!=32) continue;
        for(int rep=0;rep<=(profile && !monitor?1:8);rep++) {
            for(int slot=0;slot<cells;slot++) {
                int cell=(slot+rep)%cells;
                if(profile && cell!=selected) continue;
                int threads=(cell/2)%2?1024:256;
                int blocks=cell>=cells/2?int(n/1024):small;
                bool wide=cell%2;
                CUDA(cudaMemset(dst,0xff,bytes)); CUDA(cudaDeviceSynchronize());
                bool sampled=monitor && monitor->take(0);
                CUDA(cudaEventRecord(start));
                int windows=monitor && getenv("HBM_PROFILE_EXTENDED")?16:1;
                for(int copy=0;copy<copies*windows;copy++){
                    if(wide) width_copy<float4><<<blocks,threads>>>((float4*)src,(float4*)dst,n/4);
                    else width_copy<float><<<blocks,threads>>>(src,dst,n);
                }
                CUDA(cudaEventRecord(end)); CUDA(cudaEventSynchronize(end));
                float ms; CUDA(cudaEventElapsedTime(&ms,start,end));
                if(sampled && monitor->take(1)) {
                    double dram=monitor->bandwidth(), occ=monitor->bandwidth(NVML_GPM_METRIC_SM_OCCUPANCY);
                    if(std::isfinite(dram) && std::isfinite(occ))
                        fprintf(stderr,"%d,%d,%.9g,%.9g\n",cell,rep,occ,dram);
                }
                CUDA(cudaMemset(bad,0,sizeof(unsigned)));
                validate<<<small,256>>>(dst,n,false,bad);
                unsigned mismatch; CUDA(cudaMemcpy(&mismatch,bad,sizeof(unsigned),cudaMemcpyDeviceToHost));
                if(mismatch) return 3;
                printf("{\"copies\":%d,\"repeat\":%d,\"slot\":%d,\"width\":%d,\"blocks\":%d,\"threads\":%d,\"event_ms\":%.9g,\"correct\":true}\n",
                       copies*windows,rep,slot,wide?16:4,blocks,threads,ms);
            }
        }
    }
    CUDA(cudaEventDestroy(start)); CUDA(cudaEventDestroy(end));
    CUDA(cudaFree(src)); CUDA(cudaFree(dst)); CUDA(cudaFree(bad));
    return 0;
}
