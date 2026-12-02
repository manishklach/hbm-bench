#include <cuda_runtime.h>
#include <nvml.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#define CUDA(call) do { cudaError_t rc=(call); if(rc!=cudaSuccess){ \
    fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(rc)); exit(1); } } while(0)

__device__ float source(size_t index, unsigned seed) {
    unsigned x = unsigned(index) ^ seed;
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    return float(x & 0xffff);
}

__global__ void initialize(float *a, float *b, size_t n) {
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=gridDim.x*blockDim.x) {
        a[i]=source(i,20261202);
        b[i]=source(i,451);
    }
}

template<bool triad>
__global__ void stream(const float4 *__restrict__ a, const float4 *__restrict__ b,
                       float4 *__restrict__ out, size_t n) {
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=gridDim.x*blockDim.x) {
        float4 v=a[i];
        if(triad) {
            float4 w=b[i];
            v=make_float4(v.x+3*w.x,v.y+3*w.y,v.z+3*w.z,v.w+3*w.w);
        }
        out[i]=v;
    }
}

__global__ void validate(const float *out,size_t n,bool triad,unsigned *bad) {
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=gridDim.x*blockDim.x) {
        float expected=source(i,20261202);
        if(triad) expected+=3*source(i,451);
        if(out[i]!=expected) atomicExch(bad,1);
    }
}

struct Gpm {
    nvmlDevice_t dev{};
    nvmlGpmSample_t sample[2]{};
    bool enabled=false, restore=false;
    Gpm() {
        unsigned int state=0;
        if(nvmlInit_v2() || nvmlDeviceGetHandleByIndex_v2(0,&dev) ||
           nvmlGpmQueryIfStreamingEnabled(dev,&state)) return;
        if(!state) {
            if(nvmlGpmSetStreamingEnabled(dev,1)) return;
            restore=true;
        }
        enabled=!nvmlGpmSampleAlloc(&sample[0]) && !nvmlGpmSampleAlloc(&sample[1]);
    }
    bool take(int i) {return enabled && nvmlGpmSampleGet(dev,sample[i])==NVML_SUCCESS;}
    double bandwidth(unsigned metric=NVML_GPM_METRIC_DRAM_BW_UTIL) {
        nvmlGpmMetricsGet_t req{};
        req.version=NVML_GPM_METRICS_GET_VERSION;
        req.numMetrics=1;
        req.sample1=sample[0]; req.sample2=sample[1];
        req.metrics[0].metricId=metric;
        if(nvmlGpmMetricsGet(&req) || req.metrics[0].nvmlReturn) return NAN;
        return req.metrics[0].value;
    }
    ~Gpm(){
        for(auto s:sample) if(s) nvmlGpmSampleFree(s);
        if(restore) nvmlGpmSetStreamingEnabled(dev,0);
        nvmlShutdown();
    }
};

#include "memory_telemetry.h"

int main() {
    int count; CUDA(cudaGetDeviceCount(&count)); if(count!=1) return 2;
    cudaDeviceProp p{}; CUDA(cudaGetDeviceProperties(&p,0));
    int grid=4*p.multiProcessorCount;
    printf("{\"kind\":\"device\",\"model\":\"%s\",\"sm_count\":%d,\"l2_bytes\":%d}\n",
           p.name,p.multiProcessorCount,p.l2CacheSize);
    Gpm gpm;
    MemoryTelemetry telemetry(gpm.dev,getenv("HBM_TELEMETRY_DIR"),p);
    cudaEvent_t start,end; CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&end));
    unsigned *bad; CUDA(cudaMalloc(&bad,sizeof(unsigned)));
    for(int sweep=1;sweep<=2;sweep++) {
      telemetry.health(sweep,"before");
      for(int mib=8;mib<=4096;mib*=2) {
        size_t bytes=size_t(mib)<<20;
        if(3*bytes>p.totalGlobalMem*0.8) {fprintf(stderr,"insufficient device memory\n");return 2;}
        float4 *a,*b,*out;
        CUDA(cudaMalloc(&a,bytes)); CUDA(cudaMalloc(&b,bytes)); CUDA(cudaMalloc(&out,bytes));
        initialize<<<grid,256>>>((float*)a,(float*)b,bytes/4);
        for(int triad=0;triad<=1;triad++) {
            auto launch=[&](){
                if(triad) stream<true><<<grid,256>>>(a,b,out,bytes/16);
                else stream<false><<<grid,256>>>(a,b,out,bytes/16);
            };
            for(int loops=32;loops<=((sweep==1 && mib==1024)?2048:32);loops*=8) {
                launch();
                for(int rep=1;rep<=8;rep++) {
                    CUDA(cudaMemset(out,0xff,bytes)); CUDA(cudaDeviceSynchronize());
                    FILE *detail=telemetry.samples?stdout:nullptr;
                    if(detail) {
                        printf("{\"kind\":\"repeat\",\"before\":");
                        sensor_read(detail,gpm.dev);
                    }
                    bool ready=gpm.take(0);
                    auto t0=std::chrono::steady_clock::now();
                    CUDA(cudaEventRecord(start));
                    for(int j=0;j<loops;j++) launch();
                    CUDA(cudaEventRecord(end)); CUDA(cudaEventSynchronize(end));
                    double wall=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
                    auto t1=std::chrono::steady_clock::now();
                    double bw=ready && gpm.take(1)?gpm.bandwidth():NAN;
                    if(detail) {
                        printf(",\"start_us\":%lld,\"end_us\":%lld,\"after\":",
                            (long long)std::chrono::duration_cast<std::chrono::microseconds>(t0.time_since_epoch()).count(),
                            (long long)std::chrono::duration_cast<std::chrono::microseconds>(t1.time_since_epoch()).count());
                        sensor_read(detail,gpm.dev);
                        fputc(',',detail);
                    } else fputs("{\"kind\":\"repeat\",",stdout);
                    float ms; CUDA(cudaEventElapsedTime(&ms,start,end));
                    CUDA(cudaMemset(bad,0,sizeof(unsigned)));
                    validate<<<grid,256>>>((float*)out,bytes/4,triad,bad);
                    unsigned mismatch; CUDA(cudaMemcpy(&mismatch,bad,sizeof(unsigned),cudaMemcpyDeviceToHost));
                    char value[48]="null"; if(std::isfinite(bw) && bw>=0 && bw<=100) snprintf(value,sizeof(value),"%.8f",bw);
                    printf("\"sweep\":%d,\"pattern\":\"%s\",\"array_mib\":%d,\"launches\":%d,\"repeat\":%d,\"event_ms\":%.9g,\"wall_ms\":%.9g,\"gpm_dram_pct\":%s,\"correct\":%s}\n",
                           sweep,triad?"TRIAD":"COPY",mib,loops,rep,ms,wall,value,mismatch?"false":"true");
                    fflush(stdout); if(mismatch) return 3;
                }
            }
        }
        CUDA(cudaFree(a)); CUDA(cudaFree(b)); CUDA(cudaFree(out));
    }
      telemetry.health(sweep,"after");
    }
    CUDA(cudaFree(bad)); CUDA(cudaEventDestroy(start)); CUDA(cudaEventDestroy(end));
}
