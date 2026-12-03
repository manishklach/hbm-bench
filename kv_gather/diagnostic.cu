#define main frozen_entry
#include "bench.cu"
#undef main
#include <nvml.h>
#include "../memory_telemetry.h"

struct Timer {
    nvmlDevice_t gpu;
    cudaEvent_t start,end;
    Timer() {
        if (nvmlInit_v2() || nvmlDeviceGetHandleByIndex_v2(0,&gpu))
            throw std::runtime_error("NVML init");
        check(cudaEventCreate(&start)); check(cudaEventCreate(&end));
    }
    void snapshot() {
        unsigned mw=0;
        auto rc=nvmlDeviceGetPowerUsage(gpu,&mw);
        printf("{");
        reading(stdout,"power_mw",rc,mw);
        printf(",\"sensors\":"); sensor_read(stdout,gpu); printf("}");
    }
    template<class Launch>
    float window(int n,Launch launch) {
        check(cudaDeviceSynchronize());
        printf("\"before\":"); snapshot();
        check(cudaEventRecord(start));
        for(int i=0;i<n;++i) launch();
        check(cudaGetLastError()); check(cudaEventRecord(end)); check(cudaEventSynchronize(end));
        printf(",\"after\":"); snapshot();
        float ms; check(cudaEventElapsedTime(&ms,start,end)); return ms;
    }
    ~Timer() { cudaEventDestroy(start); cudaEventDestroy(end); nvmlShutdown(); }
};

static void copy_control(Timer &timer,const char *phase) {
    constexpr size_t words=(256u<<20)/sizeof(u32);
    std::vector<u32> input(words),out(words);
    for(size_t i=0;i<words;++i) input[i]=mix(u32(i));
    Device<u32> src,dst; src.upload(input); dst.upload(out);
    for(int rep=0;rep<=4;++rep) for(int n : {1,32}) {
        check(cudaMemset(dst.ptr,0xff,words*sizeof(u32)));
        printf("{\"op\":\"copy\",\"phase\":\"%s\",\"rep\":%d,\"n\":%d,",phase,rep,n);
        float ms=timer.window(n,[&]{check(cudaMemcpyAsync(dst.ptr,src.ptr,words*sizeof(u32),cudaMemcpyDeviceToDevice));});
        check(cudaMemcpy(out.data(),dst.ptr,words*sizeof(u32),cudaMemcpyDeviceToHost));
        if(out!=input) throw std::runtime_error("COPY mismatch");
        printf(",\"bytes_one_way\":%zu,\"ms\":%.9g,\"correct\":true}\n",words*sizeof(u32),ms);
    }
}

static void paired(Timer &timer,u32 batch,u32 block,bool scatter) {
    constexpr u32 ctx=8192, window=512;
    u32 rows=batch*ctx, slots=batch*window;
    std::vector<u32> table(rows/block),req(slots);
    for(u32 i=0;i<table.size();++i) table[i]=i;
    if(scatter) {
        u32 state=0x51a7u;
        for(u32 i=u32(table.size());i>1;--i) {
            state=1664525u*state+1013904223u;
            std::swap(table[i-1],table[(uint64_t(state)*i)>>32]);
        }
    }
    for(u32 i=0;i<slots;++i) req[i]=(i/window)*ctx+mix(i/window+13)%(ctx-window+1)+i%window;
    std::vector<u16> fp(size_t(rows)*width),scales(2*rows);
    std::vector<u8> packed(fp.size()/2);
    for(u32 row=0;row<rows;++row) {
        u32 phys=table[row/block]*block+row%block;
        for(int h=0;h<2;++h) {
            float f=scale(row,h); scales[2*phys+h]=bits(f);
            for(int j=h*128;j<(h+1)*128;j+=2) {
                size_t pos=size_t(phys)*width+j;
                int a=code(row,j),b=code(row,j+1);
                fp[pos]=bits(a*f); fp[pos+1]=bits(b*f);
                packed[pos/2]=u8((a&15)|((b&15)<<4));
            }
        }
    }
    std::vector<u16> out(size_t(slots)*width),oracle(out.size());
    for(size_t i=0;i<out.size();++i) {
        u32 row=req[i/width]; int j=i%width;
        oracle[i]=bits(code(row,j)*scale(row,j/128));
    }
    Device<u32> requests,map; Device<u16> full,meta,dst; Device<u8> codes;
    requests.upload(req); map.upload(table); full.upload(fp); meta.upload(scales);
    dst.upload(out); codes.upload(packed);
    View v{requests.ptr,map.ptr,full.ptr,meta.ptr,codes.ptr,dst.ptr};
    for(int rep=0;rep<=8;++rep) for(int w=0;w<2;++w) {
        int n=((rep/2+w)%2)?256:1;
        for(int pos=0;pos<2;++pos) {
            bool quant=(rep+pos)%2;
            check(cudaMemset(dst.ptr,0xff,out.size()*sizeof(u16)));
            printf("{\"op\":\"gather\",\"batch\":%u,\"block\":%u,\"scatter\":%d,\"rep\":%d,\"n\":%d,\"pos\":%d,\"format\":\"%s\",",
                   batch,block,int(scatter),rep,n,pos,quant?"int4":"fp16");
            float ms=timer.window(n,[&]{
                if(quant) gather<true><<<slots,128>>>(v,block);
                else gather<false><<<slots,128>>>(v,block);
            });
            check(cudaMemcpy(out.data(),dst.ptr,out.size()*sizeof(u16),cudaMemcpyDeviceToHost));
            if(out!=oracle) throw std::runtime_error("gather mismatch");
            printf(",\"ms\":%.9g,\"correct\":true}\n",ms);
        }
    }
}
int main() {
    try {
        Timer timer;
        copy_control(timer,"before");
        for(u32 batch : {32u,128u}) for(u32 block : {8u,4096u}) for(bool scatter : {false,true})
            paired(timer,batch,block,scatter);
        copy_control(timer,"after");
    } catch(const std::exception &e) {fprintf(stderr,"%s\n",e.what()); return 1;}
    return 0;
}
