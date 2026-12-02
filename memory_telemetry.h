#pragma once
#include <atomic>
#include <thread>
#include <string>

inline long long mono_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void reading(FILE *f,const char *name,nvmlReturn_t rc,unsigned long long v) {
    fprintf(f,"\"%s\":{\"status\":%d,\"value\":",name,(int)rc);
    if(rc==NVML_SUCCESS) fprintf(f,"%llu}",v); else fputs("null}",f);
}

inline void sensor_read(FILE *f,nvmlDevice_t dev) {
    long long start=mono_us();
    unsigned gpu=0,mem=0,sm=0;
    nvmlFieldValue_t hbm{};
    hbm.fieldId=NVML_FI_DEV_MEMORY_TEMP;
    auto r=nvmlDeviceGetFieldValues(dev,1,&hbm);
    if(r==NVML_SUCCESS) r=hbm.nvmlReturn;
    auto g=nvmlDeviceGetTemperature(dev,NVML_TEMPERATURE_GPU,&gpu);
    auto m=nvmlDeviceGetClockInfo(dev,NVML_CLOCK_MEM,&mem);
    auto s=nvmlDeviceGetClockInfo(dev,NVML_CLOCK_SM,&sm);
    fprintf(f,"{\"read_start_us\":%lld,\"read_end_us\":%lld,\"hbm_driver_timestamp_us\":%lld,",start,mono_us(),hbm.timestamp);
    reading(f,"gpu_c",g,gpu); fputc(',',f); reading(f,"hbm_c",r,hbm.value.uiVal);
    fputc(',',f); reading(f,"mem_mhz",m,mem); fputc(',',f); reading(f,"sm_mhz",s,sm); fputc('}',f);
}

struct MemoryTelemetry {
    nvmlDevice_t dev;
    std::string directory;
    FILE *samples=nullptr;
    std::atomic<bool> done{false};
    std::thread sampler;

    FILE *open_file(const std::string &name) {
        FILE *f=fopen((directory+"/"+name).c_str(),"wx");
        if(!f){perror(name.c_str());exit(1);}
        return f;
    }

    MemoryTelemetry(nvmlDevice_t device,const char *path,const cudaDeviceProp &p):dev(device),directory(path?path:"") {
        if(directory.empty()) return;
        auto f=open_file("memory-config.json");
        nvmlMemory_v2_t memory{};
        memory.version=nvmlMemory_v2;
        auto mr=nvmlDeviceGetMemoryInfo_v2(dev,&memory);
        unsigned bits=0,mhz=0;
        auto br=nvmlDeviceGetMemoryBusWidth(dev,&bits);
        auto cr=nvmlDeviceGetMaxClockInfo(dev,NVML_CLOCK_MEM,&mhz);
        fprintf(f,"{\"model\":\"%s\",\"cuda_global_bytes\":%llu,\"l2_bytes\":%d,",p.name,(unsigned long long)p.totalGlobalMem,p.l2CacheSize);
        reading(f,"nvml_total_bytes",mr,memory.total);fputc(',',f);reading(f,"reserved_bytes",mr,memory.reserved);
        fputc(',',f);reading(f,"bus_bits",br,bits);fputc(',',f);reading(f,"max_mem_mhz",cr,mhz);fputs("}\n",f);fclose(f);
        samples=open_file("sensors.ndjson");
        sampler=std::thread([this]{
            while(!done.load()){
                sensor_read(samples,dev);fputc('\n',samples);
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        });
    }

    void health(int sweep,const char *when) {
        if(directory.empty()) return;
        FILE *f=open_file("health-"+std::to_string(sweep)+"-"+when+".json");
        fprintf(f,"{\"mono_us\":%lld,",mono_us());
        nvmlEnableState_t current{},pending{};
        auto rc=nvmlDeviceGetEccMode(dev,&current,&pending);
        reading(f,"ecc_enabled",rc,current);fputc(',',f);reading(f,"ecc_pending",rc,pending);
        for(int aggregate=0;aggregate<2;aggregate++) for(int ue=0;ue<2;ue++){
            unsigned long long count=0;
            auto st=nvmlDeviceGetMemoryErrorCounter(dev,(nvmlMemoryErrorType_t)ue,
                (nvmlEccCounterType_t)aggregate,NVML_MEMORY_LOCATION_DEVICE_MEMORY,&count);
            std::string name=std::string(aggregate?"aggregate_":"volatile_")+(ue?"uncorrected":"corrected");
            fputc(',',f);reading(f,name.c_str(),st,count);
        }
        unsigned ce=0,ue=0;nvmlEnableState_t pend{},fail{};
        rc=nvmlDeviceGetRemappedRows(dev,&ce,&ue,&pend,&fail);
        fputc(',',f);reading(f,"remapped_correctable",rc,ce);fputc(',',f);reading(f,"remapped_uncorrectable",rc,ue);
        fputc(',',f);reading(f,"remap_pending",rc,pend);fputc(',',f);reading(f,"remap_failure",rc,fail);
        nvmlRowRemapperHistogramValues_t hist{};
        rc=nvmlDeviceGetRowRemapperHistogram(dev,&hist);
        fputc(',',f);reading(f,"banks_max",rc,hist.max);fputc(',',f);reading(f,"banks_high",rc,hist.high);
        fputc(',',f);reading(f,"banks_partial",rc,hist.partial);fputc(',',f);reading(f,"banks_low",rc,hist.low);
        fputc(',',f);reading(f,"banks_none",rc,hist.none);fputs("}\n",f);fclose(f);
    }
    ~MemoryTelemetry(){
        if(samples){done=true;sampler.join();fclose(samples);}
    }
};
