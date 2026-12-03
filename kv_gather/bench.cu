#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using u32 = uint32_t;
using u16 = uint16_t;
using u8 = uint8_t;
constexpr int width = 256;

static u32 mix(u32 x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

static int code(u32 row, int element) {
    return int(mix(row * width + element) & 15) - 8;
}

static float scale(u32 row, int head) {
    return float(1u << (mix(row * 2 + head) % 4)) / 8;
}

static u16 bits(float x) {
    return __half_as_ushort(__float2half_rn(x));
}

struct View {
    const u32 *requests, *table;
    const u16 *fp, *scales;
    const u8 *packed;
    u16 *output;
};

template<bool quantized>
__host__ __device__ void gather_pair(View v, u32 slot, u32 block, unsigned lane) {
    u32 logical = v.requests[slot];
    u32 physical = v.table[logical / block] * block + logical % block;
    size_t src = size_t(physical) * width + 2 * lane;
    size_t dst = size_t(slot) * width + 2 * lane;
    if constexpr (quantized) {
        unsigned byte = v.packed[src / 2];
        float factor = __half2float(__ushort_as_half(v.scales[2 * physical + lane / 64]));
        for (int i = 0; i < 2; ++i) {
            int nibble = (byte >> (4*i)) & 15;
            int signed_code = nibble >= 8 ? nibble - 16 : nibble;
            v.output[dst+i] = __half_as_ushort(__float2half_rn(signed_code * factor));
        }
    } else {
        v.output[dst] = v.fp[src];
        v.output[dst+1] = v.fp[src+1];
    }
}

template<bool quantized>
__global__ void gather(View v, u32 block) {
    gather_pair<quantized>(v, blockIdx.x, block, threadIdx.x);
}

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

template<class T>
struct Device {
    T *ptr = nullptr;
    void upload(const std::vector<T>& a) {
        if (a.empty()) return;
        check(cudaMalloc(&ptr, a.size()*sizeof(T)));
        check(cudaMemcpy(ptr, a.data(), a.size()*sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Device() { if (ptr) cudaFree(ptr); }
};

template<bool quantized>
void cell(unsigned batch, unsigned context, unsigned window, unsigned block,
          bool scattered, bool local) {
    u32 rows = batch * context, slots = batch * window;
    std::vector<u32> table(rows / block), requests(slots);
    for (u32 i=0; i<table.size(); ++i) table[i]=i;
    if (scattered) {
        u32 state=0x51a7u;
        for (u32 i=u32(table.size()); i>1; --i) {
            state=1664525u*state+1013904223u;
            std::swap(table[i-1], table[(uint64_t(state)*i)>>32]);
        }
        if (std::is_sorted(table.begin(),table.end())) throw std::runtime_error("identity scatter");
    }
    for (u32 i=0; i<slots; ++i) {
        unsigned seq=i/window;
        requests[i]=seq*context + mix(seq+13)%(context-window+1) + i%window;
    }
    std::vector<u16> fp(quantized ? 0 : size_t(rows)*width);
    std::vector<u16> scales(quantized ? 2*rows : 0);
    std::vector<u8> packed(quantized ? size_t(rows)*width/2 : 0);
    for (u32 row=0; row<rows; ++row) {
        u32 phys=table[row/block]*block+row%block;
        for (int h=0; h<2; ++h) {
            float factor=scale(row,h);
            if constexpr (quantized) scales[2*phys+h]=bits(factor);
            for (int j=h*128;j<(h+1)*128;j+=2) {
                size_t pos=size_t(phys)*width+j;
                int a=code(row,j), b=code(row,j+1);
                if constexpr (quantized) packed[pos/2]=u8((a&15)|((b&15)<<4));
                else { fp[pos]=bits(a*factor); fp[pos+1]=bits(b*factor); }
            }
        }
    }
    std::vector<u16> out(size_t(slots)*width), oracle(out.size());
    for (size_t i=0;i<oracle.size();++i) {
        u32 row=requests[i/width];
        int j=int(i%width);
        oracle[i]=bits(code(row,j)*scale(row,j/128));
    }
    Device<u32> req,map;
    Device<u16> full,metadata,dest;
    Device<u8> codes;
    View view{requests.data(),table.data(),fp.data(),scales.data(),packed.data(),out.data()};
    cudaEvent_t start{},end{};
    if (!local) {
        req.upload(requests); map.upload(table); full.upload(fp); metadata.upload(scales);
        codes.upload(packed); dest.upload(out);
        view={req.ptr,map.ptr,full.ptr,metadata.ptr,codes.ptr,dest.ptr};
        check(cudaEventCreate(&start)); check(cudaEventCreate(&end));
    }
    for (int rep=0;rep<=(local?0:8);++rep) {
        float ms=0;
        if (local) {
            std::fill(out.begin(),out.end(),0xffff);
            for (u32 s=0;s<slots;++s)
                for (unsigned lane=0;lane<128;++lane) gather_pair<quantized>(view,s,block,lane);
        } else {
            check(cudaMemset(dest.ptr,0xff,out.size()*sizeof(u16)));
            check(cudaEventRecord(start));
            gather<quantized><<<slots,128>>>(view,block);
            check(cudaGetLastError()); check(cudaEventRecord(end)); check(cudaEventSynchronize(end));
            check(cudaEventElapsedTime(&ms,start,end));
            check(cudaMemcpy(out.data(),dest.ptr,out.size()*sizeof(u16),cudaMemcpyDeviceToHost));
        }
        if (out!=oracle) throw std::runtime_error("output differs from logical CPU reference");
        if (!local) std::printf("{\"batch\":%u,\"block\":%u,\"format\":\"%s\",\"layout\":\"%s\",\"rep\":%d,\"ms\":%.9g,\"tokens\":%u,\"correct\":true}\n",
            batch,block,quantized?"int4":"fp16",scattered?"scattered":"contiguous",rep,ms,slots);
    }
    if (!local) { check(cudaEventDestroy(start)); check(cudaEventDestroy(end)); }
}

int main(int argc,char **argv) {
    bool local=argc==2 && !std::strcmp(argv[1],"--self-test");
    if (!local && !(argc==2 && !std::strcmp(argv[1],"--benchmark"))) return 2;
    try {
        for (unsigned batch : {32u,128u})
            for (unsigned block : {8u,4096u})
                for (bool scatter : {false,true}) {
                    unsigned b=local?batch/8:batch, ctx=local?128:8192, w=local?65:512;
                    unsigned page=local && block==4096?64:block;
                    cell<false>(b,ctx,w,page,scatter,local);
                    cell<true>(b,ctx,w,page,scatter,local);
                }
        if(local) std::puts("CPU self-test passed for packed dequantization, FP16, both layouts and block sizes");
    } catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
