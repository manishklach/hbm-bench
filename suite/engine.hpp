#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define BOTH __host__ __device__
static void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        const char *message=cudaGetErrorString(rc);
        throw std::runtime_error("CUDA error " + std::to_string(int(rc)) + ": " +
                                 (message ? message : "runtime unavailable"));
    }
}
#else
#define BOTH
#endif

using Word = uint32_t;
enum Op { Read, Write, Copy, Triad, Stride, Gather, Chase };
constexpr const char* names[] = {"read","write","copy","triad","stride32","gather","chase"};
struct Buffers { const Word *a, *b, *index; Word *out; };

template<Op op>
BOTH void lane(Buffers v, Word n, Word id, Word lanes, Word steps, Word first) {
    if constexpr (op == Chase) {
        Word p = first;
        for (Word j=0; j<steps; ++j) p=v.index[p];
        v.out[0]=p;
    } else {
        [[maybe_unused]] Word sum=0;
        for (Word i=id; i<n; i+=lanes) {
            if constexpr (op == Read) sum+=v.a[i];
            if constexpr (op == Write) v.out[i]=i;
            if constexpr (op == Copy) v.out[i]=v.a[i];
            if constexpr (op == Triad) v.out[i]=v.a[i]+3u*v.b[i];
            if constexpr (op == Stride) v.out[i]=v.a[(i%(n/32))*32+i/(n/32)];
            if constexpr (op == Gather) v.out[i]=v.a[v.index[i]];
        }
        if constexpr (op == Read) v.out[id]=sum;
    }
}

#ifdef __CUDACC__
template<Op op>
__global__ void kernel(Buffers v, Word n, Word steps, Word first) {
    lane<op>(v,n,blockIdx.x*blockDim.x+threadIdx.x,gridDim.x*blockDim.x,steps,first);
}
struct DeviceBuffer {
    Word *p=nullptr;
    explicit DeviceBuffer(size_t n) { check(cudaMalloc(&p,n*sizeof(Word))); }
    ~DeviceBuffer() { cudaFree(p); }
    void upload(const std::vector<Word>& v) { check(cudaMemcpy(p,v.data(),v.size()*4,cudaMemcpyHostToDevice)); }
};
struct Events {
    cudaEvent_t start,end;
    Events() { check(cudaEventCreate(&start)); check(cudaEventCreate(&end)); }
    ~Events() { cudaEventDestroy(start); cudaEventDestroy(end); }
};
#endif

static uint32_t hash_word(uint32_t x) {
    x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; return x^(x>>16);
}

struct Trial {
    Word n,lanes,steps;
    std::vector<Word> a,b,order,index,out;
#ifdef __CUDACC__
    DeviceBuffer da,db,di,dout;
    Events events;
#endif
    Trial(Word count, Word workers) : n(count),lanes(workers),steps(std::min(n-1,262143u)),
      a(n),b(n),order(n),index(n),out(n)
#ifdef __CUDACC__
      ,da(n),db(n),di(n),dout(n)
#endif
    {
        std::iota(order.begin(),order.end(),0u);
        std::mt19937 rng(1729);
        // Specify the shuffle so the request layout also matches across standard libraries.
        for(Word i=n;i>1;--i) std::swap(order[i-1],order[(uint64_t(rng())*i)>>32]);
        for(Word i=0;i<n;++i) { a[i]=hash_word(i); b[i]=hash_word(i+31); }
#ifdef __CUDACC__
        da.upload(a); db.upload(b);
#endif
    }

    template<Op op> void run(int repeats) {
        Word results=n;
        std::vector<Word> expected;
        if constexpr (op==Chase) {
            results=1;
            for(Word i=0;i<n;++i) index[order[i]]=order[(i+1)%n];
            expected.resize(1);
        } else if constexpr (op==Read) {
            results=lanes;
            expected.assign(lanes,0);
            for(Word i=0;i<n;++i) expected[i%lanes]+=a[i];
        } else {
            if constexpr (op==Gather) index=order;
            expected.resize(n);
            for(Word i=0;i<n;++i) {
                if constexpr (op==Write) expected[i]=i;
                if constexpr (op==Copy) expected[i]=a[i];
                if constexpr (op==Triad) expected[i]=a[i]+3u*b[i];
                if constexpr (op==Stride) expected[i]=a[(i%(n/32))*32+i/(n/32)];
                if constexpr (op==Gather) expected[i]=a[order[i]];
            }
        }
#ifdef __CUDACC__
        if constexpr (op==Chase || op==Gather) di.upload(index);
        Buffers v{da.p,db.p,di.p,dout.p};
#else
        Buffers v{a.data(),b.data(),index.data(),out.data()};
#endif
        for(int rep=0;rep<=repeats;++rep) {
            Word first=0;
            if constexpr (op==Chase) {
                Word offset=Word(uint64_t(rep)*steps%n);
                first=order[offset];
                expected[0]=order[(offset+steps)%n];
            }
#ifdef __CUDACC__
            check(cudaMemset(dout.p,0xa5,results*4ull));
            check(cudaEventRecord(events.start));
            if constexpr (op==Chase) kernel<op><<<1,1>>>(v,n,steps,first);
            else kernel<op><<<lanes/256,256>>>(v,n,steps,first);
            check(cudaGetLastError()); check(cudaEventRecord(events.end)); check(cudaEventSynchronize(events.end));
            float ms; check(cudaEventElapsedTime(&ms,events.start,events.end));
            double ns=double(ms)*1e6;
            check(cudaMemcpy(out.data(),dout.p,results*4ull,cudaMemcpyDeviceToHost));
#else
            std::fill_n(out.begin(),results,0xa5a5a5a5u);
            auto start=std::chrono::steady_clock::now();
            lane<op>(v,n,0,1,steps,first);
            auto end=std::chrono::steady_clock::now();
            double ns=std::chrono::duration<double,std::nano>(end-start).count();
#endif
            if (!std::equal(expected.begin(),expected.end(),out.begin())) throw std::runtime_error("output mismatch");
            if(ns<=0) throw std::runtime_error("timer did not advance");
            std::cout<<"{\"op\":"<<std::quoted(names[op])<<",\"rep\":"<<rep<<",\"ns\":"<<std::setprecision(15)<<ns
                     <<",\"units\":"<<(op==Chase?steps:uint64_t(n)*4*(op==Triad||op==Gather?3:(op==Copy||op==Stride)?2:1))
                     <<",\"correct\":true}\n";
        }
    }
};

#ifdef __CUDACC__
struct Pinned {
    Word *p=nullptr;
    explicit Pinned(size_t bytes) { check(cudaMallocHost(&p,bytes)); }
    ~Pinned() { cudaFreeHost(p); }
};

static void transfer(const std::string& op, Word n, int repeats) {
    size_t bytes=size_t(n)*sizeof(Word);
    Pinned host(bytes);
    DeviceBuffer source(n), destination(n);
    std::vector<Word> expected(n), observed(n);
    for(Word i=0;i<n;++i) expected[i]=hash_word(i);
    source.upload(expected);
    std::copy(expected.begin(),expected.end(),host.p);
    Events events;
    for(int rep=0;rep<=repeats;++rep) {
        if(op=="d2h") std::fill_n(host.p,n,0xa5a5a5a5u);
        else check(cudaMemset(destination.p,0xa5,bytes));
        check(cudaEventRecord(events.start));
        if(op=="h2d") check(cudaMemcpyAsync(destination.p,host.p,bytes,cudaMemcpyHostToDevice));
        if(op=="d2h") check(cudaMemcpyAsync(host.p,source.p,bytes,cudaMemcpyDeviceToHost));
        if(op=="d2d") check(cudaMemcpyAsync(destination.p,source.p,bytes,cudaMemcpyDeviceToDevice));
        check(cudaEventRecord(events.end)); check(cudaEventSynchronize(events.end));
        float ms; check(cudaEventElapsedTime(&ms,events.start,events.end));
        if(op=="d2h") std::copy_n(host.p,n,observed.begin());
        else check(cudaMemcpy(observed.data(),destination.p,bytes,cudaMemcpyDeviceToHost));
        if(observed!=expected || !(ms>0)) throw std::runtime_error("transfer validation failed");
        std::cout<<"{\"op\":"<<std::quoted(op)<<",\"rep\":"<<rep<<",\"ns\":"
                 <<std::setprecision(15)<<double(ms)*1e6<<",\"units\":"<<bytes<<",\"correct\":true}\n";
    }
}
#endif

int main(int argc,char** argv) {
    try {
        if(argc!=5) throw std::runtime_error("use hbm.py for run, list and compare");
        int device=std::stoi(argv[1]), mib=std::stoi(argv[2]), repeats=std::stoi(argv[3]);
        std::string op=argv[4];
        if(mib<1||mib>1024||repeats<1||repeats>100||device<0) throw std::runtime_error("invalid arguments");
        Word workers=1;
#ifdef __CUDACC__
        check(cudaSetDevice(device));
        cudaDeviceProp p{}; check(cudaGetDeviceProperties(&p,device));
        workers=std::min(Word(mib)*262144u,256u*4*p.multiProcessorCount);
        std::cout<<"{\"device\":"<<std::quoted(p.name)<<",\"backend\":\"cuda\",\"sm\":"<<p.major*10+p.minor<<",\"l2_bytes\":"<<p.l2CacheSize<<",\"workers\":"<<workers<<"}\n";
        if(op=="h2d" || op=="d2h" || op=="d2d") {
            transfer(op,Word(mib)*262144u,repeats);
            return 0;
        }
#else
        if(device!=0) throw std::runtime_error("CPU backend supports device 0");
        std::cout<<"{\"device\":\"host CPU\",\"backend\":\"cpu\",\"workers\":1}\n";
#endif
        Trial trial(Word(mib)*262144u,workers);
        if(op=="read") trial.run<Read>(repeats);
        else if(op=="write") trial.run<Write>(repeats);
        else if(op=="copy") trial.run<Copy>(repeats);
        else if(op=="triad") trial.run<Triad>(repeats);
        else if(op=="stride32") trial.run<Stride>(repeats);
        else if(op=="gather") trial.run<Gather>(repeats);
        else if(op=="chase") trial.run<Chase>(repeats);
        else throw std::runtime_error("unknown workload");
    } catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
}
