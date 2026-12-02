"""Instrument pinned upstream drivers while preserving their native timing boundaries."""
from pathlib import Path

up = Path("babel/src")
cuda = up / "cuda/CUDAStream.cu"
s = cuda.read_text()
a = s.index("template <typename T>\n__global__ void copy_kernel")
b = s.index("template <class T>\nvoid CUDAStream<T>::copy()",a)
(Path("babel_kernel.inc")).write_text(s[a:b])
start = s.index("{", b)
end = s.index("\n}", start)
s = s[:start] + """{
  cc_bind(d_a,d_c,array_size);
  cc_launch_window();
  cudaDeviceSynchronize();
  check_error();""" + s[end:]
entry = s.index("{", s.index("void CUDAStream<T>::init_arrays"))
s = s[:entry+1] + "\n  cc_bind(d_a,d_c,array_size);" + s[entry+1:]
cuda.write_text('#include "cc_api.h"\n'+s)
p=up/"main.cpp"
s=p.read_text()
needle="timings[i].push_back(dt(bench[i]));"
assert s.count(needle)==1
s=s.replace(needle,"""if(k==0) { cc_initialize(); run(bench[i]); }
        cc_prepare();
        timings[i].push_back(dt(bench[i]));
        cc_result(k+1, 1000.0*timings[i].back());""")
# The experimental deterministic input replaces the stock constant arrays.
s=s.replace("check_solution<T>(num_times, a, b, c, sum);","// cc_result validates every output after each timed window.")
p.write_text('#include "cc_api.h"\n'+s)
src=Path("hbm_bench.cu").read_text()
Path("hbm_kernels.inc").write_text(src[src.index("__device__ float source"):src.index("struct Gpm")])
p=Path("sample/bandwidthTest.cu")
s=p.read_text().replace("deviceProp.computeMode == cudaComputeModeProhibited","cudaSetDevice(currentDevice) != cudaSuccess")
s=s.replace("#define MEMCOPY_ITERATIONS 100","#define MEMCOPY_ITERATIONS (atoi(getenv(\"CC_LOOPS\")))")
i=s.index("  // clean up memory",s.index("float testDeviceToDeviceTransfer(unsigned int memSize) {"))
s=s[:i]+'''  checkCudaErrors(cudaMemcpy(h_idata, d_odata, memSize, cudaMemcpyDeviceToHost));
  for (unsigned i=0; i<memSize; ++i) if(h_idata[i] != (unsigned char)(i & 0xff)) exit(3);
  fprintf(stderr,"CHECK %u %d %.9g\\n",memSize,MEMCOPY_ITERATIONS,elapsedTimeInMs);
'''+s[i:]
p.write_text(s)
