# H200 suite validation

One NVIDIA H200 in Runpod US-NC-1 ran all ten CUDA workloads at 4, 64 and 256 MiB per array with five measured repeats plus one checked warm-up per cell. The native sm_90 Release build used source c5004b7. All 180 samples passed the engine's correctness checks. The JSON was replayed on the pod and again after download, with its SHA-256 and reported engine digest matched against the acquisition hashes.

Replay from the repository root:

~~~sh
python hbm.py verify results/suite-h200/report.json
~~~

[Raw JSON](report.json) | [Acquisition hashes](hashes.txt) | [Device and driver](device.csv) | [Compiler](compiler.txt) | [Workload definitions](../../docs/suite.md)

Median rates are decimal GB/s except chase, which reports ns/load. Kernel copy counts reads plus writes; transfer tests count payload once. The single-thread chain advances its starting position across repeats. These results cover one allocation and the suite's integer workloads.

~~~text
NVIDIA H200  |  cuda  |  5 measured repeats
    MiB  workload       median          min          max  unit
      4  read         645.675      530.656      658.653  GB/s
      4  write        572.367      473.184      593.086  GB/s
      4  copy        1159.929     1028.016     1208.037  GB/s
      4  triad       1591.968     1310.720     1618.173  GB/s
      4  stride32     647.269      609.637      691.673  GB/s
      4  gather       954.408      786.432      970.904  GB/s
      4  chase        142.634      142.616      142.742  ns/load
      4  h2d           50.783       46.628       51.320  GB/s
      4  d2h           39.114       38.940       39.337  GB/s
      4  d2d          582.542      487.256      612.486  GB/s
     64  read        1211.526     1199.744     1218.566  GB/s
     64  write       3426.719     3393.450     3466.367  GB/s
     64  copy        1885.080     1878.327     1912.587  GB/s
     64  triad       2382.225     2366.989     2400.403  GB/s
     64  stride32     577.807      574.012      583.109  GB/s
     64  gather       713.479      710.979      715.101  GB/s
     64  chase        250.032      244.372      250.333  ns/load
     64  h2d           54.860       54.800       54.904  GB/s
     64  d2h           53.971       53.922       54.130  GB/s
     64  d2d         1837.995     1828.380     1846.084  GB/s
    256  read        1347.568     1319.794     1352.783  GB/s
    256  write       4072.140     4004.109     4096.000  GB/s
    256  copy        2060.830     2048.500     2062.096  GB/s
    256  triad       2585.087     2576.354     2589.076  GB/s
    256  stride32     450.045      449.442      450.577  GB/s
    256  gather       503.951      502.502      504.517  GB/s
    256  chase        331.251      329.399      331.345  ns/load
    256  h2d           55.212       55.073       55.312  GB/s
    256  d2h           54.969       54.959       55.003  GB/s
    256  d2d         2044.506     2037.554     2047.500  GB/s
~~~
