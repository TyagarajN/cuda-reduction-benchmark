# CUDA Parallel Sum Reduction

![CUDA](https://img.shields.io/badge/CUDA-NVIDIA-76B900?logo=nvidia)
![C++](https://img.shields.io/badge/Language-C++-00599C?logo=cplusplus)
![GPU](https://img.shields.io/badge/GPU-RTX%203060-76B900)
![Architecture](https://img.shields.io/badge/Architecture-Ampere-blue)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

## Overview

An implementation of parallel sum reduction from scratch using CUDA C++,
with CPU vs GPU performance benchmarking, hardware-level profiling,
and incremental kernel optimization.

The objective of this project is to understand GPU execution,
memory hierarchy, thread synchronization, warp utilization,
and performance bottlenecks through practical implementation.

The initial shared-memory reduction kernel achieves a **12.16x speedup**
over sequential CPU reduction for 10 million FP32 elements,
with an effective memory bandwidth of **103.66 GB/s**.

---

## 1. Hardware and Environment

| Component | Specification |
|-----------|---------------|
| GPU | NVIDIA GeForce RTX 3060 |
| VRAM | 12 GB GDDR6 |
| Architecture | Ampere |
| Compute Capability | 8.6 |
| Streaming Multiprocessors | 28 |
| Warp Size | 32 |
| Operating System | Ubuntu Linux |
| Programming Language | CUDA C++ |
| Profiler | NVIDIA Nsight Compute |
| Compiler Optimization | -O3 |

---

## 2. Problem Statement

Given an array of N floating-point elements, compute the sum of
all elements.

$$
S = \sum_{i=0}^{N-1} x_i
$$

A sequential CPU implementation processes elements one at a time,
creating a dependency between consecutive additions.

A GPU implementation distributes the computation across multiple
threads and combines intermediate results using parallel reduction.

### Sequential CPU Reduction

```cpp
float cpu_reduce(const float* input, int n)
{
    float sum = 0.0f;

    for (int i = 0; i < n; i++)
        sum += input[i];

    return sum;
}
```

### Parallel GPU Reduction

```text
Input:     1    2    3    4    5    6    7    8
           |    |    |    |    |    |    |    |
Stage 1:   6    8   10   12
           |    |    |    |
Stage 2:  16   20
           |    |
Stage 3:  36
```

| Property | Sequential CPU | Parallel Reduction |
|----------|----------------|--------------------|
| Total computational work | O(N) | O(N) |
| Dependency depth | O(N) | O(log N) |
| Execution | Sequential | Parallel |
| Synchronization | Not required | Required |
| Shared memory | Not used | Used |

The GPU implementation reduces the theoretical dependency depth
without changing the overall computational complexity.

---

## 3. CUDA Kernel Implementation

### V1: Shared Memory Tree Reduction

```cpp
__global__ void reduce_v1(
    const float* input,
    float* output,
    int n
)
{
    extern __shared__ float sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + tid;

    sdata[tid] = (i < n) ? input[i] : 0.0f;

    __syncthreads();

    for (unsigned int stride = blockDim.x / 2;
         stride > 0;
         stride >>= 1)
    {
        if (tid < stride)
            sdata[tid] += sdata[tid + stride];

        __syncthreads();
    }

    if (tid == 0)
        output[blockIdx.x] = sdata[0];
}
```

### Implementation Characteristics

- Coalesced global memory loads.
- Dynamic shared memory allocation.
- Sequential addressing.
- Tree-based parallel reduction.
- Block-level synchronization using `__syncthreads()`.
- Boundary handling for non-divisible input sizes.
- Multi-pass reduction.
- Ping-pong buffers for intermediate results.

### Thread Configuration

| Parameter | Value |
|-----------|------:|
| Threads per block | 256 |
| Warps per block | 8 |
| Dynamic shared memory per block | 1,024 bytes |
| Reduction iterations per block | 8 |

### Active Threads During Reduction

| Iteration | Stride | Participating threads |
|-----------|-------:|----------------------:|
| 1 | 128 | 128 |
| 2 | 64 | 64 |
| 3 | 32 | 32 |
| 4 | 16 | 16 |
| 5 | 8 | 8 |
| 6 | 4 | 4 |
| 7 | 2 | 2 |
| 8 | 1 | 1 |

As the reduction progresses, fewer threads participate in arithmetic
operations, while block-wide synchronization is still required.

This creates opportunities for warp-level optimization.

---

## 4. Multi-Pass Reduction

CUDA thread blocks execute independently. Therefore, each block
initially produces one partial sum.

Additional kernel launches reduce the partial sums until a single
result remains.

For 10 million elements:

```text
Global Memory
10,000,000 FP32 elements
          |
          v
+-------------------------+
| Kernel Launch 1         |
| 39,063 blocks           |
| 256 threads per block   |
+-------------------------+
          |
          v
    39,063 partial sums
          |
          v
+-------------------------+
| Kernel Launch 2         |
| 153 blocks              |
+-------------------------+
          |
          v
     153 partial sums
          |
          v
+-------------------------+
| Kernel Launch 3         |
| 1 block                 |
+-------------------------+
          |
          v
       Final Sum
```

---

## 5. Benchmark Methodology

The benchmark compares sequential CPU reduction against the complete
multi-pass CUDA reduction.

| Parameter | Configuration |
|-----------|---------------|
| Data type | FP32 |
| Input values | 1.0 |
| Benchmark iterations | 100 |
| GPU warm-up iterations | 10 |
| Threads per block | 256 |
| CPU timing | std::chrono::steady_clock |
| GPU timing | CUDA Events |
| Host-device transfers | Excluded |
| Memory allocation | Excluded |
| CPU baseline | Single-threaded sequential reduction |
| Correctness validation | Expected sum equals N |

GPU timings include all reduction kernel passes.

The benchmark measures GPU-resident computation rather than
end-to-end application latency.

---

## 6. Benchmark Results

### CPU vs GPU Execution Time

| Elements | Input Size | CPU (ms) | GPU (ms) | Speedup | Effective Bandwidth |
|---------:|-----------:|---------:|---------:|--------:|--------------------:|
| 1,000 | 4 KB | 0.000436 | 0.004062 | 0.11x | 0.98 GB/s |
| 10,000 | 40 KB | 0.004626 | 0.004239 | 1.09x | 9.44 GB/s |
| 100,000 | 400 KB | 0.046593 | 0.009535 | 4.89x | 41.95 GB/s |
| 1,000,000 | 4 MB | 0.466914 | 0.044585 | 10.47x | 89.72 GB/s |
| 10,000,000 | 40 MB | 4.691300 | 0.385864 | 12.16x | 103.66 GB/s |

All benchmark configurations passed correctness validation
for the all-ones input.

### Speedup

$$
\text{Speedup} = \frac{T_{CPU}}{T_{GPU}}
$$

### Effective Memory Bandwidth

$$
BW_{effective} = \frac{N \times sizeof(float)}{T_{GPU}}
$$

Effective bandwidth measures original input bytes processed per
second. It does not represent total physical memory traffic.

---

## 7. Performance Visualization

### CPU vs GPU Execution Time

![Execution Time](plots/execution_time.png)

### GPU Speedup vs Input Size

![GPU Speedup](plots/speedup.png)

### Effective Memory Bandwidth

![Memory Bandwidth](plots/bandwidth.png)

---

## 8. Performance Observations

### Small Workloads: Kernel Launch Overhead

For 1,000 elements, sequential CPU reduction is approximately
9.3 times faster than GPU reduction.

The GPU workload is too small to amortize kernel launch and
scheduling overhead.

### Crossover Point

At approximately 10,000 elements, the GPU begins outperforming
the sequential CPU implementation in the tested configurations.

The exact crossover point depends on hardware, implementation,
and benchmarking methodology.

### Large Workloads: Parallelism

At 10 million elements, the GPU achieves:

- 12.16x speedup.
- 0.386 ms execution time.
- 103.66 GB/s effective memory bandwidth.

Larger workloads provide more parallel work and better amortize
fixed execution overhead.

---

## 9. NVIDIA Nsight Compute Profiling

The first reduction kernel was profiled independently using
NVIDIA Nsight Compute with 10 million input elements.

### GPU Throughput

| Metric | Measured Value |
|--------|---------------:|
| Kernel Duration | 380.29 us |
| Memory Throughput | 89.32% |
| DRAM Throughput | 32.28% |
| Compute SM Throughput | 89.32% |
| L1/TEX Cache Throughput | 89.59% |
| L2 Cache Throughput | 11.63% |
| Memory Throughput | 113.00 GB/s |
| Memory Pipes Busy | 89.32% |

### Occupancy

| Metric | Measured Value |
|--------|---------------:|
| Theoretical Occupancy | 100% |
| Achieved Occupancy | 90.61% |
| Theoretical Active Warps per SM | 48 |
| Achieved Active Warps per SM | 43.49 |
| Registers per Thread | 16 |
| Streaming Multiprocessors | 28 |
| Grid Size | 39,063 |
| Block Size | 256 |

### Scheduler Statistics

| Metric | Measured Value |
|--------|---------------:|
| Active Warps per Scheduler | 10.80 |
| Eligible Warps per Scheduler | 0.87 |
| Issued Warps per Scheduler | 0.41 |
| One or More Eligible | 41.37% |
| No Eligible | 58.63% |
| Issue Slots Busy | 41.24% |

### Warp Execution Statistics

| Metric | Measured Value |
|--------|---------------:|
| Average Active Threads per Warp | 31.81 |
| Average Non-Predicated-Off Threads per Warp | 20.03 |
| Branch Efficiency | 100% |
| Average Divergent Branches | 0 |
| Warp Cycles per Issued Instruction | 26.10 |

### Memory Statistics

| Metric | Measured Value |
|--------|---------------:|
| L1/TEX Hit Rate | 0.51% |
| L2 Hit Rate | 2.95% |
| Local Memory Spilling Requests | 0 |
| Shared Memory Spilling Requests | 0 |
| Global Store Sector Utilization | 4 / 32 bytes |

---

## 10. Profiling Analysis

### 10.1 High Occupancy Does Not Guarantee High Performance

The kernel achieves 90.61% occupancy.

However, the scheduler reports no eligible warps during 58.63%
of scheduler cycles.

This demonstrates that having a large number of resident warps
does not necessarily mean those warps are ready to execute.

Instruction dependencies, memory operations, and synchronization
are potential contributors that require further investigation.

### 10.2 Load/Store Pipeline Utilization

Memory pipeline utilization reaches 89.32%, while DRAM throughput
reaches only 32.28%.

This suggests that external memory bandwidth is not fully saturated,
despite heavy utilization of memory-related execution pipelines.

The repeated shared memory operations inside the reduction loop
are a potential optimization target.

### 10.3 Reduced Thread Utilization

Although the average number of active threads per warp is 31.81,
only 20.03 threads per warp execute non-predicated-off instructions
on average.

This is consistent with the decreasing number of participating
threads during tree reduction.

Warp shuffle instructions may reduce shared memory traffic and
synchronization overhead during the final reduction stages.

### 10.4 Global Store Efficiency

Each block writes a single FP32 partial sum to global memory.

Nsight Compute reports that only 4 bytes of each 32-byte sector
are utilized for these stores.

This is consistent with the single-thread output pattern.

Processing more elements per block may reduce the total number
of partial sums and associated store operations.

### 10.5 Register Pressure

The kernel uses 16 registers per thread and reports no register
spilling.

Register pressure is therefore not an obvious primary bottleneck
in the current implementation.

These observations are optimization hypotheses. Their impact must
be validated through subsequent implementations and benchmarks.

---


## 11. Build and Run

### Prerequisites

- NVIDIA CUDA-capable GPU.
- NVIDIA GPU driver.
- CUDA Toolkit.
- C++ compiler.
- NVIDIA Nsight Compute (optional).

### Compilation

```bash
nvcc -O3 -arch=sm_86 reduction.cu -o reduction
```

The `sm_86` architecture flag targets the NVIDIA RTX 3060.

Adjust the architecture flag when using a different GPU.

### Execution

```bash
./reduction
```

### Example Output

```text
===== REDUCTION BENCHMARK =====

GPU: NVIDIA GeForce RTX 3060
Elements: 10000000
Threads/block: 256
Initial blocks: 39063

CPU result: 1e+07
GPU result: 1e+07

CPU time: 4.6913 ms
GPU time: 0.385864 ms

Speedup: 12.1579x
Effective bandwidth: 103.664 GB/s

Correctness: PASS
```

To benchmark different input sizes, modify the constant `N`
in `reduction.cu` and recompile.

```cpp
constexpr int THREADS = 256;
constexpr int N = 10000000;
constexpr int RUNS = 100;
```

---

## 12. Profiling Commands

Profile the first kernel launch:

```bash
ncu --set full --launch-count 1 ./reduction
```

Profile the first kernel after 10 warm-up reductions,
for the 10-million-element configuration:

```bash
ncu --set full \
    --launch-skip 30 \
    --launch-count 1 \
    ./reduction
```

Export the profiling report:

```bash
mkdir -p profiling

ncu --set full \
    --launch-count 1 \
    -o profiling/reduction_v1 \
    ./reduction
```

Open the report using Nsight Compute GUI:

```bash
ncu-ui profiling/reduction_v1.ncu-rep
```

Benchmark execution times should be collected separately from
profiling runs to avoid profiler-induced measurement overhead.

---

## 13. Repository Structure

```text
cuda-reduction-benchmark/
|
|-- README.md
|-- reduction.cu
|-- .gitignore
|
|-- benchmarks/
|   `-- results.csv
|
|-- profiling/
|   |-- reduction_v1.ncu-rep
|   `-- analysis.md
|
|-- plots/
|   |-- execution_time.png
|   |-- speedup.png
|   `-- bandwidth.png
|
`-- scripts/
    `-- plot_benchmark.py
```

---

## 14. Benchmark Limitations

- The CPU baseline is single-threaded and sequential.
- SIMD and multithreaded CPU implementations are not yet compared.
- Host-device memory transfers are excluded.
- Correctness is currently tested using all-ones FP32 inputs.
- Floating-point accumulation order may affect numerical accuracy.
- Randomized input validation is planned.
- Median, standard deviation, and percentile measurements
  are not yet reported.
- Results are hardware-specific.
- Effective bandwidth does not include all intermediate
  memory traffic.

---

## 15. Key Learnings

- GPU acceleration depends on workload size.
- Parallel reduction decreases computational dependency depth.
- Shared memory enables efficient intra-block communication.
- Synchronization introduces execution overhead.
- High occupancy does not guarantee high throughput.
- Predication can reduce useful thread utilization even when
  branch efficiency is 100%.
- Hardware profiling helps identify optimization opportunities
  beyond execution-time measurements.

---

## 16. References

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
- [NVIDIA CUDA Samples](https://github.com/NVIDIA/cuda-samples)
- [NVIDIA CCCL / CUB](https://github.com/NVIDIA/cccl)

---

## Author

**Tyagaraj Naik**

Machine Learning Engineer

Exploring GPU programming, CUDA kernel optimization,
high-performance computing, ML systems, and AI infrastructure.