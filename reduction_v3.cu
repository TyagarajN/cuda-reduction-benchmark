#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cstdlib>

#define CHECK(call)                                      \
do {                                                     \
    cudaError_t err = (call);                            \
    if (err != cudaSuccess) {                            \
        std::cerr << cudaGetErrorString(err) << '\n';     \
        std::exit(EXIT_FAILURE);                         \
    }                                                    \
} while (0)

constexpr int THREADS = 256;
constexpr int N = 1000000;
constexpr int RUNS = 100;

float cpu_reduce(const float* input, int n)
{
    float sum = 0.0f;

    for (int i = 0; i < n; i++)
        sum += input[i];

    return sum;
}

__device__ __forceinline__
float warp_reduce(float sum)
{
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }

    return sum;
}

__global__ void reduce_v3(
    const float* input,
    float* output,
    int n
)
{
    extern __shared__ float sdata[];

    unsigned int tid = threadIdx.x;

    unsigned int i = blockIdx.x * blockDim.x * 2 + tid;

    float sum = 0.0f;

    if (i < n)
        sum = input[i];

    if (i + blockDim.x < n)
        sum += input[i + blockDim.x];

    sdata[tid] = sum;

    __syncthreads();

    // Block-level shared memory reduction
    for (unsigned int stride = blockDim.x / 2;
         stride > 32;
         stride >>= 1)
    {
        if (tid < stride)
            sdata[tid] += sdata[tid + stride];

        __syncthreads();
    }

    // Warp-level register reduction
    if (tid < 32)
    {
        sum = sdata[tid] + sdata[tid + 32];

        sum = warp_reduce(sum);

        if (tid == 0)
            output[blockIdx.x] = sum;
    }
}
const float* gpu_reduce(
    const float* input,
    float* buffer_a,
    float* buffer_b,
    int n
)
{
    const float* src = input;
    float* dst = buffer_a;

    while (n > 1)
    {
        int blocks = (n +  2 * THREADS - 1) / (2 * THREADS);


        reduce_v3<<<
                blocks,
                THREADS,
                THREADS * sizeof(float)
            >>>(src, dst, n);

        CHECK(cudaGetLastError());

        n = blocks;
        src = dst;

        dst = (dst == buffer_a)
            ? buffer_b
            : buffer_a;
    }

    return src;
}

int main()
{
    std::vector<float> input(N, 1.0f);

    float *d_input, *d_a, *d_b;

    int blocks = (N +  2 * THREADS - 1) /( 2 * THREADS);

    CHECK(cudaMalloc(&d_input, N * sizeof(float)));
    CHECK(cudaMalloc(&d_a, blocks * sizeof(float)));
    CHECK(cudaMalloc(&d_b, blocks * sizeof(float)));

    CHECK(cudaMemcpy(
        d_input,
        input.data(),
        N * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    // CPU benchmark
    volatile float cpu_result = 0.0f;

    auto cpu_start =
        std::chrono::steady_clock::now();

    for (int i = 0; i < RUNS; i++)
    {
        cpu_result = cpu_reduce(input.data(), N);
    }

    auto cpu_end =
        std::chrono::steady_clock::now();

    double cpu_ms =
        std::chrono::duration<double, std::milli>(
            cpu_end - cpu_start
        ).count() / RUNS;

    // GPU warm-up
    for (int i = 0; i < 10; i++)
    {
                gpu_reduce(d_input, d_a, d_b, N);
    }

    CHECK(cudaDeviceSynchronize());

    // GPU benchmark
    cudaEvent_t start, stop;

    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    CHECK(cudaEventRecord(start));

    const float* result_ptr = nullptr;

    for (int i = 0; i < RUNS; i++)
    {
        result_ptr =
            gpu_reduce(d_input, d_a, d_b, N);
    }

    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float gpu_ms = 0.0f;

    CHECK(cudaEventElapsedTime(
        &gpu_ms, start, stop
    ));

    gpu_ms /= RUNS;

    float gpu_result;

    CHECK(cudaMemcpy(
        &gpu_result,
        result_ptr,
        sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    double speedup = cpu_ms / gpu_ms;

    double bandwidth =
        (N * sizeof(float)) / (gpu_ms * 1e6);

    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));

    std::cout << "\nn===== REDUCTION V3 BENCHMARK =====\n";

    std::cout << "GPU: " << prop.name << '\n';
    std::cout << "Elements: " << N << '\n';
    std::cout << "Threads/block: " << THREADS << '\n';
    std::cout << "Initial blocks: " << blocks << '\n';

    std::cout << "CPU result: " << cpu_result << '\n';
    std::cout << "GPU result: " << gpu_result << '\n';

    std::cout << "CPU time: " << cpu_ms << " ms\n";
    std::cout << "GPU time: " << gpu_ms << " ms\n";

    std::cout << "Speedup: " << speedup << "x\n";

    std::cout << "Effective bandwidth: "
              << bandwidth << " GB/s\n";

    bool correct =
        cpu_result == N && gpu_result == N;

    std::cout << "Correctness: "
              << (correct ? "PASS" : "FAIL")
              << '\n';

    CHECK(cudaFree(d_input));
    CHECK(cudaFree(d_a));
    CHECK(cudaFree(d_b));

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));

    return correct ? 0 : 1;
}