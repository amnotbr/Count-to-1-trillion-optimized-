#include <iostream>
#include <chrono>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#define TARGET_COUNT 1000000000000ULL // 1 trillion

// Macro for tracking down hidden CUDA errors
#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true) {
   if (code != cudaSuccess) {
      std::fprintf(stderr,"GPU Error: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}

__global__ void countKernel(unsigned long long* d_totalCount, unsigned long long target) {
    unsigned long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long totalThreads = blockDim.x * gridDim.x;

    unsigned long long baseRange = target / totalThreads;
    unsigned long long remainder = target % totalThreads;

    unsigned long long local_count = baseRange;
    if (tid < remainder) {
        local_count++;
    }

    if (local_count > 0) {
        atomicAdd(d_totalCount, local_count);
    }
}

int main() {
    unsigned long long h_totalCount = 0;
    unsigned long long* d_totalCount = nullptr;

    // Allocate and initialize GPU memory with error checking
    gpuErrchk(cudaMalloc((void**)&d_totalCount, sizeof(unsigned long long)));
    gpuErrchk(cudaMemset(d_totalCount, 0, sizeof(unsigned long long)));

    auto start_time = std::chrono::high_resolution_clock::now();

    int threadsPerBlock = 1024;
    int blocksPerGrid = 32; 

    // Launch kernel
    countKernel<<<blocksPerGrid, threadsPerBlock>>>(d_totalCount, TARGET_COUNT);
    
    // Check for immediate launch errors (e.g., bad grid dimensions or unsupported architecture)
    gpuErrchk(cudaGetLastError());

    // Wait for GPU to finish execution and catch runtime errors
    gpuErrchk(cudaDeviceSynchronize());

    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> interval = end_time - start_time;

    // Copy result back to CPU
    gpuErrchk(cudaMemcpy(&h_totalCount, d_totalCount, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    gpuErrchk(cudaFree(d_totalCount));

    std::cout << "Total count: " << h_totalCount << std::endl;
    std::fprintf(stderr, "GPU Execution time: %f seconds\n", interval.count());

    return 0;
}