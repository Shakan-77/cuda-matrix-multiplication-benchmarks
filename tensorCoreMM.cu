#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_fp16.h>

using namespace nvcuda;

#define M 2048
#define K 4096
#define N 2048

// Tensor Cores operate on fixed 16x16x16 hardware tiles for FP16 inputs
const int WMMA_M = 16;
const int WMMA_K = 16;
const int WMMA_N = 16;

// Tensor Core Matrix Multiplication using WMMA API
__global__ void tensorCoreMatrixMul(half *a, half *b, float *c, int m, int k, int n) {
    // Map the execution per WARP (32 threads), not per individual thread.
    // Our block configuration uses 32 threads in X (1 warp width) and multiple threads in Y.
    int warpM = (blockIdx.y * blockDim.y + threadIdx.y);
    int warpN = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;

    // Declare the fragments for matrices A, B, and Accumulator C
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;

    // Initialize the accumulator fragment to 0.0f
    wmma::fill_fragment(c_frag, 0.0f);

    // Loop over the K dimension in chunks of WMMA_K (16)
    for (int i = 0; i < k; i += WMMA_K) {
        int aRow = warpM * WMMA_M;
        int aCol = i;
        int bRow = i;
        int bCol = warpN * WMMA_N;

        // Bounds check before collaboratively loading the tiles
        if (aRow < m && aCol < k && bRow < k && bCol < n) {
            // The warp cooperatively loads a 16x16 tile into the fragments
            wmma::load_matrix_sync(a_frag, a + aRow * k + aCol, k);
            wmma::load_matrix_sync(b_frag, b + bRow * n + bCol, n);
            
            // Execute the physical Tensor Core instruction (D = A * B + C) in one step
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
    }

    // Calculate global starting indices for this 16x16 output tile
    int cRow = warpM * WMMA_M;
    int cCol = warpN * WMMA_N;

    // Store the computed 16x16 fragment back to global memory C
    if (cRow < m && cCol < n) {
        wmma::store_matrix_sync(c + cRow * n + cCol, c_frag, n, wmma::mem_row_major);
    }
}

int main() {
    int m = M;
    int k = K;
    int n = N;

    // Tensor Cores utilize mixed-precision: half (FP16) inputs, float (FP32) outputs
    size_t size_a = m * k * sizeof(half);
    size_t size_b = k * n * sizeof(half);
    size_t size_c = m * n * sizeof(float);

    // Allocate memory on host (CPU)
    half *h_a = (half*)malloc(size_a);
    half *h_b = (half*)malloc(size_b);
    float *h_c = (float*)malloc(size_c);

    // Initialize matrices using FP16 conversion intrinsic
    for (int i = 0; i < m * k; i++) {
        h_a[i] = __float2half(1.0f);
    }
    for (int i = 0; i < k * n; i++) {
        h_b[i] = __float2half(2.0f);
    }

    // Allocate memory on device (GPU)
    half *d_a, *d_b;
    float *d_c;
    cudaMalloc((void**)&d_a, size_a);
    cudaMalloc((void**)&d_b, size_b);
    cudaMalloc((void**)&d_c, size_c);

    // Copy input data from CPU to GPU
    cudaMemcpy(d_a, h_a, size_a, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size_b, cudaMemcpyHostToDevice);

    // Block and Grid setup mapped to Warps
    // block.x = 32 (1 warp width), block.y = 4 (4 warps stacked vertically) = 128 threads
    dim3 threadsPerBlock(32, 4);
    dim3 numBlocks((n + WMMA_N - 1) / WMMA_N, (m + (WMMA_M * threadsPerBlock.y) - 1) / (WMMA_M * threadsPerBlock.y));

    // Timing GPU kernel with CUDA events
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    tensorCoreMatrixMul<<<numBlocks, threadsPerBlock>>>(d_a, d_b, d_c, m, k, n);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float gpu_milliseconds = 0;
    cudaEventElapsedTime(&gpu_milliseconds, start, stop);

    // Copy GPU result back to CPU
    cudaMemcpy(h_c, d_c, size_c, cudaMemcpyDeviceToHost);

    // Fast verification against mathematical expected result
    float expected = (float)k * 1.0f * 2.0f; // 4096 * 1.0 * 2.0 = 8192.0
    int passed = 1;
    for (int i = 0; i < m * n; i++) {
        if (fabs(h_c[i] - expected) > 1e-3) {
            printf("Mismatch at index %d: GPU = %f, Expected = %f\n", i, h_c[i], expected);
            passed = 0;
            break;
        }
    }

    printf("\n==================================================\n");
    printf(" WMMA Tensor Core Matrix Multiplication\n");
    printf(" Matrix Dimensions: A(%d x %d) * B(%d x %d) = C(%d x %d)\n", m, k, k, n, m, n);
    printf("--------------------------------------------------\n");
    printf(" GPU Kernel Execution Time : %8.2f ms\n", gpu_milliseconds);
    printf("--------------------------------------------------\n");
    if (passed) {
        printf(" Verification Status       : [SUCCESS] All values match expected result (%.1f)!\n", expected);
    } else {
        printf(" Verification Status       : [FAILED] Output mismatch!\n");
    }
    printf("==================================================\n");

    // Free memory
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    free(h_a);
    free(h_b);
    free(h_c);

    return 0;
}