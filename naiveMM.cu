#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>

#define M 2048
#define K 4096
#define N 2048

// Coalesced Naive Matrix Multiplication Kernel
__global__ void naiveMatrixMulwCoalc(float *a, float *b, float *c, int m, int k, int n) {
    // Calculate global row and column for each thread
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        float sum = 0.0f;
        for (int i = 0; i < k; i++) {
            sum += a[row * k + i] * b[i * n + col];
        }
        c[row * n + col] = sum;
    }
}

int main() {
    int m = M;
    int k = K;
    int n = N;

    size_t size_a = m * k * sizeof(float);
    size_t size_b = k * n * sizeof(float);
    size_t size_c = m * n * sizeof(float);

    // Allocate memory on host (CPU)
    float *h_a = (float*)malloc(size_a);
    float *h_b = (float*)malloc(size_b);
    float *h_c = (float*)malloc(size_c);

    // Initialize matrices
    for (int i = 0; i < m * k; i++) {
        h_a[i] = 1.0f;
    }
    for (int i = 0; i < k * n; i++) {
        h_b[i] = 2.0f;
    }

    // Allocate memory on device (GPU)
    float *d_a, *d_b, *d_c;
    cudaMalloc((void**)&d_a, size_a);
    cudaMalloc((void**)&d_b, size_b);
    cudaMalloc((void**)&d_c, size_c);

    // Copy input data from CPU to GPU
    cudaMemcpy(d_a, h_a, size_a, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size_b, cudaMemcpyHostToDevice);

    // Block and Grid setup (16x16 threads per block)
    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks((n + threadsPerBlock.x - 1) / threadsPerBlock.x, 
                   (m + threadsPerBlock.y - 1) / threadsPerBlock.y);

    // Timing GPU kernel with CUDA events
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    naiveMatrixMulwCoalc<<<numBlocks, threadsPerBlock>>>(d_a, d_b, d_c, m, k, n);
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
    printf(" Coalesced Naive Matrix Multiplication\n");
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
