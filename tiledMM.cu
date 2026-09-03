#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>

#define M 2048
#define K 4096
#define N 2048
#define TILE_WIDTH 16

// Tiled matrix multiplication kernel using shared memory
__global__ void tiledMatrixMul(float *a, float *b, float *c, int m, int k, int n) {
    // Shared memory for tiles of A and B
    __shared__ float s_a[TILE_WIDTH][TILE_WIDTH];
    __shared__ float s_b[TILE_WIDTH][TILE_WIDTH];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = blockIdx.y * TILE_WIDTH + ty;
    int col = blockIdx.x * TILE_WIDTH + tx;

    float sum = 0.0f;

    // Loop over all tiles along the shared K dimension
    int numTiles = (k + TILE_WIDTH - 1) / TILE_WIDTH;
    for (int t = 0; t < numTiles; t++) {
        // Load element from A into shared memory (with bounds check: row < m and (t*TILE_WIDTH + tx) < k)
        if (row < m && (t * TILE_WIDTH + tx) < k) {
            s_a[ty][tx] = a[row * k + t * TILE_WIDTH + tx];
        } else {
            s_a[ty][tx] = 0.0f;
        }

        // Load element from B into shared memory (with bounds check: (t*TILE_WIDTH + ty) < k and col < n)
        if ((t * TILE_WIDTH + ty) < k && col < n) {
            s_b[ty][tx] = b[(t * TILE_WIDTH + ty) * n + col];
        } else {
            s_b[ty][tx] = 0.0f;
        }

        // Synchronize to ensure the entire tile is loaded
        __syncthreads();

        // Multiply the two tiles together
        for (int i = 0; i < TILE_WIDTH; i++) {
            sum += s_a[ty][i] * s_b[i][tx];
        }

        // Synchronize before loading the next tile
        __syncthreads();
    }

    // Write output value to global memory
    if (row < m && col < n) {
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
    float *h_c_cpu = (float*)malloc(size_c);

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

    // Block and Grid setup (TILE_WIDTH x TILE_WIDTH threads per block)
    dim3 threadsPerBlock(TILE_WIDTH, TILE_WIDTH);
    dim3 numBlocks((n + threadsPerBlock.x - 1) / threadsPerBlock.x, (m + threadsPerBlock.y - 1) / threadsPerBlock.y);

    // Timing GPU kernel with CUDA events
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    tiledMatrixMul<<<numBlocks, threadsPerBlock>>>(d_a, d_b, d_c, m, k, n);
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
    printf(" Tiled Shared Memomry Matrix Multiplication\n");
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
    free(h_c_cpu);

    return 0;
}
