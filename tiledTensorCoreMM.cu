#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>

using namespace nvcuda;

#define M 2048
#define K 4096
#define N 2048

// Tensor Cores operate on fixed 16x16x16 hardware tiles for FP16 inputs
const int WMMA_M = 16;
const int WMMA_K = 16;
const int WMMA_N = 16;

// Shared memory block tile sizes (each block computes a 128x128 tile of C)
const int BLOCK_M = 128;
const int BLOCK_N = 128;
const int BLOCK_K = 32;

// Warp layout inside a block: 2 x 4 = 8 warps (256 threads)
const int WARPS_M = 2;
const int WARPS_N = 4;
const int WARP_TILE_M = BLOCK_M / WARPS_M;   // 64 rows of C per warp
const int WARP_TILE_N = BLOCK_N / WARPS_N;   // 32 cols of C per warp
const int FRAGS_M = WARP_TILE_M / WMMA_M;    // 4 fragments down
const int FRAGS_N = WARP_TILE_N / WMMA_N;    // 2 fragments across

// Extra halves added to every shared memory row to avoid bank conflicts
const int SKEW = 8;

// Two shared memory buffers: load the next tile while computing the current one
const int STAGES = 2;

// Copies one BLOCK_M x BLOCK_K tile of A and one BLOCK_K x BLOCK_N tile of B from
// Global Memory into Shared Memory. Each copy moves 16 bytes (8 halves) and is
// asynchronous: the thread issues it and continues without waiting for the data.
__device__ void loadTilesAsync(half *sh_a, half *sh_b, half *a, half *b, int k_idx, int k, int n) {
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int numThreads = blockDim.x * blockDim.y;

    // A tile: BLOCK_M rows x BLOCK_K cols, copied in chunks of 8 halves
    for (int i = tid; i < BLOCK_M * BLOCK_K / 8; i += numThreads) {
        int row = i / (BLOCK_K / 8);
        int col = (i % (BLOCK_K / 8)) * 8;
        int gRow = blockIdx.y * BLOCK_M + row;
        int gCol = k_idx + col;
        __pipeline_memcpy_async(&sh_a[row * (BLOCK_K + SKEW) + col], &a[gRow * k + gCol], 16);
    }

    // B tile: BLOCK_K rows x BLOCK_N cols, copied in chunks of 8 halves
    for (int i = tid; i < BLOCK_K * BLOCK_N / 8; i += numThreads) {
        int row = i / (BLOCK_N / 8);
        int col = (i % (BLOCK_N / 8)) * 8;
        int gRow = k_idx + row;
        int gCol = blockIdx.x * BLOCK_N + col;
        __pipeline_memcpy_async(&sh_b[row * (BLOCK_N + SKEW) + col], &b[gRow * n + gCol], 16);
    }
}

// Tiled Tensor Core Matrix Multiplication using Shared Memory & WMMA API
__global__ void tiledTensorCoreMatrixMul(half *a, half *b, float *c, int m, int k, int n) {
    // Linear thread index within the thread block
    int tid = threadIdx.y * blockDim.x + threadIdx.x;

    // Determine warp mapping within the 128x128 block tile (8 warps = 2x4 grid of warps)
    int warpId = tid / warpSize;
    int warpM = warpId / WARPS_N;   // Warp row index (0..1 -> offset 0 or 64)
    int warpN = warpId % WARPS_N;   // Warp column index (0..3 -> offset 0, 32, 64, 96)

    // Two shared memory buffers for A and B (rows padded by SKEW halves)
    __shared__ __align__(128) half sh_a[STAGES][BLOCK_M][BLOCK_K + SKEW];
    __shared__ __align__(128) half sh_b[STAGES][BLOCK_K][BLOCK_N + SKEW];

    // Each warp computes a 64x32 tile of C = 4x2 accumulator fragments
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag[FRAGS_M];
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag[FRAGS_N];
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag[FRAGS_M][FRAGS_N];

    // Initialize accumulator fragments to 0.0f
    #pragma unroll
    for (int i = 0; i < FRAGS_M; i++) {
        #pragma unroll
        for (int j = 0; j < FRAGS_N; j++) {
            wmma::fill_fragment(c_frag[i][j], 0.0f);
        }
    }

    int numTiles = k / BLOCK_K;

    // 1. Start loading the first K tile into buffer 0
    loadTilesAsync(&sh_a[0][0][0], &sh_b[0][0][0], a, b, 0, k, n);
    __pipeline_commit();

    // Loop over the K dimension in chunks of BLOCK_K (32)
    for (int t = 0; t < numTiles; t++) {
        int cur = t % STAGES;

        // 2. Wait until the current tile has arrived in shared memory, and make sure
        //    every warp has finished with the buffer that is overwritten next
        __pipeline_wait_prior(0);
        __syncthreads();

        // 3. Start loading the next K tile into the other buffer (overlaps with step 4)
        if (t + 1 < numTiles) {
            int nxt = (t + 1) % STAGES;
            loadTilesAsync(&sh_a[nxt][0][0], &sh_b[nxt][0][0], a, b, (t + 1) * BLOCK_K, k, n);
        }
        __pipeline_commit();

        // 4. Load fragments from Shared Memory and run Tensor Core MMA
        #pragma unroll
        for (int kk = 0; kk < BLOCK_K; kk += WMMA_K) {
            // Load this warp's 4 A fragments and 2 B fragments
            #pragma unroll
            for (int i = 0; i < FRAGS_M; i++) {
                int sh_aRow = warpM * WARP_TILE_M + i * WMMA_M;
                wmma::load_matrix_sync(a_frag[i], &sh_a[cur][sh_aRow][kk], BLOCK_K + SKEW);
            }
            #pragma unroll
            for (int j = 0; j < FRAGS_N; j++) {
                int sh_bCol = warpN * WARP_TILE_N + j * WMMA_N;
                wmma::load_matrix_sync(b_frag[j], &sh_b[cur][kk][sh_bCol], BLOCK_N + SKEW);
            }

            // Execute 4x2 = 8 Tensor Core MMA operations (D = A * B + C),
            // reusing every A fragment twice and every B fragment four times
            #pragma unroll
            for (int i = 0; i < FRAGS_M; i++) {
                #pragma unroll
                for (int j = 0; j < FRAGS_N; j++) {
                    wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
                }
            }
        }
    }

    // 5. Store the warp's 4x2 accumulator fragments directly to Global Memory C
    #pragma unroll
    for (int i = 0; i < FRAGS_M; i++) {
        #pragma unroll
        for (int j = 0; j < FRAGS_N; j++) {
            int cRow = blockIdx.y * BLOCK_M + warpM * WARP_TILE_M + i * WMMA_M;
            int cCol = blockIdx.x * BLOCK_N + warpN * WARP_TILE_N + j * WMMA_N;
            wmma::store_matrix_sync(c + cRow * n + cCol, c_frag[i][j], n, wmma::mem_row_major);
        }
    }
}

int main() {
    int m = M;
    int k = K;
    int n = N;

    // This kernel has no bounds checks: the sizes must be multiples of the tile sizes
    if (m % BLOCK_M != 0 || n % BLOCK_N != 0 || k % BLOCK_K != 0) {
        printf("Matrix sizes must be multiples of %d x %d x %d\n", BLOCK_M, BLOCK_N, BLOCK_K);
        return 1;
    }

    // Mixed-precision allocations: FP16 inputs, FP32 output
    size_t size_a = m * k * sizeof(half);
    size_t size_b = k * n * sizeof(half);
    size_t size_c = m * n * sizeof(float);

    // Allocate host memory
    half *h_a = (half*)malloc(size_a);
    half *h_b = (half*)malloc(size_b);
    float *h_c = (float*)malloc(size_c);

    // Initialize host data
    for (int i = 0; i < m * k; i++) {
        h_a[i] = __float2half(1.0f);
    }
    for (int i = 0; i < k * n; i++) {
        h_b[i] = __float2half(2.0f);
    }

    // Allocate device memory
    half *d_a, *d_b;
    float *d_c;
    cudaMalloc((void**)&d_a, size_a);
    cudaMalloc((void**)&d_b, size_b);
    cudaMalloc((void**)&d_c, size_c);

    // Copy host inputs to device
    cudaMemcpy(d_a, h_a, size_a, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size_b, cudaMemcpyHostToDevice);

    // Block configuration: 8 warps (256 threads) per block, one block per 128x128 tile of C
    dim3 threadsPerBlock(32, 8);
    dim3 numBlocks(n / BLOCK_N, m / BLOCK_M);

    // Warm-up launch (the first launch includes one-time start-up overhead)
    tiledTensorCoreMatrixMul<<<numBlocks, threadsPerBlock>>>(d_a, d_b, d_c, m, k, n);
    cudaDeviceSynchronize();

    // CUDA event timer setup (average over several launches)
    const int NUM_RUNS = 10;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int r = 0; r < NUM_RUNS; r++) {
        tiledTensorCoreMatrixMul<<<numBlocks, threadsPerBlock>>>(d_a, d_b, d_c, m, k, n);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float gpu_milliseconds = 0;
    cudaEventElapsedTime(&gpu_milliseconds, start, stop);
    gpu_milliseconds /= NUM_RUNS;

    // Copy result back to CPU host
    cudaMemcpy(h_c, d_c, size_c, cudaMemcpyDeviceToHost);

    // Verification step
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
    printf(" Tiled Shared-Memory WMMA Tensor Core Matrix Mul\n");
    printf(" Matrix Dimensions: A(%d x %d) * B(%d x %d) = C(%d x %d)\n", m, k, k, n, m, n);
    printf("--------------------------------------------------\n");
    printf(" GPU Kernel Execution Time : %8.2f ms (average of %d runs)\n", gpu_milliseconds, NUM_RUNS);
    printf("--------------------------------------------------\n");
    if (passed) {
        printf(" Verification Status       : [SUCCESS] All values match expected result (%.1f)!\n", expected);
    } else {
        printf(" Verification Status       : [FAILED] Output mismatch!\n");
    }
    printf("==================================================\n");

    // Clean up resources
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    free(h_a);
    free(h_b);
    free(h_c);

    return 0;
}
