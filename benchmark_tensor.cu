// =====================================================================
//  Side-by-side benchmark of the Tensor Core GEMM kernels
//  (same random FP16 inputs, same timing method, all verified)
//
//   1. tensorCoreMM.cu kernel        - one warp per 16x16 tile, global loads
//   2. tiled v1 (original attempt)   - 32x32 block tile, scalar smem copies
//   3. tiled v2 (tiledTensorCoreMM.cu) - 128x128 tile, async copies, double buffering
//   4. cuBLAS cublasGemmEx           - vendor library reference
//
//  Build:  nvcc -arch=sm_89 -O3 benchmark_tensor.cu -lcublas -o benchmark_tensor.exe
// =====================================================================
// Pull in the kernel from tiledTensorCoreMM.cu; its main() is renamed so it
// does not clash with the benchmark's own main().
#define main tiledTensorCoreMM_main
#include "tiledTensorCoreMM.cu"
#undef main
#include <cublas_v2.h>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            printf("CUDA error '%s' at %s:%d\n", cudaGetErrorString(err_),      \
                   __FILE__, __LINE__);                                         \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

// FP32 reference (CUDA cores) for verification: same FP16 inputs.
__global__ void referenceMatrixMul(const half *a, const half *b, float *c, int m, int k, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m && col < n) {
        float sum = 0.0f;
        for (int i = 0; i < k; ++i)
            sum += __half2float(a[(size_t)row * k + i]) * __half2float(b[(size_t)i * n + col]);
        c[(size_t)row * n + col] = sum;
    }
}

// ---- 1. Kernel from tensorCoreMM.cu (unchanged) -------------------------
__global__ void tensorCoreMatrixMul(half *a, half *b, float *c, int m, int k, int n) {
    int warpM = (blockIdx.y * blockDim.y + threadIdx.y);
    int warpN = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);
    for (int i = 0; i < k; i += 16) {
        int aRow = warpM * 16, aCol = i, bRow = i, bCol = warpN * 16;
        if (aRow < m && aCol < k && bRow < k && bCol < n) {
            wmma::load_matrix_sync(a_frag, a + aRow * k + aCol, k);
            wmma::load_matrix_sync(b_frag, b + bRow * n + bCol, n);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
    }
    int cRow = warpM * 16, cCol = warpN * 16;
    if (cRow < m && cCol < n)
        wmma::store_matrix_sync(c + cRow * n + cCol, c_frag, n, wmma::mem_row_major);
}

// ---- 2. Original tiled kernel (first version of tiledTensorCoreMM.cu) ----
__global__ void tiledTensorCoreV1(half *a, half *b, float *c, int m, int k, int n) {
    const int V1_BM = 32, V1_BN = 32, V1_BK = 16;
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int numThreads = blockDim.x * blockDim.y;
    int warpId = tid / warpSize, warpM = warpId / 2, warpN = warpId % 2;
    __shared__ half sh_a[V1_BM][V1_BK];
    __shared__ half sh_b[V1_BK][V1_BN];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);
    for (int k_idx = 0; k_idx < k; k_idx += V1_BK) {
        for (int i = tid; i < V1_BM * V1_BK; i += numThreads) {
            int row = i / V1_BK, col = i % V1_BK;
            int gRow = blockIdx.y * V1_BM + row, gCol = k_idx + col;
            sh_a[row][col] = (gRow < m && gCol < k) ? a[gRow * k + gCol] : __float2half(0.0f);
        }
        for (int i = tid; i < V1_BK * V1_BN; i += numThreads) {
            int row = i / V1_BN, col = i % V1_BN;
            int gRow = k_idx + row, gCol = blockIdx.x * V1_BN + col;
            sh_b[row][col] = (gRow < k && gCol < n) ? b[gRow * n + gCol] : __float2half(0.0f);
        }
        __syncthreads();
        wmma::load_matrix_sync(a_frag, &sh_a[warpM * 16][0], V1_BK);
        wmma::load_matrix_sync(b_frag, &sh_b[0][warpN * 16], V1_BN);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        __syncthreads();
    }
    int cRow = blockIdx.y * V1_BM + warpM * 16, cCol = blockIdx.x * V1_BN + warpN * 16;
    if (cRow < m && cCol < n)
        wmma::store_matrix_sync(c + cRow * n + cCol, c_frag, n, wmma::mem_row_major);
}

// ---- helpers ------------------------------------------------------------
#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t s_ = (call);                                            \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                     \
            printf("cuBLAS error %d at %s:%d\n", (int)s_, __FILE__, __LINE__); \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

template <typename F>
static float timeKernel(F launch, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s));
    CUDA_CHECK(cudaEventCreate(&e));
    CUDA_CHECK(cudaEventRecord(s));
    for (int i = 0; i < iters; ++i) launch();
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
    CUDA_CHECK(cudaEventDestroy(s));
    CUDA_CHECK(cudaEventDestroy(e));
    return ms / iters;
}

static double maxAbsErr(const float *d_c, const float *h_ref, float *h_tmp, size_t count) {
    CUDA_CHECK(cudaMemcpy(h_tmp, d_c, count * sizeof(float), cudaMemcpyDeviceToHost));
    double err = 0.0;
    for (size_t i = 0; i < count; ++i) err = fmax(err, fabs((double)h_tmp[i] - h_ref[i]));
    return err;
}

int main(int argc, char **argv) {
    const int m = M, k = K, n = N;
    // Usage: benchmark_tensor.exe [iterations] [warm-up launches]
    const int iters = (argc > 1) ? atoi(argv[1]) : 20;
    const int warmup = (argc > 2) ? atoi(argv[2]) : 3;
    const size_t cnt_a = (size_t)m * k, cnt_b = (size_t)k * n, cnt_c = (size_t)m * n;
    const double flop = 2.0 * m * n * (double)k;

    half *h_a = (half *)malloc(cnt_a * sizeof(half));
    half *h_b = (half *)malloc(cnt_b * sizeof(half));
    float *h_ref = (float *)malloc(cnt_c * sizeof(float));
    float *h_tmp = (float *)malloc(cnt_c * sizeof(float));
    srand(2026);
    for (size_t i = 0; i < cnt_a; ++i) h_a[i] = __float2half(2.0f * rand() / RAND_MAX - 1.0f);
    for (size_t i = 0; i < cnt_b; ++i) h_b[i] = __float2half(2.0f * rand() / RAND_MAX - 1.0f);

    half *d_a, *d_b;
    float *d_c, *d_ref;
    CUDA_CHECK(cudaMalloc(&d_a, cnt_a * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, cnt_b * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_c, cnt_c * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref, cnt_c * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, cnt_a * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, cnt_b * sizeof(half), cudaMemcpyHostToDevice));

    // FP32 CUDA-core reference result
    referenceMatrixMul<<<dim3((n + 15) / 16, (m + 15) / 16), dim3(16, 16)>>>(d_a, d_b, d_ref, m, k, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_ref, d_ref, cnt_c * sizeof(float), cudaMemcpyDeviceToHost));

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    const float alpha = 1.0f, beta = 0.0f;

    struct Row { const char *name; float ms; double err; };
    Row rows[4];

    // 1. tensorCoreMM.cu configuration: block (32,4), grid (N/16, M/64)
    rows[0].name = "tensorCoreMM (simple WMMA)";
    rows[0].ms = timeKernel([&] {
        tensorCoreMatrixMul<<<dim3((n + 15) / 16, (m + 63) / 64), dim3(32, 4)>>>(d_a, d_b, d_c, m, k, n);
    }, warmup, iters);
    rows[0].err = maxAbsErr(d_c, h_ref, h_tmp, cnt_c);

    // 2. original tiled kernel: block (32,4), grid (N/32, M/32)
    rows[1].name = "tiled v1 (original)";
    rows[1].ms = timeKernel([&] {
        tiledTensorCoreV1<<<dim3((n + 31) / 32, (m + 31) / 32), dim3(32, 4)>>>(d_a, d_b, d_c, m, k, n);
    }, warmup, iters);
    rows[1].err = maxAbsErr(d_c, h_ref, h_tmp, cnt_c);

    rows[2].name = "tiled v2 (new, cp.async)";
    // 3. new tiled kernel: block (32,8), grid (N/128, M/128)
    rows[2].ms = timeKernel([&] {
        tiledTensorCoreMatrixMul<<<dim3(n / BLOCK_N, m / BLOCK_M), dim3(32, 8)>>>(d_a, d_b, d_c, m, k, n);
    }, warmup, iters);
    rows[2].err = maxAbsErr(d_c, h_ref, h_tmp, cnt_c);

    // 4. cuBLAS: row-major C = A*B  <=>  column-major C^T = B^T * A^T
    rows[3].name = "cuBLAS GemmEx (FP16->FP32)";
    rows[3].ms = timeKernel([&] {
        CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
                                  d_b, CUDA_R_16F, n, d_a, CUDA_R_16F, k, &beta,
                                  d_c, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }, warmup, iters);
    rows[3].err = maxAbsErr(d_c, h_ref, h_tmp, cnt_c);

    printf("\nGEMM %d x %d x %d, FP16 inputs, FP32 accumulate, avg of %d runs after %d warm-up\n",
           m, n, k, iters, warmup);
    printf("%-30s %10s %10s %12s %12s  %s\n", "Kernel", "Time (ms)", "TFLOPS", "vs simple", "max |err|", "check");
    for (int i = 0; i < 4; ++i)
        printf("%-30s %10.3f %10.2f %11.2fx %12.2e  %s\n", rows[i].name, rows[i].ms,
               flop / (rows[i].ms * 1e-3) / 1e12, rows[0].ms / rows[i].ms, rows[i].err,
               rows[i].err < 1e-2 ? "PASS" : "FAIL");

    cublasDestroy(handle);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c); cudaFree(d_ref);
    free(h_a); free(h_b); free(h_ref); free(h_tmp);
    return 0;
}
