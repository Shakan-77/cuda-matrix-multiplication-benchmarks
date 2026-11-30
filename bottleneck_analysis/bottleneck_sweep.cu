// =====================================================================
//  30-configuration sweep: tiledMM (FP32, CUDA cores, shared memory)
//  vs tiledTensorCoreMM (FP16 in / FP32 acc, Tensor Cores, shared memory)
//  plus cuBLAS references:
//      cuBLAS SGEMM  (FP32, CUDA cores only - default math mode, no TF32)
//      cuBLAS GemmEx (FP16 in / FP32 acc, Tensor Cores)
//
//  The two kernels are taken unchanged from ../tiledMM.cu and
//  ../tiledTensorCoreMM.cu (their main() functions are renamed).
//
//  Usage:
//    bottleneck_sweep.exe [results.csv]      timing sweep, writes CSV
//    bottleneck_sweep.exe --profile          one launch of each kernel per
//                                            config (run under Nsight Compute)
//  Build (any GPU, sm_80 or newer):
//    nvcc -O3 -arch=native bottleneck_sweep.cu -lcublas -o bottleneck_sweep.exe
// =====================================================================
// System/CUDA headers first: the included kernel files #define M, N and K,
// which would otherwise clash with template parameter names in these headers.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cuda_pipeline.h>
#include <cublas_v2.h>

#define main tiledMM_main
#include "../tiledMM.cu"
#undef main
#define main tiledTensorCoreMM_main
#include "../tiledTensorCoreMM.cu"
#undef main

// NOTE: M, N, K are macros from the included files - use lower-case names here.

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            printf("CUDA error '%s' at %s:%d\n", cudaGetErrorString(err_),      \
                   __FILE__, __LINE__);                                         \
            exit(1);                                                            \
        }                                                                       \
    } while (0)
#define CUBLAS_CHECK(call)                                                      \
    do {                                                                        \
        cublasStatus_t s_ = (call);                                             \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                      \
            printf("cuBLAS error %d at %s:%d\n", (int)s_, __FILE__, __LINE__);  \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

struct Config { const char *group; int m, n, k; };

// All dimensions are multiples of 128 so that the Tensor Core kernel
// (128x128x32 tiles, no bounds checks) can run every configuration.
static const Config CONFIGS[] = {
    // --- square (12) -------------------------------------------------
    {"square", 256, 256, 256},     {"square", 512, 512, 512},
    {"square", 768, 768, 768},     {"square", 1024, 1024, 1024},
    {"square", 1536, 1536, 1536},  {"square", 2048, 2048, 2048},
    {"square", 2560, 2560, 2560},  {"square", 3072, 3072, 3072},
    {"square", 4096, 4096, 4096},  {"square", 5120, 5120, 5120},
    {"square", 6144, 6144, 6144},  {"square", 8192, 8192, 8192},
    // --- rectangular (10) --------------------------------------------
    {"rect", 2048, 2048, 4096},    {"rect", 4096, 4096, 1024},
    {"rect", 1024, 1024, 8192},    {"rect", 8192, 1024, 1024},
    {"rect", 1024, 8192, 1024},    {"rect", 4096, 1024, 4096},
    {"rect", 1024, 4096, 4096},    {"rect", 8192, 8192, 256},
    {"rect", 256, 256, 8192},      {"rect", 3072, 768, 3072},
    // --- LLM layers, Llama-3-8B (hidden 4096, FFN 14336), M = tokens (8)
    {"llm", 128, 4096, 4096},      {"llm", 128, 14336, 4096},
    {"llm", 512, 4096, 4096},      {"llm", 512, 14336, 4096},
    {"llm", 512, 4096, 14336},     {"llm", 2048, 4096, 4096},
    {"llm", 2048, 14336, 4096},    {"llm", 2048, 4096, 14336},
};
static const int NUM_CONFIGS = sizeof(CONFIGS) / sizeof(CONFIGS[0]);

// Deterministic pseudo-random values in [-1, 1], rounded to FP16 so that the
// FP32 and FP16 kernels multiply exactly the same numbers.
__global__ void initInputs(float *x32, half *x16, size_t count, unsigned seed) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < count) {
        unsigned h = (unsigned)i * 2654435761u ^ seed;
        h ^= h >> 15; h *= 2246822519u; h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
        float v = (h & 0xFFFFFF) / 8388607.5f - 1.0f;
        half hv = __float2half(v);
        x16[i] = hv;
        x32[i] = __half2float(hv);
    }
}

template <typename F>
static float timeKernel(F launch, double target_ms, int *iters_out) {
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s));
    CUDA_CHECK(cudaEventCreate(&e));
    launch();                                   // warm-up
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(s));             // one timed launch to size the loop
    launch();
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float one = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&one, s, e));
    int iters = (int)(target_ms / (one > 1e-3f ? one : 1e-3f));
    if (iters < 3) iters = 3;
    if (iters > 500) iters = 500;
    CUDA_CHECK(cudaEventRecord(s));
    for (int i = 0; i < iters; ++i) launch();
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total, s, e));
    CUDA_CHECK(cudaEventDestroy(s));
    CUDA_CHECK(cudaEventDestroy(e));
    *iters_out = iters;
    return total / iters;
}

// max |x - ref| / max |ref|
static double relErr(const float *d_x, const float *h_ref, float *h_tmp, size_t count) {
    CUDA_CHECK(cudaMemcpy(h_tmp, d_x, count * sizeof(float), cudaMemcpyDeviceToHost));
    double maxDiff = 0.0, maxRef = 0.0;
    for (size_t i = 0; i < count; ++i) {
        maxDiff = fmax(maxDiff, fabs((double)h_tmp[i] - h_ref[i]));
        maxRef = fmax(maxRef, fabs((double)h_ref[i]));
    }
    return maxDiff / (maxRef > 0 ? maxRef : 1.0);
}

static void launchTiledMM(float *a, float *b, float *c, int m, int k, int n) {
    dim3 block(TILE_WIDTH, TILE_WIDTH);
    dim3 grid((n + TILE_WIDTH - 1) / TILE_WIDTH, (m + TILE_WIDTH - 1) / TILE_WIDTH);
    tiledMatrixMul<<<grid, block>>>(a, b, c, m, k, n);
}
static void launchTensorCore(half *a, half *b, float *c, int m, int k, int n) {
    dim3 block(32, 8);
    dim3 grid(n / BLOCK_N, m / BLOCK_M);
    tiledTensorCoreMatrixMul<<<grid, block>>>(a, b, c, m, k, n);
}

int main(int argc, char **argv) {
    const bool profileMode = (argc > 1 && strcmp(argv[1], "--profile") == 0);
    const char *csvPath = (!profileMode && argc > 1) ? argv[1] : "sweep_results.csv";

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    // Allocate once for the largest configuration.
    size_t maxA = 0, maxB = 0, maxC = 0;
    for (int i = 0; i < NUM_CONFIGS; ++i) {
        const Config &c = CONFIGS[i];
        if ((size_t)c.m * c.k > maxA) maxA = (size_t)c.m * c.k;
        if ((size_t)c.k * c.n > maxB) maxB = (size_t)c.k * c.n;
        if ((size_t)c.m * c.n > maxC) maxC = (size_t)c.m * c.n;
    }
    float *a32, *b32, *c32, *cOut;
    half *a16, *b16;
    CUDA_CHECK(cudaMalloc(&a32, maxA * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&b32, maxB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&a16, maxA * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&b16, maxB * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&c32, maxC * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&cOut, maxC * sizeof(float)));
    float *hRef = (float *)malloc(maxC * sizeof(float));
    float *hTmp = (float *)malloc(maxC * sizeof(float));

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));   // no TF32 for SGEMM
    const float alpha = 1.0f, beta = 0.0f;

    // Global warm-up so the GPU clock has ramped before the first measurement.
    if (!profileMode) {
        initInputs<<<(unsigned)((maxA + 255) / 256), 256>>>(a32, a16, maxA, 1u);
        initInputs<<<(unsigned)((maxB + 255) / 256), 256>>>(b32, b16, maxB, 2u);
        int it;
        timeKernel([&] { launchTensorCore(a16, b16, cOut, 4096, 4096, 4096); }, 1000.0, &it);
    }

    FILE *csv = NULL;
    if (!profileMode) {
        csv = fopen(csvPath, "w");
        if (!csv) { printf("cannot open %s\n", csvPath); return 1; }
        fprintf(csv, "gpu,group,m,n,k,gflop,t_tiledMM_ms,t_tensorCore_ms,t_cublasSgemm_ms,"
                     "t_cublasHgemm_ms,tflops_tiledMM,tflops_tensorCore,tflops_cublasSgemm,"
                     "tflops_cublasHgemm,speedup_tc_vs_tiledMM,speedup_cublas_tc_vs_fp32,"
                     "relerr_tensorCore,relerr_cublasSgemm,relerr_cublasHgemm\n");
        printf("\n%-7s %6s %6s %6s | %9s %9s %9s %9s | %8s %8s | %s\n", "group", "m", "n", "k",
               "tiledMM", "TC kernel", "cuBLAS32", "cuBLAS16", "TC/tiled", "cuB16/32", "rel.err TC");
    }

    for (int ci = 0; ci < NUM_CONFIGS; ++ci) {
        const Config cfg = CONFIGS[ci];
        const int m = cfg.m, n = cfg.n, k = cfg.k;
        const size_t ca = (size_t)m * k, cb = (size_t)k * n, cc = (size_t)m * n;
        const double gflop = 2.0 * m * n * (double)k / 1e9;
        initInputs<<<(unsigned)((ca + 255) / 256), 256>>>(a32, a16, ca, 1234u + ci);
        initInputs<<<(unsigned)((cb + 255) / 256), 256>>>(b32, b16, cb, 5678u + ci);
        CUDA_CHECK(cudaDeviceSynchronize());

        if (profileMode) {           // exactly one launch of each kernel, in this order
            launchTiledMM(a32, b32, c32, m, k, n);
            launchTensorCore(a16, b16, cOut, m, k, n);
            CUDA_CHECK(cudaDeviceSynchronize());
            printf("profiled config %2d: %s %d x %d x %d\n", ci, cfg.group, m, n, k);
            continue;
        }

        const double target = 300.0;   // ms of measurement per kernel and config
        int it;
        float tTiled = timeKernel([&] { launchTiledMM(a32, b32, c32, m, k, n); }, target, &it);
        CUDA_CHECK(cudaMemcpy(hRef, c32, cc * sizeof(float), cudaMemcpyDeviceToHost));  // reference

        float tTC = timeKernel([&] { launchTensorCore(a16, b16, cOut, m, k, n); }, target, &it);
        double eTC = relErr(cOut, hRef, hTmp, cc);

        // cuBLAS (column-major): row-major C = A*B  <=>  C^T = B^T * A^T
        float tS = timeKernel([&] {
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
                                     b32, n, a32, k, &beta, cOut, n));
        }, target, &it);
        double eS = relErr(cOut, hRef, hTmp, cc);

        float tH = timeKernel([&] {
            CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
                                      b16, CUDA_R_16F, n, a16, CUDA_R_16F, k, &beta,
                                      cOut, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }, target, &it);
        double eH = relErr(cOut, hRef, hTmp, cc);

        auto tf = [&](float ms) { return gflop / ms; };   // GFLOP / ms = TFLOP/s
        fprintf(csv, "\"%s\",%s,%d,%d,%d,%.4f,%.5f,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3e,%.3e,%.3e\n",
                prop.name, cfg.group, m, n, k, gflop, tTiled, tTC, tS, tH, tf(tTiled), tf(tTC), tf(tS),
                tf(tH), tTiled / tTC, tS / tH, eTC, eS, eH);
        fflush(csv);
        printf("%-7s %6d %6d %6d | %8.3fms %8.3fms %8.3fms %8.3fms | %7.2fx %7.2fx | %.1e\n", cfg.group,
               m, n, k, tTiled, tTC, tS, tH, tTiled / tTC, tS / tH, eTC);
    }

    if (csv) { fclose(csv); printf("\nResults written to %s\n", csvPath); }
    cublasDestroy(handle);
    cudaFree(a32); cudaFree(b32); cudaFree(a16); cudaFree(b16); cudaFree(c32); cudaFree(cOut);
    free(hRef); free(hTmp);
    return 0;
}
