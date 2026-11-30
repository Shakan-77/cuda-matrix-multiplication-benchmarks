# Tiled Tensor Core GEMM: what was wrong, the fix, and the results

GEMM: C (2048×2048, FP32) = A (2048×4096, FP16) × B (4096×2048, FP16). The GPU is an RTX 4050 Laptop (sm_89).

## 1. Was the original `tiledTensorCoreMM.cu` working?

**No, the file as it stood did not compile.** It contained an unfinished extra kernel, `tiledMatrixMul`, with two errors:

```
error: identifier "TILE_WIDTH" is undefined
error: no instance of "wmma::load_matrix_sync" matches (fragment<half>, float(*)[16], int)
```

The second kernel in the file, `tiledTensorCoreMatrixMul`, was logically correct. The 9.29 ms in `profile_tiledTensorCoreMM.ncu-rep` came from an older build that contained only that kernel. It produced correct results but was **slower than the simple `tensorCoreMM.cu`**. That original kernel is preserved as `tiledTensorCoreV1` inside `benchmark_tensor.cu`.

`tiledTensorCoreMM.cu` now holds a new, working, optimised kernel.

## 2. Results

`benchmark_tensor.exe 100 300` runs every kernel on the **same random inputs**: 300 warm-up launches, then the average of 100 launches. Every kernel is checked against an FP32 CUDA-core reference. The numbers below are typical of three repeat runs.

| Kernel | Time (ms) | TFLOPS | vs `tensorCoreMM` | max \|error\| |
|---|---|---|---|---|
| `tensorCoreMM` (simple WMMA) | 5.70 | 6.0 | 1.00× | 1.3e-3 ✔ |
| tiled v1 (your original) | 8.05 | 4.3 | **0.71×** | 1.3e-3 ✔ |
| **tiled v2 (new `tiledTensorCoreMM.cu`)** | **1.41** | **24.3** | **4.04×** | 1.3e-3 ✔ |
| cuBLAS `cublasGemmEx` (reference) | 1.33 | 25.7 | 4.27× | 1.3e-3 ✔ |

The new kernel runs at **94% of cuBLAS speed**.

### Nsight Compute (`profile_tensorCompare.ncu-rep`, clock locked at 2.13 GHz)

| Metric | simple WMMA | tiled v1 | **tiled v2** | cuBLAS |
|---|---|---|---|---|
| Duration (ms) | 6.93 | 9.24 | **1.71** | 1.62 |
| **Tensor Core throughput (% of FP16→FP32 peak)** | 22.7 | 17.0 | **92.0** | 97.3 |
| L1/TEX throughput (%) | **99.9** (saturated) | 50.4 | 35.1 | 29.2 |
| L2 read traffic (GB) | 3.92 | 1.54 | 0.81 | 0.54 |
| Executed warp instructions (M) | 185 | 823 | **32** | 25 |
| Shared-memory bank conflicts | 0 | **67.1 M** | 13 k | 11 k |
| Main warp stall | long scoreboard (41 cyc) + MIO throttle | long scoreboard | **math-pipe throttle** | math-pipe throttle |
| Registers / threads per block | 34 / 128 | 27 / 128 | 127 / 256 | 234 / 128 |

The most telling row is the main warp stall. The new kernel and cuBLAS are mostly stalled on **"math pipe throttle"**, meaning warps are waiting because the **Tensor Cores themselves are busy**, which is where a GEMM should be. The two older kernels are stalled waiting for memory.

## 3. Why the original tiled kernel was slower than the simple one

1. **12-way shared-memory bank conflicts (67 M of them).** The rows of `sh_a[32][16]` are 32 bytes apart, so `load_matrix_sync` (which compiles to `ldmatrix`) reads 8 rows that fall on the same banks.
2. **Scalar copies with heavy index arithmetic.** Each thread copied 2-byte elements using `/` and `%` per element, which works out to 823 M instructions, 4.5× more than the simple kernel.
3. **Very little work per barrier.** There were two `__syncthreads()` for each single `mma_sync`, so loading, waiting and computing were completely serial.
4. **Little reuse.** In a 32×32 block tile each staged element is reused only twice, which is no better than what the L1 cache already gave the simple kernel for free.

Shared-memory tiling is not automatically faster. It only pays off when the tile is large and conflict-free and the loads overlap with computation.

## 4. What the new kernel does differently

| Change | Effect |
|---|---|
| **128×128 block tile, 64×32 warp tile** (8 warps, each with 4×2 = 8 accumulator fragments) | Each A fragment is reused 2× and each B fragment 4× straight from registers, and each staged element feeds several warps. Arithmetic intensity against L2 rises from about 8 FLOP/byte to about 64 FLOP/byte. |
| **16-byte asynchronous copies** (`__pipeline_memcpy_async`, which compiles to `cp.async` / `LDGSTS.BYPASS.128`; sm_80+) | One instruction moves 8 halves without passing through registers. Instruction count drops from 185 M to 32 M. |
| **2-stage pipeline** | Tile *k+1* is loading while tile *k* is multiplied. With 37.9 KB of shared memory per block, **two blocks fit per SM**. In the sweep, 2 stages beat 3–4 stages (1.41 ms vs. 1.65 ms) because the extra resident block hides latency better than a deeper pipeline. |
| **+8 half padding per shared-memory row** | Row pitch becomes 80 B and 272 B, so the 8 rows read by each `ldmatrix` land on different banks: 67 M conflicts down to 13 k. |
| **BK = 32** | 16 `mma_sync` per warp between barriers instead of 1. |

Measured tile and stage sweep (`-DTC_STAGES -DTC_BM -DTC_BN -DTC_BK`, ms):

| Stages | BM×BN×BK | ms |
|---|---|---|
| **2** | **128×128×32** | **1.41** |
| 2 | 64×128×32 | 1.40 |
| 3 | 64×128×32 | 1.45 |
| 2 | 128×128×64 | 1.59 |
| 3 | 128×64×32 | 1.63 |
| 3 / 4 | 128×128×32 | 1.65 |

## 5. Is it possible to beat `tensorCoreMM.cu`? Yes, and why

**Yes, by about 4×, as shown above.** The simple kernel did not lack math hardware. It **could not feed the Tensor Cores**:

- Each warp loads its own 16×16 A and B fragments **directly from global memory** for every `mma_sync`. That is 1 KB of loads for 8,192 FLOPs (about 8 FLOP/byte), with no data shared between warps except by luck in the L1 cache.
- Result: **L1 throughput is at 99.9%** while the **Tensor Cores are active only 23% of the time**, and warps spend most of their cycles waiting on loads (long-scoreboard stalls).

The Tensor Cores on this GPU can sustain about 21.8 TFLOPS (FP16 inputs, FP32 accumulate, at 2.13 GHz). To run at that rate they need operands far faster than one global load per MMA can deliver. Tiling solves this by **reusing each loaded byte many times** from shared memory and registers, so the memory system only has to supply a fraction of the data. Once that is done, the limiter becomes the Tensor Core itself, and the profiler confirms it (92% of peak, math-pipe stalls).

## 6. How much further can it go?

- **Hard ceiling:** 34.36 GFLOP ÷ 21.8 TFLOPS ≈ **1.58 ms** at 2.13 GHz. No kernel can go below the Tensor Core peak at a given clock. The new kernel (1.71 ms locked) is at 92% of it and cuBLAS at 97%.
- **The remaining ~6% gap to cuBLAS** comes from techniques the WMMA API cannot express. cuBLAS uses PTX `mma.sync`/`ldmatrix` with swizzled (XOR) shared-memory layouts instead of padding, larger per-warp tiles (234 registers per thread), more pipeline stages, and fewer barriers. Closing it would mean moving from WMMA to inline-PTX `mma.sync`, or to CUTLASS.
- **Beyond this GPU:** going faster requires different hardware or precision: FP16 accumulation (2× rate), FP8 (Ada supports FP8 Tensor Cores), or Hopper/Blackwell features such as TMA, `wgmma`/`tcgen05` and TMEM.

## Files

| File | Purpose |
|---|---|
| `tiledTensorCoreMM.cu` | New working kernel, written in the same style as the original file (1 warm-up launch, then the average of 10 runs; same 1.0/2.0 check) |
| `benchmark_tensor.cu` | Side-by-side benchmark of all four kernels: `nvcc -arch=sm_89 -O3 benchmark_tensor.cu -lcublas -o benchmark_tensor.exe` |
| `profile_tensorCompare.ncu-rep` | Nsight Compute report of all four kernels plus the reference kernel |
