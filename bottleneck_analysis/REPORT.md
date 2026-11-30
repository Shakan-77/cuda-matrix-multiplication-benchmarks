# Bottleneck Analysis: `tiledMM` vs `tiledTensorCoreMM` (30 configurations)

**GPU:** NVIDIA GeForce RTX 4050 Laptop (Ada Lovelace, sm_89, 20 SMs, 24 MB L2, 96-bit GDDR6). CUDA 13.3, Nsight Compute 2026.2.1.

**Kernels compared.** Both use shared-memory tiling and are taken unchanged from the project:

| | `tiledMM.cu` | `tiledTensorCoreMM.cu` |
|---|---|---|
| Math unit | CUDA cores (`FFMA`) | Tensor Cores (`HMMA` via WMMA) |
| Data type | FP32 in, FP32 accumulate | FP16 in, FP32 accumulate |
| Block tile | 16×16, BK = 16 | 128×128, BK = 32 |
| Work per thread / warp | 1 output element per thread | 64×32 outputs per warp (8 fragments) |
| Global → shared | 1 float per thread, synchronous | 16-byte async copies, double-buffered |
| Threads / block | 256 | 256 |

**Method.**
- **Timing:** `bottleneck_sweep.exe` times each kernel for about 300 ms per configuration after a warm-up, at the GPU's normal boost clock.
- **Profiling:** Nsight Compute profiles one launch per kernel per configuration (60 launches), with the clock locked at 2.13 GHz.
- **References:** cuBLAS SGEMM (FP32, CUDA cores only, TF32 off) and cuBLAS GemmEx (FP16 → FP32, Tensor Cores) are timed as well.
- **Correctness:** every Tensor Core result is checked against `tiledMM`. The maximum relative error is 3.0e-5.

Raw data is in [`results/rtx4050/`](results/rtx4050/): `sweep_results.csv`, `metrics_per_config.csv`, `summary.txt`, `profile_sweep.ncu-rep`, and the figures below.

---

## 1. How much speed-up do the Tensor Cores give?

| Comparison | Geomean | Range | Meaning |
|---|---|---|---|
| **`tiledTensorCoreMM` vs `tiledMM`** (all 30) | **18.2×** | 2.5× – 24.2× | What switching your kernel to Tensor Cores gave |
| `tiledTensorCoreMM` vs `tiledMM` (23 configs ≥ 10 GFLOP) | **21.7×** | 16.6× – 24.2× | Realistic, GPU-filling sizes |
| `tiledTensorCoreMM` vs cuBLAS SGEMM (best CUDA-core code) | 2.6× | 0.6× – 3.1× | Your Tensor Core kernel against NVIDIA's best FP32 library |
| **cuBLAS FP16-TC vs cuBLAS FP32** | **3.2×** | 2.0× – 3.6× | Gain from the Tensor Core *hardware* when both sides are fully optimised |

By shape group (TC kernel / `tiledMM`): square **16.9×**, rectangular **17.7×**, LLM layers **21.2×**.

Best throughput: `tiledMM` 1.07 TFLOPS, cuBLAS FP32 8.88 TFLOPS, `tiledTensorCoreMM` **23.4 TFLOPS**, cuBLAS FP16-TC 26.3 TFLOPS. The Tensor Core kernel runs at **87% of cuBLAS** speed (geomean over configs ≥ 10 GFLOP).

![Speed-up per configuration](results/rtx4050/fig_speedup.png)
![Throughput vs size](results/rtx4050/fig_tflops_vs_size.png)

### Where the ~20× comes from

Measured with the clock locked at 2.13 GHz:
- **FP32 CUDA-core peak:** 20 SMs × 128 lanes × 2 FLOP × 2.13 GHz = **10.9 TFLOPS**.
- **FP16→FP32 Tensor Core peak:** **21.8 TFLOPS**, read from the profiler's Tensor Core counter. That is **2× the FP32 peak**.

On the 23 large configurations:

$$
\text{speed-up} \;=\; \underbrace{\frac{21.8}{10.9}}_{\text{hardware peak ratio}=2.0}\;\times\;\underbrace{\frac{85.1\%}{8.0\%}}_{\text{efficiency ratio}=10.6}\;=\;21.4\times
$$

- `tiledMM` reaches only **8.0% of FP32 peak** on every configuration.
- `tiledTensorCoreMM` reaches **85% of Tensor Core peak**, and 88–90% on the largest shapes.

So only **2×** of the speed-up comes from the Tensor Cores being "faster maths units". The other **~10×** comes from the Tensor Core kernel avoiding the bottleneck that cripples `tiledMM`, explained in Sections 2–3. A fully optimised FP32 kernel (cuBLAS SGEMM, up to 8.9 TFLOPS, about 8× faster than `tiledMM`) shrinks the hardware-only gain to about **3×**. That is still more than 2×, because FP16 also halves the bytes moved, and an FP32 FFMA kernel can never quite reach its theoretical peak.

---

## 2. Bottleneck of `tiledMM`: load/store instruction issue (all 30 configs)

| Metric (configs ≥ 10 GFLOP, averaged) | `tiledMM` | `tiledTensorCoreMM` |
|---|---|---|
| Compute (SM) / Memory SOL | 95.8% / 95.8% | 42.7% / 57.6% |
| **LSU pipe utilisation** | **95.8%** | 21.1% |
| FMA pipe utilisation | 10.0% | 5.4% |
| Tensor pipe (FP16→FP32 ops, % of peak) | 0% | **85.4%** |
| Warp instructions (ratio) | **42×** more | 1× |
| FLOP per warp instruction | **16.7** | **703** |
| L2 traffic (ratio) | 10× more | 1× |
| DRAM traffic (ratio) | 12× more | 1× |
| Achieved occupancy | 99.7% | 32.2% |
| Warp cycles per issued instruction | 39.2 | 24.1 |
| Top stall reason (all 30 configs) | **MIO throttle** | **Math-pipe throttle** |

![Speed-of-Light map](results/rtx4050/fig_sol_map.png)

**Evidence that `tiledMM` is issue-bound, not math- or DRAM-bound:**
1. **LSU pipe 89–98%, FMA pipe only about 10%** on every configuration. The units that do the arithmetic are idle 90% of the time because the load/store unit is saturated.
2. **The top stall in all 30 configs is "MIO throttle"** (13–21 cycles per instruction), meaning the shared-memory instruction queue is full. "Barrier" (`__syncthreads`, about 6–8 cycles) and "long scoreboard" (waiting for global loads) follow.
3. **The profiler counts 1.25 shared-memory loads per FFMA.** In `sum += s_a[ty][i] * s_b[i][tx]`, the compiler packs four `s_a` values (the same for the whole row) into one 128-bit load (0.25 per FMA) but needs one load of `s_b` per FMA (1.0). Each thread computes **one** output, so nothing loaded is reused from registers.
4. **Throughput is flat at about 1.0 TFLOPS from 0.27 GFLOP to 1100 GFLOP.** It does not depend on problem size, cache behaviour or DRAM. For square sizes ≥ 2560, DRAM utilisation jumps from about 2% to 56%, because the matrices no longer fit in the 24 MB L2, yet the run time per FLOP **does not change**. Memory bandwidth is therefore not the limiter.
5. **Occupancy is 99.7%**, so this is not a latency-hiding problem either. Every SM is full of warps that are all waiting for the same saturated LSU/MIO path.

![Pipe utilisation](results/rtx4050/fig_pipes.png)
![Warp stall breakdown](results/rtx4050/fig_stalls.png)

---

## 3. Bottleneck of `tiledTensorCoreMM`: the Tensor Cores themselves

For all 30 configurations the top stall is **"math-pipe throttle"**: warps wait because the Tensor Core pipe is busy. A compute-bound GEMM should stall here. On large shapes the Tensor Cores deliver 85–90% of their peak while the LSU pipe sits at about 21%.

**How the Tensor Core kernel escapes the `tiledMM` bottleneck:**

| Mechanism | Effect measured |
|---|---|
| **One instruction does far more work.** A 16×16×16 `mma_sync` becomes 2 `HMMA.16816` instructions of 4,096 FLOP each, against 64 FLOP for one warp-wide `FFMA`. | **42× fewer instructions**, 703 vs 16.7 FLOP per instruction. The issue slots and the LSU pipe are no longer the limit. |
| **Wide operand loads.** Fragments come from shared memory through `ldmatrix` (`LDSM.x4`, 16 B per thread) instead of 4-byte `LDS`, and global data arrives in 16-byte async copies. | LSU pipe falls from 96% to 21%; "MIO throttle" disappears. |
| **Register-level reuse.** Each warp holds 8 accumulator fragments; each A fragment feeds 2 MMAs and each B fragment feeds 4. | Fewer shared-memory reads per FLOP. |
| **Bigger tiles and half-size data.** 128×128 block tiles with FP16 operands. | **10× less L2 traffic and 12× less DRAM traffic** for the same GEMM. |
| **Higher hardware peak.** FP16→FP32 Tensor Core throughput is twice the FP32 FFMA peak on this GPU. | The 2× factor in the equation above. |

![Instruction and traffic reduction](results/rtx4050/fig_reduction.png)

**Where the Tensor Core kernel falls short of 85–90%:**
- **Too few blocks to fill the GPU (5 configs).** At 128×128 per block, 256³ and 256×256×8192 launch only **4 blocks** for 20 SMs. 512³ launches 16, 768³ launches 36, and the 128-token LLM layer launches 32. With two blocks per SM, 40 blocks are needed to fill one wave. Tensor Core utilisation falls to 12–15% on the tiny shapes, which is why the speed-up there is only 2.5–3.8×. `tiledMM` uses 16×16 tiles and launches hundreds of blocks, so it fills the GPU even at 256³. Smaller tiles or split-K would fix this.
- **Wave quantisation.** 1024³ and 1024×1024×8192 launch 64 blocks, which is 1.6 waves. The second wave leaves 40% of the slots idle, so Tensor Core utilisation is about 66–70%.
- **Approaching the DRAM limit (6 configs).** When the FP16 matrices exceed the 24 MB L2 (e.g. 5120³: A and B are 50 MB each), DRAM utilisation reaches 84–87% and throughput drops from 23.4 to about 21.5 TFLOPS. The next optimisation would be thread-block swizzling (scheduling neighbouring tiles together for better L2 reuse) or larger tiles.
- **Occupancy is only 32%** (16 of 48 warps) because of 94 registers per thread and 37.9 KB of shared memory per block. This is deliberate: each warp has 8 independent MMAs in flight, so instruction-level parallelism replaces occupancy.

---

## 4. All 30 configurations

Times are at the boost clock (timing sweep). The Tensor Core percentages and bottlenecks come from the profile.

| # | Config (M×N×K) | tiledMM ms | TC kernel ms | **Speed-up** | cuBLAS TC / FP32 | TC % of TC peak | TC DRAM % | TC bottleneck |
|---|---|---|---|---|---|---|---|---|
| 1 | square 256×256×256 | 0.037 | 0.014 | **2.5×** | 2.02× | 12 | 11 | too few blocks to fill the GPU |
| 2 | square 512×512×512 | 0.258 | 0.020 | **12.8×** | 2.68× | 52 | 23 | too few blocks to fill the GPU |
| 3 | square 768×768×768 | 0.849 | 0.050 | **17.1×** | 2.89× | 69 | 21 | too few blocks to fill the GPU |
| 4 | square 1024×1024×1024 | 2.015 | 0.121 | **16.6×** | 2.88× | 66 | 15 | Tensor-Core math |
| 5 | square 1536×1536×1536 | 6.765 | 0.351 | **19.3×** | 3.04× | 78 | 12 | Tensor-Core math |
| 6 | square 2048×2048×2048 | 16.032 | 0.751 | **21.3×** | 3.31× | 86 | 13 | Tensor-Core math |
| 7 | square 2560×2560×2560 | 31.762 | 1.440 | **22.1×** | 3.40× | 88 | 14 | Tensor-Core math |
| 8 | square 3072×3072×3072 | 60.009 | 2.479 | **24.2×** | 3.39× | 88 | 14 | Tensor-Core math |
| 9 | square 4096×4096×4096 | 137.578 | 5.997 | **22.9×** | 3.39× | 88 | 67 | Tensor-Core math |
| 10 | square 5120×5120×5120 | 281.075 | 12.389 | **22.7×** | 3.47× | 89 | 86 | Tensor-Core math (DRAM near limit) |
| 11 | square 6144×6144×6144 | 496.304 | 21.687 | **22.9×** | 3.49× | 89 | 87 | Tensor-Core math (DRAM near limit) |
| 12 | square 8192×8192×8192 | 1158.483 | 50.330 | **23.0×** | 3.43× | 90 | 87 | Tensor-Core math (DRAM near limit) |
| 13 | rect 2048×2048×4096 | 34.308 | 1.492 | **23.0×** | 3.43× | 87 | 14 | Tensor-Core math |
| 14 | rect 4096×4096×1024 | 32.164 | 1.503 | **21.4×** | 3.30× | 87 | 21 | Tensor-Core math |
| 15 | rect 1024×1024×8192 | 16.922 | 0.931 | **18.2×** | 3.25× | 70 | 20 | Tensor-Core math |
| 16 | rect 8192×1024×1024 | 16.122 | 0.765 | **21.1×** | 3.32× | 86 | 24 | Tensor-Core math |
| 17 | rect 1024×8192×1024 | 17.343 | 0.759 | **22.8×** | 3.35× | 86 | 29 | Tensor-Core math |
| 18 | rect 4096×1024×4096 | 32.103 | 1.492 | **21.5×** | 3.35× | 87 | 15 | Tensor-Core math |
| 19 | rect 1024×4096×4096 | 34.446 | 1.526 | **22.6×** | 3.41× | 87 | 65 | Tensor-Core math |
| 20 | rect 8192×8192×256 | 32.120 | 1.719 | **18.7×** | 3.18× | 82 | 72 | Tensor-Core math |
| 21 | rect 256×256×8192 | 1.089 | 0.284 | **3.8×** | 3.12× | 15 | 13 | too few blocks to fill the GPU |
| 22 | rect 3072×768×3072 | 14.762 | 0.754 | **19.6×** | 3.12× | 79 | 16 | Tensor-Core math |
| 23 | llm 128×4096×4096 | 4.235 | 0.243 | **17.4×** | 2.34× | 67 | 62 | too few blocks to fill the GPU |
| 24 | llm 128×14336×4096 | 15.926 | 0.742 | **21.5×** | 2.50× | 81 | 76 | Tensor-Core math |
| 25 | llm 512×4096×4096 | 17.194 | 0.816 | **21.1×** | 3.23× | 80 | 60 | Tensor-Core math |
| 26 | llm 512×14336×4096 | 63.841 | 2.882 | **22.2×** | 3.36× | 87 | 83 | Tensor-Core math (DRAM near limit) |
| 27 | llm 512×4096×14336 | 61.505 | 2.962 | **20.8×** | 3.49× | 81 | 74 | Tensor-Core math |
| 28 | llm 2048×4096×4096 | 68.966 | 3.046 | **22.6×** | 3.42× | 88 | 66 | Tensor-Core math |
| 29 | llm 2048×14336×4096 | 254.980 | 11.193 | **22.8×** | 3.38× | 89 | 85 | Tensor-Core math (DRAM near limit) |
| 30 | llm 2048×4096×14336 | 246.575 | 11.301 | **21.8×** | 3.59× | 88 | 84 | Tensor-Core math (DRAM near limit) |

`tiledMM` is limited by **LSU / shared-memory instruction issue** in all 30 configurations, at about 8% of FP32 peak.

---

## 5. Conclusions

1. **Tensor Cores make this GEMM 18× faster on average (22× on large shapes) than the shared-memory FP32 kernel.** About 2× is the hardware peak ratio; the rest comes from removing `tiledMM`'s instruction-issue bottleneck.
2. **`tiledMM` is load/store-issue bound everywhere.** It needs 1.25 shared-memory loads per FMA and computes one output per thread, so the LSU pipe saturates at about 96% while the FP32 units sit at 10%. Making it faster requires **register tiling** (each thread computing 4×4 or 8×8 outputs), not more memory bandwidth.
3. **`tiledTensorCoreMM` is Tensor-Core bound** (math-pipe throttle in all 30 configs, 85–90% of peak on large shapes). Its remaining losses are **GPU under-fill on small shapes**, **wave quantisation**, and **DRAM pressure on very large shapes**.
4. **The fair hardware-only gain is about 3×** (cuBLAS FP16 Tensor Cores vs cuBLAS FP32). The extra factor in our comparison measures how much easier it is to approach peak with Tensor Cores than with scalar FFMAs.
5. **Precision cost:** the inputs are FP16. Here they were chosen to be FP16-representable, so the error stayed at 3e-5. With arbitrary FP32 data, FP16 rounding would add relative errors of about 1e-3, so the speed-up comes with a precision trade-off.

## 6. Limitations
- **Timing vs profiling clocks.** The laptop GPU's boost clock varies with temperature and power, so timing-sweep numbers can vary by a few percent between runs. Profiler numbers are taken at a locked 2.13 GHz and are directly comparable with each other.
- **Different inputs.** `tiledMM` reads FP32 inputs, which is twice the bytes of the FP16 inputs used by the Tensor Core kernel. This is the realistic comparison, since FP16 inputs are what Tensor Cores require, but it is not a pure "same data, different unit" test.
- **One GPU.** The results apply to one consumer Ada GPU. Section 7 explains how to repeat the study on the lab's Blackwell GPU.

## 7. Repeating on the lab's Blackwell GPU
See [`README.md`](README.md). Copy the whole `CUDA programs` folder and run `./run_sweep.sh blackwell`. Interesting things to look for:
- **Datacenter Blackwell (B200):** WMMA compiles to warp-level `mma.sync`, while full Tensor Core speed on B200 needs `tcgen05.mma` with Tensor Memory. Expect `tiledTensorCoreMM` to reach a much **lower fraction of peak** than on the RTX 4050, and a much larger gap to cuBLAS, which uses `tcgen05`. That gap directly measures the value of the new Blackwell Tensor Core path.
- **Consumer Blackwell (RTX 50-series):** `mma.sync` remains the main path, so the results should resemble the RTX 4050 at higher absolute speed.
- `tiledMM` should again be LSU-bound, since its bottleneck does not depend on the architecture.
