# CUDA Matrix Multiplication Benchmarks

CUDA matrix-multiplication implementations, progressing from a naive baseline to Tensor Core acceleration:

- `naiveMMwoCoalc.cu`: naive multiplication with non-coalesced access mapping
- `naiveMM.cu`: naive multiplication with coalesced access mapping
- `tiledMM.cu`: shared-memory tiled multiplication
- `tensorCoreMM.cu`: WMMA Tensor Core multiplication using FP16 inputs and FP32 accumulation
- `tiledTensorCoreMM.cu`: tiled WMMA Tensor Core multiplication (128x128 tiles, cp.async pipeline, padded shared memory); about 4x faster than `tensorCoreMM.cu`
- `benchmark_tensor.cu`: side-by-side benchmark of the Tensor Core kernels and cuBLAS (build with `-lcublas`); results in `TILED_TENSOR_CORE_RESULTS.md`
- `bottleneck_analysis/`: 30-configuration bottleneck study of `tiledMM` vs `tiledTensorCoreMM` with Nsight Compute (see `bottleneck_analysis/REPORT.md`), plus scripts to repeat it on another GPU
- `report/`: B.Tech project report in LaTeX (`main.tex`, figures, data and the script that builds them from the Nsight Compute reports)
- `poster/`: project poster (`poster.pdf`, 42 x 21 in), its HTML source and the script that draws its charts

## Results (RTX 4050 Laptop GPU, Ada, sm_89)

| Kernel | Time (ms) | GFLOP/s | Speed-up vs. naive |
|---|---|---|---|
| `naiveMMwoCoalc` | 225.8 | 152 | 1.0x |
| `naiveMM` | 53.1 | 647 | 4.3x |
| `tiledMM` | 39.4 | 871 | 5.7x |
| `tensorCoreMM` (WMMA) | 7.04 | 4,881 | 32x |
| `tiledTensorCoreMM` | 1.81 | 19,004 | 125x |

Times are Nsight Compute kernel durations for M = 2048, K = 4096, N = 2048. Over 30 matrix shapes, `tiledTensorCoreMM` is 18.2x faster than `tiledMM` (geometric mean; 21.7x on shapes of 10 GFLOP or more) and reaches 85-90% of the Tensor Core peak on large shapes, while `tiledMM` is limited by shared-memory load instructions at about 8% of the FP32 peak.

Each program multiplies an `M x K` matrix by a `K x N` matrix with:

```text
M = 2048, K = 4096, N = 2048
```

The inputs are initialized to `1.0` and `2.0`, and each program verifies the expected output of `8192.0` while reporting GPU kernel time.

## Requirements

- NVIDIA GPU with CUDA support
- CUDA Toolkit with `nvcc`
- MSVC host compiler on Windows
- Tensor Core-capable GPU for `tensorCoreMM.cu`

The provided commands target NVIDIA architecture `sm_89`. Change the architecture flag in `run.bat` or your command if your GPU requires a different compute capability.

## Build and run

From a Visual Studio developer shell in this directory:

```bat
nvcc -arch=sm_89 naiveMMwoCoalc.cu -o naiveMMwoCoalc.exe
naiveMMwoCoalc.exe

nvcc -arch=sm_89 naiveMM.cu -o naiveMM.exe
naiveMM.exe

nvcc -arch=sm_89 tiledMM.cu -o tiledMM.exe
tiledMM.exe

nvcc -arch=sm_89 tensorCoreMM.cu -o tensorCoreMM.exe
tensorCoreMM.exe

nvcc -arch=sm_89 -O3 tiledTensorCoreMM.cu -o tiledTensorCoreMM.exe
tiledTensorCoreMM.exe
```

On the original Windows setup, `run.bat <program-name>` builds and runs a selected program, for example:

```bat
run naiveMM
```

## Profiling

Nsight Compute reports are intentionally excluded from version control because they are large generated artifacts. Use `profile.bat <program-name>` locally after building the executable. The metrics extracted from them are kept as CSV files (`report/data/metrics.csv`, `bottleneck_analysis/results/rtx4050/*.csv`).

## Report and poster

- Report: upload the `report/` folder to Overleaf (or run `pdflatex main` twice). `python report/scripts/build_figures.py` rebuilds its figures from the `.ncu-rep` files.
- Poster: `poster/poster.pdf`. After editing `poster/poster.html`, `python poster/make_figures.py` redraws the charts, and printing the page to PDF from Chrome or Edge (no margins, background graphics on) regenerates the poster.
