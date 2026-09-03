# CUDA Matrix Multiplication Benchmarks

Four CUDA matrix-multiplication implementations, progressing from a naive baseline to Tensor Core acceleration:

- `naiveMMwoCoalc.cu`: naive multiplication with non-coalesced access mapping
- `naiveMM.cu`: naive multiplication with coalesced access mapping
- `tiledMM.cu`: shared-memory tiled multiplication
- `tensorCoreMM.cu`: WMMA Tensor Core multiplication using FP16 inputs and FP32 accumulation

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
```

On the original Windows setup, `run.bat <program-name>` builds and runs a selected program, for example:

```bat
run naiveMM
```

## Profiling

Nsight Compute reports are intentionally excluded from version control because they are large generated artifacts. Use `profile.bat <program-name>` locally after building the executable.
