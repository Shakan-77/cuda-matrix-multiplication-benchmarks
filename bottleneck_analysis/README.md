# Bottleneck analysis: tiledMM vs tiledTensorCoreMM (30 configurations)

| File | Purpose |
|---|---|
| `bottleneck_sweep.cu` | Times `tiledMM` (FP32, CUDA cores), `tiledTensorCoreMM` (FP16 → FP32, Tensor Cores), cuBLAS SGEMM (FP32, CUDA cores) and cuBLAS GemmEx (FP16, Tensor Cores) on 30 matrix shapes, and checks the results. The two kernels are taken unchanged from `../tiledMM.cu` and `../tiledTensorCoreMM.cu`. |
| `analyze.py` | Turns `sweep_results.csv` and `profile_sweep.ncu-rep` into `metrics_per_config.csv`, `summary.txt` and figures. |
| `run_sweep.sh` / `run_sweep.bat` | Build, sweep, profile and analyse in one step (Linux / Windows). |
| `REPORT.md` | The bottleneck analysis and speed-up results. |
| `results/<gpu>/` | Raw and processed results for each GPU. |

## The 30 configurations
- **Square (12):** 256³ … 8192³.
- **Rectangular (10):** tall, wide, deep-K and shallow-K shapes.
- **LLM (8):** Llama-3-8B projection and FFN layers (hidden size 4096, FFN size 14336) with 128, 512 and 2048 tokens.

Every dimension is a multiple of 128, which the Tensor Core kernel requires.

## Running on the lab's B200 / GB200

1. Copy the whole `CUDA programs` folder to the lab machine. The sweep includes `../tiledMM.cu` and `../tiledTensorCoreMM.cu`.
2. Check the tools: `nvcc --version` must show CUDA **12.8 or newer**, since earlier versions can't build for B200 (`sm_100`). Nsight Compute (`ncu`) **2025.1 or newer** is needed for the profile, and `python3` with `matplotlib` is optional.
3. Pick an idle GPU. A B200 node usually has 8 GPUs shared by several people, and a busy GPU makes the timings meaningless. Run `nvidia-smi`, choose a GPU with no processes and 0% utilisation, and pass its index in `CUDA_VISIBLE_DEVICES`.
4. Run (GPU 3 as an example):
   ```bash
   cd "CUDA programs/bottleneck_analysis"
   chmod +x run_sweep.sh
   CUDA_VISIBLE_DEVICES=3 ./run_sweep.sh b200
   ```
   - The timing sweep takes a few minutes, and the Nsight Compute profile 10–30 minutes.
   - **SLURM:** if the lab uses SLURM, run it inside a job, e.g. `srun --gres=gpu:1 --time=01:00:00 ./run_sweep.sh b200`. SLURM sets `CUDA_VISIBLE_DEVICES` for you.
   - **`ERR_NVGPUCTRPERM`:** if `ncu` reports this, run `sudo env "PATH=$PATH" CUDA_VISIBLE_DEVICES=3 ./run_sweep.sh b200`, or ask the administrator to allow GPU performance counters for users.
   - **No GPU at build time:** if the node you build on has no GPU visible, add `ARCH=sm_100` in front of the command.
5. Bring back the whole folder `results/b200/`. It holds the timings, the profile, the GPU and tool versions, and the list of profiler metrics this GPU supports. `python analyze.py results/b200` then produces the same tables and figures as for the RTX 4050.

The script keeps cuBLAS SGEMM as true FP32. It turns off TF32 and Blackwell's optional BF16x9 FP32 emulation, so the CUDA-core baseline is the same kind of baseline as on the RTX 4050. If a profiler metric name doesn't exist on B200, the script skips that metric, and `analyze.py` falls back to the B200 equivalent where there is one.

**What to expect on B200:**
- **The Tensor Core kernel will reach a much smaller share of peak.** `tiledTensorCoreMM` uses WMMA, which compiles to warp-level `mma.sync`. On B200 (`sm_100`), the full Tensor Core rate (about 8192 FP16 FLOP per clock per SM, 16× the RTX 4050's FP32-accumulate rate) needs the new `tcgen05.mma` instructions and Tensor Memory. cuBLAS uses `tcgen05`, so expect a much bigger gap between this kernel and cuBLAS than the 94% seen on the RTX 4050. That gap is itself a key Blackwell result.
- **The speed-up over `tiledMM` may still be large**, because `tiledMM` stays limited by shared-memory instruction issue on any GPU.
- **Many configurations won't fill the GPU.** B200 has 148 SMs against the RTX 4050's 20, so any shape with fewer than about 300 output tiles of 128×128 (2048×2048 and smaller, and the 128-token LLM shapes) launches fewer blocks than the GPU can run at once. The kernel fits 2 blocks per SM, which gives 296 slots on B200. The analysis reports these as "too few blocks to fill the GPU".
