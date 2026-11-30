#!/usr/bin/env bash
# =====================================================================
#  Run the 30-config tiledMM vs tiledTensorCoreMM sweep on a Linux machine
#  (e.g. the lab's B200 / GB200) and analyse it.
#
#  Usage (from anywhere; needs the whole "CUDA programs" folder):
#     ./run_sweep.sh [tag] [--no-profile]
#  e.g.  CUDA_VISIBLE_DEVICES=3 ./run_sweep.sh b200
#
#  Environment:
#     CUDA_VISIBLE_DEVICES  which GPU to use on a multi-GPU node (pick an idle one)
#     ARCH                  nvcc -arch value (default: native; use sm_100 on a node
#                           where no GPU is visible at build time)
#
#  Needs: CUDA Toolkit 12.8+ for Blackwell (nvcc, cuBLAS), optional Nsight
#  Compute 2025.1+ (ncu) for the bottleneck profile, optional python3 + matplotlib.
#  If ncu reports ERR_NVGPUCTRPERM, run with:  sudo env "PATH=$PATH" ./run_sweep.sh b200
# =====================================================================
set -e
cd "$(dirname "$0")"

TAG=${1:-$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' /' '__')}
OUT="results/$TAG"
ARCH=${ARCH:-native}
mkdir -p "$OUT"
# Keep cuBLAS SGEMM as true FP32 on CUDA cores: no TF32 and no Blackwell BF16x9 FP32 emulation.
export NVIDIA_TF32_OVERRIDE=0
unset CUBLAS_EMULATE_SINGLE_PRECISION CUBLAS_EMULATION_STRATEGY

echo "[1/4] Building (-arch=$ARCH)"
if ! nvcc -O3 -arch="$ARCH" bottleneck_sweep.cu -lcublas -o bottleneck_sweep; then
    echo "Build failed. If no GPU is visible on this node, run again with ARCH=sm_100 (B200/GB200)."
    exit 1
fi

echo "[2/4] Recording GPU information"
nvidia-smi > "$OUT/nvidia_smi.txt" 2>&1 || true
nvidia-smi --query-gpu=index,name,compute_cap,clocks.max.sm,memory.total,utilization.gpu,memory.used \
    --format=csv > "$OUT/gpu_info.csv" 2>&1 || true
nvcc --version > "$OUT/nvcc_version.txt" 2>&1 || true
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<not set, GPU 0>}" >> "$OUT/gpu_info.csv"
BUSY=$(nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader 2>/dev/null || true)
if [ -n "$BUSY" ]; then
    echo "      WARNING: other processes are using GPUs on this node:"
    echo "$BUSY" | sed 's/^/        /'
    echo "      Timings are only valid on an idle GPU - set CUDA_VISIBLE_DEVICES to a free one."
fi

echo "[3/4] Timing sweep (30 configurations, a few minutes)"
./bottleneck_sweep "$OUT/sweep_results.csv" | tee "$OUT/sweep_log.txt"

if [ "$2" != "--no-profile" ] && command -v ncu > /dev/null; then
    echo "[4/4] Nsight Compute profile of both kernels on every configuration (can take 10-30 min)"
    ncu --version > "$OUT/ncu_version.txt" 2>&1 || true
    SECTIONS="--section SpeedOfLight --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis \
--section MemoryWorkloadAnalysis_Tables --section Occupancy --section WarpStateStats \
--section SchedulerStats --section InstructionStats --section LaunchStats"
    METRICS="sm__pipe_tensor_op_hmma_cycles_active_v2.avg.pct_of_peak_sustained_active,\
sm__pipe_tensor_cycles_active_v2.avg.pct_of_peak_sustained_active,\
sm__ops_path_tensor_src_fp16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed,\
sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active,\
sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active,\
sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active,\
smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,smsp__inst_executed_op_shared_ld.sum,\
smsp__inst_executed_op_global_ld.sum,smsp__inst_executed_op_ldgsts.sum,smsp__inst_executed_op_ldsm.sum,\
dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared.sum"
    # Metric names differ between GPU generations: keep only those this GPU has.
    ncu --query-metrics > "$OUT/ncu_available_metrics.txt" 2>&1 || true
    if grep -q "^dram__bytes_read " "$OUT/ncu_available_metrics.txt"; then
        KEEP=""
        for m in $(echo "$METRICS" | tr ',' ' '); do
            if grep -q "^${m%%.*} " "$OUT/ncu_available_metrics.txt"; then
                KEEP="$KEEP,$m"
            else
                echo "      metric not available on this GPU, skipped: $m"
            fi
        done
        METRICS=${KEEP#,}
    fi
    if ! ncu -k "regex:^tiled" $SECTIONS --metrics "$METRICS" -o "$OUT/profile_sweep" -f \
            ./bottleneck_sweep --profile > "$OUT/ncu_log.txt" 2>&1; then
        echo "      profiling with the extra metrics failed - retrying with standard sections only"
        ncu -k "regex:^tiled" $SECTIONS -o "$OUT/profile_sweep" -f \
            ./bottleneck_sweep --profile > "$OUT/ncu_log.txt" 2>&1 || echo "      ncu failed, see $OUT/ncu_log.txt"
    fi
else
    echo "[4/4] Skipping Nsight Compute profile"
fi

if command -v python3 > /dev/null; then
    python3 analyze.py "$OUT" || echo "analysis failed (needs matplotlib) - send the $OUT folder instead"
fi
echo "Done. Results are in $OUT"
