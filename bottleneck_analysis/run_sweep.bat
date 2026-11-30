@echo off
rem =====================================================================
rem  Run the 30-config tiledMM vs tiledTensorCoreMM sweep on Windows and
rem  analyse it.   Usage:  run_sweep.bat [tag] [--no-profile]
rem  Needs nvcc + cuBLAS, optional Nsight Compute and python + matplotlib.
rem =====================================================================
setlocal
cd /d "%~dp0"
set TAG=%~1
if "%TAG%"=="" set TAG=local
set OUT=results\%TAG%
if not exist "%OUT%" mkdir "%OUT%"
set NCU="C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.2.1\ncu.bat"

echo [1/4] Building for the installed GPU
nvcc -O3 -arch=native bottleneck_sweep.cu -lcublas -o bottleneck_sweep.exe || exit /b 1

echo [2/4] Recording GPU information
nvidia-smi > "%OUT%\nvidia_smi.txt" 2>&1

echo [3/4] Timing sweep (30 configurations)
bottleneck_sweep.exe "%OUT%\sweep_results.csv"

if "%~2"=="--no-profile" goto analyse
echo [4/4] Nsight Compute profile of both kernels on every configuration
call %NCU% -k "regex:^tiled" --section SpeedOfLight --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis --section MemoryWorkloadAnalysis_Tables --section Occupancy --section WarpStateStats --section SchedulerStats --section InstructionStats --section LaunchStats --metrics sm__pipe_tensor_op_hmma_cycles_active_v2.avg.pct_of_peak_sustained_active,sm__ops_path_tensor_src_fp16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed,sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,smsp__inst_executed_op_shared_ld.sum,smsp__inst_executed_op_global_ld.sum,smsp__inst_executed_op_ldgsts.sum,smsp__inst_executed_op_ldsm.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared.sum -o "%OUT%\profile_sweep" -f bottleneck_sweep.exe --profile > "%OUT%\ncu_log.txt" 2>&1

:analyse
python analyze.py "%OUT%"
echo Done. Results are in %OUT%
