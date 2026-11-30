@echo off
if "%~1"=="" (
    echo Usage: profile_bottleneck filename [kernel_name]
    echo Example: profile_bottleneck tiledMM tiledMatrixMul
    exit /b 1
)

set FILENAME=%~n1
set KERNEL_NAME=%~2

echo [Bottleneck Analysis] Running Nsight Compute full metric collection on %FILENAME%.exe ...

if "%KERNEL_NAME%"=="" (
    "C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.2.1\ncu.bat" --set full -o "bottleneck_%FILENAME%" -f "%FILENAME%.exe"
) else (
    "C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.2.1\ncu.bat" --set full -k "%KERNEL_NAME%" -o "bottleneck_%FILENAME%" -f "%FILENAME%.exe"
)

if %ERRORLEVEL% EQU 0 (
    echo [SUCCESS] Bottleneck profile saved to bottleneck_%FILENAME%.ncu-rep
    echo [INFO] Analyze Speed of Light (SOL) and Scheduler stats using: ncu-ui bottleneck_%FILENAME%.ncu-rep
) else (
    echo [ERROR] Profiling failed!
)