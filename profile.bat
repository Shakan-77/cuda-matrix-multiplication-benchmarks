@echo off
if "%~1"=="" (
    echo Usage: profile filename [e.g., profile naiveMM]
    exit /b 1
)

set FILENAME=%~n1
echo [Profiling] Running Nsight Compute on %FILENAME%.exe ...
"C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.2.1\ncu.bat" --set full -o "profile_%FILENAME%" -f "%FILENAME%.exe"

if %ERRORLEVEL% EQU 0 (
    echo [SUCCESS] Profile saved to profile_%FILENAME%.ncu-rep
) else (
    echo [ERROR] Profiling failed!
)
