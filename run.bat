@echo off
if "%~1"=="" (
    echo Usage: run filename [e.g., run naiveMM]
    exit /b 1
)

set FILENAME=%~n1
echo [1/2] Compiling %FILENAME%.cu ...
nvcc -arch=sm_89 -ccbin "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64" "%FILENAME%.cu" -o "%FILENAME%.exe"

if %ERRORLEVEL% EQU 0 (
    echo [2/2] Running %FILENAME%.exe ...
    echo.
    "%FILENAME%.exe"
) else (
    echo [ERROR] Compilation failed!
)
