@echo off
setlocal
set MARCH=%1
if "%MARCH%"=="" set MARCH=znver5
bin\lanec.exe build src\main.lane --std-dir ..\lane\std --march %MARCH% -l ws2_32 -o bin\lane-llm.exe
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
bin\lanec.exe build src\gpu_kernels.lane --std-dir ..\lane\std --target nvptx64-nvidia-cuda -o bin\lane-llm-gpu.ptx
if %ERRORLEVEL% NEQ 0 (
    echo Built bin\lane-llm.exe, but not the kernels for --gpu: that needs lanec from hiroog/lane#16 or later.
    exit /b 0
)
bin\lanec.exe build src\gpu_kernels.lane --std-dir ..\lane\std --target amdgcn-amd-amdhsa -o bin\lane-llm-gpu.ll
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
echo Built bin\lane-llm.exe and the GPU kernels (lane-llm-gpu.ptx for NVIDIA, lane-llm-gpu.ll for AMD) cleanly!
