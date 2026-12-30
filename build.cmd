@echo off
setlocal
set MARCH=%1
if "%MARCH%"=="" set MARCH=znver5
bin\lanec.exe build src\main.lane --std-dir ..\lane\std --march %MARCH% -l ws2_32 -o bin\lane-llm.exe
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%
echo Built bin\lane-llm.exe cleanly!
