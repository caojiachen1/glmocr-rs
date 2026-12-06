@echo off
setlocal enabledelayedexpansion

pushd "%~dp0" 2>nul || (
    echo [BENCH] Error: cannot enter script directory
    exit /b 1
)

set RUNS=5
set BACKEND=
set IMAGE=
set MODEL=
set BENCH_EXE=target\release\bench.exe
set "EXE=target\release\glmocr_rs.exe"
set TMPF=%TEMP%\glmocr_bench_run.txt
set TMPE=%TEMP%\glmocr_bench_err.txt

:parse_args
if "%~1"=="" goto args_done
if /i "%~1"=="--backend" (
    if "%~2"=="" goto missing_value
    set "BACKEND=%~2"
    shift
    shift
    goto parse_args
)
if /i "%~1"=="--image" (
    if "%~2"=="" goto missing_value
    set "IMAGE=%~2"
    shift
    shift
    goto parse_args
)
if /i "%~1"=="--model" (
    if "%~2"=="" goto missing_value
    set "MODEL=%~2"
    shift
    shift
    goto parse_args
)
if /i "%~1"=="--runs" (
    if "%~2"=="" goto missing_value
    set "RUNS=%~2"
    shift
    shift
    goto parse_args
)
if /i "%~1"=="--stream" (
    set "STREAM=1"
    shift
    goto parse_args
)
if /i "%~1"=="--no-stream" (
    set "NOSTREAM=1"
    shift
    goto parse_args
)
if /i "%~1"=="--no-pause" (
    set "NOPAUSE=1"
    shift
    goto parse_args
)
if /i "%~1"=="-h" goto usage
if /i "%~1"=="--help" goto usage
echo [BENCH] Unknown argument: %~1
exit /b 1

:missing_value
echo [BENCH] Error: %~1 requires a value
exit /b 1

:usage
echo Usage: benchmark.bat [--backend gguf^|rust-cuda^|aha^|native] [--image path] [--model dir] [--runs N]
echo   Default: gguf + rust-cuda, 5 runs each
echo   Timing comes from bench.exe: model loaded once, per-image ms, load time excluded
echo   Each backend also runs one live streaming pass; --no-stream skips it
echo   --model defaults to %%GLMOCR_MODEL%% or the usual GLM-OCR-GGUF location
exit /b 0

:args_done
if not exist "%BENCH_EXE%" (
    echo [BENCH] Error: %BENCH_EXE% not found. Run cargo build --release first.
    popd
    exit /b 1
)

rem Resolve the model directory: explicit flag, env var, then the usual places.
if not defined MODEL set "MODEL=%GLMOCR_MODEL%"
if not defined MODEL if exist "D:\Codebase\xDoc\model\GLM-OCR-GGUF\GLM-OCR-Q8_0.gguf" set "MODEL=D:\Codebase\xDoc\model\GLM-OCR-GGUF"
if not defined MODEL if exist "..\xDoc\model\GLM-OCR-GGUF\GLM-OCR-Q8_0.gguf" set "MODEL=..\xDoc\model\GLM-OCR-GGUF"
if not defined MODEL if exist "model\GLM-OCR-GGUF\GLM-OCR-Q8_0.gguf" set "MODEL=model\GLM-OCR-GGUF"
if not defined MODEL if exist "GLM-OCR-GGUF\GLM-OCR-Q8_0.gguf" set "MODEL=GLM-OCR-GGUF"
if not defined MODEL (
    echo [BENCH] Error: model directory not found.
    echo [BENCH]   Pass --model ^<dir^> or set GLMOCR_MODEL to the folder holding GLM-OCR-Q8_0.gguf
    popd
    exit /b 1
)
if not exist "%MODEL%\GLM-OCR-Q8_0.gguf" (
    echo [BENCH] Error: "%MODEL%" has no GLM-OCR-Q8_0.gguf
    popd
    exit /b 1
)

rem Default image: test.png when present, otherwise the first benchmark crop.
if not defined IMAGE (
    if exist "test.png" (
        set "IMAGE=test.png"
    ) else if exist "bench_crops\q00_paper.png" (
        set "IMAGE=bench_crops\q00_paper.png"
    ) else (
        set "IMAGE=test.png"
    )
)
if not exist "%IMAGE%" (
    echo [BENCH] Error: input image "%IMAGE%" not found. Pass --image ^<path^>, e.g. --image bench_crops\q00_paper.png
    popd
    exit /b 1
)

set "RUNS_BAD="
if not defined RUNS set "RUNS_BAD=1"
for /f "delims=0123456789" %%c in ("!RUNS!") do set "RUNS_BAD=1"
if defined RUNS_BAD (
    echo [BENCH] Error: --runs must be a positive integer, got "%RUNS%"
    popd
    exit /b 1
)
if %RUNS% lss 1 (
    echo [BENCH] Error: --runs must be at least 1, got %RUNS%
    popd
    exit /b 1
)

if defined STREAM (
    if not exist "%EXE%" (
        echo [BENCH] Error: %EXE% not found.
        popd
        exit /b 1
    )
    if not defined BACKEND set "BACKEND=rust-cuda"
    echo [BENCH] model: %MODEL%
    echo [BENCH] image: %IMAGE%
    echo [BENCH] streaming backend !BACKEND! ...
    echo.
    "%EXE%" -b !BACKEND! -m "%MODEL%" -i "%IMAGE%" --no-verbose --timing
    echo.
    popd
    if not defined NOPAUSE pause
    exit /b 0
)
echo [BENCH] model: %MODEL%
echo [BENCH] image: %IMAGE%
if exist "%IMAGE%\*" echo [BENCH] note: directory input, one row per image
set "ISDIR=1"
echo [BENCH] runs : %RUNS%  ^(per image, load excluded^)

if "%BACKEND%"=="" (
    for %%b in (gguf rust-cuda) do (
        echo.
        call :bench_backend %%b
    )
    echo.
    echo [BENCH] ========================================
    echo [BENCH]  Comparison  ^(avg ms per image, lower is better^)
    echo [BENCH] ========================================
    if defined BEST_NAME (
        echo [BENCH]  Winner: !BEST_NAME! ^(!BEST_TPS! tok/s, !BEST_ELAPSED!^)
    ) else (
        echo [BENCH]  No backend produced timing data.
    )
    if defined GGUF_AVG if defined RC_AVG (
        call :ratio !GGUF_AVG! !RC_AVG! R
        echo [BENCH]  gguf !GGUF_AVG!ms vs rust-cuda !RC_AVG!ms  = !R!x
    )
) else (
    call :bench_backend %BACKEND%
)

del "%TMPF%" 2>nul
popd
if not defined NOPAUSE pause
exit /b 0

rem Runs bench.exe for one backend and prints min/avg ms per image plus tok/s.
:bench_backend
set "BNAME=%~1"
set "MINMS="
set "AVGMS="
set "TOKS="
set "TPSX="

echo [BENCH] Backend: %BNAME%  Runs: %RUNS%
"%BENCH_EXE%" --backends %BNAME% --model "%MODEL%" --images "%IMAGE%" --runs %RUNS% >"%TMPF%" 2>&1
if errorlevel 1 (
    echo [BENCH]  bench.exe failed:
    call :show_reason
    exit /b 1
)

rem Data row: <image> <backend> <min_ms> <avg_ms> <tokens> <tok/s>
for /f "usebackq tokens=1-6" %%a in ("%TMPF%") do (
    if /i "%%b"=="%BNAME%" (
        set "MINMS=%%c"
        set "AVGMS=%%d"
        set "TOKS=%%e"
        set "TPSX=%%f"
    )
)

if not defined AVGMS (
    echo [BENCH]  no data row for %BNAME%
    call :show_reason
    exit /b 1
)

echo [BENCH]  min=%MINMS%ms  avg=%AVGMS%ms  tokens=%TOKS%  %TPSX% tok/s

rem Live pass: let the terminal show the tokens arriving, then print the load-excluded decode rate.
if not defined NOSTREAM (
    echo [BENCH]  --- live stream ---
    set "OCR_TIMING=1"
    "%EXE%" -b %BNAME% -m "%MODEL%" -i "%IMAGE%" --no-verbose --timing 2>"%TMPE%"
    set "OCR_TIMING="
    echo.
    findstr /c:"TIMING" "%TMPE%"
)

if /i "%BNAME%"=="gguf" set "GGUF_AVG=%AVGMS%"
if /i "%BNAME%"=="rust-cuda" set "RC_AVG=%AVGMS%"

if not defined BEST_NAME (
    set "BEST_NAME=%BNAME%"
    set "BEST_TPS=%TPSX%"
    set "BEST_ELAPSED=%AVGMS%ms"
    set "BEST_AVG=%AVGMS%"
) else (
    call :cmp_float %AVGMS% !BEST_AVG!
    if !cmp!==1 (
        set "BEST_NAME=%BNAME%"
        set "BEST_TPS=%TPSX%"
        set "BEST_ELAPSED=%AVGMS%ms"
        set "BEST_AVG=%AVGMS%"
    )
)
exit /b 0

rem cmp=1 when %1 < %2 (both plain decimals).
:cmp_float
for /f "delims=" %%r in ('powershell -NoProfile -Command "if ([double]'%~1' -lt [double]'%~2') { 1 } else { 0 }"') do set "cmp=%%r"
exit /b 0

rem ratio = %1 / %2 with two decimals.
:ratio
for /f "delims=" %%r in ('powershell -NoProfile -Command "[math]::Round([double]'%~1' / [double]'%~2', 2)"') do set "%3=%%r"
exit /b 0

rem Echoes why the last run did not yield data.
:show_reason
set "EMSG="
for /f "usebackq delims=" %%L in (`findstr /i /c:"error" /c:"panic" /c:"missing" "%TMPF%" 2^>nul`) do set "EMSG=%%L"
if not defined EMSG for /f "usebackq delims=" %%L in ("%TMPF%") do set "EMSG=%%L"
if defined EMSG (
    echo [BENCH]   ^> !EMSG!
) else (
    echo [BENCH]   bench.exe printed no data row.
)
exit /b 0
