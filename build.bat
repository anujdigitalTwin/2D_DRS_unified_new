@echo off
setlocal enabledelayedexpansion

echo.
echo ============================================================
echo  Building edgeplay-inference.exe
echo ============================================================
echo.

:: ---------------------------------------------------------------
:: 1. Activate the project venv
:: ---------------------------------------------------------------
call .venv\Scripts\activate.bat

:: ---------------------------------------------------------------
:: 1b. Preflight: catch ImportError-by-exclusion bugs in seconds
::     instead of after a 2-3 hour compile. Simulates every
::     --nofollow-import-to=X below by blocking import of X in a
::     normal venv run, then imports app.py exactly like uvicorn
::     does in production.
:: ---------------------------------------------------------------
echo Running import preflight check (verify_imports.py) ...
python verify_imports.py
if %ERRORLEVEL% neq 0 (
    echo.
    echo Preflight check FAILED - app.py does not import cleanly under
    echo the current --nofollow-import-to exclusion list. Fix this before
    echo spending 2-3 hours on a Nuitka build that will fail the same way.
    exit /b 1
)
echo.

:: ---------------------------------------------------------------
:: 2. Nuitka module-level cache
::    Nuitka skips recompiling any module whose source is unchanged.
::    On the second build this cuts the C-compilation stage to near zero
::    for all packages you haven't touched.
::    Default location: %LOCALAPPDATA%\Nuitka\Nuitka\Cache\
::    Override by setting NUITKA_CACHE_DIR before calling this script.
:: ---------------------------------------------------------------
if not defined NUITKA_CACHE_DIR (
    set "NUITKA_CACHE_DIR=%LOCALAPPDATA%\Nuitka\Cache"
)
echo Nuitka cache dir: %NUITKA_CACHE_DIR%
echo.

:: ---------------------------------------------------------------
:: 3. Nuitka build
::    --jobs=N  compile N C files in parallel (speeds up first build
::              and any partial rebuilds that miss the cache).
::              Capped at physical core count (not logical/hyperthreaded),
::              since each cl.exe can use 1-2+ GB of heap on torch's/sympy's
::              larger generated files -- going higher risks memory
::              thrashing instead of speedup. Lower this if builds start
::              swapping or MSVC hits "out of heap space" again.
::    --low-memory forks fewer C compiler jobs and trims other memory use;
::              combined with a low --jobs count this gives each cl.exe
::              more headroom on machines with limited free RAM.
:: ---------------------------------------------------------------
python -m nuitka ^
    --standalone ^
    --output-filename=edgeplay-inference.exe ^
    --output-dir=dist ^
    --windows-console-mode=attach ^
    --jobs=2 ^
    --low-memory ^
    --module-parameter=torch-disable-jit=yes ^
    --enable-plugin=no-qt ^
    --nofollow-import-to=*.tests ^
    --nofollow-import-to=torch.testing._internal.generated ^
    --nofollow-import-to=torch.testing._internal.common_methods_invocations ^
    --nofollow-import-to=keras ^
    ^
    --include-module=app ^
    --include-package=utils ^
    --include-package=service_auth ^
    ^
    --include-data-files=log_config.yaml=log_config.yaml ^
    --include-data-dir=images=images ^
    ^
    --include-package=uvicorn ^
    --include-package=fastapi ^
    --include-package=starlette ^
    --include-package=anyio ^
    --include-package=pydantic ^
    --include-package=dotenv ^
    ^
    --include-module=uvicorn.logging ^
    --include-module=uvicorn.protocols.http.h11_impl ^
    --include-module=uvicorn.protocols.http.httptools_impl ^
    --include-module=uvicorn.protocols.websockets.websockets_impl ^
    --include-module=uvicorn.protocols.websockets.wsproto_impl ^
    --include-module=uvicorn.lifespan.on ^
    --include-module=anyio._backends._asyncio ^
    ^
    --include-package=cv2 ^
    --include-package=ultralytics ^
    --include-package=openvino ^
    --include-package=onnxruntime ^
    --include-package=torch ^
    ^
    --include-package=boto3 ^
    --include-package=botocore ^
    --include-package=httpx ^
    --include-package=requests ^
    --include-package=yaml ^
    --include-package=scipy ^
    --include-package=sklearn ^
    --include-package=pandas ^
    --include-package=moviepy ^
    --include-package=filterpy ^
    --include-package=statsmodels ^
    --include-package=parse ^
    ^
    start_drs.py

if %ERRORLEVEL% neq 0 (
    echo.
    echo Build FAILED with exit code %ERRORLEVEL%
    exit /b %ERRORLEVEL%
)

echo.
echo ============================================================
echo  Build complete.
echo  Executable: dist\edgeplay-inference.dist\edgeplay-inference.exe
echo ============================================================
echo.
