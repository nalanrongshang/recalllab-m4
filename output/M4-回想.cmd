@echo off
setlocal
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"
set "OPENBLAS_NUM_THREADS=3"
set "OMP_NUM_THREADS=4"
set "MKL_NUM_THREADS=4"
pushd "%~dp0" || exit /b 1
if /i "%~1"=="--check" (
  python -B -m studio.check
) else (
  python -B -m studio.service
)
set "returncode=%errorlevel%"
if not "%returncode%"=="0" (
  echo Unable to open RecallLab. See README.md.
  if /i not "%~1"=="--check" pause
)
popd
exit /b %returncode%

