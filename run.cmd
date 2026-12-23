@echo off
setlocal
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"
set "OPENBLAS_NUM_THREADS=3"
set "OMP_NUM_THREADS=4"
set "MKL_NUM_THREADS=4"
pushd "%~dp0" || exit /b 1
if not exist "assets\models\e5.onnx" (
  echo Encoder assets are missing. Run: python scripts\download_models.py
  popd
  exit /b 2
)
if /i "%~1"=="--check" (
  python -B -m studio.check
) else (
  python -B -m studio.service
)
set "returncode=%errorlevel%"
popd
exit /b %returncode%
