@echo off
REM ==========================================================================
REM  Brain MRI Analysis Studio - Windows build script
REM  Creates dist\BrainMRIAnalysisStudio\BrainMRIAnalysisStudio.exe
REM  Requirements: Python 3.11 (64-bit) on PATH as "py -3.11" or "python".
REM ==========================================================================
setlocal
cd /d "%~dp0\.."

where py >nul 2>nul && (set PY=py -3.11) || (set PY=python)

if not exist .venv (
    echo [1/5] Creating virtual environment...
    %PY% -m venv .venv || goto :error
)
call .venv\Scripts\activate.bat || goto :error

echo [2/5] Installing dependencies (CPU PyTorch keeps the EXE much smaller)...
python -m pip install --upgrade pip
if /I "%BMAS_GPU%"=="1" (
    echo       BMAS_GPU=1 - installing CUDA-enabled PyTorch from the default index
    python -m pip install torch torchvision || goto :error
) else (
    python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu || goto :error
)
python -m pip install -r requirements.txt -r requirements-dev.txt || goto :error

echo [3/5] Running automated tests...
python -m pytest -q tests || (
    echo Tests failed - fix them before packaging.
    goto :error
)

echo [4/5] Building with PyInstaller...
pyinstaller --noconfirm --clean build_tools\BrainMRIAnalysisStudio.spec || goto :error

echo [5/5] Copying model folder and documentation...
if not exist dist\BrainMRIAnalysisStudio\models mkdir dist\BrainMRIAnalysisStudio\models
if exist models\convnextv2_brain_tumor_fp16.pt (
    copy /Y models\convnextv2_brain_tumor_fp16.pt dist\BrainMRIAnalysisStudio\models\ >nul
) else (
    echo WARNING: models\convnextv2_brain_tumor_fp16.pt not found - the EXE will start but report the missing weights.
)
copy /Y models\README.txt dist\BrainMRIAnalysisStudio\models\ >nul 2>nul
if exist sample_data xcopy /E /I /Y sample_data dist\BrainMRIAnalysisStudio\sample_data >nul
copy /Y README.md dist\BrainMRIAnalysisStudio\ >nul

echo.
echo Build complete:  dist\BrainMRIAnalysisStudio\BrainMRIAnalysisStudio.exe
echo Zip the whole dist\BrainMRIAnalysisStudio folder to distribute it.
exit /b 0

:error
echo.
echo BUILD FAILED (error %errorlevel%).
exit /b 1
