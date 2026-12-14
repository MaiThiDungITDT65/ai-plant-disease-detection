@echo off
setlocal EnableExtensions
chcp 65001 >nul

set "PROJECT_ROOT=%~dp0"
if "%PROJECT_ROOT:~-1%"=="\" set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"
cd /d "%PROJECT_ROOT%"

echo ============================================================
echo   PlantCare AI - Cai dat moi truong Python (.venv CPU)
echo ============================================================
echo Thu muc du an: "%PROJECT_ROOT%"

set "PYTHON_CMD="
where py >nul 2>&1
if %errorlevel%==0 (
    py -3.12 -c "import sys" >nul 2>&1
    if %errorlevel%==0 set "PYTHON_CMD=py -3.12"
)

if "%PYTHON_CMD%"=="" (
    where python >nul 2>&1
    if %errorlevel%==0 set "PYTHON_CMD=python"
)

if "%PYTHON_CMD%"=="" (
    echo [LOI] Khong tim thay Python 3.12 trong PATH.
    echo Vui long cai dat Python 3.12 (x64) roi chay lai script nay.
    exit /b 1
)

echo Su dung trinh thong dich: %PYTHON_CMD%

if not exist "%PROJECT_ROOT%\.venv\Scripts\python.exe" (
    echo Dang tao moi truong ao cuc bo .venv...
    %PYTHON_CMD% -m venv "%PROJECT_ROOT%\.venv"
    if errorlevel 1 (
        echo [LOI] Khong the tao .venv.
        exit /b 1
    )
) else (
    echo Da phat hien .venv hien co. Khong ghi de Python toan cuc.
)

echo Dang cap nhat pip trong .venv...
"%PROJECT_ROOT%\.venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 (
    echo [LOI] Cap nhat pip that bai.
    exit /b 1
)

if exist "%PROJECT_ROOT%\requirements-lock.txt" (
    echo Dang cai dat thu vien tu requirements-lock.txt (PyTorch CPU)...
    "%PROJECT_ROOT%\.venv\Scripts\python.exe" -m pip install -r "%PROJECT_ROOT%\requirements-lock.txt"
) else (
    echo Dang cai dat thu vien tu requirements.txt (PyTorch CPU)...
    "%PROJECT_ROOT%\.venv\Scripts\python.exe" -m pip install -r "%PROJECT_ROOT%\requirements.txt"
)

if errorlevel 1 (
    echo [LOI] Cai dat phu thuoc that bai. Kiem tra ket noi mang hoac Python 3.12.
    exit /b 1
)

echo.
echo Hoan tat cai dat .venv thanh cong!
echo Luu y: Script nay khong tu dong tai PlantVillage hay huan luyen lai mo hinh.
echo De khoi dong ung dung, hay chay: KhoiDong_Windows.bat
endlocal
