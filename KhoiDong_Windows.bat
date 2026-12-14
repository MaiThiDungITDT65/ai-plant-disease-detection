@echo off
setlocal EnableExtensions
chcp 65001 >nul

set "PROJECT_ROOT=%~dp0"
if "%PROJECT_ROOT:~-1%"=="\" set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"
cd /d "%PROJECT_ROOT%"

set "VENV_PY=%PROJECT_ROOT%\.venv\Scripts\python.exe"
set "MODEL_CKPT=%PROJECT_ROOT%\models\mobilenet_v3_small_best.pt"

if not exist "%VENV_PY%" (
    echo [LOI] Khong tim thay moi truong ao ".venv\Scripts\python.exe".
    echo Vui long chay CaiDat_Windows.bat truoc de tao .venv va cai dat thu vien.
    exit /b 1
)

if not exist "%PROJECT_ROOT%\app.py" (
    echo [LOI] Khong tim thay app.py trong "%PROJECT_ROOT%".
    exit /b 1
)

if not exist "%MODEL_CKPT%" (
    echo [CANH BAO] Chua tim thay tep trong so mo hinh: "%MODEL_CKPT%"
    echo Cac trang Tong quan, Phan tich du lieu va Danh gia mo hinh van hoat dong binh thuong.
    echo Trang Nhan dien benh se hien thi huong dan tai lap mo hinh:
    echo   .venv\Scripts\python.exe scripts\download_dataset.py
    echo   .venv\Scripts\python.exe scripts\prepare_dataset.py
    echo   .venv\Scripts\python.exe train.py --model mobilenet_v3_small --stage frozen
    echo   .venv\Scripts\python.exe train.py --model mobilenet_v3_small --stage finetune
    echo.
)

echo Khoi dong PlantCare AI tai http://127.0.0.1:8501 ...
"%VENV_PY%" -m streamlit run "%PROJECT_ROOT%\app.py" --server.address 127.0.0.1 --server.port 8501
endlocal
