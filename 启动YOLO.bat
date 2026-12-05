@echo off
title 斗地主军师 · YOLO 版
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8

echo ============================================
echo   斗地主军师 · YOLO 识别版
echo ============================================
echo.

rem ---- 1. 找 Python ----
set "PY=C:\Program Files\Python311\python.exe"
if not exist "%PY%" (
    where python >nul 2>nul
    if errorlevel 1 (
        echo [错误] 没找到 Python。
        echo        请安装 Python 3.11 ^(64 位^)，或把本文件里的 PY 改成你的 python.exe 路径。
        pause
        exit /b 1
    )
    set "PY=python"
)
echo [1/3] Python:  %PY%

rem ---- 2. 检查依赖 ----
"%PY%" -c "import ultralytics, torch, cv2" >nul 2>nul
if errorlevel 1 (
    echo [2/3] 缺少依赖，正在安装（首次约 2-3 分钟，只装一次）...
    "%PY%" -m pip install -q ultralytics -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 (
        echo [错误] 依赖安装失败，请检查网络后重试。
        pause
        exit /b 1
    )
    "%PY%" -c "import torchvision" >nul 2>nul
    if errorlevel 1 "%PY%" -m pip install -q torchvision==0.27.1 -i https://pypi.tuna.tsinghua.edu.cn/simple
) else (
    echo [2/3] 依赖齐全
)

rem ---- 3. 检查权重 ----
if not exist "assets\yolo\best.pt" (
    echo [错误] 缺少识别模型 assets\yolo\best.pt
    pause
    exit /b 1
)
echo [3/3] 识别模型就位
echo.
echo 提示：先打开欢乐斗地主并进入牌局；悬浮条出现后可拖动，
echo       双击切迷你，右键退出。
echo.

"%PY%" hud_yolo.py
if errorlevel 1 (
    echo.
    echo [程序异常退出] 上面的信息可能有帮助。
    pause
)
