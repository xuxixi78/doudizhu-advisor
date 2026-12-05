@echo off
title 斗地主军师 · 现场诊断
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo 正在读取当前游戏画面，请保持欢乐斗地主可见且未最小化...
echo.
"C:\Program Files\Python311\python.exe" 诊断.py
echo.
pause
