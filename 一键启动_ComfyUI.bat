@echo off
chcp 65001 >nul
setlocal
set "ROOT=%~dp0"
set "PYTHONPATH=%ROOT%src"

echo ============================================================
echo   Colab ComfyUI 本机一键连接器
echo ============================================================
python -m colab_comfyui.cli open %*
if errorlevel 1 (
    echo.
    echo [提示] 如需手动传入链接，可执行: 一键启动_ComfyUI.bat --url https://xxxx.trycloudflare.com
)
echo.
pause
