@echo off
chcp 65001 >nul
setlocal
set "ROOT=%~dp0"
set "PYTHONPATH=%ROOT%src"

echo ============================================================
echo   同步本机框架与 Notebook 到 Google Drive (Colab_ComfyUI)
echo ============================================================
python -m colab_comfyui.cli sync %*
if errorlevel 1 (
    echo.
    echo [错误] 同步失败，请检查 gdrive CLI 是否已配置在 PATH 中或网络状态。
) else (
    echo.
    echo [完成] 本机框架、目录结构与 Colab Notebook 已同步至 Google Drive。
)
echo.
pause
