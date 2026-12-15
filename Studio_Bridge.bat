@echo off
setlocal
chcp 65001 >nul
python -X utf8 "%~dp0scripts\studio_bridge.py"
if errorlevel 1 pause
