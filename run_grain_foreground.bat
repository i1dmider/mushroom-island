@echo off
cd /d "%~dp0"
title Grain search B 0.97
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_grain_search.ps1" -Chunk 100000 -MinGrain 0.97
echo.
echo Stopped. Press any key to close.
pause >nul
