@echo off
title Mushroom Island Auto Scan
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0auto_scan.ps1" %*
if errorlevel 1 pause
