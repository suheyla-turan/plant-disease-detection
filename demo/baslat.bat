@echo off
chcp 65001 >nul
title Yaprak hastaligi demosu
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
python uygulama.py %*
pause
