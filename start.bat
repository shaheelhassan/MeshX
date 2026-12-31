@echo off
title 3D Tool
start "3D Tool Backend" cmd /k "cd /d %~dp0backend && python main.py"
timeout /t 2 /nobreak >nul
start "3D Tool Frontend" cmd /k "cd /d %~dp0frontend && npm run dev"
