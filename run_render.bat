@echo off
rem Test run:  run.bat
rem Full run:  run.bat --limit 200
cd /d "%~dp0"
set "BLENDER=C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
set "ARGS=%*"
if "%ARGS%"=="" set "ARGS=--limit 4 --max-frames 0"
"%BLENDER%" -b -P render_dataset.py -- %ARGS%
pause