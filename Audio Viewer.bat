@echo off
title Call of the Future - Audio Viewer
set "PY=python"
where py >nul 2>nul && set "PY=py -3"
%PY% "%~dp0scripts\cotf_audio_gui.py" %*
if errorlevel 1 (
  echo.
  echo The Audio Viewer stopped with an error ^(see above^).
  echo If Python is missing: install it from python.org, then run
  echo     pip install numpy pillow "pyglet>=2.1"
  pause
)
