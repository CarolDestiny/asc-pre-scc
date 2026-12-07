@echo off
setlocal
if not defined SDPA_PYTHON set "SDPA_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%SDPA_PYTHON%" (
  echo Install the repo Python environment first; see README.md. 1>&2
  exit /b 2
)
"%SDPA_PYTHON%" -I -B -X utf8 "%~dp0archive\sdpa\experiments\release_pair.py" %*
exit /b %errorlevel%
