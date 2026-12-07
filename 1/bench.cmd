@echo off
setlocal
if not defined SDPA_KERNEL set "SDPA_KERNEL=qk12_pe_cv"
set "PYTHON=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo Missing repository .venv. See docs/freeze.md for setup. 1>&2
  exit /b 1
)
"%PYTHON%" -B -X utf8 "%~dp0bench_sdpa.py" %*
exit /b %ERRORLEVEL%
