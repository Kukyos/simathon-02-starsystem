@echo off
setlocal
cd /d "%~dp0"
rem Taichi only supports Python 3.10-3.12. This finds one, or prints the fix.
rem
rem   run.bat                 the showcase - the real solar system
rem   run.bat tier1           a star and three planets, Euler vs leapfrog
rem   run.bat tier2           a system built from one number, under the real sky
rem   run.bat --check         physics self-tests (works with a tier too)

set "SIM=starsystem.py"
set "ARGS="

:parse
if "%~1"=="" goto ready
if /i "%~1"=="tier1" goto pick1
if /i "%~1"=="tier2" goto pick2
if /i "%~1"=="tier3" goto pick3
set "ARGS=%ARGS% %~1"
shift
goto parse

:pick1
set "SIM=star_and_planet.py"
shift
goto parse

:pick2
set "SIM=real_sky.py"
shift
goto parse

:pick3
set "SIM=starsystem.py"
shift
goto parse

:ready
echo Running %SIM% ...

where uv >nul 2>nul && goto useuv

py -3.12 -c "" >nul 2>nul && set "PY=py -3.12" && goto usepy
py -3.11 -c "" >nul 2>nul && set "PY=py -3.11" && goto usepy
py -3.10 -c "" >nul 2>nul && set "PY=py -3.10" && goto usepy

echo(
echo   No compatible Python found. Taichi needs Python 3.10 - 3.12
echo   and 3.13 / 3.14 will NOT work.
echo(
echo   Easiest fix - copy this one line into PowerShell, then re-run run.bat:
echo(
echo     powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 ^| iex"
echo(
echo   Or install Python 3.12 from python.org/downloads - scroll past the
echo   big button to "Looking for a specific release?".
echo(
pause
goto end

:useuv
echo Using uv - it fetches Python 3.12, taichi and numpy automatically...
uv run --python 3.12 --with taichi --with numpy %SIM%%ARGS%
if errorlevel 1 pause
goto end

:usepy
echo Using %PY% ...
if not exist .venv %PY% -m venv .venv
.venv\Scripts\python -m pip install --quiet -r requirements.txt
.venv\Scripts\python %SIM%%ARGS%
if errorlevel 1 pause

:end
endlocal
