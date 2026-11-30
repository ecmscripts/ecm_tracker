@echo off
setlocal EnableExtensions DisableDelayedExpansion
title ECM Tracker

rem One double-click does everything, on a fresh machine too:
rem   1. find uv (install it with the official installer when it is missing),
rem   2. "uv sync" this folder's own .venv (a no-op when it is already up to date),
rem   3. start ECM Tracker without a console window.
rem "Start ECM Tracker.bat /setup" (used by 1_install_uv.bat) does steps 1-2 only.
rem
rem Flow uses goto, not ( ) blocks: a PATH entry such as "C:\Program Files (x86)"
rem would end a parenthesized block early.

rem Resolve everything from this file, including when launched from a shortcut
rem or "Run as administrator" (which starts in System32).
cd /d "%~dp0"
if errorlevel 1 goto no_folder

set "MODE=start"
if /i "%~1"=="/setup" set "MODE=setup"

rem Always use this folder's own .venv, whatever the surrounding shell set.
set "UV_PROJECT_ENVIRONMENT="
set "VIRTUAL_ENV="
set "PYTHONW=%CD%\.venv\Scripts\pythonw.exe"

call :find_uv
if defined UV goto have_uv

echo uv, the tool that installs ECM Tracker's Python, is not installed yet.
echo Installing it with the official installer from astral.sh ...
echo (an internet connection is required)
echo.
rem Clear PSModulePath: one inherited from PowerShell 7 stops Windows PowerShell
rem from loading its own modules (the installer then fails).
set "PSModulePath="
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 3072; $ErrorActionPreference = 'Stop'; Invoke-RestMethod -Uri 'https://astral.sh/uv/install.ps1' | Invoke-Expression"
call :find_uv
if defined UV goto have_uv

rem The PowerShell installer can be blocked by company policy; try winget.
where winget.exe >nul 2>&1
if errorlevel 1 goto uv_install_failed
echo.
echo Trying winget instead ...
winget.exe install --id astral-sh.uv --exact --accept-source-agreements --accept-package-agreements
call :find_uv
if not defined UV goto uv_install_failed

:have_uv
rem The folder may be synced by Dropbox, and a synced .venv breaks (and Dropbox
rem locking its files makes "uv sync" fail). Mark it ignored before creating it.
if not exist ".venv" mkdir ".venv"
call :mark_dropbox_ignored

echo Preparing ECM Tracker's Python environment ...
"%UV%" sync
if errorlevel 1 goto sync_failed
rem uv recreates a broken .venv (e.g. one synced from a Mac), dropping the mark.
call :mark_dropbox_ignored
if not exist "%PYTHONW%" goto sync_failed
if /i "%MODE%"=="setup" goto setup_done

:launch
start "" "%PYTHONW%" -m app.main
if errorlevel 1 goto launch_failed
exit /b 0


rem ---------------------------------------------------------------- helpers

:find_uv
rem Sets UV to a working uv.exe: on PATH, else in the folders the installers use
rem (this window's PATH does not see an install that just happened).
set "UV="
for %%I in (uv.exe) do set "UV=%%~$PATH:I"
if defined UV goto check_uv
for %%D in ("%UV_INSTALL_DIR%" "%XDG_BIN_HOME%" "%USERPROFILE%\.local\bin" "%USERPROFILE%\.cargo\bin" "%LOCALAPPDATA%\Microsoft\WinGet\Links" "%USERPROFILE%\scoop\shims") do if not defined UV if exist "%%~D\uv.exe" set "UV=%%~D\uv.exe"
if not defined UV exit /b 1
:check_uv
"%UV%" --version >nul 2>&1
if errorlevel 1 set "UV="
exit /b 0

:mark_dropbox_ignored
if exist ".venv" (echo 1)>".venv:com.dropbox.ignored" 2>nul
exit /b 0


rem ------------------------------------------------------------- outcomes

:setup_done
echo.
echo Setup complete. Double-click "Start ECM Tracker.bat" to start ECM Tracker.
pause
exit /b 0

:sync_failed
echo.
echo "uv sync" could not prepare ECM Tracker's Python environment (see above).
echo Common causes: no internet connection on the first start, or ECM Tracker
echo is already running and its files are in use (close it and try again).
if /i "%MODE%"=="setup" goto pause_fail
if not exist "%PYTHONW%" goto pause_fail
echo.
echo An existing environment was found. Press a key to start ECM Tracker with
echo it anyway, or close this window to cancel.
pause >nul
goto launch

:uv_install_failed
echo.
echo uv could not be installed automatically. Install it by hand:
echo   https://docs.astral.sh/uv/getting-started/installation/
echo then double-click this file again.
goto pause_fail

:launch_failed
echo ECM Tracker could not be started.
echo Open a terminal in this folder and run
echo.
echo   uv run tracker
echo.
echo to see the startup errors.
goto pause_fail

:no_folder
echo The application folder "%~dp0" could not be opened.

:pause_fail
echo.
pause
exit /b 1
