@echo off
rem First-time setup: installs uv if it is missing and creates this folder's
rem Python environment ("uv sync"), keeping the window open to show the result.
rem Optional: "Start ECM Tracker.bat" does the same on its own when needed.
call "%~dp0Start ECM Tracker.bat" /setup
