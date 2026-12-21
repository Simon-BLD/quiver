@echo off
rem Quiver (M10 aeroelastic GUI preview, by BlueLeaf Dynamics): starts the local server (127.0.0.1 only) and opens the browser.
rem Stop with Ctrl+C in this window. Options: --port N, --no-browser
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Project environment .venv not found. See docs\reproducibility.md, section 2.
  exit /b 1
)
".venv\Scripts\python.exe" tools\gui\server.py %*
