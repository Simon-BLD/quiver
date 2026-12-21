@echo off
rem M10.3 / M10.3a desktop window: Quiver (computational aeroelasticity) in its own application window (embedded WebView2 when the optional
rem requirements-desktop.lock.txt packages are installed, else an Edge / Chrome app window or a dedicated Firefox window).
rem Closing the window stops the local server and cancels running jobs. Browser launch: launch_gui.cmd.
rem Options: --port N, --browser auto / webview / edge / chrome / firefox, --check
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Project environment .venv not found. See docs\reproducibility.md, section 2.
  exit /b 1
)
".venv\Scripts\python.exe" tools\gui\desktop.py %*
