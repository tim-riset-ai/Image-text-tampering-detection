@echo off
rem Menjalankan antarmuka desktop InkTrace (memakai .venv bila ada).
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
  start "" ".venv\Scripts\pythonw.exe" -m antarmuka
) else (
  start "" pythonw -m antarmuka
)
