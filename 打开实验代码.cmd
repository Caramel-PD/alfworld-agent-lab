@echo off
setlocal EnableExtensions DisableDelayedExpansion
(
  "%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-lab.ps1" -Action Code
  if not errorlevel 1 exit /b 0
  pause
  exit /b 1
)
