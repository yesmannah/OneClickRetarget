@echo off
rem Starts One Click Retarget with the Python environment in .venv (see README, "Running from source").
"%~dp0.venv\Scripts\pythonw.exe" "%~dp0run.py" %*
