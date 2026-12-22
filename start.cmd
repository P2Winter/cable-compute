@echo off
setlocal
cd /d "%~dp0" || exit /b 1
py -c "import sys;sys.exit(sys.version_info < (3,11))" >nul 2>&1
if not errorlevel 1 goto usepy
python -c "import sys;sys.exit(sys.version_info < (3,11))" >nul 2>&1
if errorlevel 1 goto needpython
python start.py %*
goto finish
:usepy
py start.py %*
:finish
if not errorlevel 1 exit /b 0
echo Check the message above before trying again.
goto failed
:needpython
echo Install Python 3.11 or later and enable the launcher or add Python to PATH.
:failed
if "%~1"=="" pause
exit /b 1
