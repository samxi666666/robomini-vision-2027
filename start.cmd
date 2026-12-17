@echo off
setlocal
pushd "%~dp0"
if not exist ".venv\Scripts\python.exe" goto setup
".venv\Scripts\python.exe" -B -X utf8 preview.py
if errorlevel 1 pause
goto done
:setup
echo In this directory, run the following commands once with Python 3.12 installed.
echo py -3.12 -m venv .venv
echo .venv\Scripts\python.exe -m pip install -r requirements.lock.txt
pause
:done
popd
