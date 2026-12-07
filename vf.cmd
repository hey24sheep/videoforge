@echo off
rem videoforge launcher: `vf <command> ...` from anywhere (render python + this repo on the path)
setlocal
set "VF_ROOT=%~dp0"
set "PYTHONPATH=%VF_ROOT%;%PYTHONPATH%"
set "PYTHONIOENCODING=utf-8"
rem the folder you typed the command in: relative episode paths are read from here, not from the repo
set "VF_CWD=%CD%"
pushd "%VF_ROOT%"
"%LOCALAPPDATA%\Programs\Python\Python312\python.exe" -m vf %*
set RC=%ERRORLEVEL%
popd
exit /b %RC%
