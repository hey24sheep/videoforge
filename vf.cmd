@echo off
rem videoforge launcher: `vf <command> ...` from anywhere (render python + this repo on the path)
setlocal
set "VF_ROOT=%~dp0"
set "PYTHONPATH=%VF_ROOT%;%PYTHONPATH%"
set "PYTHONIOENCODING=utf-8"
rem the folder you typed the command in: relative episode paths are read from here, not from the repo
set "VF_CWD=%CD%"
pushd "%VF_ROOT%"
rem the render python: the per-user Python 3.12 install, else the py launcher (all-users installs)
set "VF_PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if exist "%VF_PY%" ("%VF_PY%" -m vf %*) else (py -3.12 -m vf %*)
set RC=%ERRORLEVEL%
popd
exit /b %RC%
