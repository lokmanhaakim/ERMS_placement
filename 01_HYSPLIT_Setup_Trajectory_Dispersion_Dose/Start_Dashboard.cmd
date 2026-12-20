@echo off
setlocal
cd /d "%~dp0..\.." || goto failed
if not exist "weatherDashboardApp.py" goto missing
if not exist "trajectoryCluster.py" goto missing
set "PY=python"
if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"
set "HOST=127.0.0.1"
set "PORT=8000"
echo Starting the local dashboard. Keep this window open. Press Ctrl+C to stop.
"%PY%" -B -c "import webbrowser; import weatherDashboardApp as app; srv=app.ThreadingHTTPServer((app.HOST,app.PORT),app.Handler); url='http://127.0.0.1:8000/'; print(url,flush=True); webbrowser.open(url); srv.serve_forever()"
if errorlevel 1 goto failed
exit /b 0
:missing
echo The original ARLreader project was not found two folders above this launcher.
:failed
echo If port 8000 is already in use by this dashboard, open http://127.0.0.1:8000/
pause
exit /b 1
