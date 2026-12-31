@echo off
rem Double-click on a Windows PC with Python 3.12 (python.org) installed.
cd /d "%~dp0\.."
py -3.12 -m venv .venv || goto :error
.venv\Scripts\python -m pip install -r requirements.txt pyinstaller || goto :error
.venv\Scripts\python -m unittest tests.test_engine tests.test_session tests.test_platform || goto :error
.venv\Scripts\pyinstaller packaging\app.spec --noconfirm || goto :error
echo.
echo Done: "dist\Nepali Typing\Nepali Typing.exe"
pause
exit /b 0
:error
echo.
echo The build failed. See the message above.
pause
exit /b 1
