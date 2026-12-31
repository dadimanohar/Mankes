@echo off
REM Builds dist\ManKes\ManKes.exe and, when Inno Setup 6 is installed, dist\ManKes-Setup.exe
setlocal
python -m venv .venv || goto :fail
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip || goto :fail
pip install -r requirements-build.txt || goto :fail
python tests\test_engine.py || goto :fail
pyinstaller --noconfirm --clean mankes.spec || goto :fail
powershell -NoProfile -Command "Compress-Archive -Force -Path dist\ManKes\* -DestinationPath dist\ManKes-windows.zip" || goto :fail
if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" (
  "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" installer\mankes.iss || goto :fail
  echo.
  echo Done. Installer: dist\ManKes-Setup.exe
) else (
  echo.
  echo Done. Run dist\ManKes\ManKes.exe or share dist\ManKes-windows.zip
  echo Install Inno Setup 6 if you also want dist\ManKes-Setup.exe
)
exit /b 0
:fail
echo Build failed.
exit /b 1
