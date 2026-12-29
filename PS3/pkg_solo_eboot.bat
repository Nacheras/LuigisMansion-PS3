@echo off
rem Run from the PS3 folder, after your usual build. Makes a small PKG with only the new EBOOT.BIN
rem (the game files already installed on the console are not included).
setlocal
set BIN=C:\PSDK3v2\ps3dev\bin
set PY=C:\PSDK3v2\mingw\Python27\python.exe
set PYTHONPATH=%BIN%
set CID=UP0001-LM3600001_00-0000000000000000
if not exist dist\pkg\USRDIR\EBOOT.BIN (
  echo No existe dist\pkg\USRDIR\EBOOT.BIN
  pause
  exit /b 1
)
if not exist dist\upd\USRDIR mkdir dist\upd\USRDIR
copy /y dist\pkg\PARAM.SFO dist\upd\ >nul
copy /y dist\pkg\ICON0.PNG dist\upd\ >nul
copy /y dist\pkg\USRDIR\EBOOT.BIN dist\upd\USRDIR\ >nul
"%PY%" "%BIN%\pkg.py" --contentid %CID% dist\upd\ dist\LM_update.pkg
dir dist\pkg\USRDIR\EBOOT.BIN dist\LM_update.pkg
pause
