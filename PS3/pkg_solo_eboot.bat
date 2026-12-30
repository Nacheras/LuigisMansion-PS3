@echo off
rem Goes in the PS3 folder; run it after your usual build (needs lm_ps3.elf).
rem Makes dist\LM_update.pkg with everything except the game files: EBOOT.BIN, PARAM.SFO,
rem ICON0.PNG and PIC1.PNG (the last two taken from this PS3 folder).
rem Usage: pkg_solo_eboot.bat [psdk3v2_dir]   (default C:\PSDK3v2)
setlocal
cd /d "%~dp0"
set "PSDK3V2=%~1"
if "%PSDK3V2%"=="" set "PSDK3V2=C:\PSDK3v2"
set "BIN=%PSDK3V2%\ps3dev\bin"
set "PY=%PSDK3V2%\mingw\Python27\python.exe"
set "PYTHONPATH=%BIN%"
set "CID=UP0001-LM3600001_00-0000000000000000"
set "FLAGS=--self-app-version=0001000000000000 --sce-type=SELF --compress-data=TRUE --self-add-shdrs=TRUE --skip-sections=FALSE --key-revision=1 --self-auth-id=1010000001000003 --self-vendor-id=01000002 --self-fw-version=0003004000000000"
set "SDK=%SCE_PS3_ROOT%"
if "%SDK%"=="" set "SDK=C:\usr\local\cell"

if not exist lm_ps3.elf (
  echo No existe lm_ps3.elf: compila primero.
  goto fallo
)

rem Carpeta limpia, para que no se cuele nada de antes
if exist dist\upd rd /s /q dist\upd
mkdir dist\upd\USRDIR
if exist dist\LM_update.pkg del /q dist\LM_update.pkg
if exist dist\lm_stripped.elf del /q dist\lm_stripped.elf

echo == EBOOT.BIN ==
"%SDK%\host-win32\ppu\bin\ppu-lv2-strip.exe" lm_ps3.elf -o dist\lm_stripped.elf
if errorlevel 1 goto fallo
"%BIN%\fake_scetool.exe" --self-type=NPDRM --np-license-type=FREE --np-app-type=EXEC --np-real-fname=EBOOT.BIN %FLAGS% --np-content-id=%CID% --encrypt "%CD%\dist\lm_stripped.elf" "%CD%\dist\upd\USRDIR\EBOOT.BIN"
if not exist dist\upd\USRDIR\EBOOT.BIN goto fallo

echo == PARAM.SFO ==
"%PY%" "%BIN%\sfo.py" --title "Luigi's Mansion" --appid LM3600001 -f sfo.xml dist\upd\PARAM.SFO
if errorlevel 1 goto fallo

echo == Imagenes ==
if exist ICON0.PNG (
  copy /y ICON0.PNG dist\upd\ICON0.PNG >nul
) else (
  echo AVISO: no hay PS3\ICON0.PNG, se usa el icono por defecto.
  copy /y "%BIN%\ICON0.PNG" dist\upd\ICON0.PNG >nul
)
if exist PIC1.PNG (
  copy /y PIC1.PNG dist\upd\PIC1.PNG >nul
) else (
  echo AVISO: no hay PS3\PIC1.PNG, el PKG no lleva fondo.
)

rem lm_env.txt (opciones del juego): se usa PS3\lm_env.txt si existe; si no, se crea uno
if exist lm_env.txt (
  copy /y lm_env.txt dist\upd\USRDIR\lm_env.txt >nul
) else (
  >dist\upd\USRDIR\lm_env.txt echo LM_GX_THREAD=1
)

echo == PKG ==
"%PY%" "%BIN%\pkg.py" --contentid %CID% dist\upd\ dist\LM_update.pkg
if errorlevel 1 goto fallo
if not exist dist\LM_update.pkg goto fallo

echo.
echo Listo: PS3\dist\LM_update.pkg
dir dist\upd\USRDIR\EBOOT.BIN dist\LM_update.pkg
pause
exit /b 0

:fallo
echo ERROR: no se ha podido crear el PKG. Mira los mensajes de arriba.
pause
exit /b 1
