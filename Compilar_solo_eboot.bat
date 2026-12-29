@echo off
chcp 65001 >nul
title Compilador - Luigi's Mansion PS3 - solo EBOOT

echo ========================================================
echo   Luigi's Mansion PS3: compilar y crear el PKG solo con el EBOOT
echo ========================================================
echo.

:: --- CONFIGURACION (ajusta estas rutas si es necesario) ---
set "ISO_PATH=C:\Users\srign\LuigisMansion-X360\Luigi.rvz"
set "MSYS_BASH=C:\msys64\usr\bin\bash.exe"
set "PSDK3V2_PATH=C:\PSDK3v2"

:: Comprobar que estamos en la raiz del repositorio
if not exist "Tools\rvz_extract.py" goto err_raiz

:: Comprobar Python 3
where python >nul 2>nul
if errorlevel 1 goto err_python

:: Comprobar dependencias de Python (numpy y zstandard)
echo [1/6] Comprobando dependencias de Python...
python -c "import numpy, zstandard" >nul 2>nul
if errorlevel 1 (
    echo Instalando numpy y zstandard...
    python -m pip install --user numpy zstandard
    if errorlevel 1 goto fallo
)

:: Comprobar repositorios en Reference/
echo [2/6] Comprobando repositorios de referencia en Reference\...
if not exist "Reference" mkdir "Reference"
if not exist "Reference\sms-xenon-languages" git clone https://github.com/EduDicaseGameplay/sms-xenon-languages Reference/sms-xenon-languages
if errorlevel 1 goto fallo
if not exist "Reference\LuigisMansionPC" git clone https://github.com/rob646464/luigis-mansion-recompiled Reference/LuigisMansionPC
if errorlevel 1 goto fallo

:: Pedir ruta de la imagen (.rvz o .iso) si no esta extraida
echo.
if exist "GameData\GLMP01_rev0\sys\main.dol" goto skip_extract
echo [3/6] Extraccion del disco europeo rev0 (GLMP01)...
if "%ISO_PATH%"=="" set /p "ISO_PATH=Arrastra aqui tu archivo .rvz o .iso y pulsa Enter: "
set "ISO_PATH=%ISO_PATH:"=%"
if not exist "%ISO_PATH%" goto err_iso
python Tools/rvz_extract.py extract "%ISO_PATH%" GameData/GLMP01_rev0
if errorlevel 1 goto fallo
goto after_extract

:skip_extract
echo [3/6] Disco ya extraido en GameData\GLMP01_rev0. Omitiendo extraccion.

:after_extract
:: Generar codigo recompilado
echo.
echo [4/6] Generando codigo recompilado en Builds\gen...
python Tools/recomp/make_hooks.py Tools/recomp/GLMP01_names.txt Tools/recomp/hooks.txt
if errorlevel 1 goto fallo

python Tools/recomp/ppc_recomp.py --dol GameData/GLMP01_rev0/sys/main.dol ^
  --symbols Reference/LuigisMansionPC/decomp/config/GLMP01_00/symbols.txt ^
  --names Tools/recomp/GLMP01_names.txt --hooks Tools/recomp/hooks.txt ^
  --localize Tools/recomp/localize.txt --localize-all --out Builds/gen
if errorlevel 1 goto fallo

:: Compilar (Via Make con msys64 bash)
echo.
echo [5/6] Compilando el ejecutable PS3 (lm_ps3.self)...
if not exist "%MSYS_BASH%" goto err_msys
pushd PS3
"%MSYS_BASH%" -lc "cd '%cd%' && bash build_ps3.sh"
if errorlevel 1 (
    popd
    goto fallo
)

:: Empaquetar solo el EBOOT, sin los archivos del juego
echo.
echo [6/6] Creando el PKG de actualizacion, solo EBOOT...
set "BIN=%PSDK3V2_PATH%\ps3dev\bin"
set "PY=%PSDK3V2_PATH%\mingw\Python27\python.exe"
set "PYTHONPATH=%BIN%"
set "CID=UP0001-LM3600001_00-0000000000000000"
set "FLAGS=--self-app-version=0001000000000000 --sce-type=SELF --compress-data=TRUE --self-add-shdrs=TRUE --skip-sections=FALSE --key-revision=1 --self-auth-id=1010000001000003 --self-vendor-id=01000002 --self-fw-version=0003004000000000"
set "SDK=%SCE_PS3_ROOT%"
if "%SDK%"=="" set "SDK=C:\usr\local\cell"

if not exist lm_ps3.elf goto fallo
if not exist dist mkdir dist
if exist dist\upd rd /s /q dist\upd
mkdir dist\upd\USRDIR
if exist dist\LM_update.pkg del /q dist\LM_update.pkg
if exist dist\lm_stripped.elf del /q dist\lm_stripped.elf

"%SDK%\host-win32\ppu\bin\ppu-lv2-strip.exe" lm_ps3.elf -o dist\lm_stripped.elf
if errorlevel 1 goto fallo

"%BIN%\fake_scetool.exe" --self-type=NPDRM --np-license-type=FREE --np-app-type=EXEC --np-real-fname=EBOOT.BIN %FLAGS% --np-content-id=%CID% --encrypt "%CD%\dist\lm_stripped.elf" "%CD%\dist\upd\USRDIR\EBOOT.BIN"
if not exist dist\upd\USRDIR\EBOOT.BIN goto fallo

"%PY%" "%BIN%\sfo.py" --title "Luigi's Mansion" --appid LM3600001 -f sfo.xml dist\upd\PARAM.SFO
if errorlevel 1 goto fallo
copy /y "%BIN%\ICON0.PNG" dist\upd\ICON0.PNG >nul

"%PY%" "%BIN%\pkg.py" --contentid %CID% dist\upd\ dist\LM_update.pkg
if errorlevel 1 goto fallo
if not exist dist\LM_update.pkg goto fallo
popd

echo.
echo ========================================================
echo   Listo: PS3\dist\LM_update.pkg
echo ========================================================
pause
exit /b 0

:err_raiz
echo ERROR: ejecuta este archivo desde la carpeta raiz del proyecto.
goto fin_error
:err_python
echo ERROR: no se encuentra Python 3.
goto fin_error
:err_iso
echo ERROR: no se encuentra la imagen del disco: %ISO_PATH%
goto fin_error
:err_msys
echo ERROR: no se encuentra MSYS2 en %MSYS_BASH%
goto fin_error
:fallo
echo ERROR: la compilacion ha fallado. Mira los mensajes de arriba.
:fin_error
pause
exit /b 1
