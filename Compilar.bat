@echo off
chcp 65001 >nul
title Compilador - Luigi's Mansion PS3

echo ========================================================
echo   Compilador automatico: Luigi's Mansion (PS3)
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

:: Empaquetar EBOOT.BIN y PKG
echo.
echo [6/6] Empaquetando EBOOT.BIN y LuigisMansionPS3.pkg...
call make_pkg.bat "%PSDK3V2_PATH%"
if errorlevel 1 (
    popd
    goto fallo
)
popd

echo