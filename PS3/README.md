# Luigi's Mansion — port a PS3 (Cell SDK oficial)

Port nativo a **PlayStation 3** del mismo proyecto que `LuigisMansion-X360`: el juego de
GameCube recompilado (vía `Tools/recomp`) corre directamente en el Cell PPE, sin emulación.
El PPE es PowerPC big-endian como el Xenon de Xbox 360 y el Gekko de GameCube, así que el
runtime PPC recompilado y todo el HLE de GameCube (`Source/runtime`, `Source/hle`) se reutilizan
tal cual. Lo nuevo es la capa de plataforma PS3:

| Pieza Xbox 360 | Equivalente PS3 |
|---|---|
| `Source/xbox360/main360.cpp` (XDK, `game:\`) | `Source/ps3/main_ps3.cpp` (Cell SDK, raíz `/dev_hdd0/game/LM3600001/USRDIR`) |
| Xenos/D3D9 (`xe_gx_*`, HLSL generado en runtime) | **RSX/libgcm** (`Source/gxrsx`): programas de fragmentos generados en ejecución para el TEV y transformación de vértices en la GPU, con shaders Cg precompilados (`sce-cgc`) de apoyo |
| XAudio2 (`audio360.cpp`) | `cellAudio` (`Source/ps3/audio_ps3.cpp`), con resample 32→48 kHz y el mezclador en una SPU |
| XInput (`hle_card_pad.cpp`) | `cellPad` (misma rama con `LM_PS3`) |
| Fibras Win32 (`CreateFiber`) | Fibras propias en asm PPE (`Source/ps3/fiber_switch.S`) |
| `XShowMessageBoxUI` (idioma) | `LM_LANGUAGE` en `lm_env.txt` (`Source/ps3/lm_language_ps3.cpp`) |

## Estado

- Funciona en una PS3 real: imagen en 16:9 (Hor+), sonido, mando y partidas guardadas.
- Compila con `make` y el Cell SDK oficial 475. El proyecto de Visual Studio 2012 **no está
  actualizado** con los archivos nuevos.
- Cambios respecto a la primera versión: [`../CHANGELOG.md`](../CHANGELOG.md).

Limitaciones conocidas:

- No llega a 30 fps estables: las escenas cargadas de la mansión bajan a unos 12-13 fps.
- Texturas GX con mipmaps se suben **sin niveles mipmap** (nivel 0; posible shimmering).
- Materiales con **más de 8 etapas TEV** se ejecutan truncados a 8 (log `[rsx] ... stages`).
- `GXReadPixMetric` devuelve 0 (sin uso en Luigi's Mansion).

## Requisitos

- **Cell SDK oficial** (`C:\usr\local\cell`, `CELL_SDK`/`SCE_PS3_ROOT` configurados) y **msys64 bash**.
- El árbol staged del port de Sunshine para los headers Dolphin (igual que el build de Xbox):
  ```sh
  git clone https://github.com/EduDicaseGameplay/sms-xenon-languages Reference/sms-xenon-languages
  git clone https://github.com/rob646464/luigis-mansion-recompiled Reference/LuigisMansionPC
  ```
- Tu imagen del disco **Luigi's Mansion (Europa) revisión 0** — para extraer `GameData/` y
  generar el código recompilado (`Builds/gen/`). Sin esto el SELF enlaza con tablas stub y
  se detiene al arrancar (no hay juego que ejecutar), igual que en Xbox sin el disco.

## Generar el código del juego (desde tu disco)

Igual que en Xbox 360 (carpeta raíz del repo):

```sh
python Tools/rvz_extract.py extract "<tu imagen>.rvz" GameData/GLMP01_rev0
python Tools/recomp/make_hooks.py Tools/recomp/GLMP01_names.txt Tools/recomp/hooks.txt
python Tools/recomp/ppc_recomp.py --dol GameData/GLMP01_rev0/sys/main.dol \
  --symbols Reference/LuigisMansionPC/decomp/config/GLMP01_00/symbols.txt \
  --names Tools/recomp/GLMP01_names.txt --hooks Tools/recomp/hooks.txt \
  --localize Tools/recomp/localize.txt --localize-all --out Builds/gen
```

## Compilar

En msys64 bash:

```sh
cd PS3
bash build_ps3.sh        # o directamente: CELL_SDK=/C/usr/local/cell make -j4
```

Produce `lm_ps3.self`. Los shaders Cg de apoyo se compilan con `sce-cgc` y se embeben con
`objcopy -I binary`; el `Makefile` compila también el programa de SPU del mezclador de audio.

## Instalar en la PS3 (CFW/HEN)

Copia junto al SELF la estructura del disco extraído (sin `main.dol` **no** arranca):

```
/dev_hdd0/game/LM3600001/USRDIR/
    EBOOT.BIN        <- lm_ps3.self renombrado (o lm_ps3_ps3.self vía make_fself)
    sys/main.dol, sys/fst.bin
    files/...        <- GameData/GLMP01_rev0/files
    saves/card_a/    <- se crea solo (partidas .gci, compatibles con Dolphin)
    lm360.log        <- log de arranque (se escribe en la misma carpeta)
```

Para CFW/HEN, el paso de empaquetado es un solo comando (usa el `fake_scetool` y el Python 2.7
del PSDK3v2 en `C:\PSDK3v2`, ajustable con el primer argumento):

```bat
make_pkg.bat
```

**Icono y fondo del XMB** (opcionales): pon estos archivos en la carpeta `PS3/` antes de
empaquetar. Sin `ICON0.PNG` se usa el icono por defecto del PSDK3v2.

| Archivo | Tamaño | Qué es |
|---|---|---|
| `ICON0.PNG` | 320×176 | Icono del juego |
| `PIC1.PNG` | 1920×1080 | Imagen de fondo al seleccionar el juego |

Genera en `dist/`:

- **`EBOOT.BIN`** — SELF *fake-signed* (tipo APP) para copiar a mano en `USRDIR/` (FTP/multiman).
- **`LuigisMansionPS3.pkg`** (~294 MB) — instalable desde XMB → Install Package Files
  (NPDRM `UP0001-LM3600001_00-0000000000000000`, categoría HG). **El PKG es completo**: incluye
  `USRDIR/EBOOT.BIN` + `USRDIR/sys/` + `USRDIR/files/` del disco extraído; instalar y jugar.
  (Si el paso «game files» del script no encuentra `GameData/`, genera un PKG solo-ejecutable
  y tendrás que copiar `sys/` y `files/` a mano tras instalar.)

## Primera prueba en consola — qué mirar

1. **Arranque:** `lm360.log` debe llegar a `[boot] FST ...; entering ...` sin `[fatal]`.
   Si hay fatal, el log y `lm360_gx.log` son el diagnóstico (como en Xbox).
2. **Imagen:** título en 16:9. Un archivo `lm360_43.txt` junto al `EBOOT.BIN` fuerza 4:3.
   Para diagnosticar fallos, pon `LM_DEBUG=1` en `lm_env.txt`.
3. **Controles PS3:** Cruceta = botón A (abajo), Círculo = B, Cuadrado = X, Triángulo = Y,
   L1/R1 = Z, L2/R2 = L/R (analógicos), sticks = principal/C, Start o Select en el juego =
   START. **Select+START 2 s** = salir al XMB. R3 guarda en el log el detalle de un fotograma.
4. **Audio:** 32 kHz del juego resampleado a 48 kHz; si no suena, mirar `[audio]` en el log.
5. **Guardado:** el juego crea `saves/card_a/*.gci` (se puede copiar a Dolphin y de vuelta).
6. **Idioma:** `lm_env.txt` con `LM_LANGUAGE=pt` para el pack PT-BR (carpeta `lang/pt/`,
   generada con `Tools/lm_language.py` igual que en Xbox); sin menú en pantalla en esta versión.

Recompilar el juego **no** requiere tocar este puerto: el mismo `Builds/gen` sirve para Xbox y PS3.
Nunca compartas el SELF/hogar: contiene código traducido de tu `main.dol`.

Luigi's Mansion es marca de Nintendo. Este proyecto no está afiliado ni respaldado por Nintendo.
