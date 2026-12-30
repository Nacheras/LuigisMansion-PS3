# Luigi's Mansion — PS3

**Español** | [English](#english)

Port nativo para **PlayStation 3** de **Luigi's Mansion** (Nintendo GameCube), construido sobre la
recompilación del disco que ya usa el port de Xbox 360 (`LuigisMansion-X360`): el juego se
recompila desde **tu propio disco** a código Cell/PowerPC nativo (`.self`) y corre directamente
en la consola, **sin emulación de GameCube**. El PPE de la PS3 es PowerPC big-endian como el
Xenon de Xbox 360 y el Gekko de GameCube, así que el runtime recompilado y el HLE de la SDK de
GameCube se reutilizan tal cual; lo nuevo es la capa de plataforma PS3 (RSX, cellAudio, cellPad,
fibras propias en asm).

**Estado:** jugable en una PS3 real. Arranca, se ve en 16:9, tiene sonido, mando y partidas guardadas.
El rendimiento es el punto pendiente: no llega a 30 fps estables y las escenas cargadas de la mansión
bajan a unos 12-13 fps. Los cambios respecto a la primera versión están en [`CHANGELOG.md`](CHANGELOG.md).

**No se incluye ningún dato del juego, y no se incluirá.** Necesitas tu propia copia:
la versión europea, revisión 0 (*Luigi's Mansion (Europe) (En,Fr,De,Es,It)*, `GLMP01`).
Nunca compartas los archivos que genera la compilación: contienen código traducido del juego.

| Xbox 360 (proyecto base) | PS3 (este repo) |
|---|---|
| Xenos / D3D9, shaders HLSL generados en runtime | RSX / libgcm: programas de fragmentos generados en ejecución y transformación de vértices en la GPU, con shaders Cg precompilados (`sce-cgc`) de apoyo |
| XAudio2 | cellAudio (resample 32 → 48 kHz), con el mezclador en una SPU |
| XInput | cellPad (Select+START 2 s = salir al XMB) |
| Fibras Win32 | Fibras PPC propias en asm (`Source/ps3/fiber_switch.S`) |
| Menú de idioma D3D | `LM_LANGUAGE` en `lm_env.txt` (sin menú en pantalla en v1) |

## Screenshots
![Title](screenshots/02-title-press-start.jpg)

## Compilarlo tú mismo

**Necesitas:**

- Windows con el **Cell SDK oficial 475** (`C:\usr\local\cell`, variables `CELL_SDK`/`SCE_PS3_ROOT`).
- **msys64 bash** y **Python 3** con `numpy` y `zstandard`
  (`python -m pip install --user numpy zstandard`).
- Los headers Dolphin y los símbolos, en `Reference/` (no están en el repo):
  ```sh
  git clone https://github.com/EduDicaseGameplay/sms-xenon-languages Reference/sms-xenon-languages
  git clone https://github.com/rob646464/luigis-mansion-recompiled Reference/LuigisMansionPC
  ```
- Tu imagen del disco europeo rev0 (`.rvz` o `.iso`).

El archivo `Compilar.bat` lo automatiza todo, al ejecutarlo compila el PKG directamente, sino se puede compilar paso a paso desde la línea de comandos siguiendo estos pasos:

**Pasos** (desde la raíz del repo):

1. Extrae tu disco:
   `python Tools/rvz_extract.py extract "<tu imagen>.rvz" GameData/GLMP01_rev0`
2. Genera el código recompilado (el mismo `Builds/gen` sirve para Xbox 360 y PS3):
   ```sh
   python Tools/recomp/make_hooks.py Tools/recomp/GLMP01_names.txt Tools/recomp/hooks.txt
   python Tools/recomp/ppc_recomp.py --dol GameData/GLMP01_rev0/sys/main.dol \
     --symbols Reference/LuigisMansionPC/decomp/config/GLMP01_00/symbols.txt \
     --names Tools/recomp/GLMP01_names.txt --hooks Tools/recomp/hooks.txt \
     --localize Tools/recomp/localize.txt --localize-all --out Builds/gen
   ```
3. Compila: `cd PS3 && bash build_ps3.sh` (produce `lm_ps3.self`). El proyecto de Visual Studio 2012
   (`PS3/LuigisMansionPS3.sln`) **no está actualizado** con los archivos nuevos; usa `make`.
4. Empaqueta para la consola: `cd PS3 && make_pkg.bat` (usa el `fake_scetool` y el Python 2.7
   del PSDK3v2 en `C:\PSDK3v2`, ajustable con el primer argumento). Genera en `PS3/dist/`:
   - `EBOOT.BIN` — SELF *fake-signed* para copiar a mano en `USRDIR/`.
   - `LuigisMansionPS3.pkg` (~294 MB) — instalable desde XMB → *Install Package Files*;
     **es autocontenido**: incluye el ejecutable y el juego entero (`sys/` + `files/`).

**En la consola**, la carpeta de instalación es `/dev_hdd0/game/LM3600001/USRDIR/` con:

```
EBOOT.BIN
sys\main.dol, sys\fst.bin
files\...        (del disco extraído; el PKG ya los trae)
```

Arranca desde la columna de juegos del XMB. Las partidas se guardan en `saves\card_a\*.gci`
junto al ejecutable (compatibles con Dolphin). Los logs `lm360.log`/`lm360_gx.log` se escriben
en esa misma carpeta. Detalle completo y checklist de primera prueba: [`PS3/README.md`](PS3/README.md).

**Controles:** Cruceta = A · Círculo = B · Cuadrado = X · Triángulo = Y · L1/R1 = Z ·
L2/R2 = L/R analógicos · sticks = stick principal / C · START y SELECT = START en el juego.
R3 guarda en el log el detalle de un fotograma (para diagnosticar fallos gráficos).
**Select+START pulsados 2 s = salir al XMB.**

**Idioma:** los cinco idiomas europeos se eligen dentro del juego. El pack en portugués de
Brasil es opcional (igual que en Xbox): genera `lang/` con `Tools/lm_language.py` desde tus
discos y pon en `lm_env.txt` la línea `LM_LANGUAGE=pt`; elige *English* en el menú del juego
(el portugués ocupa su lugar).

**Pantalla:** 16:9 por defecto. Un archivo `lm360_43.txt` junto al `EBOOT.BIN` fuerza 4:3.

**Opciones:** se ponen en `lm_env.txt`, junto al `EBOOT.BIN`. La lista está en
[`CHANGELOG.md`](CHANGELOG.md). Con `LM_GX_THREAD=1` el dibujo usa el segundo hilo del PPU y con
`LM_DEBUG=1` se escribe el log completo.

## Limitaciones conocidas

- No llega a 30 fps estables en las escenas cargadas.
- Las texturas con mipmaps se suben **sin niveles mipmap** (posible shimmering).
- Materiales con **más de 8 etapas TEV** se ejecutan truncados a 8 (queda en el log).
- `GXReadPixMetric` devuelve 0.

## ¿Encontraste un bug?

Si algo va mal (imagen, sonido, cuelgues, tirones, controles), abre un
[issue](../../issues/new/choose). Ayuda mucho incluir:

- los ficheros **`lm360.log`** y **`lm360_gx.log`** que el juego escribe junto al `EBOOT.BIN`
  (mejor con `LM_DEBUG=1` en `lm_env.txt`);
- qué estabas haciendo y en qué parte del juego, y si puedes un vídeo corto o foto;
- tu consola (modelo), CFW/HEN y cómo has instalado (PKG o carpeta).

## Créditos

- El núcleo gráfico/de audio GX proviene del port a PC/Xbox 360 de Super Mario Sunshine
  (MIT; ver `Source/thirdparty/sms_gx/LICENSE.txt` y `Source/thirdparty/sms_audio/LICENSE.txt`).
- El ensamblador de programas de fragmentos procede de `cgcomp`, de
  [PSL1GHT](https://github.com/ps3dev/PSL1GHT) (MIT; ver `Source/gxrsx/fpasm/LICENSE.PSL1GHT`).
- Los nombres de símbolos vienen de la configuración del proyecto de decompilación de
  Luigi's Mansion (dominio público).
- El texto en portugués de Brasil es obra de los autores de la traducción fan (no incluido).

Luigi's Mansion es marca registrada de Nintendo. Este proyecto no tiene afiliación ni respaldo de Nintendo.

---

## English

Native **PlayStation 3** port of **Luigi's Mansion** (Nintendo GameCube), built on the disc
recompilation already used by the Xbox 360 port (`LuigisMansion-X360`): the game is recompiled
from **your own disc** into native Cell/PowerPC code (`.self`) that runs directly on the console,
with **no GameCube emulation**. The PS3's PPE is big-endian PowerPC like the Xbox 360's Xenon and
the GameCube's Gekko, so the recompiled runtime and the GameCube SDK HLE carry over unchanged;
what is new is the PS3 platform layer (RSX, cellAudio, cellPad, own asm fibers).

**Status:** playable on a real PS3: it boots, runs in 16:9, and has sound, controls and saves.
Performance is the open issue: it does not hold 30 fps, and busy mansion scenes drop to about
12-13 fps. Changes since the first version are listed in [`CHANGELOG.md`](CHANGELOG.md) (Spanish).

**No game data is included, and none will be.** You need your own copy: the European release,
revision 0 (*Luigi's Mansion (Europe) (En,Fr,De,Es,It)*, `GLMP01`). Never share the files the
build produces: they contain code translated from the game.

### Building it yourself

**You need:** Windows with the official **Cell SDK 475** (`CELL_SDK`/`SCE_PS3_ROOT` set); msys64
bash; Python 3 with `numpy`/`zstandard`; the Dolphin headers and symbols under `Reference/` (clone
`EduDicaseGameplay/sms-xenon-languages` and `rob646464/luigis-mansion-recompiled` there); and
your own European rev0 disc image (`.rvz`/`.iso`).

`Compilar.bat` file automates everything; running it compiles the PKG directly. Alternatively, you can compile it step-by-step from the command line by following these steps:

**Steps:** extract the disc (`Tools/rvz_extract.py` → `GameData/GLMP01_rev0`), generate the
recompiled code (`Tools/recomp/make_hooks.py`, then `ppc_recomp.py` → `Builds/gen`; full commands
in the Spanish section), then build with `cd PS3 && bash build_ps3.sh`. The VS2012 project is
**not up to date** with the new files. Run `PS3/make_pkg.bat` to produce `dist/EBOOT.BIN`
(fake-signed SELF) and `dist/LuigisMansionPS3.pkg` (~294 MB, self-contained). Install from the XMB
(*Install Package Files*) or copy the folder to `/dev_hdd0/game/LM3600001/USRDIR/`.
More details: [`PS3/README.md`](PS3/README.md).

**Controls:** Cross = A · Circle = B · Square = X · Triangle = Y · L1/R1 = Z · L2/R2 = analog
L/R · sticks = main stick / C-stick · START and SELECT = in-game START. **Select+START held
for 2 s exits to the XMB.** R3 writes one frame's drawing details to the log. The picture is
16:9 unless a `lm360_43.txt` file sits next to `EBOOT.BIN`. The five European languages are chosen inside the game; the optional
Brazilian Portuguese pack is selected with `LM_LANGUAGE=pt` in `lm_env.txt`. `LM_GX_THREAD=1`
draws on the PPU's second hardware thread; `LM_DEBUG=1` writes the full log.

**Known limitations:** no stable 30 fps in busy scenes; GX mipmaps uploaded as level 0 only;
materials with more than 8 TEV stages truncated to 8; `GXReadPixMetric` returns 0.

### Found a bug?

Please open an [issue](../../issues/new/choose) with `lm360.log` and `lm360_gx.log` (written next
to `EBOOT.BIN`), what you were doing and where in the game, a short video/photo if you can, and
your console model + CFW/HEN + install method (PKG or folder).

### Credits

The GX graphics/audio core comes from the Super Mario Sunshine PC/Xbox 360 port (MIT, see
`Source/thirdparty/sms_gx/LICENSE.txt` and `Source/thirdparty/sms_audio/LICENSE.txt`). The fragment
program assembler comes from PSL1GHT's `cgcomp` (MIT, `Source/gxrsx/fpasm/LICENSE.PSL1GHT`). Symbol
names come from the Luigi's Mansion decompilation project's configuration (public domain). The
Brazilian Portuguese text is the work of the fan-translation authors (not included).

Luigi's Mansion is a trademark of Nintendo. This project is not affiliated with or endorsed by Nintendo.
