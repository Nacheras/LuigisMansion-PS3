# Cambios respecto a la primera versión

La versión original compilaba, pero no se había probado en consola y en una PS3 real se quedaba con la pantalla en negro. Esta versión arranca, se ve, suena y se puede jugar en 16:9.

## Pantalla en negro y arranque

- **Memoria de la RSX:** el renderizador usaba memoria principal sin mapearla para la GPU. Ahora se reserva y se mapea con `cellGcmMapMainMemory`.
- **Profundidad:** se ajusta el rango Z de GameCube al de la RSX. Sin esto se recortaba gran parte de la geometría 3D.
- **Recortes y viewport:** se toleran valores no válidos (NaN, números enormes o scissor de ancho nulo) que descartaban el dibujo.
- **Atasco en el logo de Nintendo:** el hilo principal ahora cede tiempo en cada fotograma para que funcionen los hilos de carga.

## Gráficos

- Combinadores TEV: programas de fragmentos generados en ejecución (`lm_tev`, `fp_assembler`, `fpasm`).
- Transformación e iluminación de vértices en la GPU (`lm_xf`, `vp_builder`).
- Correcciones de colores, texturas, copias del EFB, reflejos, efectos, pomos de las puertas y Luigi invisible.
- Sombras.
- Cinemáticas visibles.

## Pantalla 16:9

- Vista 3D ampliada a los lados (Hor+), con el descarte de objetos ajustado.
- Menús, textos, HUD y Game Boy Horror sin estirar.
- Retrato del profesor E. Gadd y mapa colocados dentro de la Game Boy.
- El archivo `lm360_43.txt` sigue forzando 4:3.

## Sonido

- Corregido el orden de las muestras en la salida estéreo (voces agudas y sonido "enlatado").
- Corregido el manejo del búfer cuando se quedaba sin datos.
- Mezclador de audio ejecutado en una SPU.

## Mando, partidas y sistema

- Botones y sticks leídos correctamente (START, pulsaciones fantasma, extremos de los sticks invertidos).
- Guardar y cargar partida.
- Salir desde el botón PS sin que la consola pite ni haya que forzar el cierre.
- Refresco a 59,94 Hz (PAL60) para un ritmo más regular.

## Rendimiento

- Hilo de render separado (opcional, `LM_GX_THREAD`).
- Unión de dibujos pequeños (partículas) y ruta rápida de vértices.
- Caché de texturas y menos sincronizaciones de memoria.
- Funciones del juego muy usadas reescritas en nativo (matrices y búsquedas de datos).
- Perfilador desactivado por defecto (`-DLM_PROFILE` lo recupera).
- Log reducido a errores y avisos.

## Opciones de `lm_env.txt`

| Opción | Efecto |
|---|---|
| `LM_GX_THREAD=1` o `2` | Render en el segundo hilo del PPU (1: un fotograma por delante; 2: espera cada fotograma) |
| `LM_DEBUG=1` | Log completo |
| `LM_SPU_AUDIO=0` | Mezcla de audio en el PPU |
| `LM_PAL50=1` | Refresco a 50 Hz |
| `LM_SHADOWS=0` | Sin sombras |
| `LM_2D_STRETCH=1` | Menús y HUD estirados |
| `LM_WS_PARTIAL=0` | No recolocar las vistas 3D pequeñas en 16:9 |
| `LM_MERGE_FAST=0` | Sin la ruta rápida de vértices |
| `LM_NATIVE_MTX=0` | Sin las funciones nativas de matrices |

## Limitaciones conocidas

- El rendimiento no llega a 30 fps estables: en las escenas cargadas de la mansión baja a unos 12-13 fps.

## Compilación

- El `PS3/Makefile` incluye los archivos nuevos y compila el programa de SPU.
- El proyecto de Visual Studio 2012 (`PS3/LuigisMansionPS3.sln`) no está actualizado: hay que compilar con `make`.
- Si vienes de la primera versión, hay que volver a generar el código recompilado (`Builds/gen`) porque cambió `Tools/recomp/hooks_extra.txt`.

## Créditos de código añadido

`Source/gxrsx/fpasm` procede de `cgcomp`, de [PSL1GHT](https://github.com/ps3dev/PSL1GHT) (licencia MIT, incluida en `LICENSE.PSL1GHT`).
