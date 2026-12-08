# De bits a modelos: cuantización de LLMs en un ESP32-S3

[![Licencia: MIT (parcial)](https://img.shields.io/badge/licencia-MIT%20(parcial)-blue.svg)](#licencia-y-procedencia)
![Chip: ESP32-S3](https://img.shields.io/badge/chip-ESP32--S3-E7352C.svg)
![Arduino core esp32 3.3](https://img.shields.io/badge/Arduino%20core-esp32%203.3-00979D.svg)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)

Código del demo de la charla **«De bits a modelos: cuantización para correr IA en un microcontrolador»**
(Python CDMX, 8 de diciembre de 2026). El mismo modelo de lenguaje corre en **float32** y en **int8**
dentro de un ESP32-S3 de 8 MB de PSRAM, y después se muestra lo que la cuantización desbloquea:
un modelo 12× más grande que en float32 no cabe en el chip.

> **English summary.** Demo code for a Spanish-language talk on quantization. It runs Karpathy's
> [llama2.c](https://github.com/karpathy/llama2.c) TinyStories models on an ESP32-S3 (N16R8 module)
> through the [esp32-llm](https://github.com/doryiii/esp32-llm) port: the same 260K-parameter model
> in float32 vs int8 side by side, plus a 3M-parameter model that only fits in 8 MB of PSRAM once
> quantized to int8. It also ships NumPy tools to quantize llama2.c checkpoints to Q8_0, reproduce the
> chip's int8 inference on a laptop and measure the quality loss.

![stories3M generando texto en un ESP32-S3 (captura del proyecto original esp32-llm)](example.png)

## Resultados medidos en la placa

ESP32-S3 N16R8 (8 MB PSRAM octal) · build de Arduino IDE · prompt `"Once upon a time"`, temperatura 0,
256 tokens · MB = 2²⁰ bytes. Detalle completo en [`docs/MEDICIONES.md`](docs/MEDICIONES.md).

| Opción | Modelo | Archivo | tok/s | PSRAM usada |
|---|---|---|---|---|
| `[1]` | stories260K float32 | 1.01 MB | 27.3 | 1.69 MB |
| `[2]` | stories260K int8 (grupos de 16) | 0.32 MB | 37.3 | 0.96 MB |
| `[3]` | stories3M int8 (grupos de 64) | 3.20 MB | 10.7 | 4.76 MB |
| `[4]` | stories3M float32 | 12.0 MB | — | `malloc` → `NULL`: no cabe |

- **3.18× más chico y 1.36× más rápido**: el int8 de stories260K frente a su original en float32.
- **Las dos historias son idénticas durante 71 tokens** y luego se separan, igual en la placa que en la laptop.
- **Calidad (25 prompts, 128 tokens, en laptop):** con el mismo contexto, el int8 elige el mismo token
  que el float32 en el **98.7 %** de los pasos (peor prompt: 96.9 %); KL media 0.00056 nats.
- stories3M en int8 lee 34.2 MB/s de PSRAM, cerca del límite de ~40 MB/s: está limitado por memoria.

## Hardware

- Placa con **ESP32-S3 y al menos 8 MB de PSRAM** (para stories3M; 2 MB bastan para stories260K)
  y **16 MB de flash**. Probado en una «ESP32-S3 UNO» con módulo **ESP32-S3-N16R8** (PSRAM octal)
  y conversor USB–serie CH340.
- Un cable USB-C. Sin GPU ni nube.

## Estructura

```
main/                 Firmware (C). Compila con ESP-IDF y, vía el sketch, con Arduino.
  llm.c / llm8.c        Motores float32 e int8 (derivados de run.c / runq.c de llama2.c)
  engine_f32.c / _q8.c  Incluyen cada motor con un prefijo de símbolos para enlazar ambos
  main.c                Menú por puerto serie, medición de tok/s, PSRAM y MB/s
arduino/llm_demo/     Sketch de Arduino IDE (las fuentes se copian con tools/arduino_sync.sh)
spiffs_data/          Modelos y tokenizadores que se graban en la partición SPIFFS
tools/                Herramientas en Python + NumPy
  llama_ref.py          Forward pass de referencia, float32 e int8 (W8A8, igual que el chip)
  quantize_q80.py       float32 → int8 Q8_0, con reporte de SQNR por tensor
  compare.py            float32 vs int8: punto de divergencia, % de tokens iguales, KL
  explain_group.py      Desarma un grupo de 16 pesos reales, bit a bit (para proyectar)
  arduino_sync.sh       Copia main/ al sketch
  arduino_flash_models.sh  Graba spiffs_data/ en la flash con mkspiffs + esptool
docs/
  MEDICIONES.md         Mediciones en la placa y cambios hechos al firmware
  WORKFLOW.md           Guía para entrenar tiny LLMs útiles para una tarea específica
```

## Inicio rápido

### 1. En la laptop (sin placa)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Cuantizar stories260K a int8 (reproduce bit a bit el archivo incluido)
python tools/quantize_q80.py spiffs_data/stories260K.bin spiffs_data/stories260K-q80.bin

# Comparar float32 contra int8 con un prompt…
python tools/compare.py spiffs_data/stories260K.bin spiffs_data/stories260K-q80.bin \
    --tok spiffs_data/tok512.bin --prompt "Once upon a time"

# …o con los 25 prompts de tools/prompts.txt (media y peor caso)
python tools/compare.py spiffs_data/stories260K.bin spiffs_data/stories260K-q80.bin \
    --tok spiffs_data/tok512.bin --prompts tools/prompts.txt

# Ver la cuantización de un grupo de 16 pesos reales
python tools/explain_group.py spiffs_data/stories260K.bin --tensor wq --layer 0 --group 3 --show 16
```

### 2. En la placa con Arduino IDE (camino probado)

1. Instala el core **esp32 de Espressif 3.3.x** en Arduino IDE.
2. Copia el firmware al sketch: `tools/arduino_sync.sh`
3. Abre `arduino/llm_demo/llm_demo.ino` y configura en *Herramientas*:
   placa **ESP32S3 Dev Module**, PSRAM **OPI PSRAM**, Flash Size **16MB (128Mb)**,
   USB CDC On Boot **Disabled**. Compila y sube.
4. Graba los modelos en la partición SPIFFS (no toca el programa):
   ```bash
   tools/arduino_flash_models.sh /dev/ttyUSB0
   ```
5. Abre el monitor serie a **115200** baudios.

En Linux, si no tienes permiso sobre el puerto: `sudo usermod -aG dialout $USER` y vuelve a iniciar sesión.

### 3. Con ESP-IDF

```bash
idf.py set-target esp32s3
idf.py build
idf.py -p /dev/ttyUSB0 flash monitor     # Ctrl+] para salir
```

`sdkconfig.defaults` configura 16 MB de flash, PSRAM octal, 240 MHz, 64 KB de caché de datos y la
tabla de particiones (2 MB de app + 13 MB de SPIFFS). La imagen SPIFFS se genera desde `spiffs_data/`
y se graba junto con el programa. La dependencia `espressif/esp-dsp` la descarga el component manager.

> Las mediciones de arriba son del build de Arduino. El build de ESP-IDF usa la caché de datos completa
> (64 KB / líneas de 64 B frente a 32 KB / 32 B del core de Arduino) y debería ser algo más rápido, pero
> no se ha medido en esta placa.

Si tu placa usa el USB nativo del chip en lugar de un CH340, cambia la consola en `sdkconfig.defaults`
por `CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=y`.

## El menú por serie

| Tecla | Acción |
|---|---|
| `1` | stories260K en float32 |
| `2` | stories260K en int8 |
| `3` | stories3M en int8 |
| `4` | Intenta reservar stories3M en float32 (12 MB) y muestra que la PSRAM devuelve `NULL` |
| `c` | Corre `1` y `2` en greedy y compara tamaño, tok/s y MB/s leídos de PSRAM |
| `p` / `t` / `n` / `s` | Cambia prompt, temperatura, tokens máximos (1–512) y semilla |

## Cómo funciona la cuantización

Formato **Q8_0** de `runq.c`: cada grupo de `GS` pesos consecutivos comparte una escala float32.

```
escala = max(|w|) / 127      q = round(w / escala)      w ≈ q · escala
```

- **Grupos, no tensores.** Una escala por grupo evita que un peso extremo ensanche el escalón de todos
  los demás: en stories260K el SQNR a 8 bits es de 46.7 dB con grupos de 16, frente a 37.7 dB con una
  escala por matriz.
- **El tamaño de grupo cuesta bytes.** Las escalas añaden 4/GS bytes por peso: 3.2× de compresión con
  `GS=16`, 3.76× con `GS=64`.
- **Restricciones del motor int8.** La instrucción SIMD `EE.VMULAS.S8` procesa 16 bytes por vuelta:
  `GS` debe ser múltiplo de 16 y dividir `dim` y `hidden_dim`. stories260K tiene `hidden_dim = 172`,
  así que `quantize_q80.py` lo rellena a 176 con neuronas en cero; el modelo calcula exactamente lo mismo.
- **Redondeo de C, no de NumPy.** `np.round` redondea los empates al par; `roundf` de C los aleja del
  cero. Las herramientas usan el de C (`c_round` en `llama_ref.py`) para coincidir bit a bit con el
  firmware.
- **W8A8.** El chip también cuantiza las activaciones antes de cada producto matricial;
  `llama_ref.py` hace lo mismo, por eso sus resultados en la laptop sirven para predecir los del chip.

Para cuantizar tu propio checkpoint de llama2.c (formato v0):

```bash
python tools/quantize_q80.py mi_modelo.bin spiffs_data/mi_modelo-q80.bin --gs 64
```

## Cambios respecto a esp32-llm

- Los dos motores (float32 e int8) se compilan en **un solo binario** con prefijos de símbolos
  (`engine_prefix.h`), en lugar de elegir uno en `menuconfig`.
- Menú interactivo por serie con métricas: tok/s, ms/token, PSRAM usada, MB/s y tiempo de carga.
- El firmware compila con ESP-IDF y con Arduino (`demo_main()`, entrada por `Serial.read()`).
- Los motores guardan tokens y tiempo de la última generación y ceden al RTOS una vez por segundo en
  lugar de en cada token.
- Configuración para placas N16R8 con consola por UART0 (CH340).
- Herramientas de cuantización y verificación en Python.

Las optimizaciones de esp32-llm se conservan: producto matricial int8 con instrucciones SIMD del
Xtensa, float32 con `esp-dsp`, decuantización al vuelo de la tabla de embeddings y activaciones en la
RAM interna.

## Limitaciones conocidas

- Los modelos solo escriben cuentos infantiles en inglés (dataset TinyStories). Para tareas reales,
  ver [`docs/WORKFLOW.md`](docs/WORKFLOW.md).
- El punto donde float32 e int8 se separan depende del orden de las sumas; en otro chip o con otro
  motor puede cambiar.
- Con stories260K el límite es el cómputo, no la memoria (lee solo 11.8 MB/s de PSRAM).
- Bajo Arduino, el arranque imprime `E esp_core_dump_flash: No core dump partition found!`; es inofensivo.
- Grabar los 13 MB de SPIFFS por un CH340 tarda; si solo usas los modelos incluidos (4.75 MB) puedes
  reducir la partición en `partitions.csv` y en `tools/arduino_flash_models.sh`.

## Créditos

- [llama2.c](https://github.com/karpathy/llama2.c) y [tinyllamas](https://huggingface.co/karpathy/tinyllamas), de Andrej Karpathy.
- [esp32-llm](https://github.com/doryiii/esp32-llm), de Dory: el port de llama2.c al ESP32-S3 sobre el que se construye este proyecto.
- [TinyStories](https://arxiv.org/abs/2305.07759), de Ronen Eldan y Yuanzhi Li (2023).

## Licencia y procedencia

Ver [`LICENSE`](LICENSE). En resumen:

- Las contribuciones de este repositorio (`tools/`, `arduino/`, `docs/`, el menú y la integración del
  firmware) se publican bajo **licencia MIT**.
- `main/llm.c` y `main/llm8.c` derivan de llama2.c (MIT, © 2023 Andrej Karpathy).
- El port original de esp32-llm **no declara licencia** en su repositorio. Se incluye con atribución;
  sus derechos pertenecen a su autora.

## Autor

**Alex López** · GitHub [@Al3jandr032](https://github.com/Al3jandr032) · X [@ZayneBit](https://x.com/ZayneBit)
