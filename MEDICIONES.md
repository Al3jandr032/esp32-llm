# Mediciones en la placa (2026-11-21)

Placa: ESP32-S3 UNO (módulo N16R8, chip rev v0.2, 8 MB PSRAM octal), por CH340 en `/dev/ttyUSB0`.
Firmware compilado con **Arduino IDE, core esp32 3.3.12** (ESP-IDF 5.5.5 precompilado).
Prompt "Once upon a time", temperatura 0, 256 tokens. MB = 2^20 bytes.

| Modelo | tok/s | ms/token | MB/s de PSRAM | PSRAM usada | Carga (ms) |
|---|---|---|---|---|---|
| [1] 260K float32 | 27.3 | 36.6 | 27.5 | 1.69 MB | 1131 |
| [2] 260K int8 | 37.3 | 26.8 | 11.8 | 0.96 MB | 846 |
| [3] 3M int8 | 10.7 | 93.6 | 34.2 | 4.76 MB | 2401 |

- [c] con "Once upon a time", greedy: int8 3.18× más chico y 1.36× más rápido que float32.
  Se separan en el mismo punto que en la laptop (token 71): el texto de [1] y [2] en la placa
  es idéntico al de `compare.py`. Leído comparando los textos; el firmware no cuenta el token.
- [4]: ¿NULL? **sí**. Necesita 12.01 MB; la PSRAM tiene 8.00 MB libres (bloque mayor 7.87 MB).
- [3] diez veces seguidas: sin reinicios ni watchdog, 10.7 tok/s en las diez, PSRAM libre
  vuelve a 8.00 MB después de cada corrida (sin fugas).
- compare.py con 25 prompts (`tools/prompts.txt`, 128 tokens, greedy, en laptop):
  - Tokens iguales con el mismo contexto: media **98.7 %**, mediana 99.2 %, peor caso **96.9 %**.
  - KL media **0.00056** nats (peor prompt 0.00074).
  - Idénticas hasta separarse: media 71 tokens, mínimo 8, máximo 128 (4 de 25 nunca se separan
    en 128 tokens). Los conteos incluyen los tokens del prompt.

## Cambios hechos al código o a la partición

- Se compiló con Arduino IDE en vez de ESP-IDF. `main/` compila con los dos:
  `demo_main()` en vez de `app_main()` bajo Arduino, entrada por `Serial.read()`,
  y `#pragma GCC optimize("O2")` en los motores (el core compila con `-Os`).
- Sketch en `arduino/llm_demo/` (copias generadas con `tools/arduino_sync.sh`).
  Modelos subidos con `tools/arduino_flash_models.sh` (mkspiffs + esptool, 460800 baudios).
- `llm.c`: `inline void matmul` → `static inline` (podía fallar al enlazar).
- `sdkconfig.defaults`: pila de la tarea principal a 8 KB (solo ESP-IDF).
- Partición sin cambios: 2 MB app + 13 MB SPIFFS. Modelos sin regenerar; los números de las láminas no cambian.

## Problemas pendientes

- **Los tok/s son del build de Arduino.** Ese core usa 32 KB de caché de datos con líneas de 32 B,
  frente a 64 KB / 64 B en `sdkconfig.defaults`. Un build con ESP-IDF debería dar algo más
  (el proyecto original reporta ~12 tok/s para el 3M). Si las láminas usan estos números,
  indicar "build de Arduino".
- "Limitado por memoria": el 3M int8 lee 34.2 MB/s de PSRAM, cerca de los ~40 MB/s estimados.
  El 260K int8 solo lee 11.8 MB/s: con un modelo tan chico el límite es el cómputo, no la memoria.
- El arranque imprime `E esp_core_dump_flash: No core dump partition found!`. Es inofensivo
  (el core de Arduino busca esa partición).
- Falta el video de respaldo del demo.
