#!/usr/bin/env bash
# Sube los modelos (spiffs_data/) a la partición "storage" usando las
# herramientas que instala el core esp32 de Arduino. No toca el programa.
#   tools/arduino_flash_models.sh [/dev/ttyUSB0] [baudios, 460800 por defecto]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${1:-/dev/ttyUSB0}"
BAUD="${2:-460800}"  # 921600 corta a veces con el CH340
TOOLS="$HOME/.arduino15/packages/esp32/tools"
MKSPIFFS="$(ls -d "$TOOLS"/mkspiffs/*/mkspiffs | sort -V | tail -1)"
ESPTOOL="$(ls -d "$TOOLS"/esptool_py/*/esptool | sort -V | tail -1)"

# Offset y tamaño de la partición "storage", leídos de partitions.csv.
# app factory en 0x10000 de 2M → storage empieza en 0x210000, 13M.
OFFSET=0x210000
SIZE=$((13 * 1024 * 1024))

OUT="$(mktemp -d)/spiffs.bin"
"$MKSPIFFS" -c "$ROOT/spiffs_data" -b 4096 -p 256 -s "$SIZE" "$OUT"
"$ESPTOOL" --chip esp32s3 --port "$PORT" --baud "$BAUD" write-flash "$OFFSET" "$OUT"
echo "Modelos subidos a $PORT en $OFFSET"
