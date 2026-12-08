#!/usr/bin/env bash
# Copia el firmware de main/ al sketch de Arduino (arduino/llm_demo/).
# Córrelo cada vez que cambies algo en main/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DST="$ROOT/arduino/llm_demo"
cp "$ROOT"/main/*.c "$ROOT"/main/*.h "$ROOT/partitions.csv" "$DST/"
echo "Sketch listo en $DST"
