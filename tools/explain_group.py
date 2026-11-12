"""Muestra, paso a paso, cómo se cuantiza UN grupo de pesos reales del modelo.

    python tools/explain_group.py spiffs_data/stories260K.bin --tensor wq --layer 0 --group 3

Pensado para proyectar en la charla: float32 (32 bits) → escala + int8 (8 bits) → reconstrucción.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from llama_ref import c_round, load_f32  # noqa: E402


def f32_bits(x: float) -> str:
    b = struct.unpack(">I", struct.pack(">f", x))[0]
    s = f"{b:032b}"
    return f"{s[0]} {s[1:9]} {s[9:]}"  # signo | exponente | mantisa


def i8_bits(v: int) -> str:
    return f"{v & 0xFF:08b}"  # complemento a dos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tensor", default="wq", choices=["wq", "wk", "wv", "wo", "w1", "w2", "w3"])
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--group", type=int, default=0)
    ap.add_argument("--gs", type=int, default=16)
    ap.add_argument("--show", type=int, default=8, help="cuántos valores del grupo imprimir")
    a = ap.parse_args()

    m = load_f32(a.model)
    w = np.asarray(getattr(m, a.tensor)[a.layer], np.float32).reshape(-1)
    g = w[a.group * a.gs : (a.group + 1) * a.gs]

    wmax = float(np.abs(g).max())
    scale = np.float32(wmax / 127.0)
    q = c_round(g / scale).astype(np.int8)
    back = q.astype(np.float32) * scale

    print(f"{a.tensor}[capa {a.layer}], grupo {a.group}: {a.gs} pesos\n")
    print(f"max |w| = {wmax:.6f}   →   escala = {wmax:.6f} / 127 = {scale:.8f}")
    print(f"escala en memoria (float32): {f32_bits(float(scale))}\n")
    print(f"{'float32 original':>17}  {'bits (signo exp mantisa)':<36} {'÷ escala':>9}  {'int8':>5}  {'bits':>8}  {'q × escala':>11}  {'error':>9}")
    for x, v, y in list(zip(g, q, back))[: a.show]:
        print(f"{x:>17.6f}  {f32_bits(float(x)):<36} {x / scale:>9.3f}  {int(v):>5}  {i8_bits(int(v)):>8}  {y:>11.6f}  {x - y:>+9.6f}")

    bits_f32 = 32 * a.gs
    bits_q = 8 * a.gs + 32
    print(f"\nmemoria del grupo: float32 = {bits_f32} bits   int8 + escala = {bits_q} bits "
          f"({bits_f32 / bits_q:.2f}x menos)")
    print(f"error máximo: {np.abs(g - back).max():.6f}  (≤ escala/2 = {scale / 2:.6f})")


if __name__ == "__main__":
    main()
