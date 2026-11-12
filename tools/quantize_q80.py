"""Cuantiza un modelo llama2.c float32 (v0) al formato int8 Q8_0 (v2) que usa el ESP32-S3.

    python tools/quantize_q80.py spiffs_data/stories260K.bin spiffs_data/stories260K-q80.bin

Esquema: cada grupo de GS pesos consecutivos comparte una escala float32
    escala = max(|w|) / 127        q = round(w / escala)        w ≈ q * escala

Restricciones del motor int8 del firmware (instrucción SIMD EE.VMULAS.S8 del ESP32-S3):
  * GS debe ser múltiplo de 16 (la instrucción procesa 16 bytes por vuelta),
  * dim y hidden_dim deben ser múltiplos de GS,
  * cada tensor debe empezar alineado a 16 bytes.

stories260K tiene hidden_dim = 172, que no es múltiplo de 16. Lo rellenamos a 176
con neuronas en cero: w1 y w3 producen 0 en esas filas, silu(0)·0 = 0, y w2 multiplica
ese 0 por columnas en cero. El modelo calcula exactamente lo mismo, solo un poco más ancho.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from llama_ref import MAGIC_Q80, load_f32, quantize_groups  # noqa: E402

SIMD_BYTES = 16


def pad_hidden(w1, w2, w3, target):
    extra = target - w1.shape[0]
    if extra == 0:
        return w1, w2, w3
    w1 = np.pad(w1, ((0, extra), (0, 0)))
    w3 = np.pad(w3, ((0, extra), (0, 0)))
    w2 = np.pad(w2, ((0, 0), (0, extra)))
    return w1, w2, w3


def sqnr_db(w, w_hat):
    """Relación señal/ruido de cuantización: cuántos dB está la señal por encima del error."""
    noise = np.mean((w - w_hat) ** 2)
    return float("inf") if noise == 0 else 10 * np.log10(np.mean(w**2) / noise)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="checkpoint float32 de llama2.c (formato v0)")
    ap.add_argument("dst", help="archivo de salida Q8_0 (formato v2)")
    ap.add_argument("--gs", type=int, default=0, help="tamaño de grupo (por defecto: el mayor múltiplo de 16 posible, máx. 64)")
    args = ap.parse_args()

    m = load_f32(args.src)
    c = m.cfg
    hidden = -(-c.hidden_dim // SIMD_BYTES) * SIMD_BYTES

    if args.gs:
        gs = args.gs
    else:
        gs = next(g for g in (64, 48, 32, 16) if c.dim % g == 0 and hidden % g == 0)
    if gs % SIMD_BYTES or c.dim % gs or hidden % gs:
        sys.exit(f"GS={gs} no es válido: debe ser múltiplo de 16 y dividir dim={c.dim} y hidden_dim={hidden}")

    print(f"modelo: dim={c.dim} hidden={c.hidden_dim}->{hidden} capas={c.n_layers} "
          f"cabezas={c.n_heads}/{c.n_kv_heads} vocab={c.vocab_size} seq={c.seq_len}")
    print(f"grupo:  GS={gs}  (1 escala float32 por cada {gs} pesos int8)\n")

    out = bytearray()
    header = struct.pack("Ii", MAGIC_Q80, 2)
    header += struct.pack("7i", c.dim, hidden, c.n_layers, c.n_heads, c.n_kv_heads, c.vocab_size, c.seq_len)
    header += struct.pack("B", 1 if m.shared_classifier else 0)
    header += struct.pack("i", gs)
    out += header + bytes(256 - len(header))

    # normas: se quedan en float32 (son pocos valores y muy sensibles)
    for arr in (m.rms_att, m.rms_ffn, m.rms_final):
        out += np.ascontiguousarray(arr, np.float32).tobytes()

    report = []

    def emit(name, tensors):
        sig, err = 0.0, 0.0
        for w in tensors:
            if len(out) % SIMD_BYTES:
                sys.exit(f"{name}: tensor desalineado en el offset {len(out)}")
            w = np.ascontiguousarray(w, np.float32)
            q, s = quantize_groups(w.reshape(-1), gs)
            out.extend(q.tobytes())
            out.extend(s.astype(np.float32).tobytes())
            w_hat = q.astype(np.float32).reshape(-1, gs) * s[:, None]
            sig += float(np.sum(w**2))
            err += float(np.sum((w.reshape(-1, gs) - w_hat) ** 2))
        report.append((name, sum(t.size for t in tensors), 10 * np.log10(sig / err) if err else float("inf")))

    w1, w2, w3 = zip(*(pad_hidden(m.w1[l], m.w2[l], m.w3[l], hidden) for l in range(c.n_layers)))
    emit("tok_embeddings", [m.tok_emb])
    emit("wq", m.wq)
    emit("wk", m.wk)
    emit("wv", m.wv)
    emit("wo", m.wo)
    emit("w1", list(w1))
    emit("w2", list(w2))
    emit("w3", list(w3))
    if not m.shared_classifier:
        emit("wcls", [m.wcls])

    Path(args.dst).write_bytes(out)

    print(f"{'tensor':<16}{'pesos':>10}{'SQNR':>10}")
    for name, n, db in report:
        print(f"{name:<16}{n:>10,}{db:>9.1f} dB")
    ratio = m.file_bytes / len(out)
    print(f"\nfloat32: {m.file_bytes:>10,} bytes")
    print(f"int8:    {len(out):>10,} bytes   ({ratio:.2f}x más chico; "
          f"las escalas añaden {4 / gs * 100:.0f}% sobre los int8)")
    print(f"guardado en {args.dst}")


if __name__ == "__main__":
    main()
