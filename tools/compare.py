"""Compara un modelo float32 contra su versión int8, en la laptop.

    python tools/compare.py spiffs_data/stories260K.bin spiffs_data/stories260K-q80.bin \
        --tok spiffs_data/tok512.bin --prompt "Once upon a time"

Mide tres cosas:
  1. Las dos historias en greedy y en qué token se separan.
  2. Con el MISMO contexto (teacher forcing sobre el texto del float32): en qué % de pasos
     el int8 elige el mismo token, y la divergencia KL media entre sus distribuciones.
  3. Tamaño en bytes de cada archivo.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from llama_ref import Runner, Tokenizer, generate, load, softmax  # noqa: E402


def greedy_ids(model, tok, prompt, steps):
    r, ids = Runner(model), tok.encode(prompt)
    token, seq = ids[0], [ids[0]]
    for pos in range(min(steps, model.cfg.seq_len)):
        logits = r.forward(token, pos)
        token = ids[pos + 1] if pos + 1 < len(ids) else int(np.argmax(logits))
        if token == 1:
            break
        seq.append(token)
    return seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("f32")
    ap.add_argument("q80")
    ap.add_argument("--tok", required=True)
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--steps", type=int, default=128)
    a = ap.parse_args()

    mf, mq = load(a.f32), load(a.q80)
    tok = Tokenizer(a.tok, mf.cfg.vocab_size)

    seq_f = greedy_ids(mf, tok, a.prompt, a.steps)
    seq_q = greedy_ids(mq, tok, a.prompt, a.steps)
    split = next((i for i, (x, y) in enumerate(zip(seq_f, seq_q)) if x != y), min(len(seq_f), len(seq_q)))

    def text(seq, start=1, end=None):
        out = b"".join(tok.decode(p, t) for p, t in zip(seq[start - 1 : end], seq[start:end]))
        return out.decode("utf-8", errors="replace")

    print("── 1. Generación greedy ──────────────────────────────")
    print(f"float32: {text(seq_f)}\n")
    print(f"int8:    {text(seq_q)}\n")
    print(f"Idénticas durante {split - 1} tokens. Texto común:\n  «{text(seq_f, 1, split)}»\n")

    # teacher forcing: ambos modelos ven exactamente el mismo contexto
    rf, rq = Runner(mf), Runner(mq)
    agree, kls = 0, []
    for pos, token in enumerate(seq_f[:-1]):
        pf, pq = softmax(rf.forward(token, pos)), softmax(rq.forward(token, pos))
        agree += int(np.argmax(pf) == np.argmax(pq))
        kls.append(float(np.sum(pf * (np.log(pf + 1e-12) - np.log(pq + 1e-12)))))
    n = len(seq_f) - 1
    print("── 2. Mismo contexto, distinto modelo ────────────────")
    print(f"El int8 elige el mismo token que el float32 en {agree}/{n} pasos ({100 * agree / n:.1f}%)")
    print(f"Divergencia KL media: {np.mean(kls):.5f} nats (0 = distribuciones idénticas)\n")

    print("── 3. Tamaño ─────────────────────────────────────────")
    print(f"float32: {mf.file_bytes:>10,} bytes")
    print(f"int8:    {mq.file_bytes:>10,} bytes  ({mf.file_bytes / mq.file_bytes:.2f}x más chico)")


if __name__ == "__main__":
    main()
