"""Compara un modelo float32 contra su versión int8, en la laptop.

    python tools/compare.py spiffs_data/stories260K.bin spiffs_data/stories260K-q80.bin \
        --tok spiffs_data/tok512.bin --prompt "Once upon a time"

Mide tres cosas:
  1. Las dos historias en greedy y en qué token se separan.
  2. Con el MISMO contexto (teacher forcing sobre el texto del float32): en qué % de pasos
     el int8 elige el mismo token, y la divergencia KL media entre sus distribuciones.
  3. Tamaño en bytes de cada archivo.

Con --prompts ARCHIVO (un prompt por línea) corre lo mismo sobre cada prompt y
reporta media y peor caso, en vez de la historia completa:

    python tools/compare.py spiffs_data/stories260K.bin spiffs_data/stories260K-q80.bin \
        --tok spiffs_data/tok512.bin --prompts tools/prompts.txt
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


def teacher_forced(mf, mq, seq):
    """Ambos modelos ven exactamente el mismo contexto (el texto del float32).
    Devuelve (pasos con el mismo token elegido, pasos totales, KL media)."""
    rf, rq = Runner(mf), Runner(mq)
    agree, kls = 0, []
    for pos, token in enumerate(seq[:-1]):
        pf, pq = softmax(rf.forward(token, pos)), softmax(rq.forward(token, pos))
        agree += int(np.argmax(pf) == np.argmax(pq))
        kls.append(float(np.sum(pf * (np.log(pf + 1e-12) - np.log(pq + 1e-12)))))
    return agree, len(seq) - 1, float(np.mean(kls))


def first_split(seq_f, seq_q):
    return next((i for i, (x, y) in enumerate(zip(seq_f, seq_q)) if x != y), min(len(seq_f), len(seq_q)))


def many_prompts(mf, mq, tok, prompts, steps):
    print(f"{'prompt':<42} {'idénticas':>9} {'iguales':>8} {'KL':>9}")
    rows = []
    for prompt in prompts:
        seq_f = greedy_ids(mf, tok, prompt, steps)
        seq_q = greedy_ids(mq, tok, prompt, steps)
        split = first_split(seq_f, seq_q) - 1
        agree, n, kl = teacher_forced(mf, mq, seq_f)
        pct = 100 * agree / n
        rows.append((prompt, split, pct, kl))
        shown = prompt if len(prompt) <= 40 else prompt[:37] + "..."
        print(f"{shown:<42} {split:>9} {pct:>7.1f}% {kl:>9.5f}", flush=True)
    splits = np.array([r[1] for r in rows])
    pcts = np.array([r[2] for r in rows])
    kls = np.array([r[3] for r in rows])
    worst = min(rows, key=lambda r: r[2])
    print(f"\n{len(rows)} prompts, {steps} tokens cada uno (greedy)")
    print(f"Tokens iguales con el mismo contexto: media {pcts.mean():.1f}%, "
          f"mediana {np.median(pcts):.1f}%, peor caso {worst[2]:.1f}% («{worst[0]}»)")
    print(f"Idénticas hasta separarse: media {splits.mean():.0f} tokens, "
          f"mín {splits.min()}, máx {splits.max()}")
    print(f"KL media: {kls.mean():.5f} nats (peor prompt {kls.max():.5f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("f32")
    ap.add_argument("q80")
    ap.add_argument("--tok", required=True)
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--prompts", help="archivo con un prompt por línea (# = comentario)")
    ap.add_argument("--steps", type=int, default=128)
    a = ap.parse_args()

    mf, mq = load(a.f32), load(a.q80)
    tok = Tokenizer(a.tok, mf.cfg.vocab_size)

    if a.prompts:
        lines = Path(a.prompts).read_text(encoding="utf-8").splitlines()
        prompts = [l.strip() for l in lines if l.strip() and not l.lstrip().startswith("#")]
        many_prompts(mf, mq, tok, prompts, a.steps)
        return

    seq_f = greedy_ids(mf, tok, a.prompt, a.steps)
    seq_q = greedy_ids(mq, tok, a.prompt, a.steps)
    split = first_split(seq_f, seq_q)

    def text(seq, start=1, end=None):
        out = b"".join(tok.decode(p, t) for p, t in zip(seq[start - 1 : end], seq[start:end]))
        return out.decode("utf-8", errors="replace")

    print("── 1. Generación greedy ──────────────────────────────")
    print(f"float32: {text(seq_f)}\n")
    print(f"int8:    {text(seq_q)}\n")
    print(f"Idénticas durante {split - 1} tokens. Texto común:\n  «{text(seq_f, 1, split)}»\n")

    agree, n, kl = teacher_forced(mf, mq, seq_f)
    print("── 2. Mismo contexto, distinto modelo ────────────────")
    print(f"El int8 elige el mismo token que el float32 en {agree}/{n} pasos ({100 * agree / n:.1f}%)")
    print(f"Divergencia KL media: {kl:.5f} nats (0 = distribuciones idénticas)\n")

    print("── 3. Tamaño ─────────────────────────────────────────")
    print(f"float32: {mf.file_bytes:>10,} bytes")
    print(f"int8:    {mq.file_bytes:>10,} bytes  ({mf.file_bytes / mq.file_bytes:.2f}x más chico)")


if __name__ == "__main__":
    main()
