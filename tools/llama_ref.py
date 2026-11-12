"""Implementación de referencia en NumPy de los modelos llama2.c (float32 y int8).

Sirve para tres cosas:
  * verificar en la laptop que un modelo cuantizado produce lo mismo que el original,
  * medir cuánto se degrada (top-1, divergencia KL) sin tener la placa conectada,
  * leer el código en la charla: el forward pass cabe en una pantalla.

Formatos soportados:
  * v0 (legacy float32 de llama2.c): 7 ints de config + pesos float32.
  * v2 (Q8_0 de runq.c): header de 256 bytes + normas float32 + tensores int8 con
    una escala float32 por grupo de GS valores.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAGIC_Q80 = 0x616B3432  # "ak42"


@dataclass
class Config:
    dim: int
    hidden_dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    vocab_size: int
    seq_len: int

    @property
    def head_size(self) -> int:
        return self.dim // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.dim * self.n_kv_heads // self.n_heads


@dataclass
class QTensor:
    """Tensor cuantizado por grupos: valor_real ≈ q * s[grupo]."""

    q: np.ndarray  # int8, forma (filas, columnas)
    s: np.ndarray  # float32, una escala por grupo de GS valores consecutivos
    gs: int

    def dequantize(self) -> np.ndarray:
        rows, cols = self.q.shape
        scales = np.repeat(self.s, self.gs).reshape(rows, cols)
        return self.q.astype(np.float32) * scales


@dataclass
class Model:
    cfg: Config
    kind: str  # "f32" o "q80"
    gs: int = 0
    tok_emb: np.ndarray | QTensor = None
    rms_att: np.ndarray = None  # (layers, dim)
    rms_ffn: np.ndarray = None  # (layers, dim)
    rms_final: np.ndarray = None  # (dim,)
    wq: list = field(default_factory=list)
    wk: list = field(default_factory=list)
    wv: list = field(default_factory=list)
    wo: list = field(default_factory=list)
    w1: list = field(default_factory=list)
    w2: list = field(default_factory=list)
    w3: list = field(default_factory=list)
    wcls: np.ndarray | QTensor = None
    shared_classifier: bool = True
    file_bytes: int = 0

    def n_params(self) -> int:
        c = self.cfg
        per_layer = (
            2 * c.dim * c.dim
            + 2 * c.dim * c.kv_dim
            + 3 * c.dim * c.hidden_dim
            + 2 * c.dim
        )
        total = c.vocab_size * c.dim + c.n_layers * per_layer + c.dim
        if not self.shared_classifier:
            total += c.vocab_size * c.dim
        return total


# ----------------------------------------------------------------------------
# carga de checkpoints


def load_f32(path: str | Path) -> Model:
    raw = Path(path).read_bytes()
    dims = struct.unpack("7i", raw[:28])
    shared = dims[5] > 0
    cfg = Config(*dims[:5], abs(dims[5]), dims[6])
    w = np.frombuffer(raw, dtype=np.float32, offset=28)
    pos = 0

    def take(*shape):
        nonlocal pos
        n = int(np.prod(shape))
        out = w[pos : pos + n].reshape(shape)
        pos += n
        return out

    L, d, h, kv, V = cfg.n_layers, cfg.dim, cfg.hidden_dim, cfg.kv_dim, cfg.vocab_size
    m = Model(cfg=cfg, kind="f32", shared_classifier=shared, file_bytes=len(raw))
    m.tok_emb = take(V, d)
    m.rms_att = take(L, d)
    m.wq = list(take(L, d, d))
    m.wk = list(take(L, kv, d))
    m.wv = list(take(L, kv, d))
    m.wo = list(take(L, d, d))
    m.rms_ffn = take(L, d)
    m.w1 = list(take(L, h, d))
    m.w2 = list(take(L, d, h))
    m.w3 = list(take(L, h, d))
    m.rms_final = take(d)
    take(cfg.seq_len * cfg.head_size // 2)  # freq_cis_real (ya no se usa)
    take(cfg.seq_len * cfg.head_size // 2)  # freq_cis_imag (ya no se usa)
    m.wcls = m.tok_emb if shared else take(V, d)
    return m


def load_q80(path: str | Path) -> Model:
    raw = Path(path).read_bytes()
    magic, version = struct.unpack("Ii", raw[:8])
    if magic != MAGIC_Q80 or version != 2:
        raise ValueError(f"{path}: no es un checkpoint Q8_0 v2")
    cfg = Config(*struct.unpack("7i", raw[8:36]))
    shared = raw[36] == 1
    gs = struct.unpack("i", raw[37:41])[0]
    pos = 256

    def take_f32(*shape):
        nonlocal pos
        n = int(np.prod(shape))
        out = np.frombuffer(raw, dtype=np.float32, count=n, offset=pos).reshape(shape)
        pos += 4 * n
        return out

    def take_q(rows, cols):
        nonlocal pos
        n = rows * cols
        q = np.frombuffer(raw, dtype=np.int8, count=n, offset=pos).reshape(rows, cols)
        pos += n
        s = np.frombuffer(raw, dtype=np.float32, count=n // gs, offset=pos)
        pos += 4 * (n // gs)
        return QTensor(q, s, gs)

    L, d, h, kv, V = cfg.n_layers, cfg.dim, cfg.hidden_dim, cfg.kv_dim, cfg.vocab_size
    m = Model(cfg=cfg, kind="q80", gs=gs, shared_classifier=shared, file_bytes=len(raw))
    m.rms_att = take_f32(L, d)
    m.rms_ffn = take_f32(L, d)
    m.rms_final = take_f32(d)
    m.tok_emb = take_q(V, d)
    m.wq = [take_q(d, d) for _ in range(L)]
    m.wk = [take_q(kv, d) for _ in range(L)]
    m.wv = [take_q(kv, d) for _ in range(L)]
    m.wo = [take_q(d, d) for _ in range(L)]
    m.w1 = [take_q(h, d) for _ in range(L)]
    m.w2 = [take_q(d, h) for _ in range(L)]
    m.w3 = [take_q(h, d) for _ in range(L)]
    m.wcls = m.tok_emb if shared else take_q(V, d)
    if pos != len(raw):
        raise ValueError(f"{path}: sobran {len(raw) - pos} bytes, el formato no cuadra")
    return m


def load(path: str | Path) -> Model:
    with open(path, "rb") as f:
        head = f.read(4)
    if struct.unpack("I", head)[0] == MAGIC_Q80:
        return load_q80(path)
    return load_f32(path)


# ----------------------------------------------------------------------------
# cuantización (idéntica a la del firmware: escala = max|x| / 127 por grupo)


def c_round(x: np.ndarray) -> np.ndarray:
    """round() de C: los empates se alejan del cero (NumPy redondea al par)."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def quantize_groups(x: np.ndarray, gs: int) -> tuple[np.ndarray, np.ndarray]:
    groups = x.reshape(-1, gs)
    wmax = np.abs(groups).max(axis=1)
    scale = (wmax / 127.0).astype(np.float32)
    safe = np.where(scale == 0, 1.0, scale)
    q = c_round(groups / safe[:, None]).clip(-127, 127).astype(np.int8)
    return q.reshape(x.shape), scale


def matmul(w, x: np.ndarray, gs: int) -> np.ndarray:
    """W @ x. Si W es int8, también se cuantiza la activación x (W8A8), igual que en el chip."""
    if isinstance(w, np.ndarray):
        return w @ x
    xq, xs = quantize_groups(x, gs)
    rows, cols = w.q.shape
    # producto entero por grupo (lo que hace EE.VMULAS.S8 en el ESP32-S3) ...
    prod = (w.q.astype(np.int32) * xq.astype(np.int32)).reshape(rows, cols // gs, gs).sum(axis=2)
    # ... y luego se reescala a float con las dos escalas
    return (prod * w.s.reshape(rows, cols // gs) * xs[None, :]).sum(axis=1).astype(np.float32)


# ----------------------------------------------------------------------------
# forward pass


def rmsnorm(x, weight):
    return weight * (x / np.sqrt(np.mean(x * x) + 1e-5))


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


class Runner:
    def __init__(self, model: Model):
        self.m = model
        c = model.cfg
        self.key_cache = np.zeros((c.n_layers, c.seq_len, c.kv_dim), np.float32)
        self.value_cache = np.zeros_like(self.key_cache)

    def embed(self, token: int) -> np.ndarray:
        e = self.m.tok_emb
        if isinstance(e, QTensor):
            row = e.q[token].astype(np.float32)
            return row * np.repeat(e.s.reshape(e.q.shape[0], -1)[token], e.gs)
        return e[token].copy()

    def forward(self, token: int, pos: int) -> np.ndarray:
        m, c, gs = self.m, self.m.cfg, self.m.gs
        hs, kv_mul = c.head_size, c.n_heads // c.n_kv_heads
        x = self.embed(token)

        # RoPE: frecuencias por posición dentro de cada cabeza
        idx = np.arange(0, c.dim, 2)
        freq = 1.0 / (10000.0 ** ((idx % hs) / hs))
        cos, sin = np.cos(pos * freq), np.sin(pos * freq)

        for l in range(c.n_layers):
            xb = rmsnorm(x, m.rms_att[l])
            q = matmul(m.wq[l], xb, gs)
            k = matmul(m.wk[l], xb, gs)
            v = matmul(m.wv[l], xb, gs)
            q0, q1 = q[0::2].copy(), q[1::2].copy()
            q[0::2], q[1::2] = q0 * cos - q1 * sin, q0 * sin + q1 * cos
            nk = c.kv_dim // 2
            k0, k1 = k[0::2].copy(), k[1::2].copy()
            k[0::2], k[1::2] = k0 * cos[:nk] - k1 * sin[:nk], k0 * sin[:nk] + k1 * cos[:nk]
            self.key_cache[l, pos] = k
            self.value_cache[l, pos] = v

            out = np.empty(c.dim, np.float32)
            for h in range(c.n_heads):
                qh = q[h * hs : (h + 1) * hs]
                kvh = (h // kv_mul) * hs
                keys = self.key_cache[l, : pos + 1, kvh : kvh + hs]
                att = softmax(keys @ qh / np.sqrt(hs))
                out[h * hs : (h + 1) * hs] = att @ self.value_cache[l, : pos + 1, kvh : kvh + hs]
            x = x + matmul(m.wo[l], out, gs)

            xb = rmsnorm(x, m.rms_ffn[l])
            h1 = matmul(m.w1[l], xb, gs)
            h3 = matmul(m.w3[l], xb, gs)
            hb = (h1 / (1.0 + np.exp(-h1))) * h3  # SwiGLU
            x = x + matmul(m.w2[l], hb, gs)

        x = rmsnorm(x, m.rms_final)
        return matmul(m.wcls, x, gs)


# ----------------------------------------------------------------------------
# tokenizer (formato tokenizer.bin de llama2.c)


class Tokenizer:
    def __init__(self, path: str | Path, vocab_size: int):
        raw = Path(path).read_bytes()
        self.max_len = struct.unpack("i", raw[:4])[0]
        pos, self.vocab, self.scores = 4, [], []
        for _ in range(vocab_size):
            score, n = struct.unpack("fi", raw[pos : pos + 8])
            pos += 8
            self.vocab.append(raw[pos : pos + n])
            self.scores.append(score)
            pos += n
        self.lookup = {t: i for i, t in enumerate(self.vocab)}

    def encode(self, text: str) -> list[int]:
        """BPE greedy de llama2.c: BOS + espacio inicial + fusiones por puntaje."""
        tokens = [1]
        if not text:
            return tokens
        text = " " + text
        ids = []
        for ch in text.encode("utf-8"):
            b = bytes([ch])
            ids.append(self.lookup[b] if b in self.lookup else ch + 3)
        while True:
            best, best_i = -1e10, -1
            for i in range(len(ids) - 1):
                merged = self.vocab[ids[i]] + self.vocab[ids[i + 1]]
                j = self.lookup.get(merged)
                if j is not None and self.scores[j] > best:
                    best, best_i = self.scores[j], i
            if best_i < 0:
                break
            merged = self.vocab[ids[best_i]] + self.vocab[ids[best_i + 1]]
            ids[best_i : best_i + 2] = [self.lookup[merged]]
        return tokens + ids

    def decode(self, prev: int, tok: int) -> bytes:
        piece = self.vocab[tok]
        if prev == 1 and piece.startswith(b" "):
            piece = piece[1:]
        if piece.startswith(b"<0x") and piece.endswith(b">") and len(piece) == 6:
            piece = bytes([int(piece[3:5], 16)])
        return piece


def generate(model: Model, tok: Tokenizer, prompt: str = "", steps: int = 64):
    """Generación greedy (temperatura 0). Devuelve (texto, lista de logits por paso)."""
    r = Runner(model)
    prompt_ids = tok.encode(prompt)
    token, out, all_logits = prompt_ids[0], bytearray(), []
    for pos in range(min(steps, model.cfg.seq_len)):
        logits = r.forward(token, pos)
        nxt = prompt_ids[pos + 1] if pos + 1 < len(prompt_ids) else int(np.argmax(logits))
        all_logits.append(logits)
        if nxt == 1:
            break
        out += tok.decode(token, nxt)
        token = nxt
    return out.decode("utf-8", errors="replace"), all_logits
