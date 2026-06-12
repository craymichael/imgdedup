"""Native 64-bit perceptual hash (pHash): DCT of a 32x32 grayscale thumbnail,
keep the 8x8 low-frequency block, threshold against its median (DC excluded)."""

import numpy as np
from PIL import Image

_DCT32 = None


def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)
    m = np.sqrt(2.0 / n) * np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))
    m[0] = np.sqrt(1.0 / n)
    return m


def phash64(img: Image.Image) -> int:
    """Returns the hash as a signed 64-bit int (SQLite-friendly)."""
    global _DCT32
    if _DCT32 is None:
        _DCT32 = _dct_matrix(32)
    g = img.convert("L").resize((32, 32), Image.LANCZOS)
    a = np.asarray(g, dtype=np.float64)
    d = _DCT32 @ a @ _DCT32.T
    low = d[:8, :8].reshape(-1)
    med = np.median(low[1:])  # exclude DC term so flat images don't degenerate
    bits = low > med
    raw = int.from_bytes(np.packbits(bits).tobytes(), "big")
    return raw - (1 << 64) if raw >= (1 << 63) else raw


_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount64(a: np.ndarray) -> np.ndarray:
    """Per-element popcount of a uint64 array."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(a)
    a = np.ascontiguousarray(a)
    return _POP8[a.view(np.uint8)].reshape(*a.shape, 8).sum(axis=-1, dtype=np.uint8)


def hamming_pairs(hashes: np.ndarray, max_dist: int, chunk_bytes: int = 512_000_000):
    """Yield (i, j, dist) for all pairs i<j with hamming distance <= max_dist.

    Brute force in chunks; exact. hashes: uint64 array of shape (n,).
    """
    n = len(hashes)
    if n < 2:
        return
    chunk = max(64, int(chunk_bytes // (8 * n)))
    for i0 in range(0, n, chunk):
        block = hashes[i0 : i0 + chunk]
        d = popcount64(block[:, None] ^ hashes[None, :])
        rows, cols = np.nonzero(d <= max_dist)
        for r, c in zip(rows.tolist(), cols.tolist()):
            i = i0 + r
            if c > i:
                yield i, c, int(d[r, c])
