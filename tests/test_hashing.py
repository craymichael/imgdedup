import numpy as np
import pytest
from PIL import Image

from imgdedup import hashing
from imgdedup.hashing import hamming_pairs, phash64, popcount64

from conftest import make_scene


def dist(a: int, b: int) -> int:
    return bin((a ^ b) & ((1 << 64) - 1)).count("1")


def test_phash_in_signed_64_range():
    for seed in range(5):
        h = phash64(make_scene(seed))
        assert -(1 << 63) <= h < (1 << 63)


def test_phash_identical_images():
    assert phash64(make_scene(1)) == phash64(make_scene(1))


def test_phash_resize_is_close():
    img = make_scene(2)
    small = img.resize((128, 96), Image.LANCZOS)
    assert dist(phash64(img), phash64(small)) <= 6


def test_phash_distinct_images_far():
    hashes = [phash64(make_scene(s)) for s in range(8)]
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            assert dist(hashes[i], hashes[j]) > 8


def test_popcount_native_matches_python():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2**63, size=(100,), dtype=np.uint64)
    expected = np.array([bin(int(x)).count("1") for x in a])
    assert np.array_equal(popcount64(a), expected)


def test_popcount_fallback_matches_python(monkeypatch):
    class NoBitwiseCount:
        def __getattr__(self, name):
            if name == "bitwise_count":
                raise AttributeError(name)
            return getattr(np, name)

    monkeypatch.setattr(hashing, "np", NoBitwiseCount())
    rng = np.random.default_rng(1)
    a = rng.integers(0, 2**63, size=(50,), dtype=np.uint64)
    expected = np.array([bin(int(x)).count("1") for x in a])
    assert np.array_equal(popcount64(a), expected)


def test_hamming_pairs_matches_naive_with_chunking():
    rng = np.random.default_rng(2)
    hashes = rng.integers(0, 2**63, size=(200,), dtype=np.uint64)
    max_dist = 30
    # tiny chunk_bytes forces the minimum chunk of 64 -> multiple chunks
    got = {(i, j): d for i, j, d in hamming_pairs(hashes, max_dist, chunk_bytes=1)}
    naive = {}
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            d = dist(int(hashes[i]), int(hashes[j]))
            if d <= max_dist:
                naive[(i, j)] = d
    assert got == naive
    assert all(i < j for i, j in got)


def test_hamming_pairs_trivial_inputs():
    assert list(hamming_pairs(np.array([], dtype=np.uint64), 10)) == []
    assert list(hamming_pairs(np.array([5], dtype=np.uint64), 10)) == []
    exact = list(hamming_pairs(np.array([7, 7], dtype=np.uint64), 0))
    assert exact == [(0, 1, 0)]
