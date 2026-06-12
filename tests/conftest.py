import random
import shutil

import numpy as np
import pytest
from PIL import Image, ImageDraw

from imgdedup import db as dbmod


def make_scene(seed: int, size=(256, 192)) -> Image.Image:
    """Procedural 'photo': gradient + random shapes, distinct per seed."""
    rnd = random.Random(seed * 977)
    w, h = size
    top = np.array([rnd.randint(30, 255) for _ in range(3)], dtype=float)
    bot = np.array([rnd.randint(0, 200) for _ in range(3)], dtype=float)
    t = np.linspace(0, 1, h)[:, None, None]
    arr = (top * (1 - t) + bot * t) * np.ones((h, w, 3))
    img = Image.fromarray(arr.astype(np.uint8))
    d = ImageDraw.Draw(img)
    for _ in range(8):
        col = tuple(rnd.randint(0, 255) for _ in range(3))
        x0, y0 = rnd.randint(0, w * 3 // 4), rnd.randint(0, h * 3 // 4)
        x1, y1 = x0 + rnd.randint(w // 8, w // 2), y0 + rnd.randint(h // 8, h // 2)
        if rnd.random() < 0.5:
            d.ellipse([x0, y0, x1, y1], fill=col)
        else:
            d.rectangle([x0, y0, x1, y1], fill=col)
    return img


class FakeEmbedder:
    """Deterministic stand-in for embed.Embedder: mean-pooled color blocks."""

    def __init__(self, model_name=None, device=None):
        self.model_name = model_name
        self.device = device or "cpu"

    def embed(self, arrs):
        out = np.stack(
            [a.reshape(3, 4, 56, 4, 56).mean(axis=(2, 4)).ravel() for a in arrs]
        )
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        return out.astype(np.float16)


@pytest.fixture
def fake_embedder(monkeypatch):
    monkeypatch.setattr("imgdedup.embed.Embedder", FakeEmbedder)
    return FakeEmbedder


@pytest.fixture
def con(tmp_path):
    c = dbmod.connect(str(tmp_path / "test.db"))
    yield c
    c.close()


@pytest.fixture
def tree(tmp_path):
    """Image tree: 4 distinct scenes, 3 duplicate variants, 1 corrupt file."""
    root = tmp_path / "pics"
    (root / "sub").mkdir(parents=True)
    scenes = [make_scene(i) for i in range(4)]
    p = {}
    p["base0"] = root / "base0.jpg"
    scenes[0].save(p["base0"], quality=92)
    p["copy0"] = root / "sub" / "copy0.jpg"  # exact duplicate
    shutil.copy(p["base0"], p["copy0"])
    p["base1"] = root / "base1.jpg"
    scenes[1].save(p["base1"], quality=92)
    p["small1"] = root / "sub" / "small1.jpg"  # resized duplicate
    scenes[1].resize((128, 96), Image.LANCZOS).save(p["small1"], quality=88)
    p["base2"] = root / "base2.jpg"
    scenes[2].save(p["base2"], quality=92)
    p["low2"] = root / "sub" / "low2.jpg"  # recompressed duplicate
    scenes[2].save(p["low2"], quality=20)
    p["base3"] = root / "base3.jpg"
    scenes[3].save(p["base3"], quality=92)
    p["corrupt"] = root / "corrupt.jpg"
    p["corrupt"].write_bytes(b"\xff\xd8\xffjunk")
    return root, p


def add_file(
    con,
    path,
    *,
    size=100,
    mtime=1,
    sha=None,
    phash=None,
    w=10,
    h=10,
    present=1,
    error=None,
    vec=None,
):
    cur = con.execute(
        "INSERT INTO files(path,size,mtime_ns,sha256,width,height,phash,error,present) "
        "VALUES(?,?,?,?,?,?,?,?,?)",
        (path, size, mtime, sha, w, h, phash, error, present),
    )
    fid = cur.lastrowid
    if vec is not None:
        v = np.asarray(vec, dtype=np.float32)
        v /= np.linalg.norm(v)
        con.execute(
            "INSERT INTO embeddings(file_id,model,dim,vec) VALUES(?,?,?,?)",
            (fid, "fake", len(v), v.astype(np.float16).tobytes()),
        )
    return fid
