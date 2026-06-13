"""Walk directories, fingerprint images (sha256 + pHash + embedding), store in SQLite.

Incremental: files whose (size, mtime) are unchanged are skipped; files that
disappeared are marked absent. Decode/hash runs in a thread pool feeding GPU
batches for the embedding model.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

from . import db as dbmod
from .hashing import phash64

# Personal photo libraries legitimately contain huge panoramas; we only scan
# paths the user pointed us at.
Image.MAX_IMAGE_PIXELS = None

try:  # optional HEIC/AVIF support
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:  # pragma: no cover
    pass

IMAGE_EXTS = {
    ".jpg", ".jpeg", ".jfif", ".png", ".gif", ".webp", ".bmp",
    ".tif", ".tiff", ".heic", ".heif", ".avif",
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

COMMIT_EVERY = 512  # files between incremental DB commits


def _excluded(path: str, patterns) -> bool:
    return any(fnmatch.fnmatch(path, pat) for pat in patterns)


def iter_image_files(roots, excludes=(), include_hidden=False):
    """Yield realpaths of image files under roots, deduplicated across symlinks."""
    seen = set()
    for root in roots:
        root = os.path.realpath(root)
        for dirpath, dirnames, filenames in os.walk(root):
            if not include_hidden:
                dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            dirnames[:] = [
                d for d in dirnames if not _excluded(os.path.join(dirpath, d), excludes)
            ]
            for fn in filenames:
                if not include_hidden and fn.startswith("."):
                    continue
                if os.path.splitext(fn)[1].lower() not in IMAGE_EXTS:
                    continue
                p = os.path.join(dirpath, fn)
                if _excluded(p, excludes):
                    continue
                rp = os.path.realpath(p)
                if rp not in seen:
                    seen.add(rp)
                    yield rp


def _process(task, do_embed: bool) -> dict:
    path, file_id, need_hashes, size, mtime_ns = task
    r = {
        "path": path, "file_id": file_id, "need_hashes": need_hashes,
        "size": size, "mtime_ns": mtime_ns, "sha256": None,
        "width": None, "height": None, "phash": None, "arr": None, "error": None,
    }
    try:
        if need_hashes:
            with open(path, "rb") as f:
                r["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            rgb = im.convert("RGB")
        r["width"], r["height"] = rgb.size
        if need_hashes:
            r["phash"] = phash64(rgb)
        if do_embed:
            a = np.asarray(rgb.resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0
            r["arr"] = np.ascontiguousarray(
                ((a - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)
            )
    except Exception as e:  # record per-file failures, keep going
        r["error"] = f"{type(e).__name__}: {e}"
    return r


def _bounded_map(ex, fn, items, max_pending):
    """Like ex.map but with a bounded number of in-flight tasks."""
    pending = deque()
    it = iter(items)
    exhausted = False
    while pending or not exhausted:
        while not exhausted and len(pending) < max_pending:
            try:
                pending.append(ex.submit(fn, next(it)))
            except StopIteration:
                exhausted = True
        if pending:
            yield pending.popleft().result()


_UPSERT = """
INSERT INTO files(path, size, mtime_ns, sha256, width, height, phash, error, present)
VALUES(?,?,?,?,?,?,?,?,1)
ON CONFLICT(path) DO UPDATE SET
  size=excluded.size, mtime_ns=excluded.mtime_ns, sha256=excluded.sha256,
  width=excluded.width, height=excluded.height, phash=excluded.phash,
  error=excluded.error, present=1
RETURNING id
"""


def run_index(
    con,
    roots,
    *,
    embed: bool = True,
    model_name: str | None = None,
    batch_size: int = 128,
    workers: int = 16,
    excludes=(),
    include_hidden: bool = False,
    min_bytes: int = 0,
    retry_errors: bool = False,
    device: str | None = None,
) -> dict:
    from .embed import DEFAULT_MODEL, Embedder

    model_name = model_name or DEFAULT_MODEL
    roots_rp = [os.path.realpath(r) for r in roots]

    print(f"Scanning {len(roots_rp)} root(s) for images ...")
    found: dict[str, tuple[int, int]] = {}
    on_disk: set[str] = set()
    for p in iter_image_files(roots_rp, excludes, include_hidden):
        try:
            st = os.stat(p)
        except OSError:
            continue
        on_disk.add(p)
        if st.st_size < min_bytes:
            continue  # exists, but below the index threshold — don't (re)index
        found[p] = (st.st_size, st.st_mtime_ns)
    print(f"Found {len(found):,} image files")

    db_rows = {
        path: (fid, size, mt, err)
        for fid, path, size, mt, err in con.execute(
            "SELECT id, path, size, mtime_ns, error FROM files"
        )
    }
    embedded = {fid for (fid,) in con.execute("SELECT file_id FROM embeddings")}

    # Re-embed everything if the model changed.
    if embed:
        stored_model = dbmod.get_meta(con, "embed_model")
        if stored_model and stored_model != model_name:
            print(
                f"Embedding model changed ({stored_model} -> {model_name}); "
                f"discarding {len(embedded):,} stored embeddings."
            )
            con.execute("DELETE FROM embeddings")
            embedded = set()
        dbmod.set_meta(con, "embed_model", model_name)

    # Presence reflects existence on disk, independent of the --min-bytes index
    # filter, so a small file that was already indexed isn't marked absent just
    # because this run's threshold excludes it from reindexing.
    for path, (fid, _, _, _) in db_rows.items():
        under = any(path == r or path.startswith(r + os.sep) for r in roots_rp)
        if under:
            present = 1 if path in on_disk else 0
            con.execute(
                "UPDATE files SET present=? WHERE id=? AND present<>?",
                (present, fid, present),
            )

    tasks = []
    unchanged = 0
    for path, (size, mt) in found.items():
        row = db_rows.get(path)
        if row and row[1] == size and row[2] == mt:
            fid, _, _, err = row
            if err is not None:
                if retry_errors:
                    tasks.append((path, fid, True, size, mt))
            elif embed and fid not in embedded:
                tasks.append((path, fid, False, size, mt))  # backfill embedding only
            else:
                unchanged += 1
        else:
            tasks.append((path, row[0] if row else None, True, size, mt))

    stats = {"found": len(found), "unchanged": unchanged, "indexed": 0, "errors": 0}
    if not tasks:
        con.commit()
        print("Index is up to date.")
        return stats

    embedder = Embedder(model_name, device) if embed else None
    print(f"Indexing {len(tasks):,} files ({unchanged:,} already up to date) ...")

    buf_ids: list[int] = []
    buf_arrs: list[np.ndarray] = []

    def flush():
        if not buf_ids:
            return
        vecs = embedder.embed(buf_arrs)
        con.executemany(
            "INSERT OR REPLACE INTO embeddings(file_id, model, dim, vec) VALUES(?,?,?,?)",
            [
                (fid, model_name, vecs.shape[1], vecs[i].tobytes())
                for i, fid in enumerate(buf_ids)
            ],
        )
        buf_ids.clear()
        buf_arrs.clear()

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        fn = lambda t: _process(t, do_embed=embed)
        for r in tqdm(
            _bounded_map(ex, fn, tasks, workers * 4), total=len(tasks), unit="img"
        ):
            if r["need_hashes"]:
                (fid,) = con.execute(
                    _UPSERT,
                    (
                        r["path"], r["size"], r["mtime_ns"], r["sha256"],
                        r["width"], r["height"], r["phash"], r["error"],
                    ),
                ).fetchone()
                # Content changed: any stored embedding is stale until re-embedded.
                if not embed or r["error"]:
                    con.execute("DELETE FROM embeddings WHERE file_id=?", (fid,))
            else:
                fid = r["file_id"]
                if r["error"]:
                    con.execute(
                        "UPDATE files SET error=? WHERE id=?", (r["error"], fid)
                    )
            if r["error"]:
                stats["errors"] += 1
            else:
                stats["indexed"] += 1
                if r["arr"] is not None:
                    buf_ids.append(fid)
                    buf_arrs.append(r["arr"])
                    if len(buf_ids) >= batch_size:
                        flush()
            done += 1
            if done % COMMIT_EVERY == 0:
                flush()
                con.commit()
    flush()
    con.commit()

    print(
        f"Indexed {stats['indexed']:,} files "
        f"({stats['errors']:,} errors, {unchanged:,} unchanged)."
    )
    return stats
