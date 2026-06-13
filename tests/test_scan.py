import os
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from imgdedup import scan
from imgdedup.scan import _bounded_map, _process, iter_image_files, run_index

from conftest import make_scene


# ---------- iter_image_files ----------

def test_iter_filters_and_dedup(tmp_path):
    root = tmp_path / "r"
    (root / ".hiddendir").mkdir(parents=True)
    (root / "skipme").mkdir()
    make_scene(0, (32, 32)).save(root / "a.jpg")
    make_scene(0, (32, 32)).save(root / ".hiddendir" / "h.jpg")
    make_scene(0, (32, 32)).save(root / "skipme" / "s.jpg")
    make_scene(0, (32, 32)).save(root / ".hidden.jpg")
    make_scene(0, (32, 32)).save(root / "exclme.jpg")
    (root / "notes.txt").write_text("not an image")
    os.symlink(root / "a.jpg", root / "alias.jpg")  # same file via symlink

    got = set(iter_image_files([str(root)], excludes=["*skipme*", "*exclme*"]))
    assert got == {str(root / "a.jpg")}

    got = set(iter_image_files([str(root)], include_hidden=True))
    assert got == {
        str(root / "a.jpg"),
        str(root / "exclme.jpg"),
        str(root / ".hidden.jpg"),
        str(root / ".hiddendir" / "h.jpg"),
        str(root / "skipme" / "s.jpg"),
    }


# ---------- _process ----------

def test_process_full(tmp_path):
    p = tmp_path / "img.jpg"
    make_scene(1).save(p, quality=90)
    r = _process((str(p), None, True, p.stat().st_size, 0), do_embed=True)
    assert r["error"] is None
    assert len(r["sha256"]) == 64
    assert (r["width"], r["height"]) == (256, 192)
    assert isinstance(r["phash"], int)
    assert r["arr"].shape == (3, 224, 224)


def test_process_no_hashes_no_embed(tmp_path):
    p = tmp_path / "img.png"
    make_scene(2, (32, 32)).save(p)
    r = _process((str(p), 7, False, 1, 0), do_embed=False)
    assert r["sha256"] is None and r["phash"] is None and r["arr"] is None
    assert r["file_id"] == 7 and r["width"] == 32


def test_process_corrupt(tmp_path):
    p = tmp_path / "bad.jpg"
    p.write_bytes(b"\xff\xd8\xffgarbage")
    r = _process((str(p), None, True, 10, 0), do_embed=True)
    assert r["error"] is not None and r["arr"] is None


# ---------- _bounded_map ----------

def test_bounded_map_preserves_order():
    def work(x):
        time.sleep(0.001 * (x % 3))
        return x * 2

    with ThreadPoolExecutor(4) as ex:
        assert list(_bounded_map(ex, work, range(50), 8)) == [x * 2 for x in range(50)]
        assert list(_bounded_map(ex, work, [], 8)) == []


# ---------- run_index ----------

def test_run_index_fresh_and_incremental(con, tree, fake_embedder, capsys):
    root, p = tree
    stats = run_index(con, [str(root)], workers=2, batch_size=2)
    assert stats == {"found": 8, "unchanged": 0, "indexed": 7, "errors": 1}
    assert con.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 7
    err = con.execute(
        "SELECT error FROM files WHERE path=?", (str(p["corrupt"]),)
    ).fetchone()[0]
    assert err is not None

    # Second run: everything is up to date, errored file not retried.
    stats = run_index(con, [str(root)], workers=2)
    assert stats["indexed"] == 0 and stats["unchanged"] == 7
    assert "up to date" in capsys.readouterr().out

    # With retry_errors the corrupt file is attempted again.
    stats = run_index(con, [str(root)], workers=2, retry_errors=True)
    assert stats["errors"] == 1 and stats["indexed"] == 0


def test_run_index_no_embed_then_backfill(con, tree, fake_embedder):
    root, p = tree
    stats = run_index(con, [str(root)], embed=False, workers=2)
    assert stats["indexed"] == 7
    assert con.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 0
    sha_before = con.execute(
        "SELECT sha256 FROM files WHERE path=?", (str(p["base0"]),)
    ).fetchone()[0]

    stats = run_index(con, [str(root)], workers=2)  # backfill embeddings only
    assert stats["indexed"] == 7
    assert con.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 7
    sha_after = con.execute(
        "SELECT sha256 FROM files WHERE path=?", (str(p["base0"]),)
    ).fetchone()[0]
    assert sha_before == sha_after  # backfill did not rehash


def test_run_index_modified_file_reindexed(con, tree, fake_embedder):
    root, p = tree
    run_index(con, [str(root)], workers=2)
    make_scene(9).save(p["base3"], quality=70)
    os.utime(p["base3"], ns=(1, 1))
    stats = run_index(con, [str(root)], workers=2)
    assert stats["indexed"] == 1 and stats["unchanged"] == 6


def test_run_index_changed_file_without_embed_drops_stale_vector(
    con, tree, fake_embedder
):
    root, p = tree
    run_index(con, [str(root)], workers=2)
    fid = con.execute(
        "SELECT id FROM files WHERE path=?", (str(p["base3"]),)
    ).fetchone()[0]
    make_scene(9).save(p["base3"], quality=70)
    os.utime(p["base3"], ns=(1, 1))
    run_index(con, [str(root)], embed=False, workers=2)
    gone = con.execute(
        "SELECT COUNT(*) FROM embeddings WHERE file_id=?", (fid,)
    ).fetchone()[0]
    assert gone == 0


def test_run_index_missing_file_marked_absent(con, tree, fake_embedder):
    root, p = tree
    run_index(con, [str(root)], workers=2)
    os.remove(p["base3"])
    run_index(con, [str(root)], workers=2)
    present = con.execute(
        "SELECT present FROM files WHERE path=?", (str(p["base3"]),)
    ).fetchone()[0]
    assert present == 0


def test_run_index_min_bytes_and_broken_symlink(con, tree, fake_embedder):
    root, p = tree
    os.symlink(root / "nonexistent-target.jpg", root / "dangling.jpg")
    stats = run_index(con, [str(root)], workers=2, min_bytes=10**9)
    assert stats["found"] == 0


def test_run_index_min_bytes_keeps_existing_present(con, tree, fake_embedder):
    root, p = tree
    run_index(con, [str(root)], workers=2)
    present_before = con.execute(
        "SELECT COUNT(*) FROM files WHERE present=1"
    ).fetchone()[0]
    assert present_before == 8  # 7 decodable + 1 corrupt, all on disk
    # Re-index with a threshold above every file: nothing re-indexed, but the
    # files still exist, so none may be marked absent.
    stats = run_index(con, [str(root)], workers=2, min_bytes=10**9)
    assert stats["found"] == 0
    present_after = con.execute(
        "SELECT COUNT(*) FROM files WHERE present=1"
    ).fetchone()[0]
    assert present_after == 8


def test_run_index_model_change_discards_embeddings(con, tree, fake_embedder, capsys):
    root, p = tree
    run_index(con, [str(root)], model_name="model-a", workers=2)
    run_index(con, [str(root)], model_name="model-b", workers=2)
    out = capsys.readouterr().out
    assert "model changed" in out
    models = {
        m for (m,) in con.execute("SELECT DISTINCT model FROM embeddings")
    }
    assert models == {"model-b"}


def test_run_index_backfill_decode_error_recorded(con, tree, fake_embedder):
    root, p = tree
    run_index(con, [str(root)], embed=False, workers=2)
    os.chmod(p["base3"], 0o000)
    try:
        stats = run_index(con, [str(root)], workers=2)
        assert stats["errors"] == 1
        err = con.execute(
            "SELECT error FROM files WHERE path=?", (str(p["base3"]),)
        ).fetchone()[0]
        assert "PermissionError" in err
    finally:
        os.chmod(p["base3"], 0o644)


def test_run_index_commit_cadence(con, tree, fake_embedder, monkeypatch):
    monkeypatch.setattr(scan, "COMMIT_EVERY", 2)
    root, p = tree
    stats = run_index(con, [str(root)], workers=2, batch_size=3)
    assert stats["indexed"] == 7
