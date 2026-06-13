import json
import os

import pytest

from imgdedup.apply import run_apply, run_undo


def write_groups(tmp_path, groups, name="groups.json"):
    p = tmp_path / name
    p.write_text(json.dumps({"params": {}, "stats": {}, "groups": groups}))
    return str(p)


def make_pair(tmp_path, kind="exact", subdir="g1"):
    """Create keeper + dup files on disk and return a group dict."""
    d = tmp_path / subdir
    d.mkdir(parents=True, exist_ok=True)
    keeper = d / "keeper.jpg"
    dup = d / "dup.jpg"
    keeper.write_bytes(b"K" * 100)
    dup.write_bytes(b"K" * 100 if kind == "exact" else b"D" * 80)
    return {
        "id": 1,
        "kinds": [kind],
        "savings_bytes": dup.stat().st_size,
        "files": [
            {"path": str(keeper), "bytes": keeper.stat().st_size,
             "width": 10, "height": 10, "role": "keeper"},
            {"path": str(dup), "bytes": dup.stat().st_size,
             "width": 10, "height": 10, "role": "dup", "kind": kind,
             "phash_dist": 0, "cosine": 1.0,
             # exact dups are byte-identical to the keeper; near ones are not.
             "identical_to": str(keeper) if kind == "exact" else None},
        ],
    }


def test_dry_run_changes_nothing(tmp_path, capsys):
    g = make_pair(tmp_path)
    gp = write_groups(tmp_path, [g])
    run_apply(gp, "delete")
    assert os.path.exists(g["files"][1]["path"])
    out = capsys.readouterr().out
    assert "Dry run" in out and "--yes" in out


def test_dry_run_truncates_long_plans(tmp_path, capsys):
    groups = [make_pair(tmp_path, subdir=f"g{i}") for i in range(12)]
    gp = write_groups(tmp_path, groups)
    run_apply(gp, "delete")
    out = capsys.readouterr().out
    assert "... and 2 more" in out


def test_hardlink(tmp_path, capsys):
    g = make_pair(tmp_path)
    keeper, dup = g["files"][0]["path"], g["files"][1]["path"]
    gp = write_groups(tmp_path, [g])
    run_apply(gp, "hardlink", yes=True)
    assert os.stat(keeper).st_ino == os.stat(dup).st_ino
    # Idempotent: second run skips already-linked files.
    run_apply(gp, "hardlink", yes=True)
    assert "Skipped (linked): 1" in capsys.readouterr().out


def test_hardlink_refuses_non_exact(tmp_path, capsys):
    g = make_pair(tmp_path, kind="near")
    gp = write_groups(tmp_path, [g])
    run_apply(gp, "hardlink", kinds={"near"}, yes=True)
    assert "Skipped (not_exact): 1" in capsys.readouterr().out
    assert os.stat(g["files"][1]["path"]).st_size == 80  # untouched


def test_hardlink_cross_device_skipped(tmp_path, capsys, monkeypatch):
    g = make_pair(tmp_path)
    keeper = g["files"][0]["path"]
    gp = write_groups(tmp_path, [g])
    real_stat = os.stat

    def fake_stat(p, *a, **kw):
        st = real_stat(p, *a, **kw)
        if str(p) == keeper:
            class S:
                st_size, st_ino, st_dev = st.st_size, st.st_ino, st.st_dev + 1
            return S
        return st

    monkeypatch.setattr(os, "stat", fake_stat)
    run_apply(gp, "hardlink", yes=True)
    assert "Skipped (changed): 1" in capsys.readouterr().out


def test_kind_filter_and_missing_and_size_change(tmp_path, capsys):
    g_near = make_pair(tmp_path, kind="near", subdir="a")
    g_gone = make_pair(tmp_path, subdir="b")
    os.remove(g_gone["files"][1]["path"])
    g_changed = make_pair(tmp_path, subdir="c")
    with open(g_changed["files"][1]["path"], "ab") as f:
        f.write(b"more")
    gp = write_groups(tmp_path, [g_near, g_gone, g_changed])
    run_apply(gp, "delete", yes=True)  # kinds defaults to exact only
    out = capsys.readouterr().out
    assert "Skipped (kind): 1" in out
    assert "Skipped (missing): 1" in out
    assert "Skipped (changed): 1" in out
    assert "Planned: 0" in out


def test_move_requires_dest(tmp_path):
    gp = write_groups(tmp_path, [make_pair(tmp_path)])
    with pytest.raises(SystemExit):
        run_apply(gp, "move")


def test_move_undo_cycle(tmp_path, capsys):
    g = make_pair(tmp_path)
    dup = g["files"][1]["path"]
    quarantine = tmp_path / "quarantine"
    gp = write_groups(tmp_path, [g])

    run_apply(gp, "move", dest=str(quarantine), yes=True)
    assert not os.path.exists(dup)
    moved = str(quarantine) + dup  # dest mirrors the absolute path
    assert os.path.exists(moved)
    manifests = list(quarantine.glob("imgdedup-manifest-*.json"))
    assert len(manifests) == 1

    run_undo(str(manifests[0]))  # dry run first
    assert not os.path.exists(dup)
    assert "Dry run" in capsys.readouterr().out

    run_undo(str(manifests[0]), yes=True)
    assert os.path.exists(dup) and not os.path.exists(moved)


def test_move_collision_gets_suffix(tmp_path):
    g = make_pair(tmp_path)
    dup = g["files"][1]["path"]
    quarantine = tmp_path / "q"
    collided = str(quarantine) + dup
    os.makedirs(os.path.dirname(collided))
    open(collided, "w").close()
    gp = write_groups(tmp_path, [g])
    run_apply(gp, "move", dest=str(quarantine), yes=True)
    assert os.path.exists(collided + ".dup")


def test_undo_skips_existing_src(tmp_path, capsys):
    g = make_pair(tmp_path)
    dup = g["files"][1]["path"]
    quarantine = tmp_path / "q"
    gp = write_groups(tmp_path, [g])
    run_apply(gp, "move", dest=str(quarantine), yes=True)
    open(dup, "w").close()  # something reappeared at the original path
    manifest = next(quarantine.glob("imgdedup-manifest-*.json"))
    run_undo(str(manifest), yes=True)
    assert "SKIP" in capsys.readouterr().out


def test_delete(tmp_path):
    g = make_pair(tmp_path)
    gp = write_groups(tmp_path, [g])
    run_apply(gp, "delete", yes=True)
    assert not os.path.exists(g["files"][1]["path"])
    assert os.path.exists(g["files"][0]["path"])


def test_hardlink_missing_keeper_skipped(tmp_path, capsys):
    g = make_pair(tmp_path)
    os.remove(g["files"][0]["path"])
    gp = write_groups(tmp_path, [g])
    run_apply(gp, "hardlink", yes=True)
    assert "Skipped (missing): 1" in capsys.readouterr().out


def test_hardlink_collapses_non_keeper_twins(tmp_path, capsys):
    # A group held together by perceptual links whose two non-keeper members are
    # byte-identical to each other but NOT to the keeper. hardlink must collapse
    # the twin onto its identical sibling, never onto the keeper.
    d = tmp_path / "grp"
    d.mkdir()
    keeper = d / "keeper.jpg"
    keeper.write_bytes(b"A" * 100)
    b = d / "b.jpg"
    b.write_bytes(b"B" * 80)
    c = d / "c.jpg"
    c.write_bytes(b"B" * 80)  # byte-identical to b, different from keeper
    group = {
        "id": 1, "kinds": ["near"], "savings_bytes": 160,
        "files": [
            {"path": str(keeper), "bytes": 100, "width": 10, "height": 10,
             "role": "keeper"},
            {"path": str(b), "bytes": 80, "width": 5, "height": 5, "role": "dup",
             "kind": "near", "phash_dist": 2, "cosine": None, "identical_to": None},
            {"path": str(c), "bytes": 80, "width": 5, "height": 5, "role": "dup",
             "kind": "near", "phash_dist": 2, "cosine": None,
             "identical_to": str(b)},
        ],
    }
    gp = write_groups(tmp_path, [group])
    run_apply(gp, "hardlink", yes=True)  # kinds defaults to exact; ignored here
    assert os.stat(c).st_ino == os.stat(b).st_ino  # collapsed onto its twin
    assert os.stat(keeper).st_ino != os.stat(b).st_ino  # keeper untouched
    assert c.read_bytes() == b"B" * 80  # content preserved, not keeper's bytes
    assert "Skipped (not_exact): 1" in capsys.readouterr().out  # b is the anchor


def test_hardlink_legacy_groups_without_identical_to(tmp_path):
    # groups.json from before identical_to existed: an exact dup must still
    # hardlink (falling back to the keeper) rather than silently no-op.
    d = tmp_path / "g"
    d.mkdir()
    keeper = d / "k.jpg"
    dup = d / "d.jpg"
    keeper.write_bytes(b"Z" * 50)
    dup.write_bytes(b"Z" * 50)
    group = {"id": 1, "kinds": ["exact"], "savings_bytes": 50, "files": [
        {"path": str(keeper), "bytes": 50, "width": 1, "height": 1, "role": "keeper"},
        {"path": str(dup), "bytes": 50, "width": 1, "height": 1,
         "role": "dup", "kind": "exact"},  # note: no identical_to key
    ]}
    gp = write_groups(tmp_path, [group])
    run_apply(gp, "hardlink", yes=True)
    assert os.stat(keeper).st_ino == os.stat(dup).st_ino


def test_hardlink_verifies_content_at_apply(tmp_path, capsys):
    # The index claims dup == keeper, but dup changed in place (same byte length)
    # before apply. hardlink must re-hash and refuse, never corrupting the dup.
    d = tmp_path / "g"
    d.mkdir()
    keeper = d / "k.jpg"
    dup = d / "d.jpg"
    keeper.write_bytes(b"K" * 64)
    dup.write_bytes(b"X" * 64)  # same size, different content than recorded
    group = {"id": 1, "kinds": ["exact"], "savings_bytes": 64, "files": [
        {"path": str(keeper), "bytes": 64, "width": 1, "height": 1, "role": "keeper"},
        {"path": str(dup), "bytes": 64, "width": 1, "height": 1, "role": "dup",
         "kind": "exact", "identical_to": str(keeper)},
    ]}
    gp = write_groups(tmp_path, [group])
    run_apply(gp, "hardlink", yes=True)
    assert dup.read_bytes() == b"X" * 64  # untouched
    assert os.stat(keeper).st_ino != os.stat(dup).st_ino
    out = capsys.readouterr().out
    assert "content changed" in out and "0 succeeded" in out


def test_delete_keeps_one_copy_of_identical_cluster(tmp_path, capsys):
    # delete --kinds near must not remove BOTH members of a byte-identical
    # non-keeper pair; the anchor (the last copy of that content) is protected.
    d = tmp_path / "g"
    d.mkdir()
    keeper, b, c = d / "k.jpg", d / "b.jpg", d / "c.jpg"
    keeper.write_bytes(b"A" * 100)
    b.write_bytes(b"Y" * 80)
    c.write_bytes(b"Y" * 80)  # byte-identical to b
    group = {"id": 1, "kinds": ["near"], "savings_bytes": 160, "files": [
        {"path": str(keeper), "bytes": 100, "width": 10, "height": 10, "role": "keeper"},
        {"path": str(b), "bytes": 80, "width": 5, "height": 5, "role": "dup",
         "kind": "near", "phash_dist": 2, "cosine": None, "identical_to": None},
        {"path": str(c), "bytes": 80, "width": 5, "height": 5, "role": "dup",
         "kind": "near", "phash_dist": 2, "cosine": None, "identical_to": str(b)},
    ]}
    gp = write_groups(tmp_path, [group])
    run_apply(gp, "delete", kinds={"near"}, yes=True)
    assert b.exists()  # anchor kept — content Y survives
    assert not c.exists()  # redundant copy removed
    assert keeper.exists()
    assert "Skipped (kept_copy): 1" in capsys.readouterr().out


def test_undo_dry_run_truncates_long_manifests(tmp_path, capsys):
    groups = [make_pair(tmp_path, subdir=f"m{i}") for i in range(12)]
    gp = write_groups(tmp_path, groups)
    quarantine = tmp_path / "q"
    run_apply(gp, "move", dest=str(quarantine), yes=True)
    manifest = next(quarantine.glob("imgdedup-manifest-*.json"))
    capsys.readouterr()
    run_undo(str(manifest))
    assert "... and 2 more" in capsys.readouterr().out


def test_undo_failure_reported(tmp_path, capsys, monkeypatch):
    g = make_pair(tmp_path)
    gp = write_groups(tmp_path, [g])
    quarantine = tmp_path / "q"
    run_apply(gp, "move", dest=str(quarantine), yes=True)
    manifest = next(quarantine.glob("imgdedup-manifest-*.json"))
    monkeypatch.setattr(
        "imgdedup.apply.shutil.move",
        lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")),
    )
    capsys.readouterr()
    run_undo(str(manifest), yes=True)
    out = capsys.readouterr().out
    assert "FAILED" in out and "1 failed" in out


def test_action_failure_reported(tmp_path, capsys):
    g = make_pair(tmp_path)
    gp = write_groups(tmp_path, [g])
    os.chmod(tmp_path / "g1", 0o555)
    try:
        run_apply(gp, "delete", yes=True)
        out = capsys.readouterr().out
        assert "FAILED" in out and "1 failed" in out
    finally:
        os.chmod(tmp_path / "g1", 0o755)
