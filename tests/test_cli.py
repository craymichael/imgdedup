import json

import pytest

from imgdedup import __version__
from imgdedup.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_no_command_errors():
    with pytest.raises(SystemExit) as e:
        main([])
    assert e.value.code == 2


def test_index_group_stats_flow(tmp_path, tree, fake_embedder, capsys):
    root, p = tree
    db = str(tmp_path / "cli.db")
    out_json = str(tmp_path / "groups.json")
    out_csv = str(tmp_path / "groups.csv")

    main(["index", str(root), "--db", db, "--workers", "2"])

    main(["group", "--db", db, "--out", out_json, "--csv", out_csv,
          "--device", "cpu"])
    out = capsys.readouterr().out
    assert "Wrote" in out and "duplicate groups" in out
    data = json.loads(open(out_json).read())
    assert data["params"]["model"] is not None
    # The byte-identical pair must land in the same group.
    by_group = {
        f["path"]: g["id"] for g in data["groups"] for f in g["files"]
    }
    assert by_group[str(p["base0"])] == by_group[str(p["copy0"])]
    assert open(out_csv).readline().startswith("group_id")

    main(["stats", "--db", db])
    out = capsys.readouterr().out
    assert "Files indexed : 8" in out
    assert "Decode errors : 1" in out
    assert "Embedded      : 7" in out


def test_index_no_embed_and_group_no_embed(tmp_path, tree, capsys):
    root, p = tree
    db = str(tmp_path / "ne.db")
    out_json = str(tmp_path / "g.json")
    main(["index", str(root), "--db", db, "--no-embed", "--workers", "2"])
    main(["group", "--db", db, "--out", out_json, "--no-embed"])
    data = json.loads(open(out_json).read())
    assert data["stats"]["files_embedded"] == 0
    by_group = {
        f["path"]: g["id"] for g in data["groups"] for f in g["files"]
    }
    assert by_group[str(p["base0"])] == by_group[str(p["copy0"])]

    main(["stats", "--db", db])
    assert "Embedded      : 0" in capsys.readouterr().out


def test_apply_and_undo_dispatch(tmp_path, capsys):
    keeper = tmp_path / "k.jpg"
    dup = tmp_path / "d.jpg"
    keeper.write_bytes(b"X" * 10)
    dup.write_bytes(b"X" * 10)
    gp = tmp_path / "groups.json"
    gp.write_text(json.dumps({"groups": [{
        "id": 1, "kinds": ["exact"], "savings_bytes": 10,
        "files": [
            {"path": str(keeper), "bytes": 10, "width": 1, "height": 1,
             "role": "keeper"},
            {"path": str(dup), "bytes": 10, "width": 1, "height": 1,
             "role": "dup", "kind": "exact", "identical_to": str(keeper)},
        ],
    }]}))

    main(["apply", str(gp), "--action", "hardlink"])  # dry run
    assert "Dry run" in capsys.readouterr().out

    main(["apply", str(gp), "--action", "move", "--dest",
          str(tmp_path / "q"), "--kinds", "all", "--yes"])
    manifest = next((tmp_path / "q").glob("imgdedup-manifest-*.json"))
    capsys.readouterr()

    main(["undo", str(manifest)])  # dry run
    assert "Dry run" in capsys.readouterr().out
    main(["undo", str(manifest), "--yes"])
    assert dup.exists()


def test_apply_rejects_unknown_kinds(tmp_path):
    gp = tmp_path / "g.json"
    gp.write_text(json.dumps({"groups": []}))
    with pytest.raises(SystemExit) as e:
        main(["apply", str(gp), "--action", "delete", "--kinds", "bogus"])
    assert "Unknown kinds" in str(e.value)
