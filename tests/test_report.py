import csv
import json

from imgdedup.report import human_bytes, print_summary, write_csv, write_json


def _sample_groups():
    files = [
        {"path": "/k.jpg", "bytes": 1000, "width": 100, "height": 100,
         "role": "keeper"},
        {"path": "/d1.jpg", "bytes": 500, "width": 50, "height": 50, "role": "dup",
         "kind": "exact", "phash_dist": 0, "cosine": 1.0},
        {"path": "/d2.jpg", "bytes": 400, "width": 50, "height": 50, "role": "dup",
         "kind": "near", "phash_dist": 3, "cosine": None},
        {"path": "/d3.jpg", "bytes": 300, "width": 50, "height": 50, "role": "dup",
         "kind": "semantic", "phash_dist": None, "cosine": 0.97},
        {"path": "/d4.jpg", "bytes": 200, "width": 50, "height": 50, "role": "dup",
         "kind": "chained", "phash_dist": 20, "cosine": 0.5},
        {"path": "/d5.jpg", "bytes": 100, "width": 50, "height": 50, "role": "dup",
         "kind": "exact", "phash_dist": 0, "cosine": 1.0},
    ]
    groups = [{"id": 1, "kinds": ["exact", "near"], "savings_bytes": 1500,
               "files": files}]
    stats = {
        "files_considered": 6, "files_embedded": 6,
        "edges": {"exact": 2, "near": 1, "semantic": 1},
        "groups": 1, "duplicate_files": 5, "savings_bytes": 1500,
    }
    return groups, stats


def test_human_bytes_units():
    assert human_bytes(0) == "0 B"
    assert human_bytes(1023) == "1023 B"
    assert human_bytes(1024) == "1.0 KiB"
    assert human_bytes(5 * 1024**2) == "5.0 MiB"
    assert human_bytes(3 * 1024**3) == "3.0 GiB"
    assert human_bytes(2 * 1024**4) == "2.0 TiB"
    assert human_bytes(5000 * 1024**4) == "5000.0 TiB"


def test_write_json_roundtrip(tmp_path):
    groups, stats = _sample_groups()
    out = tmp_path / "g.json"
    write_json(str(out), groups, stats, {"sim_min": 0.95})
    data = json.loads(out.read_text())
    assert data["params"]["sim_min"] == 0.95
    assert data["stats"]["groups"] == 1
    assert data["groups"][0]["files"][0]["role"] == "keeper"
    assert "generated" in data


def test_write_csv(tmp_path):
    groups, _ = _sample_groups()
    out = tmp_path / "g.csv"
    write_csv(str(out), groups)
    rows = list(csv.reader(out.open()))
    assert rows[0][0] == "group_id"
    assert len(rows) == 1 + 6
    assert rows[1][1] == "keeper" and rows[2][2] == "exact"


def test_print_summary(capsys):
    groups, stats = _sample_groups()
    print_summary(groups, stats)
    out = capsys.readouterr().out
    assert "1 duplicate groups" in out
    assert "5 redundant files" in out
    assert "1.5 KiB reclaimable" in out
    assert "keep /k.jpg" in out
    assert "... and 2 more" in out  # 6 files, 4 shown


def test_print_summary_empty(capsys):
    print_summary([], {
        "files_considered": 3, "files_embedded": 3,
        "edges": {"exact": 0, "near": 0, "semantic": 0},
        "groups": 0, "duplicate_files": 0, "savings_bytes": 0,
    })
    out = capsys.readouterr().out
    assert "0 duplicate groups" in out
    assert "Largest groups" not in out
