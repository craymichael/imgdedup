import numpy as np
import pytest
import torch

from imgdedup.group import UnionFind, _semantic_pairs, build_groups

from conftest import add_file


def test_union_find():
    uf = UnionFind(4)
    uf.union(0, 1)
    uf.union(1, 2)
    uf.union(0, 2)  # already united: no-op
    assert uf.find(0) == uf.find(1) == uf.find(2)
    assert uf.find(3) != uf.find(0)


def test_semantic_pairs_threshold_and_order():
    mat = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    pairs = list(_semantic_pairs(mat, 0.95, device="cpu"))
    assert len(pairs) == 1
    i, j, s = pairs[0]
    assert (i, j) == (0, 1)
    assert s > 0.99


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_semantic_pairs_cuda_fp16():
    mat = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    pairs = list(_semantic_pairs(mat, 0.95, device="cuda"))
    assert [(i, j) for i, j, _ in pairs] == [(0, 1)]


def test_exact_tier(con):
    add_file(con, "/x/a.jpg", sha="s1", w=20, h=20, size=200)
    add_file(con, "/x/b.jpg", sha="s1", w=10, h=10, size=100)
    add_file(con, "/x/c.jpg", sha="s2")
    add_file(con, "/x/nohash.jpg")  # sha None: skipped by the exact tier
    groups, stats = build_groups(con, use_embeddings=False)
    assert stats["groups"] == 1 and stats["edges"]["exact"] == 1
    g = groups[0]
    assert g["files"][0]["path"] == "/x/a.jpg"  # keeper has more pixels
    assert g["files"][1]["kind"] == "exact"
    assert g["files"][1]["identical_to"] == "/x/a.jpg"  # twin of the keeper
    assert g["savings_bytes"] == 100


def test_identical_to_anchors_non_keeper_twins(con):
    # Keeper A plus two byte-identical web copies (same sha) that match the
    # keeper only perceptually. The kind stays keeper-relative ("near"), but
    # identical_to must point the second copy at the first so hardlink can
    # safely collapse the pair without touching the keeper.
    add_file(con, "/a.jpg", sha="sA", phash=0, w=100, h=100, size=900)
    add_file(con, "/b.jpg", sha="sB", phash=1, w=10, h=10, size=200)
    add_file(con, "/c.jpg", sha="sB", phash=1, w=10, h=10, size=100)
    groups, _ = build_groups(con, phash_max=8, use_embeddings=False)
    assert len(groups) == 1
    by_path = {f["path"]: f for f in groups[0]["files"]}
    assert by_path["/a.jpg"]["role"] == "keeper"
    assert by_path["/b.jpg"]["kind"] == "near"
    assert by_path["/b.jpg"]["identical_to"] is None  # first sB holder = anchor
    assert by_path["/c.jpg"]["identical_to"] == "/b.jpg"  # collapses onto b


def test_near_tier_and_distance(con):
    add_file(con, "/a.jpg", sha="s1", phash=0b0, w=20, h=20)
    add_file(con, "/b.jpg", sha="s2", phash=0b111, w=10, h=10)  # distance 3
    add_file(con, "/c.jpg", sha="s3", phash=-1)  # distance 61/64: separate
    groups, stats = build_groups(con, phash_max=8, use_embeddings=False)
    assert stats["groups"] == 1 and stats["edges"]["near"] == 1
    dup = groups[0]["files"][1]
    assert dup["kind"] == "near" and dup["phash_dist"] == 3


def test_semantic_tier(con):
    add_file(con, "/a.jpg", sha="s1", vec=[1.0, 0.01], w=20, h=20)
    add_file(con, "/b.jpg", sha="s2", vec=[1.0, 0.0], w=10, h=10)
    add_file(con, "/c.jpg", sha="s3", vec=[0.0, 1.0])
    groups, stats = build_groups(con, sim_min=0.95, device="cpu")
    assert stats["groups"] == 1 and stats["edges"]["semantic"] == 1
    dup = groups[0]["files"][1]
    assert dup["kind"] == "semantic" and dup["cosine"] > 0.99
    assert dup["phash_dist"] is None


def test_cosine_zero_vector_is_safe(con):
    # A degenerate all-zero embedding must not crash cosine reporting (division
    # by zero); the reported cosine should be None and grouping still proceed.
    add_file(con, "/a.jpg", sha="s1", phash=0, w=20, h=20, vec=[1.0, 0.0])
    fid_b = add_file(con, "/b.jpg", sha="s2", phash=0, w=10, h=10, vec=[1.0, 0.0])
    con.execute(
        "INSERT OR REPLACE INTO embeddings(file_id,model,dim,vec) VALUES(?,?,?,?)",
        (fid_b, "fake", 2, np.zeros(2, dtype=np.float16).tobytes()),
    )
    groups, _ = build_groups(con, phash_max=8, sim_min=0.95, device="cpu")
    assert len(groups) == 1  # linked by phash
    dup = [f for f in groups[0]["files"] if f["role"] == "dup"][0]
    assert dup["path"] == "/b.jpg" and dup["cosine"] is None


def test_no_embeddings_flag_ignores_vectors(con):
    add_file(con, "/a.jpg", sha="s1", vec=[1.0, 0.0])
    add_file(con, "/b.jpg", sha="s2", vec=[1.0, 0.0])
    groups, stats = build_groups(con, use_embeddings=False)
    assert groups == [] and stats["files_embedded"] == 0


def test_chained_kind(con):
    # A~B and B~C by phash, but A and C are too far apart directly.
    add_file(con, "/a.jpg", phash=0b0, w=100, h=100, sha="s1")
    add_file(con, "/b.jpg", phash=0b111111, w=50, h=50, sha="s2")
    add_file(con, "/c.jpg", phash=0b111111111111, w=10, h=10, sha="s3")
    groups, stats = build_groups(con, phash_max=8, use_embeddings=False)
    assert stats["groups"] == 1 and stats["edges"]["near"] == 2
    g = groups[0]
    assert g["files"][0]["path"] == "/a.jpg"
    kinds = {f["path"]: f["kind"] for f in g["files"][1:]}
    assert kinds == {"/b.jpg": "near", "/c.jpg": "chained"}
    assert set(g["kinds"]) == {"near", "chained"}


def test_keeper_tiebreakers(con):
    # Same pixels: larger file wins; then older mtime; then shorter path.
    add_file(con, "/small-file.jpg", sha="s", size=100, w=10, h=10, mtime=5)
    add_file(con, "/big-file.jpg", sha="s", size=999, w=10, h=10, mtime=9)
    groups, _ = build_groups(con, use_embeddings=False)
    assert groups[0]["files"][0]["path"] == "/big-file.jpg"

    con.execute("DELETE FROM files")
    add_file(con, "/newer.jpg", sha="s", size=100, mtime=9)
    add_file(con, "/older.jpg", sha="s", size=100, mtime=2)
    groups, _ = build_groups(con, use_embeddings=False)
    assert groups[0]["files"][0]["path"] == "/older.jpg"


def test_absent_and_errored_files_excluded(con):
    add_file(con, "/a.jpg", sha="s")
    add_file(con, "/gone.jpg", sha="s", present=0)
    add_file(con, "/bad.jpg", sha="s", error="boom")
    groups, stats = build_groups(con, use_embeddings=False)
    assert groups == [] and stats["files_considered"] == 1


def test_groups_sorted_by_savings_with_sequential_ids(con):
    add_file(con, "/s1a.jpg", sha="t1", size=10)
    add_file(con, "/s1b.jpg", sha="t1", size=10)
    add_file(con, "/s2a.jpg", sha="t2", size=5000)
    add_file(con, "/s2b.jpg", sha="t2", size=5000)
    groups, stats = build_groups(con, use_embeddings=False)
    assert [g["id"] for g in groups] == [1, 2]
    assert groups[0]["savings_bytes"] == 5000
    assert stats["duplicate_files"] == 2
    assert stats["savings_bytes"] == 5010
