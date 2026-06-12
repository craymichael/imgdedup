from imgdedup import db as dbmod

from conftest import add_file


def test_connect_creates_schema(con):
    tables = {
        r[0]
        for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert {"meta", "files", "embeddings"} <= tables


def test_meta_roundtrip(con):
    assert dbmod.get_meta(con, "nope") is None
    dbmod.set_meta(con, "k", "v1")
    assert dbmod.get_meta(con, "k") == "v1"
    dbmod.set_meta(con, "k", "v2")  # upsert overwrites
    assert dbmod.get_meta(con, "k") == "v2"


def test_embedding_cascade_delete(con):
    fid = add_file(con, "/a.jpg", vec=[1.0, 0.0])
    assert con.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 1
    con.execute("DELETE FROM files WHERE id=?", (fid,))
    assert con.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 0
