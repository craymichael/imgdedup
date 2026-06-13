"""Build duplicate groups from the index.

Three tiers of evidence, merged with union-find:
  exact    — identical sha256 (byte-for-byte copies)
  near     — pHash hamming distance <= phash_max (resizes, re-encodes)
  semantic — embedding cosine >= sim_min (edits, crops, filters, watermarks)
"""

from __future__ import annotations

import numpy as np

from .hashing import hamming_pairs


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _semantic_pairs(mat: np.ndarray, sim_min: float, device: str | None = None):
    """Yield (i, j, cos) for pairs with cosine >= sim_min, via chunked matmul."""
    import torch

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t = torch.from_numpy(mat).to(dev)
    t = torch.nn.functional.normalize(t.float(), dim=1)
    if dev.startswith("cuda"):
        t = t.half()
    m = t.shape[0]
    cols = torch.arange(m, device=dev)
    # Bound the (chunk x m) score block to a fixed byte budget so peak memory
    # stays flat as the corpus grows (fp16 on CUDA, fp32 on CPU) instead of
    # scaling with m and eventually OOMing.
    elem = 2 if dev.startswith("cuda") else 4
    chunk = max(64, min(4096, 256_000_000 // (elem * max(m, 1))))
    for i0 in range(0, m, chunk):
        block = t[i0 : i0 + chunk]
        sims = block @ t.T
        rows = torch.arange(i0, i0 + block.shape[0], device=dev)[:, None]
        sims[cols[None, :] <= rows] = -1.0  # keep i < j only
        hits = (sims >= sim_min).nonzero()
        for r, c in hits.tolist():
            yield i0 + r, c, float(sims[r, c])


def build_groups(
    con,
    *,
    phash_max: int = 8,
    sim_min: float = 0.95,
    use_embeddings: bool = True,
    device: str | None = None,
) -> tuple[list[dict], dict]:
    rows = con.execute(
        "SELECT id, path, size, mtime_ns, width, height, sha256, phash "
        "FROM files WHERE present=1 AND error IS NULL ORDER BY id"
    ).fetchall()
    n = len(rows)
    ids = [r[0] for r in rows]
    idx_of = {fid: i for i, fid in enumerate(ids)}

    vecs: dict[int, np.ndarray] = {}
    if use_embeddings:
        for fid, dim, blob in con.execute(
            "SELECT e.file_id, e.dim, e.vec FROM embeddings e "
            "JOIN files f ON f.id = e.file_id WHERE f.present=1 AND f.error IS NULL"
        ):
            if fid in idx_of:
                vecs[fid] = np.frombuffer(blob, dtype=np.float16, count=dim)

    uf = UnionFind(n)

    # Tier 1: exact byte duplicates
    first_by_sha: dict[str, int] = {}
    n_exact = 0
    for i, r in enumerate(rows):
        sha = r[6]
        if sha is None:
            continue
        if sha in first_by_sha:
            uf.union(first_by_sha[sha], i)
            n_exact += 1
        else:
            first_by_sha[sha] = i

    # Tier 2: perceptual hash
    ph_idx = [i for i, r in enumerate(rows) if r[7] is not None]
    n_near = 0
    if len(ph_idx) > 1:
        hashes = np.array([rows[i][7] for i in ph_idx], dtype=np.int64).view(np.uint64)
        for a, b, _d in hamming_pairs(hashes, phash_max):
            uf.union(ph_idx[a], ph_idx[b])
            n_near += 1

    # Tier 3: embedding similarity
    em_idx = [i for i, fid in enumerate(ids) if fid in vecs]
    n_sem = 0
    if use_embeddings and len(em_idx) > 1:
        mat = np.stack([vecs[ids[i]] for i in em_idx]).astype(np.float32)
        for a, b, _s in _semantic_pairs(mat, sim_min, device):
            uf.union(em_idx[a], em_idx[b])
            n_sem += 1

    # Assemble connected components of size >= 2.
    comps: dict[int, list[int]] = {}
    for i in range(n):
        comps.setdefault(uf.find(i), []).append(i)

    def cosine(i: int, j: int) -> float | None:
        va, vb = vecs.get(ids[i]), vecs.get(ids[j])
        if va is None or vb is None:
            return None
        a, b = va.astype(np.float32), vb.astype(np.float32)
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na == 0.0 or nb == 0.0:
            return None
        # Normalize so the reported value matches the cosine used for linking
        # in _semantic_pairs; a raw fp16 dot can disagree at the threshold.
        return round(float(a @ b) / (na * nb), 4)

    def hamming(i: int, j: int) -> int | None:
        pa, pb = rows[i][7], rows[j][7]
        if pa is None or pb is None:
            return None
        return int(bin((pa ^ pb) & ((1 << 64) - 1)).count("1"))

    groups = []
    for members in comps.values():
        if len(members) < 2:
            continue
        # Keeper: most pixels, then largest file, then oldest, then shortest path.
        members.sort(
            key=lambda i: (
                -((rows[i][4] or 0) * (rows[i][5] or 0)),
                -rows[i][2],
                rows[i][3],
                len(rows[i][1]),
                rows[i][1],
            )
        )
        keeper = members[0]
        # Anchor each sha to the first file carrying it (keeper-priority order).
        # Later files with that sha are byte-identical to the anchor and can be
        # safely hardlinked onto it, even when they differ from the keeper.
        sha_anchor: dict[str, str] = {}
        for i in members:
            sha = rows[i][6]
            if sha is not None and sha not in sha_anchor:
                sha_anchor[sha] = rows[i][1]
        files = []
        kinds = set()
        for i in members:
            path_i = rows[i][1]
            entry = {
                "path": path_i,
                "bytes": rows[i][2],
                "width": rows[i][4],
                "height": rows[i][5],
            }
            if i == keeper:
                entry["role"] = "keeper"
            else:
                entry["role"] = "dup"
                pd = hamming(i, keeper)
                cs = cosine(i, keeper)
                if rows[i][6] is not None and rows[i][6] == rows[keeper][6]:
                    kind = "exact"
                elif pd is not None and pd <= phash_max:
                    kind = "near"
                elif cs is not None and cs >= sim_min:
                    kind = "semantic"
                else:
                    # Linked to the keeper only through other members.
                    kind = "chained"
                entry["kind"] = kind
                entry["phash_dist"] = pd
                entry["cosine"] = cs
                # A kept, byte-identical twin (the sha anchor) this file can be
                # hardlinked onto; None when it's the anchor or has no twin.
                anchor = sha_anchor.get(rows[i][6]) if rows[i][6] is not None else None
                entry["identical_to"] = anchor if anchor and anchor != path_i else None
                kinds.add(kind)
            files.append(entry)
        groups.append(
            {
                "kinds": sorted(kinds),
                "savings_bytes": sum(f["bytes"] for f in files if f["role"] == "dup"),
                "files": files,
            }
        )

    groups.sort(key=lambda g: -g["savings_bytes"])
    groups = [{"id": gid, **g} for gid, g in enumerate(groups, 1)]

    stats = {
        "files_considered": n,
        "files_embedded": len(em_idx) if use_embeddings else 0,
        "edges": {"exact": n_exact, "near": n_near, "semantic": n_sem},
        "groups": len(groups),
        "duplicate_files": sum(len(g["files"]) - 1 for g in groups),
        "savings_bytes": sum(g["savings_bytes"] for g in groups),
    }
    return groups, stats
