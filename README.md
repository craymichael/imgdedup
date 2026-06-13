# imgdedup

Find duplicate and near-duplicate images scattered across many folders, build a
reviewable mapping of what's the same, and (optionally) act on it.

## How it works

Three tiers of evidence, merged into duplicate groups with union-find:

| Tier | Signal | Catches | Cost |
|---|---|---|---|
| exact | SHA-256 of file bytes | byte-identical copies | trivial |
| near | 64-bit perceptual hash (DCT pHash, native numpy impl) | resizes, re-encodes, format changes, metadata edits | trivial |
| semantic | DINOv2 embeddings, cosine similarity (GPU brute-force) | crops, watermarks, color grades, filters, edits | ~115 img/s indexing on an RTX 3090 |

DINOv2 (self-supervised ViT) is used instead of CLIP because its features track
"same source image" rather than "same subject matter" — much better for copy
detection. Embeddings are stored in SQLite (fp16); similarity search is a chunked
GPU matmul, which outruns any vector DB at personal-collection scale (a 200k-image
all-pairs pass is a few seconds on the 3090).

The index is **incremental**: re-running `index` only processes new/changed files.
Files that fail to decode are recorded and skipped (see `--retry-errors`).

## Setup

Already done in this repo: `.venv` reuses the system CUDA torch and adds a
compatible `transformers` (the system one is broken against system `tokenizers`)
plus `pillow-heif` for HEIC/AVIF. To recreate:

```bash
uv venv --python /usr/bin/python3 --system-site-packages .venv
uv pip install -p .venv/bin/python transformers pillow-heif
```

The first `index` run downloads `facebook/dinov2-base` (~330 MB) from HuggingFace.

## Usage

```bash
./imgdedup-cli index ~/Pictures ~/Downloads /mnt/backup/photos   # fingerprint everything (incremental)
./imgdedup-cli group --out groups.json --csv groups.csv          # build the duplicate mapping
./imgdedup-cli stats                                             # index overview
```

`groups.json` / `groups.csv` are the deliverable mapping: each group lists a
suggested **keeper** (most pixels, then largest file, then oldest) and its
duplicates annotated with `kind` (exact/near/semantic/chained), pHash distance,
and cosine similarity — review it before acting.

### Acting on duplicates (always a dry run unless `--yes`)

```bash
# Replace byte-identical copies with hardlinks (zero data-loss risk):
./imgdedup-cli apply groups.json --action hardlink --yes

# Move near/semantic dups to a quarantine dir (reversible, writes a manifest):
./imgdedup-cli apply groups.json --action move --dest ~/dup-quarantine --kinds exact,near --yes
./imgdedup-cli undo ~/dup-quarantine/imgdedup-manifest-*.json --yes   # full revert

# Delete (only after you've reviewed the mapping):
./imgdedup-cli apply groups.json --action delete --kinds exact --yes
```

For **move/delete**, `--kinds` selects which dups to act on (default `exact`; opt
into `near`, `semantic`, `chained`, or `all`) — always relative to the group's
keeper. As a safety net, move/delete never removes the last on-disk copy of a
set of byte-identical files: if a group contains identical copies, one is kept
as the anchor (reported as `Skipped (kept_copy)`), so no distinct content is
ever destroyed. **hardlink** ignores `--kinds` and instead collapses every
byte-identical file onto a kept twin (so identical copies are reclaimed even
when they don't match the keeper's bytes); it never links across filesystems,
and it re-hashes each file at apply time, refusing to touch anything whose
content changed since indexing — so it cannot lose data even from a stale index.

## Tuning

- `group --phash-max N` (default 8): max hamming distance for "near". Raise to
  ~10 for more recall on heavily recompressed copies; lower to ~4 if you see
  false matches between very flat/similar images.
- `group --sim-min S` (default 0.95): min cosine for "semantic". True edits of
  the same shot typically score ≥ 0.96; different photos of the same scene
  ~0.7–0.9. Lower toward 0.90 to catch aggressive crops (at the cost of pulling
  in burst-shot siblings); raise to 0.97 for near-certain matches only.
- `kind: "chained"` marks files linked to the keeper only transitively
  (A≈B≈C but A̸≈C) — review these before acting on them.
- `index --model facebook/dinov2-small` is ~3x faster to embed with slightly
  lower accuracy; changing models auto-discards and rebuilds stored embeddings.
- `index --no-embed` skips the neural tier entirely (sha + pHash only).

## Tests

```bash
uv pip install -p .venv/bin/python pytest pytest-cov
.venv/bin/python -m pytest --cov=imgdedup --cov-report=term-missing
```

The suite is hermetic — neural embedding is exercised through a deterministic
fake embedder and a stubbed `transformers` module, so no model download, network,
or GPU is required (two GPU-path tests auto-skip without CUDA). Coverage: 100%.

## Notes

- Symlinked duplicates are collapsed via realpath before indexing; hidden
  dirs/files are skipped unless `--include-hidden`.
- Animated GIFs are matched on their first frame; EXIF rotation is normalized.
- Default DB is `./imgdedup.db`; pass `--db` to keep one index per collection.
