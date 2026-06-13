import argparse
import os
import sys

from . import __version__, db as dbmod


def main(argv=None) -> None:
    p = argparse.ArgumentParser(
        prog="imgdedup",
        description="Find duplicate and near-duplicate images across folders "
        "(exact hashes + perceptual hashes + neural embeddings).",
    )
    p.add_argument("--version", action="version", version=f"imgdedup {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("index", help="scan folders and fingerprint images (incremental)")
    pi.add_argument("roots", nargs="+", help="folders to scan recursively")
    pi.add_argument("--db", default="imgdedup.db", help="index database path")
    pi.add_argument("--no-embed", action="store_true", help="skip neural embeddings")
    pi.add_argument("--model", default=None, help="HF vision model (default: facebook/dinov2-base)")
    pi.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    pi.add_argument("--batch-size", type=int, default=128)
    pi.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    pi.add_argument("--exclude", action="append", default=[], metavar="GLOB",
                    help="glob pattern of paths to skip (repeatable)")
    pi.add_argument("--include-hidden", action="store_true")
    pi.add_argument("--min-bytes", type=int, default=0, help="skip files smaller than this")
    pi.add_argument("--retry-errors", action="store_true",
                    help="re-attempt files that previously failed to decode")

    pg = sub.add_parser("group", help="build the duplicate mapping from the index")
    pg.add_argument("--db", default="imgdedup.db")
    pg.add_argument("--out", default="groups.json", help="JSON mapping output")
    pg.add_argument("--csv", default=None, help="also write a CSV mapping")
    pg.add_argument("--phash-max", type=int, default=8,
                    help="max pHash hamming distance for 'near' (default 8)")
    pg.add_argument("--sim-min", type=float, default=0.95,
                    help="min embedding cosine for 'semantic' (default 0.95; "
                    "lower to ~0.90 for more recall, raise to ~0.97 for precision)")
    pg.add_argument("--no-embed", action="store_true", help="ignore embeddings")
    pg.add_argument("--device", default=None)

    pa = sub.add_parser("apply", help="act on a groups.json (dry run unless --yes)")
    pa.add_argument("groups", help="groups.json from `imgdedup group`")
    pa.add_argument("--action", required=True, choices=("hardlink", "move", "delete"))
    pa.add_argument("--dest", default=None, help="quarantine dir (for --action move)")
    pa.add_argument("--kinds", default="exact",
                    help="for move/delete: which dup kinds to act on — comma list of "
                    "exact,near,semantic,chained or 'all' (default: exact). hardlink "
                    "ignores this and collapses byte-identical files only.")
    pa.add_argument("--yes", action="store_true", help="actually do it")

    pu = sub.add_parser("undo", help="restore files moved by `apply --action move`")
    pu.add_argument("manifest", help="manifest JSON written by apply")
    pu.add_argument("--yes", action="store_true")

    ps = sub.add_parser("stats", help="show index statistics")
    ps.add_argument("--db", default="imgdedup.db")

    args = p.parse_args(argv)

    if args.cmd == "index":
        from .scan import run_index

        con = dbmod.connect(args.db)
        try:
            run_index(
                con,
                args.roots,
                embed=not args.no_embed,
                model_name=args.model,
                batch_size=args.batch_size,
                workers=args.workers,
                excludes=args.exclude,
                include_hidden=args.include_hidden,
                min_bytes=args.min_bytes,
                retry_errors=args.retry_errors,
                device=args.device,
            )
        finally:
            con.close()

    elif args.cmd == "group":
        from .group import build_groups
        from .report import print_summary, write_csv, write_json

        con = dbmod.connect(args.db)
        try:
            params = {
                "db": os.path.abspath(args.db),
                "phash_max": args.phash_max,
                "sim_min": args.sim_min,
                "embeddings": not args.no_embed,
                "model": dbmod.get_meta(con, "embed_model"),
            }
            groups, stats = build_groups(
                con,
                phash_max=args.phash_max,
                sim_min=args.sim_min,
                use_embeddings=not args.no_embed,
                device=args.device,
            )
        finally:
            con.close()
        write_json(args.out, groups, stats, params)
        print(f"Wrote {args.out}")
        if args.csv:
            write_csv(args.csv, groups)
            print(f"Wrote {args.csv}")
        print_summary(groups, stats)

    elif args.cmd == "apply":
        from .apply import run_apply

        kinds = (
            {"exact", "near", "semantic", "chained"}
            if args.kinds == "all"
            else {k.strip() for k in args.kinds.split(",") if k.strip()}
        )
        bad = kinds - {"exact", "near", "semantic", "chained"}
        if bad:
            sys.exit(f"Unknown kinds: {', '.join(bad)}")
        run_apply(args.groups, args.action, dest=args.dest, kinds=kinds, yes=args.yes)

    elif args.cmd == "undo":
        from .apply import run_undo

        run_undo(args.manifest, yes=args.yes)

    elif args.cmd == "stats":
        con = dbmod.connect(args.db)
        try:
            total, present, errors = con.execute(
                "SELECT COUNT(*), SUM(present), SUM(error IS NOT NULL) FROM files"
            ).fetchone()
            embedded = con.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
            model = dbmod.get_meta(con, "embed_model")
        finally:
            con.close()
        print(f"DB: {os.path.abspath(args.db)}")
        print(f"Files indexed : {total or 0:,} ({present or 0:,} present)")
        print(f"Decode errors : {errors or 0:,}")
        print(f"Embedded      : {embedded:,}" + (f"  (model: {model})" if model else ""))


if __name__ == "__main__":
    main()
