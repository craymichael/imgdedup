import csv
import datetime
import json


def human_bytes(n: int) -> str:
    f = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if f < 1024:
            return f"{f:.1f} {unit}" if unit != "B" else f"{int(f)} B"
        f /= 1024
    return f"{f:.1f} TiB"


def write_json(path: str, groups: list[dict], stats: dict, params: dict) -> None:
    payload = {
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "params": params,
        "stats": stats,
        "groups": groups,
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def write_csv(path: str, groups: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["group_id", "role", "kind", "phash_dist", "cosine",
             "width", "height", "bytes", "path"]
        )
        for g in groups:
            for fl in g["files"]:
                w.writerow(
                    [
                        g["id"], fl["role"], fl.get("kind", ""),
                        fl.get("phash_dist", ""), fl.get("cosine", ""),
                        fl["width"], fl["height"], fl["bytes"], fl["path"],
                    ]
                )


def print_summary(groups: list[dict], stats: dict) -> None:
    print(
        f"\n{stats['groups']:,} duplicate groups covering "
        f"{stats['duplicate_files']:,} redundant files "
        f"({human_bytes(stats['savings_bytes'])} reclaimable)."
    )
    e = stats["edges"]
    print(
        f"Evidence: {e['exact']:,} exact links, {e['near']:,} perceptual links, "
        f"{e['semantic']:,} semantic links across {stats['files_considered']:,} files."
    )
    if groups:
        print("\nLargest groups:")
        for g in groups[:5]:
            keeper = g["files"][0]
            print(
                f"  #{g['id']} [{','.join(g['kinds'])}] "
                f"{len(g['files'])} files, save {human_bytes(g['savings_bytes'])}"
            )
            print(f"      keep {keeper['path']} ({keeper['width']}x{keeper['height']})")
            for fl in g["files"][1:4]:
                detail = []
                if fl.get("phash_dist") is not None:
                    detail.append(f"phash {fl['phash_dist']}")
                if fl.get("cosine") is not None:
                    detail.append(f"cos {fl['cosine']}")
                print(f"      {fl['kind']:>8}  {fl['path']} ({'; '.join(detail)})")
            if len(g["files"]) > 4:
                print(f"      ... and {len(g['files']) - 4} more")
