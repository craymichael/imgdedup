"""Act on a reviewed groups.json: hardlink, quarantine (move), or delete dups.

Everything is a dry run unless --yes is passed. `move` writes a manifest so it
can be undone with `imgdedup undo`.
"""

from __future__ import annotations

import datetime
import json
import os
import shutil

from .report import human_bytes

ACTIONS = ("hardlink", "move", "delete")


def _load_groups(groups_path: str) -> list[dict]:
    with open(groups_path) as f:
        return json.load(f)["groups"]


def run_apply(
    groups_path: str,
    action: str,
    *,
    dest: str | None = None,
    kinds: set[str] = frozenset({"exact"}),
    yes: bool = False,
) -> None:
    groups = _load_groups(groups_path)
    if action == "move" and not dest:
        raise SystemExit("--dest DIR is required for --action move")

    plan = []  # (link_target, dup_entry) — link_target is only used by hardlink
    skipped = {"kind": 0, "missing": 0, "changed": 0, "not_exact": 0, "linked": 0}
    for g in groups:
        keeper_path = g["files"][0]["path"]
        for dup in g["files"][1:]:
            if action == "hardlink":
                # Hardlink is purely byte-identity based: collapse each file onto
                # a kept, identical twin regardless of --kinds. Linking to the
                # keeper would corrupt twins that don't match the keeper's bytes.
                target = dup.get("identical_to")
                if not target:
                    skipped["not_exact"] += 1
                    continue
            else:
                if dup["kind"] not in kinds:
                    skipped["kind"] += 1
                    continue
                target = keeper_path
            try:
                st = os.stat(dup["path"])
            except OSError:
                skipped["missing"] += 1
                continue
            if st.st_size != dup["bytes"]:
                skipped["changed"] += 1
                continue
            if action == "hardlink":
                try:
                    tst = os.stat(target)
                except OSError:
                    skipped["missing"] += 1
                    continue
                if tst.st_ino == st.st_ino and tst.st_dev == st.st_dev:
                    skipped["linked"] += 1
                    continue
                if tst.st_dev != st.st_dev:
                    skipped["changed"] += 1  # cross-filesystem: cannot hardlink
                    continue
            plan.append((target, dup))

    total = sum(d["bytes"] for _, d in plan)
    print(f"Action: {action}  (kinds: {', '.join(sorted(kinds))})")
    print(f"Planned: {len(plan):,} files, {human_bytes(total)}")
    for reason, cnt in skipped.items():
        if cnt:
            print(f"Skipped ({reason}): {cnt:,}")
    if not plan:
        return
    if not yes:
        print("\nDry run — first few actions that WOULD be taken:")
        for target, dup in plan[:10]:
            tgt = {"hardlink": f"-> link to {target}",
                   "move": f"-> {dest}", "delete": "(delete)"}[action]
            print(f"  {dup['path']} {tgt}")
        if len(plan) > 10:
            print(f"  ... and {len(plan) - 10} more")
        print("\nRe-run with --yes to execute.")
        return

    manifest = []
    done = failed = 0
    for target, dup in plan:
        path = dup["path"]
        try:
            if action == "hardlink":
                tmp = path + ".imgdedup-tmp"
                os.link(target, tmp)
                os.replace(tmp, path)
            elif action == "move":
                dst = os.path.join(dest, path.lstrip(os.sep))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                while os.path.exists(dst):
                    dst += ".dup"
                shutil.move(path, dst)
                manifest.append({"src": path, "dst": dst})
            elif action == "delete":
                os.remove(path)
            done += 1
        except OSError as e:
            print(f"  FAILED {path}: {e}")
            failed += 1

    if action == "move" and manifest:
        ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        mpath = os.path.join(dest, f"imgdedup-manifest-{ts}.json")
        with open(mpath, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"Manifest written to {mpath} (use `imgdedup undo {mpath}` to revert)")

    print(f"Done: {done:,} succeeded, {failed:,} failed, {human_bytes(total)} affected.")


def run_undo(manifest_path: str, yes: bool = False) -> None:
    with open(manifest_path) as f:
        entries = json.load(f)
    print(f"Manifest contains {len(entries):,} moved files.")
    if not yes:
        for e in entries[:10]:
            print(f"  {e['dst']} -> {e['src']}")
        if len(entries) > 10:
            print(f"  ... and {len(entries) - 10} more")
        print("\nDry run — re-run with --yes to restore.")
        return
    done = failed = skipped = 0
    for e in entries:
        try:
            if os.path.exists(e["src"]):
                print(f"  SKIP {e['src']} already exists")
                skipped += 1
                continue
            os.makedirs(os.path.dirname(e["src"]), exist_ok=True)
            shutil.move(e["dst"], e["src"])
            done += 1
        except OSError as ex:
            print(f"  FAILED {e['dst']}: {ex}")
            failed += 1
    print(f"Restored {done:,} files ({skipped:,} skipped, {failed:,} failed).")
