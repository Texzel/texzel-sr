#!/usr/bin/env python3
"""Vendor check: a vendored copy of another repo must match its VENDOR.toml.

Every folder that holds a VENDOR.toml is a vendored tree. The file has four keys:

    repo = "ssh://git@host/user/name.git"
    tag = "v0.1.0"
    commit = "<40 hex characters, the commit the tag pointed at>"
    sha256 = "<tree hash>"

The tree hash covers every file in the folder except VENDOR.toml, __pycache__ and .git. It uses the
relative path and the SHA-256 of the content of each file, in sorted path order.

Usage:
    vendor_check.py [--root DIR]               check every vendored tree under DIR (default: the repo root)
    vendor_check.py --upstream                 also ask the repo for the tag and fail when the tag moved
    vendor_check.py --rehash DIR               print the tree hash of DIR (use it when you vendor a new tag)

Exit 0 when every tree matches (also when there is no VENDOR.toml at all), 1 on a mismatch, 2 on a usage error.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules"}
KEYS = ("repo", "tag", "commit", "sha256")


def tree_hash(folder: Path) -> str:
    """SHA-256 over the sorted (relative path, content hash) pairs of a folder, VENDOR.toml left out."""
    lines = []
    for current, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(files):
            path = Path(current) / name
            rel = path.relative_to(folder).as_posix()
            if rel == "VENDOR.toml":
                continue
            lines.append(f"{rel}\0{hashlib.sha256(path.read_bytes()).hexdigest()}\n")
    return hashlib.sha256("".join(sorted(lines)).encode()).hexdigest()


def read_vendor(path: Path) -> dict[str, str]:
    """Read the four string keys of a VENDOR.toml. A small reader, so it runs on Python 3.8 and later."""
    found: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r'^\s*([a-z0-9_]+)\s*=\s*"([^"]*)"\s*(#.*)?$', raw)
        if m:
            found[m.group(1)] = m.group(2)
    return found


def find_trees(root: Path) -> list[Path]:
    trees = []
    for current, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        if "VENDOR.toml" in files:
            trees.append(Path(current))
    return trees


def upstream_commit(repo: str, tag: str) -> str | None:
    """The commit the tag points at in the upstream repo (an annotated tag is peeled), or None when there is no such tag."""
    out = subprocess.run(["git", "ls-remote", repo, f"refs/tags/{tag}", f"refs/tags/{tag}^{{}}"],
                         capture_output=True, text=True, check=True).stdout
    refs = {}
    for line in out.splitlines():
        sha, ref = line.split("\t")
        refs[ref] = sha
    return refs.get(f"refs/tags/{tag}^{{}}") or refs.get(f"refs/tags/{tag}")


def check_tree(folder: Path, upstream: bool) -> list[str]:
    problems = []
    meta = read_vendor(folder / "VENDOR.toml")
    missing = [k for k in KEYS if not meta.get(k)]
    if missing:
        return [f"{folder}: VENDOR.toml lacks {', '.join(missing)}"]
    actual = tree_hash(folder)
    if actual != meta["sha256"]:
        problems.append(f"{folder}: the files do not match VENDOR.toml (a vendored file was edited, added or removed). "
                        f"Expected {meta['sha256']}, found {actual}")
    if upstream:
        try:
            now = upstream_commit(meta["repo"], meta["tag"])
        except subprocess.CalledProcessError as exc:
            problems.append(f"{folder}: cannot reach {meta['repo']}: {exc.stderr.strip()}")
        else:
            if now is None:
                problems.append(f"{folder}: tag {meta['tag']} is not in {meta['repo']}")
            elif now != meta["commit"]:
                problems.append(f"{folder}: tag {meta['tag']} moved. VENDOR.toml says {meta['commit']}, the repo says {now}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="folder to search (default: the repo root, or the current folder)")
    ap.add_argument("--upstream", action="store_true", help="also check that the tag still points at the recorded commit")
    ap.add_argument("--rehash", metavar="DIR", help="print the tree hash of DIR and exit")
    args = ap.parse_args(argv)

    if args.rehash:
        print(tree_hash(Path(args.rehash)))
        return 0

    root = Path(args.root) if args.root else Path(__file__).resolve().parents[1]
    if not root.is_dir():
        print(f"no such folder: {root}", file=sys.stderr)
        return 2
    trees = find_trees(root)
    problems = [p for t in trees for p in check_tree(t, args.upstream)]
    for p in problems:
        print("VENDOR FAIL:", p)
    if not problems:
        print(f"vendor check: {len(trees)} vendored tree(s), all match")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
