"""WP-J4: the strict gate. The previous product name is written nowhere in this repository, in a file or in a file name.

Every tracked file is read as bytes, case blind. The only text that may hold the name is the proper name of the upstream project
and the lines of its MIT licence and attribution (legally required). This repository has none, so the list of exceptions is empty
apart from that proper name. The test itself holds the name only as bytes."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = bytes.fromhex("6d656d726969")  # legacy value, see texzel_server/rebrand.py
UPSTREAM = b"simplee-labs/" + OLD  # the proper name of the upstream project
ALLOWED_PHRASES = (UPSTREAM,)
# WP-K0: the MIT copyright line of the earlier fork ("<old name> contributors") is required by its licence. It may stand in these two files only.
NOTICE_FILES = ("NOTICE", "THIRD_PARTY_NOTICES.md")
NOTICE_PHRASES = (OLD + b" contributors",)


def tracked() -> list[str]:
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, check=True).stdout
    return [p.decode() for p in out.split(b"\0") if p]


def test_no_tracked_file_name_holds_the_old_name():
    bad = [p for p in tracked() if OLD in p.lower().encode()]
    assert not bad, "File names with the old name:\n" + "\n".join(bad)


def test_no_tracked_file_holds_the_old_name():
    bad = []
    for rel in tracked():
        path = ROOT / rel
        if not path.is_file() or path.is_symlink():
            continue
        data = path.read_bytes().lower()
        for phrase in ALLOWED_PHRASES + (NOTICE_PHRASES if Path(rel).name in NOTICE_FILES else ()):
            data = data.replace(phrase.lower(), b"")
        if OLD in data:
            first = next(n for n, line in enumerate(path.read_bytes().lower().split(b"\n"), 1) if OLD in line)
            bad.append(f"{rel}:{first}")
    assert not bad, "Files with the old name (first line of each):\n" + "\n".join(bad[:60])
