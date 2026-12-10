"""The scrub check catches each kind of bad line, and passes a clean repo.

Each case makes a throwaway git repo, plants one bad line in a tracked file and runs tools/scrub_check.sh on it.
The bad values are built from parts, so this file holds none of them whole."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "scrub_check.sh"
OLD_NAME = bytes.fromhex("6d656d726969").decode()

# label, planted line, needs --neutral
BAD = [
    ("box address", "server = " + "192." + "168.2.186", False),
    ("lan range", "net = " + "192." + "168.0.0/16", False),
    ("home path", "path = " + "/ho" + "me/someone/project", False),
    ("user name razr", "user = " + "raz" + "r93", False),
    ("user name crxss", "owner = " + "crxss" + "razr93", False),
    ("desktop path", "cd " + "~/Desk" + "top/Tools", False),
    ("project path", "cd " + "~/projects/" + "texzel", False),
    ("private host", "remote = git." + "rzrxr" + ".co", False),
    ("hf token", "token = " + "hf" + "_" + "a" * 30, False),
    ("sk token", "key = " + "sk" + "-" + "b" * 30, False),
    ("github token", "gh = " + "ghp" + "_" + "c" * 36, False),
    ("private key", "-----BEGIN " + "RSA PRIVATE" + " KEY-----", False),
    ("old product name", "built on " + OLD_NAME, False),
    ("personal email", "contact: someone" + "@" + "gmail" + ".com", False),
    ("workload comfy", "uses " + "Comfy" + "UI", True),
    ("workload telegram", "a " + "tele" + "gram bot", True),
    ("workload strata", "the " + "str" + "ata service", True),
    ("workload coder", "the " + "co" + "der model", True),
]


def make_repo(root: Path, files: dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    return root


def scrub(repo: Path, *flags: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(SCRIPT), *flags, str(repo)], capture_output=True, text=True)


CLEAN = {"README.md": "# Tools\n\nContact: someone@example.com\nA decoder and an encoder are fine words.\n", "src/a.py": "x = 1\n"}


def test_a_clean_repo_passes(tmp_path):
    r = scrub(make_repo(tmp_path / "r", CLEAN), "--neutral")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "clean" in r.stdout


@pytest.mark.parametrize("label,line,neutral", BAD, ids=[b[0] for b in BAD])
def test_each_planted_bad_line_is_caught(tmp_path, label, line, neutral):
    repo = make_repo(tmp_path / "r", {**CLEAN, "docs/note.md": f"fine\n{line}\nfine\n"})
    r = scrub(repo, "--neutral")
    assert r.returncode == 1, f"{label} was not caught:\n{r.stdout}{r.stderr}"
    assert "docs/note.md" in r.stdout


@pytest.mark.parametrize("label,line,neutral", [b for b in BAD if b[2]], ids=[b[0] for b in BAD if b[2]])
def test_workload_names_are_checked_only_in_neutral_mode(tmp_path, label, line, neutral):
    repo = make_repo(tmp_path / "r", {**CLEAN, "docs/note.md": line + "\n"})
    assert scrub(repo).returncode == 0
    assert scrub(repo, "--neutral").returncode == 1


def test_the_old_name_in_a_file_name_is_caught(tmp_path):
    repo = make_repo(tmp_path / "r", {**CLEAN, f"docs/{OLD_NAME}-notes.md": "nothing\n"})
    assert scrub(repo).returncode == 1


def test_the_old_name_is_found_in_any_case(tmp_path):
    repo = make_repo(tmp_path / "r", {**CLEAN, "a.txt": OLD_NAME.upper() + "\n"})
    assert scrub(repo).returncode == 1


def test_an_untracked_bad_file_is_ignored(tmp_path):
    repo = make_repo(tmp_path / "r", CLEAN)
    (repo / "scratch.txt").write_text("path = " + "/ho" + "me/x\n")
    assert scrub(repo).returncode == 0


def test_example_and_noreply_addresses_are_allowed(tmp_path):
    repo = make_repo(tmp_path / "r", {"a.md": "me@example.org and 123+x@users.noreply.github.com\n"})
    assert scrub(repo).returncode == 0


def test_a_bad_argument_is_a_usage_error(tmp_path):
    assert scrub(tmp_path / "missing").returncode == 2
    assert scrub(tmp_path).returncode == 2        # not a git repo
