"""The vendor check passes an empty or matching tree and catches a planted edit, a missing key and a moved tag."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "vendor_check.py"
spec = importlib.util.spec_from_file_location("vendor_check", TOOL)
vc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vc)


def git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                          capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def upstream(tmp_path):
    """A local repo with one file and the tag v1.0.0 (annotated)."""
    repo = tmp_path / "up"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / "mod.py").write_text("X = 1\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "one")
    git(repo, "tag", "-a", "v1.0.0", "-m", "v1.0.0")
    return repo


def vendor(root: Path, upstream_repo: Path, name="lib") -> Path:
    folder = root / "vendor" / name
    folder.mkdir(parents=True)
    (folder / "mod.py").write_text("X = 1\n")
    (folder / "sub").mkdir()
    (folder / "sub" / "data.txt").write_text("data\n")
    commit = git(upstream_repo, "rev-parse", "v1.0.0^{commit}")
    (folder / "VENDOR.toml").write_text(
        f'repo = "{upstream_repo}"\ntag = "v1.0.0"\ncommit = "{commit}"\nsha256 = "{vc.tree_hash(folder)}"\n')
    return folder


def run(root, *flags):
    return vc.main(["--root", str(root), *flags])


def test_a_repo_with_no_vendored_tree_passes(tmp_path, capsys):
    assert run(tmp_path) == 0
    assert "0 vendored" in capsys.readouterr().out


def test_a_matching_tree_passes(tmp_path, upstream):
    vendor(tmp_path, upstream)
    assert run(tmp_path) == 0
    assert run(tmp_path, "--upstream") == 0


def test_an_edited_file_is_caught(tmp_path, upstream, capsys):
    folder = vendor(tmp_path, upstream)
    (folder / "mod.py").write_text("X = 2\n")
    assert run(tmp_path) == 1
    assert "edited" in capsys.readouterr().out


def test_an_added_file_is_caught(tmp_path, upstream):
    folder = vendor(tmp_path, upstream)
    (folder / "extra.py").write_text("")
    assert run(tmp_path) == 1


def test_a_removed_file_is_caught(tmp_path, upstream):
    folder = vendor(tmp_path, upstream)
    (folder / "sub" / "data.txt").unlink()
    assert run(tmp_path) == 1


def test_a_cache_folder_does_not_change_the_hash(tmp_path, upstream):
    folder = vendor(tmp_path, upstream)
    (folder / "__pycache__").mkdir()
    (folder / "__pycache__" / "mod.pyc").write_bytes(b"\0")
    assert run(tmp_path) == 0


def test_a_missing_key_is_caught(tmp_path, upstream, capsys):
    folder = vendor(tmp_path, upstream)
    (folder / "VENDOR.toml").write_text('repo = "x"\ntag = "v1.0.0"\n')
    assert run(tmp_path) == 1
    assert "lacks" in capsys.readouterr().out


def test_a_moved_tag_is_caught_only_with_upstream(tmp_path, upstream, capsys):
    vendor(tmp_path, upstream)
    (upstream / "mod.py").write_text("X = 3\n")
    git(upstream, "commit", "-q", "-am", "two")
    git(upstream, "tag", "-f", "-a", "v1.0.0", "-m", "moved")
    assert run(tmp_path) == 0                       # the offline check cannot see it
    assert run(tmp_path, "--upstream") == 1
    assert "moved" in capsys.readouterr().out


def test_a_missing_tag_is_caught(tmp_path, upstream, capsys):
    vendor(tmp_path, upstream)
    git(upstream, "tag", "-d", "v1.0.0")
    assert run(tmp_path, "--upstream") == 1
    assert "not in" in capsys.readouterr().out


def test_the_vendored_trees_of_this_repo_match_their_vendor_files():
    """The offline check on the real repo. It passes when there is no vendor folder."""
    assert vc.main(["--root", str(TOOL.parents[1])]) == 0


def test_rehash_prints_the_tree_hash(tmp_path, upstream, capsys):
    folder = vendor(tmp_path, upstream)
    assert vc.main(["--rehash", str(folder)]) == 0
    assert capsys.readouterr().out.strip() == vc.tree_hash(folder)
