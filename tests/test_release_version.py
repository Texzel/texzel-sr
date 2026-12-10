"""The package version has one source, pyproject.toml. The module and the changelog must agree with it. The API version is separate."""

import re
from pathlib import Path

import texzel_sr
from texzel_sr import longform

ROOT = Path(__file__).resolve().parents[1]


def project_version():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    return re.search(r'^version\s*=\s*"([^"]+)"', text, re.M).group(1)


def test_the_module_version_equals_the_project_version():
    assert texzel_sr.__version__ == project_version()


def test_the_version_is_semver():
    assert re.fullmatch(r"\d+\.\d+\.\d+", project_version())


def test_the_changelog_has_an_entry_for_the_version():
    assert re.search(rf"^## {re.escape(project_version())}\b", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), re.M)


def test_the_api_version_is_the_one_health_reports():
    assert texzel_sr.API_VERSION == longform.VERSION == longform.health()["version"]
