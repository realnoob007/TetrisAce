"""Source release checks that also run inside a tree extracted without Git."""

import re
import tomllib
from pathlib import Path

import pytest

from tools.release import ROOT, checked_path, collect


@pytest.mark.parametrize(
    "bad",
    [
        "../README.md",
        "profiles/../README.md",
        "runs/test.json",
        "tests/secret.npz",
        "/etc/hosts",
        "build/screen.dll",
        "docs//x.md",
        "docs/40l/paper/README.md",
        "launcher.cmd",
        "native/tool.cmd",
        "launchers/README.md",
    ],
)
def test_nonrelease_path_rejected(bad):
    with pytest.raises(ValueError):
        checked_path(bad)


def test_distribution_includes_runtime_and_research_inputs():
    files = collect()
    from tools.build_demo import ENGINE, FRONTEND

    assert {*ENGINE, *(f"web/{name}" for name in FRONTEND)} <= files.keys()
    # The reviewed tree must contain every local dependency of its public modules.
    for name, source in files.items():
        if name.startswith("tetris_ai/") and name.endswith(".py"):
            for module in re.findall(rb"(?m)^\s*from \.([a-z0-9_]+) import ", source):
                assert f"tetris_ai/{module.decode()}.py" in files, name
    for path, data in files.items():
        if path.endswith(".md"):
            for url in re.findall(r"\]\(([^)]+)\)", data.decode("utf8")):
                if url.startswith(("https://", "http://", "#", "mailto:")):
                    continue
                link = Path(path).parent / url.split("#")[0].replace("%20", " ")
                target = (ROOT / link).resolve().relative_to(ROOT).as_posix()
                assert target in files or any(name.startswith(target + "/") for name in files), (
                    path,
                    url,
                )
    assert all(
        not name.startswith(("build/", "runs/", "dist/", "launchers/", "docs/40l/")) for name in files
    )
    assert all(not name.lower().endswith(".cmd") for name in files)


def test_license_is_consistent_across_release_and_metadata():
    files = collect()
    metadata = tomllib.loads(files["pyproject.toml"].decode())["project"]
    assert metadata["license"] == "MIT"
    assert set(metadata["license-files"]) == {"LICENSE", "NOTICE.md"}
    assert files["LICENSE"].startswith(b"MIT License")
    assert b"license: MIT" in files["CITATION.cff"].splitlines()
    assert b"[MIT License](LICENSE)" in files["README.md"]
