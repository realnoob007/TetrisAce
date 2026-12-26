"""Assemble the reviewed files without consulting local runs or Git history."""

import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
LIST = "release-files.txt"
DEMO_FILES = {
    f"assets/demos/{mode}.{extension}" for mode in ("sprint", "duel") for extension in ("gif", "mp4")
}
WEB_FILES = {"web/index.html", "web/app.js", "web/style.css", "web/worker.js"}
PAPER_SOURCES = {
    "docs/benchmarks/40l/study.typ",
    "docs/benchmarks/40l/figures.typ",
    "docs/benchmarks/40l/references.bib",
}
BINARY_DATA = {"profiles/solo/opening.pt"}
DIRECTORIES = {"docs", "profiles", "tests", "tetris_ai", "tools"}
TOP_LEVEL = {
    ".gitattributes",
    ".gitignore",
    "CITATION.cff",
    "LICENSE",
    "README.md",
    "NOTICE.md",
    "pyproject.toml",
    LIST,
}
SUFFIXES = {".py", ".json", ".md", ".html", ".csv", ".pdf"}


def checked_path(name):
    """Reject traversal, aliases, links and generated files even if listed."""
    path = PurePosixPath(name)
    if not path.parts or name != path.as_posix() or path.is_absolute() or any(c in name for c in "\\:"):
        raise ValueError(f"Invalid release path {name!r}")
    if (
        path.parts[0] == "docs"
        and path.parts[:2] != ("docs", "benchmarks")
        and name != "docs/RELEASE.md"
    ):
        raise ValueError(f"Private document path {name!r}")
    if (
        name
        in {".github/workflows/checks.yml", ".github/workflows/demo.yml"}
        | PAPER_SOURCES
        | DEMO_FILES
        | WEB_FILES
    ):
        allowed = True
    elif len(path.parts) == 1:
        allowed = name in TOP_LEVEL
    else:
        allowed = path.parts[0] in DIRECTORIES and (path.suffix in SUFFIXES or name in BINARY_DATA)
    if not allowed or ".." in path.parts or "__pycache__" in path.parts or ".zh." in name.lower():
        raise ValueError(f"Unapproved release path {name!r}")
    source = ROOT.joinpath(*path.parts)
    if not source.is_file() or source.resolve() != source or source.is_symlink():
        raise ValueError(f"Missing or linked file {name}")
    return source


def digest(data):
    return hashlib.sha256(data).hexdigest()


def collect():
    names = (ROOT / LIST).read_text(encoding="utf8").splitlines()
    if len(set(map(str.casefold, names))) != len(names):
        raise ValueError("Duplicate release path")
    files = {name: checked_path(name).read_bytes() for name in sorted(names)}
    required = (
        BINARY_DATA
        | TOP_LEVEL
        | PAPER_SOURCES
        | DEMO_FILES
        | WEB_FILES
        | {
            ".github/workflows/demo.yml",
            "tools/build_demo.py",
            "tools/check_demo.py",
            "profiles/classic/landing.json",
            "tetris_ai/browser_session.py",
            "docs/benchmarks/40l/40L-Study.pdf",
        }
    )
    if omitted := required - files.keys():
        raise ValueError(f"Missing release inputs {sorted(omitted)}")
    expected = json.loads(files["profiles/manifest.json"])
    actual = {
        p.removeprefix("profiles/"): digest(b)
        for p, b in files.items()
        if p.startswith("profiles/") and PurePosixPath(p).name not in {"README.md", "manifest.json"}
    }
    if expected != actual:
        raise ValueError("Profile list or hashes have changed")
    for name, data in files.items():
        if name.endswith(
            (
                ".py",
                ".js",
                ".css",
                ".md",
                ".typ",
                ".bib",
                ".cff",
                ".json",
                ".toml",
                ".html",
                ".txt",
                ".csv",
                ".yml",
            )
        ):
            if re.search(
                rb"(?i)(?:\b[a-z]:[\\/]+Users[\\/]|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----|ghp_[a-z0-9]{36})",
                data,
            ):
                raise ValueError(f"Review potential local path or credential in {name}")
    return files


def main():
    files = collect()
    directory = ROOT / "dist"
    directory.mkdir(exist_ok=True)
    destination = directory / "TetrisAce-source.zip"
    temp = destination.with_suffix(".tmp")
    with ZipFile(temp, "w") as archive:
        for name, data in files.items():
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(temp) as archive:
        if archive.testzip() is not None or set(archive.namelist()) != files.keys():
            raise RuntimeError("Archive validation failed")
    temp.replace(destination)
    checksum = digest(destination.read_bytes())
    destination.with_suffix(".zip.sha256").write_bytes(f"{checksum}  {destination.name}\n".encode())
    print(f"Packed {len(files)} files. SHA-256 {checksum}")


if __name__ == "__main__":
    main()
