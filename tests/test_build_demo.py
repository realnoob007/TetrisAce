"""Offline checks for the static demo builder."""

import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

from tools import build_demo


def test_engine_only_contains_reviewed_sources_profile_and_notices():
    data = build_demo.engine_zip()
    assert build_demo.engine_zip() == data
    with ZipFile(BytesIO(data)) as archive:
        assert len(archive.namelist()) == 9
        assert set(archive.namelist()) == {
            "LICENSE",
            "NOTICE.md",
            "profiles/classic/landing.json",
            "tetris_ai/__init__.py",
            "tetris_ai/arena.py",
            "tetris_ai/browser_session.py",
            "tetris_ai/landing_policy.py",
            "tetris_ai/opening_course.py",
            "tetris_ai/sprint_control.py",
        }
        for name in archive.namelist():
            assert archive.read(name) == (build_demo.ROOT / name).read_bytes()


def test_site_distributes_and_links_the_project_notices(tmp_path, monkeypatch):
    root = build_demo.ROOT
    for name in (
        *build_demo.ENGINE,
        "LICENSE",
        "NOTICE.md",
        *(Path("web") / name for name in build_demo.FRONTEND),
        *(build_demo.STUDY / name for name in (*build_demo.PUBLIC.values(), "results.json")),
    ):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((root / name).read_bytes())
    monkeypatch.setattr(build_demo, "ROOT", tmp_path.resolve())
    monkeypatch.setattr(build_demo, "runtime", lambda cache: {})
    build_demo.build()
    site = tmp_path / "dist/site"
    html = (site / "index.html").read_text(encoding="utf8")
    for dest, src in (("license.txt", "LICENSE"), ("notices.txt", "NOTICE.md")):
        assert f'href="{dest}"' in html
        assert (site / dest).read_bytes() == (root / src).read_bytes()


def test_download_cache_and_license_extraction(tmp_path, monkeypatch):
    wheel = BytesIO()
    with ZipFile(wheel, "w") as package:
        package.writestr("numpy-2.0.2.dist-info/LICENSE.txt", b"license")
    payload = wheel.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(build_demo, "SHA256", {build_demo.NUMPY: digest})
    requests = []

    def download(url, timeout):
        requests.append(url)
        return BytesIO(payload)

    monkeypatch.setattr(build_demo, "urlopen", download)
    files = build_demo.runtime(tmp_path)
    assert files == {build_demo.NUMPY: payload, "numpy-license.txt": b"license"}
    assert build_demo.runtime(tmp_path) == files
    assert requests == [build_demo.CDN + build_demo.NUMPY]
    (tmp_path / build_demo.NUMPY).write_bytes(b"stale")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build_demo.runtime(tmp_path)


def test_invalid_download_never_reaches_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(build_demo, "urlopen", lambda *a, **k: BytesIO(b"invalid"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build_demo.runtime(tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("extra", [".env", "runtime/backup.zip", "runtime/empty", "nested/file"])
def test_unreviewed_output_is_preserved_and_blocks_deployment(tmp_path, monkeypatch, extra):
    monkeypatch.setattr(build_demo, "ROOT", tmp_path)
    path = tmp_path / "dist/site" / extra
    path.parent.mkdir(parents=True)
    path.write_bytes(b"do not publish")
    with pytest.raises(ValueError, match="Unexpected site entry"):
        build_demo.build()
    assert path.read_bytes() == b"do not publish"
