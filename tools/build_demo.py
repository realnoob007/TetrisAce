"""Build the self-contained browser demo with Python's standard library."""

import hashlib
import json
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ("index.html", "app.js", "style.css", "worker.js")
STUDY = Path("docs/benchmarks/40l")
PUBLIC = {"paper.pdf": "40L-Study.pdf", "explorer.html": "explorer.html"}
NOTICES = {"license.txt": "LICENSE", "notices.txt": "NOTICE.md"}
ENGINE = (
    "profiles/classic/landing.json",
    "tetris_ai/__init__.py",
    "tetris_ai/arena.py",
    "tetris_ai/browser_session.py",
    "tetris_ai/landing_policy.py",
    "tetris_ai/opening_course.py",
    "tetris_ai/sprint_control.py",
)
CDN = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/"
LICENSE_URLS = {
    "pyodide-license.txt": "https://raw.githubusercontent.com/pyodide/pyodide/0.27.7/LICENSE",
    "python-license.txt": "https://raw.githubusercontent.com/python/cpython/v3.12.7/LICENSE",
}
NUMPY = "numpy-2.0.2-cp312-cp312-pyodide_2024_0_wasm32.whl"
SHA256 = {
    "pyodide.js": "b4cb23a53aba19c221659b9fb40a2f18281d685691dc06647fb0afd0681baf98",
    "pyodide.asm.js": "6b4c90de5b7172873f04f21884d0e9d2274e305fe32116558fe3e4fbe3618d51",
    "pyodide.asm.wasm": "a50dd1843f805a0b7c45b61037ee0d7b26dfe85efe0e18ef95a34ad24e401f5f",
    "python_stdlib.zip": "16611534726e5d8ac2bd8f926410b2dcb8d6f49aa24913463533b457a2115c16",
    "pyodide-lock.json": "9c45b916001a750f4102fc287494f3eab215909c7535c626a20db80fd6333e2c",
    NUMPY: "ebb61241d962b98b21597d7ce43b67668a6d5bab3acec4fbe958657320d7cd08",
    "pyodide-license.txt": "1f256ecad192880510e84ad60474eab7589218784b9a50bc7ceee34c2b91f1d5",
    "python-license.txt": "3b2f81fe21d181c499c59a256c8e1968455d6689d269aa85373bfb6af41da3bf",
}


def _plain(path):
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f"Refusing linked path {path}")
    return path


def engine_zip():
    """Fix member order, timestamps, permissions and encoding across build hosts."""
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        for name in (*ENGINE, *NOTICES.values()):
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, _plain(ROOT / name).read_bytes())
    return data.getvalue()


def _write(path, data):
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        temp.chmod(0o644)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def runtime(cache):
    """Verify both pre-existing and downloaded runtime bytes before using them."""
    _plain(cache).mkdir(parents=True, exist_ok=True)
    files = {}
    for name, digest in SHA256.items():
        path = _plain(cache / name)
        cached = path.is_file()
        if cached:
            data = path.read_bytes()
        else:
            print(f"Fetching {name}", flush=True)
            with urlopen(LICENSE_URLS.get(name, CDN + name), timeout=60) as response:
                data = response.read(16 * 1024 * 1024)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {path}")
        if not cached:
            _write(path, data)
        files[name] = data
    with ZipFile(BytesIO(files[NUMPY])) as wheel:
        files["numpy-license.txt"] = wheel.read("numpy-2.0.2.dist-info/LICENSE.txt")
    return files


def _check_site(site):
    """A stale or unreviewed file must never become part of a new deployment."""
    allowed = {
        *FRONTEND,
        *PUBLIC,
        *NOTICES,
        "comparisons.json",
        "engine.zip",
        *(f"runtime/{n}" for n in SHA256),
        "runtime/numpy-license.txt",
    }
    for folder in (_plain(site), _plain(site / "runtime")):
        if not folder.exists():
            continue
        for path in folder.iterdir():
            name = _plain(path).relative_to(site).as_posix()
            if name == "runtime" and path.is_dir():
                continue
            if name not in allowed or not path.is_file():
                raise ValueError(f"Unexpected site entry {path}")


def build():
    site = ROOT / "dist/site"
    _check_site(site)
    files = {name: _plain(ROOT / "web" / name).read_bytes() for name in FRONTEND}
    files.update({dest: _plain(ROOT / src).read_bytes() for dest, src in NOTICES.items()})
    files.update({dest: _plain(ROOT / STUDY / src).read_bytes() for dest, src in PUBLIC.items()})
    pairs = json.loads(_plain(ROOT / STUDY / "results.json").read_bytes())["main"]["pairs"]
    files["comparisons.json"] = json.dumps(
        {key: pairs[key] for key in ("d3-d1", "parallel-d3", "batch-d3")}
    ).encode()
    files["engine.zip"] = engine_zip()
    assets = runtime(ROOT / "build/ace-runtime")
    files.update({f"runtime/{name}": data for name, data in assets.items()})
    (site / "runtime").mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        _write(site / name, data)
    _check_site(site)
    print(f"Built {len(files)} files in {site}")


if __name__ == "__main__":
    build()
