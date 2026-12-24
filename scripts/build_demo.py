"""Build the static demo for GitHub Pages: the real UI, replies recorded from the real app, and
the Python code and model that forecast an uploaded file inside the visitor's browser.

uv run python scripts/build_demo.py _site
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from shelfsignal.app import PACKAGE, create_app

REPO = "https://github.com/ompatelz/shelfsignal"
PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.29.4/full/"  # also in static/worker.js
# the upload runs in a blob worker, which inherits this policy
CSP = (
    f"default-src 'none'; script-src 'self' 'wasm-unsafe-eval' {PYODIDE}; worker-src blob:; "
    f"style-src 'self'; img-src 'self'; font-src 'self'; connect-src 'self' {PYODIDE}; "
    "base-uri 'none'; form-action 'none'; object-src 'none'"
)
# what the browser needs to run an upload: the server's own import, model and reorder code
MODULES = ("__init__", "data", "model", "inventory", "service", "browser")
BANNER = (
    '<p class="demo-banner">Static demo with <strong>assumed (made-up) stock levels</strong>. '
    'Sales data: <a href="https://archive.ics.uci.edu/dataset/502/online+retail+ii">'
    "Online Retail II</a> by Daqing Chen, "
    '<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. '
    f'<a href="{REPO}">Code on GitHub</a></p>'
)


def static_page(html: str) -> str:
    """The server's page, marked static, with a banner, a CSP and a note on where uploads run."""
    for old, new in (
        ('<html lang="en">', '<html lang="en" data-static>'),
        (
            '<meta charset="utf-8">',
            '<meta charset="utf-8">\n'
            f'  <meta http-equiv="Content-Security-Policy" content="{CSP}">\n'
            '  <meta name="referrer" content="no-referrer">\n'
            '  <link rel="preload" href="data/demo.json" as="fetch" crossorigin>',
        ),
        ('<header class="nav wrap">', f'{BANNER}\n  <header class="nav wrap">'),
        (
            "Files are used only to build your list and are not kept.",
            "Your file is read by code running in this browser tab and is <strong>never "
            "uploaded</strong>: this site has no server to receive it. The first run downloads "
            "Python, its libraries and the model (about 33 MB) from jsdelivr and this site.",
        ),
    ):
        if html.count(old) != 1:
            raise SystemExit(f"index.html changed: expected exactly one {old!r}")
        html = html.replace(old, new)
    return html


def build(out: Path) -> None:
    with tempfile.TemporaryDirectory() as home, TestClient(create_app(home)) as client:
        demo = client.get("/api/demo").raise_for_status().json()
        model = client.get("/api/model").raise_for_status().json()

    def write(name: str, value) -> None:
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        path.write_text(text, encoding="utf-8", newline="\n")

    shutil.copytree(PACKAGE / "static", out / "static", dirs_exist_ok=True)
    (out / "py" / "shelfsignal").mkdir(parents=True, exist_ok=True)
    for module in MODULES:
        shutil.copy(PACKAGE / f"{module}.py", out / "py" / "shelfsignal")
    shutil.copytree(PACKAGE / "assets" / "model", out / "model", dirs_exist_ok=True)
    page = (out / "static" / "index.html").read_text(encoding="utf-8")
    (out / "static" / "index.html").unlink()
    (out / "index.html").write_text(static_page(page), encoding="utf-8", newline="\n")
    # sales history is only drawn for the selected product, so each gets its own file
    for number, item in enumerate(demo["items"]):
        item["id"] = number
        write(f"data/history/{number}.json", item.pop("history"))
    write("data/demo.json", demo)
    write("data/model.json", model)


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "_site"))
