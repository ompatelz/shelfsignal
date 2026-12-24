"""Build the static demo for GitHub Pages: the real UI plus replies recorded from the real app.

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
CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; font-src 'self'; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; object-src 'none'"
)
BANNER = (
    '<p class="demo-banner">Static demo with <strong>assumed (made-up) stock levels</strong>. '
    'Sales data: <a href="https://archive.ics.uci.edu/dataset/502/online+retail+ii">'
    "Online Retail II</a> by Daqing Chen, "
    '<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. '
    f'<a href="{REPO}">Code on GitHub</a></p>'
)


def static_page(html: str) -> str:
    """The server's page, marked static, with a banner, a CSP and the upload switched off."""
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
        ("Upload a sales CSV</a>", "Use your own sales</a>"),
        (
            "Files are used only to build your list and are not kept.",
            "<strong>Upload is off in this static demo</strong> (there is no server). "
            f'<a href="{REPO}#quickstart">Run it on your computer</a> to use your own files.',
        ),
        ('name="sales" accept=".csv,text/csv" required', 'name="sales" disabled'),
        ('name="stock" accept=".csv,text/csv"', 'name="stock" disabled'),
        ('name="lead_days" value="14"', 'name="lead_days" value="14" disabled'),
        ('<button class="btn">', '<button class="btn" disabled>'),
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
