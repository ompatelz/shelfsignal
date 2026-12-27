import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from shelfsignal import browser, inventory, model, registry
from shelfsignal.app import MAX_BODY, PACKAGE, create_app
from shelfsignal.data import (
    MAX_UPLOAD_BYTES,
    UploadError,
    Weekly,
    clean_uci,
    load_sales_csv,
    load_stock_csv,
    load_weekly,
    save_weekly,
    to_weekly,
)

EXAMPLE = (PACKAGE / "static" / "example-sales.csv").read_bytes()


def synthetic(products=40, weeks=60, seed=0) -> Weekly:
    rng = np.random.default_rng(seed)
    rate = rng.uniform(5, 80, size=products)
    return Weekly(
        qty=rng.poisson(rate[:, None], size=(products, weeks)).astype(float),
        weeks=pd.date_range("2022-01-03", periods=weeks, freq="7D"),
        skus=[f"SKU{i}" for i in range(products)],
        price=np.full(products, 2.0),
        description=[""] * products,
    )


@pytest.mark.parametrize(
    ("csv", "message"),
    [
        (b"date,sku\n2024-01-01,a\n", "Missing column"),
        (b"date,sku,quantity\n", "no data rows"),
        (b"date,sku,quantity\n01/02/2024,a,1\n", "day/month or month/day"),
        (b"date,sku,quantity\n13-13-2024,a,1\n", "not a real date"),
        (b"date,sku,quantity\n2024-01-01,a,lots\n", "invalid number"),
        (b"date,sku,quantity\n2024-01-01,a,inf\n", "invalid number"),
        (b"date,sku,quantity\n2024-01-01,,1\n", "needs a 'sku'"),
        (b"date,sku,quantity\n1900-01-01,a,1\n2024-01-01,a,1\n", "span"),
        (b"date,sku,quantity,qty\n2024-01-01,a,1,1\n", "same thing"),
        (b"\x00\x01garbage", "as a CSV"),
        (b"", "file is empty"),
        (b"PK\x03\x04rest", "Excel file"),
        (b"date,sku,quantity\n2024-01-13,a,1,234\n", "more values than the header"),
        (b"date,sku,quantity\n13/01/2024,a,1\n01/13/2024,a,1\n", "day/month or month/day"),
        (b"date,sku,quantity\n2024-01-01,a,1\nTotal,,1\n", "row 3"),
        (b"date,sku,quantity\n2024-02-30,a,1\n", "Could not read the date"),
        (b'date,sku,quantity\n2024-01-01,a,"1,23,x"\n', "invalid number on row 2"),
        (b"x" * (MAX_UPLOAD_BYTES + 1), "larger than"),
        (b"," * 200_000 + b"\n1\n", "columns"),
        (b"date,sku,quantity\n2024-01-01,a,1" + b"," * 200_000 + b"\n", "columns"),
    ],
)
def test_bad_uploads_are_rejected(csv, message):
    with pytest.raises(UploadError, match=message):
        load_sales_csv(csv)


def test_stock_file_validation():
    with pytest.raises(UploadError, match="between 1 and 49"):
        load_stock_csv(b"sku,on_hand,lead_time_days\na,1,400\n")


def test_weekly_aggregation_fills_gaps_and_drops_partial_week():
    sales = load_sales_csv(
        b"date,sku,quantity\n2024-01-01,a,2\n2024-01-07,a,3\n2024-01-19,a,4\n2024-01-22,a,9\n"
    )
    weekly = to_weekly(sales)
    assert weekly.qty.tolist() == [[5, 0, 4]]  # the week starting 22 Jan is only a Monday


def test_weekly_round_trip(tmp_path):
    original = synthetic(products=3, weeks=10)
    save_weekly(original, tmp_path / "w.csv.gz")
    loaded = load_weekly(tmp_path / "w.csv.gz")
    order = [loaded.skus.index(s) for s in original.skus]
    assert np.array_equal(loaded.qty[order], original.qty)


def test_uci_cleaning_removes_fees_and_reversed_sales():
    lines = pd.DataFrame(
        {
            "Invoice": ["1", "C2", "3", "4"],
            "StockCode": ["10001", "10001", "10002", "POST"],
            "Quantity": [5000, -5000, 3, 1],
            "Price": [1.0, 1.0, 2.0, 18.0],
            "Customer ID": [7, 7, 8, 8],
            "InvoiceDate": ["2011-01-01"] * 4,
            "Description": ["x"] * 4,
        }
    )
    assert clean_uci(lines)["sku"].tolist() == ["10002"]


def test_features_never_see_the_future():
    data = synthetic()
    woy = registry.week_of_year(data)
    changed = data.qty.copy()
    changed[:, 56:] = 10_000
    before = model.features(data.qty, woy, 55, 4)[1]
    after = model.features(changed, woy, 55, 4)[1]
    assert np.array_equal(before, after, equal_nan=True)


def test_exponential_smoothing_and_median_baselines():
    # starts at the first sale, so leading zeros do not drag the level down
    assert model.smoothed_level(np.array([[0.0, 0.0, 8.0, 4.0]])) == pytest.approx([7.0])
    qty = np.array([[5.0] * 7 + [100.0]])
    points = model.features(qty, np.arange(8), 7, 2)[3]
    assert points["median8"] == pytest.approx([10.0])
    assert set(points) == set(model.BASELINES)


def test_forecast_quantiles_are_ordered_and_cumulative():
    data = synthetic()
    woy = registry.week_of_year(data)
    boosters, _ = model.train(data.qty, woy, 59, rounds=30)
    rows, quantiles = model.forecast(boosters, data.qty, woy)
    assert quantiles.shape == (len(rows), 8, 3)
    assert (np.diff(quantiles, axis=2) >= 0).all()
    assert (np.diff(quantiles, axis=1) >= 0).all()


def test_interval_calibration():
    # actuals sit one unit of level below P10 and two above P90, so the offsets are -1 and +2
    y = np.array([1.0, 12.0] * 50)
    q = np.tile([2.0, 5.0, 10.0], (100, 1))
    offsets = model.interval_offsets([(y, np.ones(100), np.ones(100), q)])
    assert offsets[0] == pytest.approx([-1.0, 2.0])
    assert offsets[1] == [0.0, 0.0] and model.interval_offsets([]) == [[0.0, 0.0]] * 8


def test_calibration_never_sees_the_future():
    data = synthetic()
    woy = registry.week_of_year(data)
    changed = data.qty.copy()
    changed[:, 50:] = 10_000
    assert model.calibrate(data.qty, woy, 49, rounds=5) == model.calibrate(
        changed, woy, 49, rounds=5
    )


def test_score_known_values():
    result = model.score(np.array([10.0]), np.array([[8.0, 10.0, 15.0]]), np.array([7.0]))
    assert result["wape"] == pytest.approx(0.3)
    assert result["pinball_by_quantile"]["p10"] == pytest.approx(0.02)
    assert result["coverage_10_90"] == 1.0


def test_stockout_timing_and_plan():
    cumulative = np.array([10.0, 20.0, 30.0])
    assert inventory.weeks_until_empty(cumulative, 15) == pytest.approx(1.5)
    assert inventory.weeks_until_empty(cumulative, 0) == 0
    assert inventory.weeks_until_empty(cumulative, 31) is None
    quantiles = np.outer(np.arange(1, 9), [8.0, 10.0, 12.0])
    urgent = inventory.plan(quantiles, on_hand=5, lead_days=14, price=2)
    assert urgent["status"] == "urgent"
    assert urgent["order_qty"] == 31  # P90 of 3 weeks (36) minus 5
    assert urgent["revenue_at_risk"] == pytest.approx(50.0)
    assert inventory.plan(quantiles, on_hand=33, lead_days=14, price=2)["status"] == "reorder"
    assert inventory.plan(quantiles, on_hand=500, lead_days=14, price=2)["order_qty"] == 0


def test_registry_promotes_only_a_better_model(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "SEED_MODEL", tmp_path / "no-seed")
    models = registry.Registry(tmp_path / "home")
    data = synthetic(weeks=70)
    weak = models.retrain(data, rounds=40)
    assert weak["promoted"], weak["reason"]
    same = models.retrain(data, rounds=40)
    assert not same["promoted"], same["reason"]
    assert models.champion_version() == weak["version"]
    worse = models.retrain(data, rounds=1)
    assert not worse["promoted"], worse["reason"]
    assert len(models.history()) == 3


def test_drift_check_flags_a_demand_shift(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "SEED_MODEL", tmp_path / "no-seed")
    models = registry.Registry(tmp_path / "home")
    data = synthetic(weeks=70)
    models.retrain(data, rounds=40)
    assert models.check_drift(data)["psi"] < 0.2
    data.qty[:, -8:] *= 6
    result = models.check_drift(data)
    assert result["drift"] and result["psi"] > 0.2
    assert models.last_drift() == result


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("SHELFSIGNAL_ADMIN_TOKEN", raising=False)
    with TestClient(create_app(tmp_path)) as test_client:
        yield test_client


def test_dashboard_and_demo(client):
    assert "ShelfSignal" in client.get("/").text
    assert client.get("/api/health").json()["model"]
    demo = client.get("/api/demo").json()
    assert demo["items"] and demo["assumed_stock_count"] == demo["products"]
    assert client.get("/api/model").json()["champion"]["holdout"]["model"]["wape"] > 0
    assert client.get("/api/demo?lead_days=500").status_code == 422


def test_upload_with_stock(client):
    response = client.post(
        "/api/forecast",
        files={"sales": ("s.csv", EXAMPLE), "stock": ("k.csv", b"sku,on_hand\nMUG-01,0\n")},
        data={"lead_days": "7"},
    )
    assert response.status_code == 200, response.text
    items = {i["sku"]: i for i in response.json()["items"]}
    assert items["MUG-01"]["status"] == "urgent" and not items["MUG-01"]["stock_assumed"]
    assert items["LAMP-05"]["stock_assumed"]


def test_upload_errors(client):
    bad = client.post("/api/forecast", files={"sales": ("s.csv", b"nope\n1\n")})
    assert bad.status_code == 422 and "Missing column" in bad.json()["detail"]
    huge = client.post("/api/forecast", files={"sales": ("s.csv", b"x" * MAX_BODY)})
    assert huge.status_code == 413
    chunked = client.post("/api/forecast", content=iter([b"x"]))
    assert chunked.status_code == 411


def test_admin_endpoints_require_token(client, monkeypatch):
    assert client.post("/api/retrain").status_code == 403
    assert client.post("/api/drift").status_code == 403
    monkeypatch.setenv("SHELFSIGNAL_ADMIN_TOKEN", "test-token")
    assert client.post("/api/retrain").status_code == 401
    wrong = client.post("/api/retrain", headers={"Authorization": "Bearer nope"})
    assert wrong.status_code == 401
    assert client.post("/api/drift").status_code == 401
    assert client.post("/api/drift", headers={"Authorization": "Bearer test-token"}).is_success


def test_items_carry_history_and_cumulative_forecast(client):
    item = client.get("/api/demo").json()["items"][0]
    assert len(item["history"]) == 26 and len(item["forecast"]) == 8
    assert item["forecast"][item["window_weeks"] - 1][1] == item["demand_p50"]


def test_published_results_match_the_backtest():
    root = Path(__file__).parents[1]
    report = json.loads((root / "docs" / "backtest.json").read_text())
    readme = (root / "README.md").read_text(encoding="utf-8")
    page = (PACKAGE / "static" / "index.html").read_text(encoding="utf-8")
    overall = report["overall"]
    best = min((s["pinball"] for n, s in overall.items() if not n.startswith("model")))
    # the headline figure is measured against the strongest simple method
    headline = f"{1 - overall['model']['pinball'] / best:.0%}"
    assert headline in readme and f'id="t-big">{headline}<' in page
    for method in ("model", *model.BASELINES):
        s = overall[method]
        for text in (
            f"{s['pinball']:.3f}",
            f"{s['wape']:.1%}",
            f"{s['coverage_10_90']:.1%}",
        ):
            assert text in readme and text in page, (method, text)


def shopify_export(weeks=12, encoding="utf-8") -> bytes:
    """A made-up order export: second line items leave the order-level fields blank."""
    head = (
        "Name,Email,Financial Status,Paid at,Currency,Created at,Lineitem quantity,"
        "Lineitem name,Lineitem price,Lineitem sku,Cancelled at"
    )
    rows = [head]
    for week in range(weeks):
        day = (pd.Timestamp("2024-01-05") + pd.Timedelta(weeks=week)).strftime("%Y-%m-%d")
        stamp = f"{day} 23:30:00 -0500"
        rows += [
            f"#{week}a,x@example.com,paid,{stamp},GBP,{stamp},3,Mug,6.50,MUG,",
            f"#{week}a,x@example.com,,,,,2,Café candle – large,11.00,,",
            f"#{week}b,x@example.com,refunded,{stamp},GBP,{stamp},500,Mug,6.50,MUG,",
            f"#{week}c,x@example.com,paid,{stamp},GBP,{stamp},900,Mug,6.50,MUG,{stamp}",
            f"#{week}c,x@example.com,,,,,900,Mug,6.50,MUG,",
        ]
    return "\n".join(rows).encode(encoding)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_shopify_order_export(encoding):
    sales = load_sales_csv(shopify_export(encoding=encoding))
    weekly = to_weekly(sales)
    assert weekly.skus == ["Café candle – large", "MUG"]  # no SKU: the name stands in
    assert weekly.qty.sum(axis=1).tolist() == [24, 36]  # refunded and cancelled orders left out
    assert str(sales["date"].iloc[0])[:10] == "2024-01-05"  # not shifted to UTC
    assert weekly.price.tolist() == [11.0, 6.5] and weekly.currency == "£"
    assert weekly.description == ["", "Mug"]
    assert "36 rows from cancelled or refunded orders" in weekly.notes[0]


@pytest.mark.parametrize(
    ("dates", "expected"),
    [
        (["31/01/2024", "01/02/2024"], ["2024-01-31", "2024-02-01"]),
        (["01/31/2024 14:05", "02/01/2024 9:00 PM"], ["2024-01-31", "2024-02-01"]),
        (["31.01.24", "01.02.24"], ["2024-01-31", "2024-02-01"]),
        (["31 Jan 2024", "1 Feb 2024"], ["2024-01-31", "2024-02-01"]),
        (['"Jan 31, 2024"', '"Feb 1, 2024"'], ["2024-01-31", "2024-02-01"]),
        (["2024-01-31T23:00:00Z", "2024-02-01"], ["2024-01-31", "2024-02-01"]),
    ],
)
def test_date_formats(dates, expected):
    csv = "date,sku,quantity\n" + "".join(f"{d},a,1\n" for d in dates)
    assert load_sales_csv(csv.encode())["date"].dt.strftime("%Y-%m-%d").tolist() == expected


@pytest.mark.parametrize(
    ("price", "value", "currency"),
    [
        ('"£1,234.50"', 1234.5, "£"),
        ("$5", 5.0, "$"),
        ('"1.234,50 €"', 1234.5, "€"),
        ('"4,5"', 4.5, ""),
        ('"₹1,23,456"', 123456.0, "₹"),
        ("USD 7.25", 7.25, ""),
        ("", 0.0, ""),
    ],
)
def test_price_formats(price, value, currency):
    sales = load_sales_csv(f"date,sku,quantity,price\n2024-01-05,a,1,{price}\n".encode())
    assert sales["price"].iloc[0] == value and sales.attrs["currency"] == currency


def test_semicolon_file_with_decimal_commas_and_other_headers():
    sales = load_sales_csv(
        b"Order Date;Product Code;Units Sold;Unit Price\n13/01/2024;a;1.000;2,50\n"
    )
    assert sales[["quantity", "price"]].values.tolist() == [[1000, 2.5]]


def test_a_name_column_is_not_an_order_number_outside_shopify():
    with pytest.raises(UploadError, match="Row 3 has no date"):
        load_sales_csv(b"date,name,qty\n2024-01-05,Mug,1\n,Mug,1\n")


def test_returns_missing_prices_and_mixed_currencies_are_reported():
    returned = load_sales_csv(b"date,sku,qty\n2024-01-05,a,5\n2024-01-06,a,-2\n")
    assert "returns" in returned.attrs["notes"][0] and not returned.attrs["priced"]
    mixed = load_sales_csv("date,sku,qty,price\n2024-01-05,a,1,£2\n2024-01-05,b,1,$2\n".encode())
    assert not mixed.attrs["priced"] and "mixes currencies" in mixed.attrs["notes"][0]


def test_stock_export_with_locations_blanks_and_oversold_items():
    stock = load_stock_csv(
        b"Handle,Title,SKU,Location,Available,On hand\n"
        b"m,Mug,MUG,Shop,1,4\nm,Mug,MUG,Store room,1,6\n"
        b"c,Candle,'-C,Shop,-3,-3\nt,Tote,TOTE,Shop,,not stocked\n"
    )
    assert stock["on_hand"].to_dict() == {"MUG": 10.0, "-C": 0.0}
    assert len(stock.attrs["notes"]) == 2


def test_largest_accepted_file_stays_within_the_row_limit():
    row = "2024-01-05,sku1,1,2.00," + "x" * 60 + "\n"
    csv = ("date,sku,quantity,price,notes\n" + row * 200_000).encode()
    assert len(load_sales_csv(csv)) == 200_000
    with pytest.raises(UploadError, match="More than 200,000 rows"):
        load_sales_csv(csv + row.encode())


def test_upload_reports_notes_currency_and_unmatched_stock(client):
    response = client.post(
        "/api/forecast",
        files={
            "sales": ("orders.csv", shopify_export()),
            "stock": ("k.csv", b"sku,on_hand,lead_time_days\nMUG,0,\nNOPE,1,7\n"),
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["currency"] == "£" and body["priced"]
    assert any("1 of 2 products in the stock file match no SKU" in n for n in body["notes"])
    assert next(i for i in body["items"] if i["sku"] == "MUG")["lead_time_days"] == 14
    short = client.post("/api/forecast", files={"sales": ("s.csv", shopify_export(weeks=3))})
    assert short.status_code == 422 and "3 week(s)" in short.json()["detail"]


def test_security_headers_on_every_response(client):
    for response in (client.get("/"), client.get("/static/app.js"), client.post("/api/retrain")):
        assert "default-src 'self'" in response.headers["content-security-policy"]
        assert response.headers["x-frame-options"] == "DENY"
    assert client.get("/api/demo").headers["cache-control"] == "no-store"
    assert client.get("/docs").status_code == 404


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_download_cells_cannot_run_as_formulas():
    script = (PACKAGE / "static" / "app.js").read_text(encoding="utf-8")
    source = re.search(r"^function csvCell.*?^}", script, re.S | re.M).group()
    values = ["=1+1", "+1", "-1", "@a", "\t=1", "plain", 'a,"b"', -5, "=a,b", "a;=1"]
    out = subprocess.run(
        ["node", "-e", f"{source}\nconsole.log(JSON.stringify({json.dumps(values)}.map(csvCell)))"],
        capture_output=True,
        check=True,
    )
    assert json.loads(out.stdout) == [
        "'=1+1", "'+1", "'-1", "'@a", '"\'\t=1"', "plain", '"a,""b"""', "-5", '"\'=a,b"', '"a;=1"',
    ]  # fmt: skip


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_stock_sheet_reads_back_without_made_up_levels():
    script = (PACKAGE / "static" / "app.js").read_text(encoding="utf-8")
    source = "".join(
        re.search(rf"^function {name}\(.*?^}}", script, re.S | re.M).group()
        for name in ("csvCell", "stockSheet")
    )
    items = [
        {"sku": "=A", "description": "Mug, blue", "stock_assumed": True, "on_hand": 9},
        {"sku": "B", "description": "", "stock_assumed": False, "on_hand": 4, "lead_time_days": 7},
    ]
    out = subprocess.run(
        ["node", "-e", f"{source}\nprocess.stdout.write(stockSheet({json.dumps(items)}))"],
        capture_output=True,
        check=True,
    )
    stock = load_stock_csv(out.stdout)
    assert stock.to_dict("index") == {"B": {"on_hand": 4, "lead_time_days": 7}}
    filled = load_stock_csv(out.stdout.replace(b'"Mug, blue",,', b'"Mug, blue",30,'))
    assert filled.at["=A", "on_hand"] == 30


def test_static_demo_is_recorded_from_the_app(tmp_path, client):
    script = Path(__file__).parents[1] / "scripts" / "build_demo.py"
    subprocess.run([sys.executable, str(script), str(tmp_path / "site")], check=True)
    site = tmp_path / "site"
    real = client.get("/api/demo").json()
    recorded = json.loads((site / "data" / "demo.json").read_text(encoding="utf-8"))
    for item in recorded["items"]:
        path = site / "data" / "history" / f"{item.pop('id')}.json"
        item["history"] = json.loads(path.read_text(encoding="utf-8"))
    assert recorded == real
    page = (site / "index.html").read_text(encoding="utf-8")
    assert "Content-Security-Policy" in page and "CC BY 4.0" in page and "data-static" in page
    assert " disabled name=" not in page and "never <strong>" not in page
    assert "never uploaded" in re.sub("<[^>]+>", "", page)
    # the copied modules are enough to run an upload on their own, as they must in the browser
    code = (
        "import sys, pathlib; sys.path.insert(0, 'py'); from shelfsignal import browser\n"
        "assert browser.__file__.startswith(str(pathlib.Path('py').resolve()))\n"
        "assert 'items' in browser.forecast('model', "
        "pathlib.Path('static/example-sales.csv').read_bytes(), None, 14)"
    )
    subprocess.run([sys.executable, "-c", code], cwd=site, check=True)
    worker = (site / "static" / "worker.js").read_text(encoding="utf-8")
    pyodide = re.search(r'const PYODIDE = "(.*?)"', worker).group(1)
    assert pyodide in page
    # the one package Pyodide does not verify by itself is fetched with its hash
    assert "integrity: LIGHTGBM_HASH" in worker
    for module in (site / "py" / "shelfsignal").glob("*.py"):
        assert f'"{module.stem}"' in worker, module.name
    assert not re.search(r'(href|src)="/', page)  # it is served under /shelfsignal/


def test_browser_upload_gives_the_server_reply(client):
    stock = b"SKU,Available\nMUG-01,0\n"
    server = client.post(
        "/api/forecast", files={"sales": ("s.csv", EXAMPLE), "stock": ("k.csv", stock)}
    ).json()
    local = json.loads(browser.forecast(str(PACKAGE / "assets" / "model"), EXAMPLE, stock, 14))
    assert local == server
    assert local["columns"] == {f: f for f in ("date", "sku", "quantity", "price", "description")}
    assert local["stock_columns"] == {"sku": "SKU", "on_hand": "Available"}
    refused = json.loads(browser.forecast(str(PACKAGE / "assets" / "model"), b"", None, 14))
    assert refused == {"detail": "The file is empty."}


def test_na_is_a_product_but_not_a_number_and_future_dates_are_refused():
    sales = load_sales_csv(b"date,sku,qty,price\n2024-01-05,NA,1,N/A\n2024-01-06,None,2,3\n")
    assert sales["sku"].tolist() == ["NA", "None"] and sales["price"].tolist() == [0, 3]
    with pytest.raises(UploadError, match="Row 3 is dated 2090-01-05, in the future"):
        load_sales_csv(b"date,sku,qty\n2024-01-05,a,1\n2090-01-05,a,1\n")


def table(header: str, *rows: tuple, sep: str = "\t") -> bytes:
    return "\n".join([header.replace(",", sep), *(sep.join(map(str, r)) for r in rows)]).encode()


def test_amazon_all_orders_report():
    # header names from Amazon's "All Orders report" help page; rows are made up
    head = (
        "amazon-order-id,merchant-order-id,purchase-date,last-updated-date,order-status,"
        "product-name,sku,asin,item-status,quantity,currency,item-price"
    )
    day = "2024-01-05T18:53:56+00:00"
    sales = load_sales_csv(
        table(
            head,
            ("1", "", day, day, "Shipped", '"Big" mug', "MUG", "B0", "Shipped", 3, "USD", "15.00"),
            ("2", "", day, day, "Pending", '12" ruler', "RULE", "B1", "Unshipped", 2, "", ""),
            ("3", "", day, day, "Cancelled", "Mug", "MUG", "B0", "Cancelled", 0, "USD", ""),
            ("4", "", day, day, "Shipped", "Mug", "MUG", "B0", "Cancelled", 9, "USD", "45"),
        )
    )
    assert sales["sku"].tolist() == ["MUG", "RULE"] and sales["quantity"].tolist() == [3, 2]
    assert sales["price"].iloc[0] == 5 and np.isnan(sales["price"].iloc[1])  # per unit, not 15
    assert sales["description"].tolist() == ['"Big" mug', '12" ruler']
    assert sales.attrs["currency"] == "$"
    assert "2 rows from cancelled" in sales.attrs["notes"][0]


@pytest.mark.parametrize(
    "head",
    [
        "order-id,order-item-id,purchase-date,sku,product-name,quantity-purchased,quantity-shipped,"
        "item-price",
        "amazon-order-id,shipment-id,purchase-date,sku,product-name,carrier,quantity-shipped,"
        "item-price",
    ],
)
def test_amazon_order_and_shipment_reports(head):
    sales = load_sales_csv(table(head, ("1", "x", "2024-01-05", "MUG", "Mug", 2, 2, "10")))
    assert sales[["quantity", "price"]].values.tolist() == [[2, 5]]


def test_advanced_order_export_for_woocommerce():
    # default column labels of the plugin "Advanced Order Export For WooCommerce"
    head = (
        "Order Number,Order Status,Order Date,SKU,Item #,Item Name,Quantity (- Refund),Quantity,"
        "Item Cost"
    )
    when = "2024-01-05 10:00"
    sales = load_sales_csv(
        table(
            head,
            (1, "Completed", when, "MUG", 1, "Mug", 2, 3, "6.50"),
            (2, "Failed", when, "MUG", 1, "Mug", 5, 5, "6.50"),
            (3, "Pending payment", when, "MUG", 1, "Mug", 5, 5, "6.50"),
            sep=",",
        )
    )
    assert sales[["sku", "quantity", "price"]].values.tolist() == [["MUG", 2, 6.5]]


def test_woocommerce_orders_report_is_explained():
    head = "Date,Order #,Status,Customer,Customer type,Product(s),Items sold,Coupon(s),Net Sales"
    with pytest.raises(UploadError, match="one row per order"):
        load_sales_csv((head + "\n2024-01-05,1,completed,x,new,2x Mug,2,,10\n").encode())


@pytest.mark.parametrize(
    ("csv", "expected"),
    [
        # WooCommerce product export: "In stock?" is a flag beside the real "Stock"
        (
            b"ID,Type,SKU,Name,In stock?,Stock\n1,simple,MUG,Mug,1,7\n2,variation,V,V,1,parent\n",
            {"MUG": 7},
        ),
        # WooCommerce Analytics stock report
        (b"Product / Variation,SKU,Status,Stock\nMug,MUG,In stock,7\n", {"MUG": 7}),
        # Amazon Active Listings report (tab-delimited)
        (b"item-name\tlisting-id\tseller-sku\tprice\tquantity\nMug\t9\tMUG\t5\t7\n", {"MUG": 7}),
        # Amazon FBA Manage Inventory: fulfilled-by-Amazon plus merchant-fulfilled stock
        (
            b"sku\tproduct-name\tmfn-fulfillable-quantity\tafn-fulfillable-quantity\n"
            b"MUG\tMug\t\t7\nTEE\tTee\t4\t\nOLD\tOld\t\t\n",
            {"MUG": 7, "TEE": 4},
        ),
    ],
)
def test_woocommerce_and_amazon_stock_files(csv, expected):
    assert load_stock_csv(csv)["on_hand"].to_dict() == expected
