import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from shelfsignal import inventory, model, registry
from shelfsignal.app import PACKAGE, create_app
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
        (b"date,sku,quantity\n01/02/2024,a,1\n", "ISO 8601"),
        (b"date,sku,quantity\n2024-01-01,a,lots\n", "invalid number"),
        (b"date,sku,quantity\n2024-01-01,a,inf\n", "invalid number"),
        (b"date,sku,quantity\n2024-01-01,,1\n", "needs a 'sku'"),
        (b"date,sku,quantity\n1900-01-01,a,1\n2024-01-01,a,1\n", "span"),
        (b"date,sku,quantity,qty\n2024-01-01,a,1,1\n", "same thing"),
        (b"\xff\xfe\x00garbage", "UTF-8 CSV"),
        (b"x" * (MAX_UPLOAD_BYTES + 1), "larger than"),
        (b"," * 200_000 + b"\n1\n", "columns"),
        (b"date,sku,quantity\n2024-01-01,a,1" + b"," * 200_000 + b"\n", "columns"),
    ],
)
def test_bad_uploads_are_rejected(csv, message):
    with pytest.raises(UploadError, match=message):
        load_sales_csv(csv)


def test_stock_file_validation():
    with pytest.raises(UploadError, match="negative"):
        load_stock_csv(b"sku,on_hand\na,-1\n")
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
    huge = client.post("/api/forecast", files={"sales": ("s.csv", b"x" * (11 * 1024 * 1024))})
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
    for method in ("model", "moving_avg", "naive"):
        s = report["overall"][method]
        for text in (
            f"{s['pinball']:.3f}",
            f"{s['wape']:.1%}",
            f"{s['coverage_10_90']:.1%}",
        ):
            assert text in readme and text in page, (method, text)
