"""Command line: prepare data, backtest, train, retrain, drift check, serve."""

import argparse
import json
import logging
import os
from pathlib import Path

from .data import clean_uci, load_weekly, save_weekly, to_weekly
from .registry import SEED_MODEL, Registry, week_of_year

FULL = Path("data/raw/weekly_full.csv.gz")
DEMO = Path(__file__).parent / "assets" / "demo_weekly.csv.gz"
DEMO_PRODUCTS = 300


def prepare(xlsx: Path) -> None:
    """Raw UCI workbook -> weekly demand for all products and the small committed demo sample."""
    import pandas as pd  # openpyxl (dev dependency) reads the workbook

    sheets = pd.read_excel(xlsx, sheet_name=None, dtype={"StockCode": str, "Invoice": str})
    # the two yearly sheets overlap by a few days: drop lines repeated across sheets
    frames = list(sheets.values())
    lines = frames[0]
    for frame in frames[1:]:
        lines = pd.concat([lines[lines["InvoiceDate"] < frame["InvoiceDate"].min()], frame])
    weekly = to_weekly(clean_uci(lines))
    FULL.parent.mkdir(parents=True, exist_ok=True)
    save_weekly(weekly, FULL)
    top = weekly.qty[:, -26:].sum(axis=1).argsort()[::-1][:DEMO_PRODUCTS]
    top.sort()
    DEMO.parent.mkdir(parents=True, exist_ok=True)
    weekly.qty, weekly.price = weekly.qty[top], weekly.price[top]
    weekly.skus = [weekly.skus[i] for i in top]
    weekly.description = [weekly.description[i] for i in top]
    save_weekly(weekly, DEMO)
    print(f"{len(lines):,} raw lines, {len(weekly.weeks)} weeks -> {FULL}, {DEMO}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="shelfsignal", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare").add_argument("xlsx", type=Path)
    for name in ("backtest", "train", "retrain", "drift"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--data", type=Path, default=FULL if FULL.exists() else DEMO)
    sub.choices["backtest"].add_argument("--out", type=Path, default=Path("docs/backtest.json"))
    serve = sub.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    if args.command == "serve":
        import uvicorn

        uvicorn.run("shelfsignal.app:create_app", factory=True, host=args.host, port=args.port)
        return
    if args.command == "prepare":
        prepare(args.xlsx)
        return

    weekly = load_weekly(args.data)
    print(f"{args.data}: {len(weekly.skus):,} products, {len(weekly.weeks)} weeks")
    registry_home = Path(os.getenv("SHELFSIGNAL_HOME", "var"))
    if args.command == "backtest":
        from .model import backtest

        report = backtest(weekly.qty, week_of_year(weekly))
        for fold in report["folds"]:
            fold["origin_week"] = str(weekly.weeks[fold.pop("origin_index")].date())
        report["data"] = {"products": len(weekly.skus), "weeks": len(weekly.weeks)}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report["overall"], indent=2))
    elif args.command == "train":
        # rebuild the shipped model from scratch: train, gate against the baseline, then package
        import shutil
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            previous = SEED_MODEL.with_suffix(".previous")
            if SEED_MODEL.exists():
                SEED_MODEL.rename(previous)
            try:
                registry = Registry(Path(tmp))
                result = registry.retrain(weekly)
                if not result["promoted"]:
                    raise SystemExit(f"Not shipped: {result['reason']}")
                shutil.copytree(Path(tmp) / result["version"], SEED_MODEL)
            finally:
                if SEED_MODEL.exists():
                    shutil.rmtree(previous, ignore_errors=True)
                elif previous.exists():
                    previous.rename(SEED_MODEL)
        print(result)
    elif args.command == "retrain":
        print(Registry(registry_home).retrain(weekly))
    else:
        print(json.dumps(Registry(registry_home).check_drift(weekly), indent=2))
