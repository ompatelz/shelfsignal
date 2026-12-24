"""Sales data: CSV validation, UCI Online Retail II preparation, weekly aggregation."""

import csv
import io
from dataclasses import dataclass

import numpy as np
import pandas as pd

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_ROWS = 200_000
MAX_COLUMNS = 100
MAX_PRODUCTS = 2_000
MAX_SPAN_DAYS = 5 * 366

# accepted header -> canonical name (includes the Online Retail II headers)
ALIASES = {
    "date": "date", "invoicedate": "date",
    "sku": "sku", "stockcode": "sku", "product": "sku",
    "quantity": "quantity", "qty": "quantity",
    "price": "price", "unit_price": "price", "unitprice": "price",
    "description": "description", "name": "description",
}  # fmt: skip


class UploadError(ValueError):
    """A problem with user-supplied data; the message is safe to show."""


@dataclass
class Weekly:
    """Weekly demand: qty[product, week]; weeks are the Monday of each week."""

    qty: np.ndarray
    weeks: pd.DatetimeIndex
    skus: list[str]
    price: np.ndarray
    description: list[str]


def _read_csv(raw: bytes, required: set[str]) -> pd.DataFrame:
    if len(raw) > MAX_UPLOAD_BYTES:
        raise UploadError(f"File is larger than {MAX_UPLOAD_BYTES // 1024 // 1024} MB.")
    try:
        # pandas needs about 1 KB per column, so a very wide row must be refused before parsing
        text = io.TextIOWrapper(io.BytesIO(raw), "utf-8-sig", errors="replace", newline="")
        if any(len(record) > MAX_COLUMNS for record in csv.reader(text)):
            raise UploadError(f"More than {MAX_COLUMNS} columns.")
        df = pd.read_csv(
            io.BytesIO(raw), dtype=str, nrows=MAX_ROWS + 1, encoding="utf-8-sig", index_col=False
        )
    except UploadError:
        raise
    except (ValueError, csv.Error) as exc:  # pandas parser and decode errors are ValueErrors
        raise UploadError("Could not read this as a UTF-8 CSV file.") from exc
    if len(df) > MAX_ROWS:
        raise UploadError(f"More than {MAX_ROWS:,} rows.")
    df = df.rename(columns=lambda c: ALIASES.get(str(c).strip().lower().replace(" ", ""), c))
    if df.columns.duplicated().any():
        raise UploadError("Two columns mean the same thing (for example 'qty' and 'quantity').")
    missing = required - set(df.columns)
    if missing:
        raise UploadError(f"Missing column(s): {', '.join(sorted(missing))}.")
    if df.empty:
        raise UploadError("The file has no data rows.")
    return df


def _numbers(column: pd.Series, name: str) -> pd.Series:
    values = pd.to_numeric(column, errors="coerce")
    bad = ~np.isfinite(values) | (values.abs() > 1e9)
    if bad.any():
        raise UploadError(
            f"Column '{name}' has a missing or invalid number on row {bad.argmax() + 2}."
        )
    return values


def _skus(column: pd.Series) -> pd.Series:
    skus = column.fillna("").str.strip()
    if (skus == "").any() or (skus.str.len() > 64).any():
        raise UploadError("Every row needs a 'sku' of at most 64 characters.")
    return skus


def load_sales_csv(raw: bytes) -> pd.DataFrame:
    """Validate an uploaded sales file into date, sku, quantity, price, description."""
    df = _read_csv(raw, {"date", "sku", "quantity"})
    try:
        dates = pd.to_datetime(df["date"], format="ISO8601", utc=True).dt.tz_localize(None)
    except (ValueError, OverflowError) as exc:
        raise UploadError("Dates must look like 2024-03-31 (ISO 8601).") from exc
    if dates.isna().any():
        raise UploadError("Some rows have no date.")
    if (dates.max() - dates.min()).days > MAX_SPAN_DAYS or dates.min().year < 1990:
        raise UploadError("Dates must be after 1990 and span at most 5 years.")
    price = _numbers(df["price"].fillna("0"), "price").clip(lower=0) if "price" in df else 0.0
    description = df["description"].fillna("").str.slice(0, 120) if "description" in df else ""
    out = pd.DataFrame(
        {
            "date": dates,
            "sku": _skus(df["sku"]),
            "quantity": _numbers(df["quantity"], "quantity"),
            "price": price,
            "description": description,
        }
    )
    if out["sku"].nunique() > MAX_PRODUCTS:
        raise UploadError(f"More than {MAX_PRODUCTS:,} distinct products.")
    return out


def load_stock_csv(raw: bytes) -> pd.DataFrame:
    """Validate an optional stock file: sku, on_hand, and optionally lead_time_days."""
    df = _read_csv(raw, {"sku", "on_hand"})
    out = pd.DataFrame({"sku": _skus(df["sku"]), "on_hand": _numbers(df["on_hand"], "on_hand")})
    if (out["on_hand"] < 0).any():
        raise UploadError("'on_hand' cannot be negative.")
    if "lead_time_days" in df:
        days = _numbers(df["lead_time_days"], "lead_time_days")
        if ((days < 1) | (days > 49)).any():
            raise UploadError("'lead_time_days' must be between 1 and 49.")
        out["lead_time_days"] = days
    return out.drop_duplicates("sku", keep="last").set_index("sku")


def to_weekly(sales: pd.DataFrame) -> Weekly:
    """Aggregate sale lines to Monday-start weeks. A trailing Mon-Thu stub week is dropped."""
    sales = sales[sales["quantity"] > 0]
    if sales.empty:
        raise UploadError("No rows with a positive quantity.")
    day = sales["date"].dt.normalize()
    week = day - pd.to_timedelta(day.dt.day_of_week, unit="D")
    end = week.max()
    if day.max().weekday() < 4:
        keep = week < end
        sales, week, end = sales[keep], week[keep], end - pd.Timedelta(weeks=1)
    if sales.empty:
        raise UploadError("Need at least one full week of sales.")
    weeks = pd.date_range(week.min(), end, freq="7D")
    table = (
        sales.assign(week=week)
        .pivot_table(index="sku", columns="week", values="quantity", aggfunc="sum", fill_value=0)
        .reindex(columns=weeks, fill_value=0)
    )
    info = sales.sort_values("date").groupby("sku")
    recent_price = info["price"].apply(lambda s: float(s.tail(50).median()))
    description = info["description"].last()
    return Weekly(
        qty=table.to_numpy(dtype=float),
        weeks=weeks,
        skus=[str(s) for s in table.index],
        price=recent_price.reindex(table.index).to_numpy(dtype=float),
        description=[str(d) for d in description.reindex(table.index)],
    )


def clean_uci(lines: pd.DataFrame) -> pd.DataFrame:
    """Keep real product sales from raw Online Retail II lines.

    Drops non-product codes (postage, fees, adjustments), cancellations, and the sale lines that
    a cancellation reverses exactly (same customer, product and quantity).
    """
    df = lines.rename(columns={"Customer ID": "customer"}).copy()
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df = df[df["StockCode"].str.match(r"^\d{5}")]
    cancelled = df["Invoice"].astype(str).str.startswith("C")
    key = ["customer", "StockCode", "Quantity"]
    reversed_ = df.loc[cancelled, key].assign(Quantity=lambda c: -c["Quantity"]).dropna()
    reversed_ = reversed_.drop_duplicates().assign(_reversed=True)
    df = df[~cancelled & (df["Quantity"] > 0) & (df["Price"] > 0)]
    df = df.merge(reversed_, on=key, how="left")
    df = df[df["_reversed"].isna()]
    return pd.DataFrame(
        {
            "date": pd.to_datetime(df["InvoiceDate"]),
            "sku": df["StockCode"],
            "quantity": df["Quantity"].astype(float),
            "price": df["Price"].astype(float),
            "description": df["Description"].fillna("").astype(str).str.strip(),
        }
    )


def save_weekly(weekly: Weekly, path) -> None:
    """Long format, zero weeks omitted."""
    product, week = np.nonzero(weekly.qty)
    pd.DataFrame(
        {
            "date": weekly.weeks[week].strftime("%Y-%m-%d"),
            "sku": np.array(weekly.skus)[product],
            "quantity": weekly.qty[product, week].astype(int),
            "price": np.round(weekly.price[product], 2),
            "description": np.array(weekly.description)[product],
        }
    ).to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})


def load_weekly(path) -> Weekly:
    """Read a file written by save_weekly. Its dates are Mondays, so no stub-week trimming."""
    df = pd.read_csv(path, dtype={"sku": str, "description": str}, parse_dates=["date"])
    table = df.pivot_table(index="sku", columns="date", values="quantity", aggfunc="sum")
    weeks = pd.date_range(df["date"].min(), df["date"].max(), freq="7D")
    table = table.reindex(columns=weeks).fillna(0)
    info = df.drop_duplicates("sku").set_index("sku").reindex(table.index)
    return Weekly(
        qty=table.to_numpy(dtype=float),
        weeks=weeks,
        skus=list(table.index),
        price=info["price"].to_numpy(dtype=float),
        description=list(info["description"].fillna("")),
    )
