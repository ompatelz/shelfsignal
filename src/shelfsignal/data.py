"""Sales data: CSV validation, UCI Online Retail II preparation, weekly aggregation."""

import csv
import io
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # a year of Shopify order lines is well over 5 MB
MAX_ROWS = 200_000
MAX_COLUMNS = 150  # a Shopify order export has about 80
MAX_PRODUCTS = 2_000
MAX_SPAN_DAYS = 5 * 366
MAX_SKU = 120  # product names stand in for missing SKUs

# Accepted headers, lower-cased with punctuation and spaces removed. Each list is in order of
# preference; two columns from the same set are ambiguous.
SKU = [
    {"sku", "stockcode", "lineitemsku", "variantsku", "itemsku", "productsku", "productcode",
     "itemcode", "sellersku"},
    {"productid", "itemid"},
]  # fmt: skip
PRODUCT_NAMES = {
    "lineitemname", "productname", "itemname", "producttitle", "product", "item", "title",
    "productvariation",
}  # fmt: skip
SALES_COLUMNS = {
    "date": [
        {"date", "invoicedate", "orderdate", "saledate", "transactiondate", "purchasedate"},
        {"createdat"},
        {"paidat"},
        {"datetime", "day"},
    ],
    "sku": SKU,
    "product": [PRODUCT_NAMES, {"description"}, {"name"}],
    "description": [{"description"}, PRODUCT_NAMES, {"name"}],
    "quantity": [
        {"quantityrefund"},  # "Quantity (- Refund)": Advanced Order Export for WooCommerce
        {"quantity", "qty", "lineitemquantity", "quantitysold", "unitssold", "units",
         "netquantity", "quantitypurchased"},
        {"quantityshipped"},  # Amazon fulfilled shipments
    ],
    "price": [
        {"price", "unitprice", "lineitemprice", "itemprice", "sellingprice", "priceperunit",
         "itemcost"}
    ],
    "order": [{"name"}],  # the order number, in Shopify exports only
    "cancelled": [{"cancelledat"}],
    "status": [{"financialstatus", "orderstatus"}],
    "item_status": [{"itemstatus"}],  # Amazon
    "currency": [{"currency", "currencycode"}],
}  # fmt: skip
STOCK_COLUMNS = {
    "sku": SKU,
    "product": [PRODUCT_NAMES, {"description"}, {"name"}],
    "on_hand": [
        {"onhand", "onhandcurrent", "stockonhand", "quantityonhand", "currentstock", "stock",
         "stocklevel", "instock"},
        {"available", "availablequantity"},
        {"quantity", "qty", "inventory", "variantinventoryqty"},
        {"afnfulfillablequantity"},  # Amazon FBA Manage Inventory
    ],
    "on_hand_mfn": [{"mfnfulfillablequantity"}],  # the same report's merchant-fulfilled pool
    "lead_time_days": [{"leadtimedays", "leadtime", "leaddays"}],
    "location": [{"location"}],
}  # fmt: skip

SYMBOLS = {"GBP": "£", "USD": "$", "EUR": "€", "INR": "₹", "JPY": "¥"}
NO_VALUE = ["na", "n/a", "null", "none", "#n/a"]  # in number and date cells
VOID = ["refunded", "voided", "cancelled", "canceled", "failed", "pending payment"]
CURRENCY_TEXT = r"[A-Z]{3}|Rs\.?|kr|zł|[$£€¥₹₩]"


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
    currency: str = ""  # prefix for money, empty when the file does not say
    priced: bool = True
    notes: tuple[str, ...] = ()  # what was skipped or changed, for the user
    columns: dict[str, str] | None = None  # field -> the file's header it was read from


def week_of_year(weekly: Weekly) -> np.ndarray:
    return weekly.weeks.isocalendar().week.to_numpy(dtype=float)


def _decode(raw: bytes) -> str:
    if len(raw) > MAX_UPLOAD_BYTES:
        raise UploadError(f"File is larger than {MAX_UPLOAD_BYTES // 1024 // 1024} MB.")
    if raw.startswith((b"PK\x03\x04", b"\xd0\xcf\x11\xe0")):
        raise UploadError("This is an Excel file or a zip. Save or export it as CSV first.")
    unreadable = "Could not read this file as a CSV. Save it as CSV UTF-8 and try again."
    utf16 = raw.startswith((b"\xff\xfe", b"\xfe\xff"))
    for encoding in ("utf-16",) if utf16 else ("utf-8-sig", "cp1252"):  # cp1252: Excel on Windows
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise UploadError(unreadable)
    if "\x00" in text:
        raise UploadError(unreadable)
    if not text.strip():
        raise UploadError("The file is empty.")
    return text.lstrip("\r\n")


def _name(header: str) -> str:
    # "Item #" is not "Item", and WooCommerce's "In stock?" is a yes/no flag, not a stock level
    return re.sub(r"[^a-z0-9]", "", header.lower().replace("#", "number").replace("?", "flag"))


def _is_amazon(names: set[str]) -> bool:
    return bool(names & {"amazonorderid", "quantitypurchased"})


def _delimiter(text: str) -> str:
    header = text[: 1 << 16].splitlines()[0]
    return max(",;\t|", key=lambda d: len(next(csv.reader([header], delimiter=d), [])))


def _read_csv(raw: bytes, columns: dict) -> tuple[pd.DataFrame, str]:
    """Read only the recognised columns, renamed. The index is the row number minus 2."""
    text = _decode(raw)
    try:
        delimiter = _delimiter(text)
        # pandas needs about 1 KB per column, so a very wide row must be refused before parsing
        lines = io.StringIO(text, newline="")
        header = next(csv.reader(lines, delimiter=delimiter))
        names = [_name(h) for h in header]
        # Amazon's tab-delimited reports do not quote: 12" or "Large" is part of the name
        unquoted = delimiter == "\t" and _is_amazon(set(names))
        quoting = csv.QUOTE_NONE if unquoted else csv.QUOTE_MINIMAL
        records = csv.reader(lines, delimiter=delimiter, quoting=quoting)
        if len(header) > MAX_COLUMNS:
            raise UploadError(f"More than {MAX_COLUMNS} columns.")
        for number, record in enumerate(records, start=2):
            if len(record) > MAX_COLUMNS:
                raise UploadError(f"More than {MAX_COLUMNS} columns.")
            if len(record) > len(header) and any(record[len(header) :]):
                raise UploadError(
                    f"Row {number} has more values than the header. "
                    "The first row must be the column names. "
                    "Put quotes around values that contain the separator."
                )

        found = {}
        for canonical, tiers in columns.items():
            for tier in tiers:
                hits = [i for i, n in enumerate(names) if n in tier]
                if len(hits) > 1:
                    both = " and ".join(f"'{header[i][:40]}'" for i in hits[:2])
                    raise UploadError(f"Columns {both} mean the same thing. Remove one.")
                if hits:
                    found[canonical] = hits[0]
                    break
        if not found:
            table = pd.DataFrame()
        else:
            used = sorted(set(found.values()))
            table = pd.read_csv(
                io.BytesIO(text.encode()),
                sep=delimiter,
                quoting=quoting,
                dtype=str,
                nrows=MAX_ROWS + 1,
                usecols=used,
                index_col=False,
                skip_blank_lines=False,
                keep_default_na=False,  # "NA" and "None" are real SKUs and product names
                na_values=[""],
            )
            table = pd.DataFrame({c: table.iloc[:, used.index(i)] for c, i in found.items()})
            for c in table.columns.difference(["sku", "product", "description"]):
                table[c] = table[c].mask(table[c].str.strip().str.lower().isin(NO_VALUE))
    except UploadError:
        raise
    except (ValueError, csv.Error) as exc:  # pandas parser errors are ValueErrors
        raise UploadError("Could not read this file as a CSV. Check the quoting.") from exc
    if len(table) > MAX_ROWS:
        raise UploadError(f"More than {MAX_ROWS:,} rows. Export a shorter period.")
    table.attrs["header"] = ", ".join(h[:40] for h in header[:20])
    table.attrs["columns"] = {c: header[i][:40] for c, i in found.items()}
    table.attrs["names"] = set(names)
    return table.dropna(how="all"), delimiter


def _require(df: pd.DataFrame, wanted: dict[str, str]) -> None:
    missing = [
        f"{name} (for example '{example}')"
        for name, example in wanted.items()
        if name not in df.columns and not (name == "sku" and "product" in df.columns)
    ]
    if missing:
        raise UploadError(
            f"Missing column(s): {', '.join(missing)}. Your file has: {df.attrs.get('header', '')}."
        )
    if df.empty:
        raise UploadError("The file has no data rows.")


def _row(bad: pd.Series) -> int:
    return int(bad.index[bad.to_numpy().argmax()]) + 2


def _numbers(column: pd.Series, name: str, semicolon: bool = False) -> pd.Series:
    """Read numbers such as 1,234.50, 1.234,50 (decimal comma), £5 or (3.00) for -3."""
    text = column.fillna("").str.strip().str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    text = text.str.replace(rf"{CURRENCY_TEXT}|[\s']", "", regex=True)
    decimal_comma = (semicolon or text.str.contains(r",\d{1,2}$").any()) and not (
        text.str.contains(r"\.\d{1,2}$").any()
    )
    mark, group = (",", r"\.") if decimal_comma else (r"\.", ",")
    grouped = text.str.contains(group)
    if grouped.any():
        pattern = rf"[+-]?\d{{1,3}}(?:{group}\d{{2,3}})+(?:{mark}\d*)?"
        text = text.where(~grouped | text.str.fullmatch(pattern), "bad")
        text = text.str.replace(group, "", regex=True)
    if decimal_comma:
        text = text.str.replace(",", ".", regex=False)
    values = pd.to_numeric(text, errors="coerce")
    bad = ~np.isfinite(values) | (values.abs() > 1e9)
    if bad.any():
        raise UploadError(f"Column '{name}' has a missing or invalid number on row {_row(bad)}.")
    return values


def _dates(column: pd.Series) -> pd.Series:
    """Calendar dates as the shop wrote them; the time of day and UTC offset are ignored."""
    text = column.fillna("").str.strip()
    if (text == "").any():
        raise UploadError(f"Row {_row(text == '')} has no date.")
    day = text.str.replace(r"(?<=\d)(?:T|,? +)\d{1,2}:\d{2}.*$", "", regex=True)
    numeric = day.str.extract(r"^(\d{1,2})([/.-])(\d{1,2})[/.-](\d{2}|\d{4})$")
    if numeric[0].notna().all():
        first, second = numeric[0].astype(int), numeric[2].astype(int)
        impossible = (first > 12) & (second > 12)
        if impossible.any():
            value = text.loc[impossible].iloc[0][:30]
            raise UploadError(f"'{value}' on row {_row(impossible)} is not a real date.")
        day_first = (first > 12).any() or (numeric[1] == ".").all()
        month_first = (second > 12).any()
        if day_first == month_first:
            raise UploadError(
                "Cannot tell whether dates such as "
                f"'{day.iloc[0][:20]}' are day/month or month/day. Use 2024-03-31."
            )
        year = "%y" if numeric[3].str.len().eq(2).all() else "%Y"
        formats = [("%d/%m/" if day_first else "%m/%d/") + year]
        day = day.str.replace(r"[.-]", "/", regex=True)
    else:
        formats = [
            "%Y-%m-%d", "%Y/%m/%d", "%d %b %Y", "%d %B %Y", "%d-%b-%Y", "%d-%b-%y",
            "%b %d, %Y", "%B %d, %Y",
        ]  # fmt: skip
    for pattern in formats:
        dates = pd.to_datetime(day, format=pattern, errors="coerce")
        if pd.notna(dates.iloc[0]):
            break
    bad = dates.isna()
    if bad.any():
        value = text.loc[bad].iloc[0][:30]
        raise UploadError(
            f"Could not read the date '{value}' on row {_row(bad)}. Use one format throughout, "
            "such as 2024-03-31, 31/03/2024 or 31 Mar 2024."
        )
    return dates


def _skus(df: pd.DataFrame) -> pd.Series:
    """The SKU column; where it is blank or absent, the product name."""
    skus = pd.Series("", index=df.index, dtype=str)
    for column in ("sku", "product"):
        if column in df:
            # a leading apostrophe is how spreadsheets (and our download) mark text
            value = df[column].fillna("").str.strip().str.removeprefix("'")
            skus = skus.where(skus != "", value)
    bad = (skus == "") | (skus.str.len() > MAX_SKU)
    if bad.any():
        raise UploadError(
            f"Every row needs a 'sku' or product name of at most {MAX_SKU} characters "
            f"(row {_row(bad)})."
        )
    return skus


def _rows(count: int) -> str:
    return f"{count:,} row{'' if count == 1 else 's'}"


def load_sales_csv(raw: bytes) -> pd.DataFrame:
    """Validate an uploaded sales file into date, sku, quantity, price, description.

    `attrs` carries notes for the user, the currency and whether the file had prices.
    """
    df, delimiter = _read_csv(raw, SALES_COLUMNS)
    names = df.attrs.get("names", set())
    if {"ordernumber", "products", "itemssold"} <= names:
        raise UploadError(
            "This looks like WooCommerce's Orders report, which has one row per order and no "
            "quantity per product. Export one row per line item, with an order export plugin."
        )
    shopify, amazon = "lineitemquantity" in names, _is_amazon(names)
    _require(df, {"date": "Created at", "sku": "Lineitem sku", "quantity": "Lineitem quantity"})
    notes = []
    columns = df.attrs["columns"]
    # "order" and "description" are helpers: list them only when they are used
    if not shopify:
        columns.pop("order", None)

    # Shopify fills order-level fields only on the first line of a multi-item order
    if "order" in df and shopify:
        for column in ("date", "cancelled", "status", "currency"):
            if column in df:
                first = df.groupby("order")[column].transform("first")
                df[column] = df[column].fillna(first)
    void = pd.Series(False, index=df.index)
    if "cancelled" in df:
        void |= df["cancelled"].fillna("").str.strip() != ""
    for column in ("status", "item_status"):
        if column in df:
            void |= df[column].fillna("").str.strip().str.lower().isin(VOID)
    if void.any():
        df = df[~void]
        notes.append(f"{_rows(int(void.sum()))} from cancelled or refunded orders ignored")
        if df.empty:
            raise UploadError("Every order in the file is cancelled or refunded.")

    dates = _dates(df["date"])
    if (dates.max() - pd.Timestamp.now()).days > 1:
        day = dates.max().date()
        raise UploadError(f"Row {_row(dates == dates.max())} is dated {day}, in the future.")
    if (dates.max() - dates.min()).days > MAX_SPAN_DAYS or dates.min().year < 1990:
        raise UploadError("Dates must be after 1990 and span at most 5 years.")
    semicolon = delimiter == ";"
    quantity = _numbers(df["quantity"], "quantity", semicolon)
    if (quantity < 0).any():
        notes.append(
            f"{_rows(int((quantity < 0).sum()))} with a negative quantity (returns) ignored, "
            "not subtracted from sales"
        )

    currency, priced, price = "", "price" in df, 0.0
    if priced:
        cells = df["price"].fillna("").str.strip()
        codes = set()
        if "currency" in df:
            codes = set(df["currency"].dropna().str.strip().str.upper()) - {""}
        codes = codes or set(cells.str.extract(r"([$£€¥₹])", expand=False).dropna())
        price = _numbers(cells.where(cells != "", "0"), "price", semicolon).clip(lower=0)
        if amazon:  # item-price is the total for the line, and blank while an order is pending
            price = (price / quantity.where(quantity > 0)).where(cells != "")
        if len(codes) > 1:
            priced, price = False, 0.0
            notes.append(
                "prices ignored because the file mixes currencies "
                f"({', '.join(sorted(c[:8] for c in codes)[:4])})"
            )
        elif codes:
            code = codes.pop()[:8]
            currency = SYMBOLS.get(code, f"{code} " if len(code) > 1 else code)
    else:
        notes.append("no unit price column, so money at risk cannot be worked out")

    title = "description" if "description" in df else None
    if "sku" not in df:  # the product name is already the identifier
        title = None
    out = pd.DataFrame(
        {
            "date": dates,
            "sku": _skus(df),
            "quantity": quantity,
            "price": price,
            "description": df[title].fillna("").str.slice(0, MAX_SKU) if title else "",
        }
    )
    out.loc[out["description"] == out["sku"], "description"] = ""
    if out["sku"].nunique() > MAX_PRODUCTS:
        raise UploadError(f"More than {MAX_PRODUCTS:,} distinct products.")
    if not title:
        columns.pop("description", None)
    if columns.get("product") in (columns.get("sku"), columns.get("description")) or (
        "sku" in df and df["sku"].fillna("").str.strip().ne("").all()
    ):
        columns.pop("product", None)
    out.attrs = {"notes": tuple(notes), "currency": currency, "priced": priced, "columns": columns}
    return out


def load_stock_csv(raw: bytes) -> pd.DataFrame:
    """Validate an optional stock file: sku, on_hand, and optionally lead_time_days."""
    df, delimiter = _read_csv(raw, STOCK_COLUMNS)
    _require(df, {"sku": "SKU", "on_hand": "On hand"})
    notes = []
    columns = df.attrs["columns"]
    # "parent": a WooCommerce variation whose stock is counted on its parent product
    empty = df["on_hand"].fillna("").str.strip().str.lower().isin(["", "not stocked", "parent"])
    blank = empty
    if "on_hand_mfn" in df:
        blank = empty & (df["on_hand_mfn"].fillna("").str.strip() == "")
    if blank.any():
        notes.append(f"{_rows(int(blank.sum()))} of the stock file had no level and were skipped")
        df = df[~blank]
        if df.empty:
            raise UploadError("The stock file has no stock levels.")
    semicolon = delimiter == ";"
    on_hand = df["on_hand"]
    if "on_hand_mfn" in df:
        merchant = df["on_hand_mfn"].fillna("").str.strip()
        merchant = _numbers(merchant.where(merchant != "", "0"), "on_hand", semicolon)
        on_hand = _numbers(on_hand.fillna("0"), "on_hand", semicolon) + merchant
    else:
        on_hand = _numbers(on_hand, "on_hand", semicolon)
    if (on_hand < 0).any():
        notes.append(f"{_rows(int((on_hand < 0).sum()))} with negative stock counted as 0")
    out = pd.DataFrame({"sku": _skus(df), "on_hand": on_hand.clip(lower=0)})
    if "lead_time_days" in df:
        cells = df["lead_time_days"].fillna("").str.strip()
        days = _numbers(cells.where(cells != "", "1"), "lead_time_days", semicolon)
        if ((days < 1) | (days > 49)).any():
            raise UploadError("'lead_time_days' must be between 1 and 49.")
        out["lead_time_days"] = days.where(cells != "")  # blank: use the default
    if "location" in df:  # one row per product and location: add them up
        grouped = out.groupby("sku")
        out = grouped[["on_hand"]].sum().join(grouped.last().drop(columns="on_hand"))
    else:
        out = out.drop_duplicates("sku", keep="last").set_index("sku")
    out.attrs = {"notes": tuple(notes), "columns": columns}
    return out


def to_weekly(sales: pd.DataFrame) -> Weekly:
    """Aggregate sale lines to Monday-start weeks. A trailing Mon-Thu stub week is dropped."""
    meta = dict(sales.attrs)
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
        **meta,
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
