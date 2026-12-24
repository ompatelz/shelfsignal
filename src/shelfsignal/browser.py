"""The upload path of the server, for the static demo: run by Pyodide in the visitor's browser."""

import json
from pathlib import Path

from .data import (
    MAX_UPLOAD_BYTES,
    UploadError,
    load_sales_csv,
    load_stock_csv,
    to_weekly,
)
from .model import load_model
from .service import reorder_list


def forecast(model_dir: str, sales: bytes, stock: bytes | None, lead_days: float) -> str:
    """The same reply as POST /api/forecast, as JSON; a refused file gives {"detail": why}."""
    try:
        if not 1 <= lead_days <= 49:
            raise UploadError("Lead time must be between 1 and 49 days.")
        weekly = to_weekly(load_sales_csv(sales[: MAX_UPLOAD_BYTES + 1]))
        levels = None if stock is None else load_stock_csv(stock[: MAX_UPLOAD_BYTES + 1])
        reply = reorder_list(weekly, load_model(Path(model_dir)), lead_days, levels)
    except UploadError as error:
        reply = {"detail": str(error)}
    return json.dumps(reply, ensure_ascii=False, allow_nan=False)
