"""Long-history daily spots for WTI, Brent, and Henry Hub.

Default load path for the Streamlit app / Streamlit Cloud: bundled parquet under
`data/energy_spots.parquet` (committed to QuantIfy-io). Live FRED/Yahoo is used
only if the parquet is missing, or when refreshing via `refresh_market_data.py`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HEADERS = {"User-Agent": "QuantIfyDemo/1.0", "Accept": "*/*"}
TIMEOUT = 25
# Pull the full FRED history (WTI from 1986, Brent from 1987, HH from 1997).
HISTORY_START = pd.Timestamp("1986-01-01")
DATA_DIR = Path(__file__).resolve().parent / "data"
PARQUET_PATH = DATA_DIR / "energy_spots.parquet"

@dataclass(frozen=True)
class Product:
    id: str
    name: str
    unit: str
    source: str
    fred_id: str
    yahoo: str
    multiplier: float
    # Typical energy ATM vols used when the user does not override.
    default_vol: float
    color: str


PRODUCTS: dict[str, Product] = {
    "WTI": Product(
        id="WTI",
        name="WTI crude (Cushing spot)",
        unit="USD/bbl",
        source="FRED DCOILWTICO (EIA)",
        fred_id="DCOILWTICO",
        yahoo="CL=F",
        multiplier=1_000.0,
        default_vol=0.32,
        color="#4c8bf5",
    ),
    "BRENT": Product(
        id="BRENT",
        name="Brent crude (Europe spot)",
        unit="USD/bbl",
        source="FRED DCOILBRENTEU (EIA)",
        fred_id="DCOILBRENTEU",
        yahoo="BZ=F",
        multiplier=1_000.0,
        default_vol=0.30,
        color="#e8a838",
    ),
    "HH": Product(
        id="HH",
        name="Henry Hub natural gas (spot)",
        unit="USD/MMBtu",
        source="FRED DHHNGSP (EIA)",
        fred_id="DHHNGSP",
        yahoo="NG=F",
        multiplier=10_000.0,
        default_vol=0.55,
        color="#7ddea5",
    ),
}


def _to_series(idx, values, name: str) -> pd.Series:
    s = pd.Series(
        np.asarray(values, dtype=float),
        index=pd.to_datetime(np.asarray(idx)),
        name=name,
    )
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    if getattr(s.index, "tz", None) is not None:
        s.index = s.index.tz_convert("UTC").tz_localize(None)
    s.index = s.index.normalize()
    return s.groupby(level=0).mean()


def fetch_fred_daily(series_id: str, start: pd.Timestamp | None = None) -> pd.Series:
    """FRED graph CSV — no API key. '.' marks missing observations."""
    start = start or HISTORY_START
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    r = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text))
    date_col = df.columns[0]
    value_col = df.columns[1]
    dates = pd.to_datetime(df[date_col], errors="coerce")
    vals = pd.to_numeric(df[value_col], errors="coerce")
    mask = dates.notna() & vals.notna()
    dates = dates[mask]
    vals = vals[mask]
    if dates.empty:
        raise RuntimeError(f"FRED returned no usable rows for {series_id}")
    s = _to_series(dates, vals, series_id)
    return s.loc[s.index >= start]


def fetch_yahoo_daily(ticker: str, range_str: str = "max") -> pd.Series:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    params = {"range": range_str, "interval": "1d", "events": "history"}
    r = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    payload = r.json()
    result = payload["chart"]["result"][0]
    ts = result["timestamp"]
    close = result["indicators"]["quote"][0]["close"]
    idx = pd.to_datetime(ts, unit="s", utc=True)
    return _to_series(idx, close, ticker).loc[lambda s: s.index >= HISTORY_START]


def _looks_sane(product_id: str, series: pd.Series) -> bool:
    recent = series.dropna().tail(120)
    if recent.empty:
        return False
    med = float(recent.median())
    if product_id == "HH":
        return 0.5 <= med <= 45.0
    return 10.0 <= med <= 200.0


def fetch_product(product_id: str) -> tuple[pd.Series, str]:
    """Return (price series, status string). Prefer FRED EIA spots; Yahoo futures fallback."""
    p = PRODUCTS[product_id]
    try:
        fred = fetch_fred_daily(p.fred_id)
        if _looks_sane(product_id, fred):
            status = (
                f"{p.source}: {fred.index.min().date()} → {fred.index.max().date()} "
                f"({len(fred):,} fixes)"
            )
            return fred.rename(product_id), status
        fred_bad = fred
    except Exception as exc:  # noqa: BLE001
        fred_bad = None
        fred_err = str(exc)
    else:
        fred_err = "sanity check failed"

    try:
        y = fetch_yahoo_daily(p.yahoo)
        if _looks_sane(product_id, y):
            status = (
                f"Yahoo {p.yahoo} fallback: {y.index.min().date()} → {y.index.max().date()} "
                f"({len(y):,} closes); FRED note: {fred_err}"
            )
            return y.rename(product_id), status
    except Exception as exc:  # noqa: BLE001
        y_err = str(exc)
    else:
        y_err = "sanity check failed"
        if fred_bad is not None and not fred_bad.empty:
            status = f"{p.source} (failed sanity, used anyway): {fred_err}"
            return fred_bad.rename(product_id), status

    raise RuntimeError(
        f"Could not load {product_id}. FRED: {fred_err}. Yahoo: {y_err}."
    )


def load_bundled_parquet(
    product_ids: list[str] | None = None,
) -> tuple[dict[str, pd.Series], dict[str, str]] | None:
    """Load committed EIA/FRED history from `data/energy_spots.parquet`."""
    if not PARQUET_PATH.is_file():
        return None
    ids = product_ids or list(PRODUCTS.keys())
    df = pd.read_parquet(PARQUET_PATH)
    if "date" in df.columns:
        df = df.set_index("date")
    df.index = pd.to_datetime(df.index).normalize()
    df = df.sort_index()

    series: dict[str, pd.Series] = {}
    status: dict[str, str] = {}
    for pid in ids:
        if pid not in df.columns:
            continue
        s = df[pid].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        s = s.loc[s.index >= HISTORY_START].rename(pid)
        if s.empty:
            continue
        series[pid] = s
        p = PRODUCTS[pid]
        status[pid] = (
            f"Bundled parquet ({p.source}): {s.index.min().date()} → {s.index.max().date()} "
            f"({len(s):,} fixes) · {PARQUET_PATH.name}"
        )
    if not series:
        return None
    return series, status


def save_series_parquet(
    series_map: dict[str, pd.Series],
    path: Path | None = None,
) -> Path:
    """Write wide date × product parquet for the QuantIfy-io deploy repo."""
    path = path or PARQUET_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({pid: s for pid, s in series_map.items()}).sort_index()
    df.index.name = "date"
    df.to_parquet(path, engine="pyarrow", compression="snappy")
    return path


def fetch_all_products(
    product_ids: list[str] | None = None,
    *,
    prefer_parquet: bool = True,
) -> tuple[dict[str, pd.Series], dict[str, str]]:
    """
    Load WTI / Brent / HH history.

    Default: bundled parquet (fast, works on Streamlit Cloud without network).
    Set prefer_parquet=False to force live FRED / Yahoo.
    """
    ids = product_ids or list(PRODUCTS.keys())
    if prefer_parquet:
        bundled = load_bundled_parquet(ids)
        if bundled is not None:
            return bundled

    series: dict[str, pd.Series] = {}
    status: dict[str, str] = {}
    errors: list[str] = []

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = {pool.submit(fetch_product, pid): pid for pid in ids}
        for fut in as_completed(futs):
            pid = futs[fut]
            try:
                s, st = fut.result()
                series[pid] = s
                status[pid] = st
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{pid}: {exc}")

    if not series:
        raise RuntimeError("; ".join(errors) or "No series loaded")
    return series, status


def month_window(series: pd.Series, year: int, month: int) -> pd.Series:
    """Business-day fixings inside a calendar month (energy APO convention)."""
    start = pd.Timestamp(year=year, month=month, day=1)
    end = start + pd.offsets.MonthEnd(0)
    w = series.loc[(series.index >= start) & (series.index <= end)].dropna()
    return w


def available_months(series: pd.Series) -> list[tuple[int, int]]:
    if series.empty:
        return []
    periods = series.dropna().index.to_period("M").unique().sort_values()
    return [(int(p.year), int(p.month)) for p in periods]


def realized_vol(series: pd.Series, window: int = 21) -> pd.Series:
    """Annualized trailing realized vol from log returns (trading-day convention)."""
    s = series.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    s = s[s > 0]
    r = np.log(s / s.shift(1)).replace([np.inf, -np.inf], np.nan).dropna()
    return r.rolling(window).std() * np.sqrt(252.0)


def snapshot_table(series_map: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    for pid, s in series_map.items():
        p = PRODUCTS[pid]
        s = s.dropna()
        if s.empty:
            continue
        last = float(s.iloc[-1])
        prev = float(s.iloc[-2]) if len(s) > 1 else last
        rv = realized_vol(s).dropna()
        rows.append(
            {
                "Product": pid,
                "Name": p.name,
                "Last": last,
                "Chg %": (last / prev - 1.0) * 100.0 if prev else np.nan,
                "Unit": p.unit,
                "History start": s.index.min().date().isoformat(),
                "History end": s.index.max().date().isoformat(),
                "N fixes": int(len(s)),
                "21d RV %": float(rv.iloc[-1] * 100.0) if not rv.empty else np.nan,
                "Source": p.source,
            }
        )
    return pd.DataFrame(rows)
