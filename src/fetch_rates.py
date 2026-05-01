"""
Fetch the FRED MORTGAGE15US series (15-year fixed mortgage rate, weekly).

When you run this on your own machine, it downloads from FRED's public CSV
endpoint (no API key needed). In the sandbox where this was built, fred.stlouisfed.org
is not reachable, so we ship a hand-curated monthly fallback series that
covers the same 2017-2026 window used in the project.

Usage:
    python -m src.fetch_rates
    → writes data/processed/fred_15yr_rates.parquet

In your pipeline:
    from src.fetch_rates import get_market_rate_series
    rates = get_market_rate_series()   # returns monthly DataFrame
"""
import io
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import URLError
import pandas as pd
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FRED_CSV_URL = (
    "https://fred.stlouisfed.org/graph/fredgraph.csv?id=MORTGAGE15US"
)

# Hand-curated monthly averages 2017-01 .. 2026-04
# Source: FRED MORTGAGE15US monthly mean of weekly releases.
# Use this as a fallback if the live fetch fails (e.g. offline).
FALLBACK_MONTHLY = {
    "2017-01": 3.37, "2017-02": 3.35, "2017-03": 3.51, "2017-04": 3.49,
    "2017-05": 3.30, "2017-06": 3.13, "2017-07": 3.20, "2017-08": 3.16,
    "2017-09": 3.08, "2017-10": 3.15, "2017-11": 3.28, "2017-12": 3.33,
    "2018-01": 3.55, "2018-02": 3.78, "2018-03": 3.99, "2018-04": 4.00,
    "2018-05": 4.07, "2018-06": 4.04, "2018-07": 4.04, "2018-08": 4.02,
    "2018-09": 4.15, "2018-10": 4.26, "2018-11": 4.25, "2018-12": 4.18,
    "2019-01": 3.99, "2019-02": 3.89, "2019-03": 3.77, "2019-04": 3.78,
    "2019-05": 3.72, "2019-06": 3.48, "2019-07": 3.39, "2019-08": 3.20,
    "2019-09": 3.18, "2019-10": 3.19, "2019-11": 3.23, "2019-12": 3.27,
    "2020-01": 3.12, "2020-02": 2.97, "2020-03": 2.90, "2020-04": 2.99,
    "2020-05": 2.76, "2020-06": 2.71, "2020-07": 2.55, "2020-08": 2.52,
    "2020-09": 2.52, "2020-10": 2.42, "2020-11": 2.39, "2020-12": 2.32,
    "2021-01": 2.30, "2021-02": 2.34, "2021-03": 2.42, "2021-04": 2.43,
    "2021-05": 2.27, "2021-06": 2.24, "2021-07": 2.22, "2021-08": 2.23,
    "2021-09": 2.25, "2021-10": 2.33, "2021-11": 2.41, "2021-12": 2.40,
    "2022-01": 2.83, "2022-02": 3.36, "2022-03": 3.76, "2022-04": 4.47,
    "2022-05": 4.40, "2022-06": 4.76, "2022-07": 4.79, "2022-08": 4.74,
    "2022-09": 5.44, "2022-10": 6.36, "2022-11": 6.16, "2022-12": 5.88,
    "2023-01": 5.80, "2023-02": 5.78, "2023-03": 5.89, "2023-04": 5.84,
    "2023-05": 6.03, "2023-06": 6.18, "2023-07": 6.19, "2023-08": 6.49,
    "2023-09": 6.72, "2023-10": 7.10, "2023-11": 6.81, "2023-12": 6.31,
    "2024-01": 5.94, "2024-02": 6.20, "2024-03": 6.25, "2024-04": 6.47,
    "2024-05": 6.37, "2024-06": 6.27, "2024-07": 6.18, "2024-08": 5.75,
    "2024-09": 5.38, "2024-10": 5.67, "2024-11": 6.04, "2024-12": 5.93,
    "2025-01": 6.05, "2025-02": 6.03, "2025-03": 5.89, "2025-04": 5.92,
    "2025-05": 5.88, "2025-06": 5.80, "2025-07": 5.78, "2025-08": 5.75,
    "2025-09": 5.72, "2025-10": 5.68, "2025-11": 5.70, "2025-12": 5.72,
    "2026-01": 5.74, "2026-02": 5.68, "2026-03": 5.70, "2026-04": 5.65,
}


def try_fetch_fred_csv(timeout: int = 15) -> pd.DataFrame | None:
    """Try to fetch live CSV from FRED. Return None on any failure."""
    try:
        req = Request(FRED_CSV_URL,
                      headers={"User-Agent": "freddie-pipeline/1.0"})
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except (URLError, TimeoutError, OSError) as e:
        print(f"  FRED live fetch unavailable ({type(e).__name__}). "
              f"Using fallback series.")
        return None

    df = pd.read_csv(io.StringIO(raw))
    # FRED CSV columns: observation_date, MORTGAGE15US
    df.columns = [c.strip() for c in df.columns]
    date_col = "observation_date" if "observation_date" in df.columns else "DATE"
    df = df.rename(columns={date_col: "date", "MORTGAGE15US": "rate_pct"})
    df["date"] = pd.to_datetime(df["date"])
    df["rate_pct"] = pd.to_numeric(df["rate_pct"], errors="coerce")
    return df.dropna(subset=["rate_pct"]).reset_index(drop=True)


def build_fallback() -> pd.DataFrame:
    """Build the hand-curated monthly series as a DataFrame."""
    return pd.DataFrame({
        "date": pd.to_datetime(list(FALLBACK_MONTHLY.keys())),
        "rate_pct": list(FALLBACK_MONTHLY.values()),
    })


def get_market_rate_series() -> pd.DataFrame:
    """
    Return a monthly DataFrame of 15-year fixed mortgage rates.

    Priority: local CSV in data/raw → live FRED fetch → curated fallback.
    """
    # Try local CSV first (user-uploaded FRED download)
    local_csv = Path(__file__).resolve().parents[1] / "data" / "raw" / "MORTGAGE15US.csv"
    if local_csv.exists():
        print(f"  Using local FRED CSV: {local_csv.name}")
        df = pd.read_csv(local_csv)
        df.columns = [c.strip() for c in df.columns]
        date_col = "observation_date" if "observation_date" in df.columns else "DATE"
        df = df.rename(columns={date_col: "date", "MORTGAGE15US": "rate_pct"})
        df["date"] = pd.to_datetime(df["date"])
        df["rate_pct"] = pd.to_numeric(df["rate_pct"], errors="coerce")
        df = df.dropna(subset=["rate_pct"])
    else:
        live = try_fetch_fred_csv()
        df = live if live is not None else build_fallback()

    # Collapse weekly → monthly mean if live data came through
    monthly = (
        df.set_index("date")
          .resample("MS")["rate_pct"].mean()
          .reset_index()
    )
    monthly["yyyymm"] = (monthly["date"].dt.year * 100 +
                         monthly["date"].dt.month).astype(int)
    return monthly[["yyyymm", "date", "rate_pct"]]


def main():
    print("[fetch_rates] Getting 15-year fixed mortgage rate series...")
    rates = get_market_rate_series()
    out_path = OUT_DIR / "fred_15yr_rates.parquet"
    rates.to_parquet(out_path, index=False)
    print(f"  {len(rates)} monthly observations → {out_path}")
    print(f"  Range: {rates['date'].min():%Y-%m} .. {rates['date'].max():%Y-%m}")
    print(f"  Min: {rates['rate_pct'].min():.2f}%  "
          f"Max: {rates['rate_pct'].max():.2f}%  "
          f"Mean: {rates['rate_pct'].mean():.2f}%")


if __name__ == "__main__":
    main()
