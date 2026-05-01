"""
Run the full Freddie Mac data pipeline end-to-end.

Usage:
    python -m src.run_pipeline

Produces in data/processed/:
    - originations.parquet    One row per loan, filtered population
    - panel_monthly.parquet   Main modeling panel (one row per loan-month)
    - fred_15yr_rates.parquet Market rate series
    - panel_sample.csv        First 1,000 rows of panel, for eyeballing
"""
import sys
from pathlib import Path
import pandas as pd

# Make project imports work whether run as module or script
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.load_freddie import load_all_raw
from src.fetch_rates import get_market_rate_series
from src.build_panel import build_panel, summarize_panel

RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 64)
    print("  FREDDIE MAC SFLLD  →  PREPAYMENT MODELING PANEL")
    print("=" * 64)

    # Step 1: Load and filter raw Freddie Mac files
    print("\n[1/4] Loading raw Freddie Mac files...")
    orig, perf = load_all_raw(RAW_DIR)

    # Step 2: Fetch market rate series
    print("\n[2/4] Fetching 15-year market rate series...")
    rates = get_market_rate_series()
    print(f"  {len(rates)} monthly observations "
          f"({rates['date'].min():%Y-%m} .. {rates['date'].max():%Y-%m})")

    # Step 3: Build the panel
    print("\n[3/4] Building monthly panel...")
    panel = build_panel(orig, perf, market_rates=rates)
    summarize_panel(panel)

    # Step 4: Persist outputs
    print("\n[4/4] Writing outputs...")
    orig_path = OUT_DIR / "originations.parquet"
    panel_path = OUT_DIR / "panel_monthly.parquet"
    rates_path = OUT_DIR / "fred_15yr_rates.parquet"
    sample_path = OUT_DIR / "panel_sample.csv"

    orig.to_parquet(orig_path, index=False)
    panel.to_parquet(panel_path, index=False)
    rates.to_parquet(rates_path, index=False)
    panel.head(1000).to_csv(sample_path, index=False)

    print(f"  {orig_path.name:30s} {orig_path.stat().st_size/1e6:>8.2f} MB")
    print(f"  {panel_path.name:30s} {panel_path.stat().st_size/1e6:>8.2f} MB")
    print(f"  {rates_path.name:30s} {rates_path.stat().st_size/1e6:>8.2f} MB")
    print(f"  {sample_path.name:30s} {sample_path.stat().st_size/1e6:>8.2f} MB")

    print("\n" + "=" * 64)
    print("  ✓ Done. Load in your notebook with:")
    print("      panel = pd.read_parquet('data/processed/panel_monthly.parquet')")
    print("=" * 64)


if __name__ == "__main__":
    main()
