"""
Load and filter raw Freddie Mac SFLLD files.

This module does ONE thing: turn pipe-delimited Freddie Mac text files
into typed pandas DataFrames with NaN sentinels handled, filtered to the
target population (15-year FRM, 2017-2020 vintage).

Usage:
    from src.load_freddie import load_all_raw
    orig, perf = load_all_raw("data/raw")
"""
from pathlib import Path
import re
import pandas as pd
import numpy as np

from src.config import (
    ORIGINATION_COLS, PERFORMANCE_COLS,
    NUMERIC_ORIG_COLS, NUMERIC_PERF_COLS, NA_SENTINELS,
    TARGET_ORIG_TERM, TARGET_AMORT_TYPE,
    TARGET_VINTAGE_MIN, TARGET_VINTAGE_MAX,
)


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------
# Supports TWO naming conventions:
#   Full dataset (by quarter):
#     historical_data_YYYYQn.txt / historical_data_time_YYYYQn.txt
#   Sample dataset (by year):
#     sample_orig_YYYY.txt / sample_svcg_YYYY.txt
ORIG_QTR = re.compile(r"^historical_data_(\d{4})Q([1-4])\.txt$")
PERF_QTR = re.compile(r"^historical_data_time_(\d{4})Q([1-4])\.txt$")
ORIG_YR  = re.compile(r"^sample_orig_(\d{4})\.txt$")
PERF_YR  = re.compile(r"^sample_svcg_(\d{4})\.txt$")


def discover_files(raw_dir: Path) -> list[tuple[str, Path, Path]]:
    """Find matched (origination, performance) file pairs."""
    raw_dir = Path(raw_dir)
    orig_map = {}
    perf_map = {}

    for f in raw_dir.iterdir():
        if not f.is_file():
            continue
        # Try quarterly naming first
        if (m := ORIG_QTR.match(f.name)):
            orig_map[f"{m.group(1)}Q{m.group(2)}"] = f
        elif (m := PERF_QTR.match(f.name)):
            perf_map[f"{m.group(1)}Q{m.group(2)}"] = f
        # Then annual sample naming
        elif (m := ORIG_YR.match(f.name)):
            orig_map[m.group(1)] = f
        elif (m := PERF_YR.match(f.name)):
            perf_map[m.group(1)] = f

    matched = []
    for key in sorted(orig_map.keys()):
        if key in perf_map:
            matched.append((key, orig_map[key], perf_map[key]))
        else:
            print(f"  ⚠  Origination file for {key} has no matching "
                  f"performance file")
    return matched


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
def _clean_numeric(s: pd.Series) -> pd.Series:
    """Replace Freddie Mac sentinel values with NaN, then coerce to float."""
    s = s.astype(str).str.strip()
    s = s.where(~s.isin(NA_SENTINELS), np.nan)
    return pd.to_numeric(s, errors="coerce")


def read_origination(path: Path) -> pd.DataFrame:
    """Read one origination file with the correct column schema."""
    df = pd.read_csv(
        path,
        sep="|",
        header=None,
        names=ORIGINATION_COLS,
        dtype=str,
        na_values=list(NA_SENTINELS),
        keep_default_na=True,
        low_memory=False,
    )
    for col in NUMERIC_ORIG_COLS:
        df[col] = _clean_numeric(df[col])

    # Dates stay as Int64 (nullable integer) — cleaner than datetime for
    # the downstream YYYYMM arithmetic we'll do.
    for col in ["first_payment_date", "maturity_date"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    return df


def read_performance(path: Path) -> pd.DataFrame:
    """Read one monthly performance file with the correct column schema."""
    df = pd.read_csv(
        path,
        sep="|",
        header=None,
        names=PERFORMANCE_COLS,
        dtype=str,
        na_values=list(NA_SENTINELS),
        keep_default_na=True,
        low_memory=False,
    )
    for col in NUMERIC_PERF_COLS:
        df[col] = _clean_numeric(df[col])

    df["report_period"] = pd.to_numeric(
        df["report_period"], errors="coerce").astype("Int64")
    df["zero_balance_code"] = df["zero_balance_code"].fillna("").astype(str)
    # zero_balance_code is often written as "1" not "01" in some releases;
    # standardize to two-char string for reliable downstream comparisons.
    df["zero_balance_code"] = df["zero_balance_code"].str.zfill(2).replace(
        "00", "")
    return df


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------
def filter_target_population(orig: pd.DataFrame) -> pd.DataFrame:
    """Apply the project's population filter: 15-year FRM, 2017-2020."""
    n0 = len(orig)

    mask_term = orig["orig_term"] == TARGET_ORIG_TERM
    mask_frm = orig["amortization_type"].str.upper() == TARGET_AMORT_TYPE
    mask_vintage = (
        (orig["first_payment_date"] >= TARGET_VINTAGE_MIN) &
        (orig["first_payment_date"] <= TARGET_VINTAGE_MAX)
    )
    # Exclude HARP refis — they have different prepayment dynamics
    mask_not_harp = orig["harp_indicator"].fillna("") != "Y"
    # Require valid credit score (drops ~0.1% of loans)
    mask_cs = orig["credit_score"].notna()

    filt = orig[mask_term & mask_frm & mask_vintage &
                mask_not_harp & mask_cs].copy()

    print(f"    Origination filter:  {n0:,}  →  {len(filt):,}  "
          f"({len(filt)/n0:.1%} retained)")
    print(f"      - 15-year FRM:           {mask_term.sum():,} pass term, "
          f"{mask_frm.sum():,} pass FRM")
    print(f"      - Vintage {TARGET_VINTAGE_MIN}-{TARGET_VINTAGE_MAX}: "
          f"{mask_vintage.sum():,} pass")
    print(f"      - Non-HARP + valid CS:   "
          f"{(mask_not_harp & mask_cs).sum():,} pass")
    return filt


def filter_performance_to_loans(
    perf: pd.DataFrame, keep_loan_ids: pd.Index | set
) -> pd.DataFrame:
    """Restrict performance rows to loans in the filtered origination set."""
    keep = set(keep_loan_ids)
    n0 = len(perf)
    out = perf[perf["loan_seq_num"].isin(keep)].copy()
    print(f"    Performance filter:  {n0:,} rows  →  {len(out):,} rows "
          f"({len(out)/n0:.1%} retained)")
    return out


# ---------------------------------------------------------------------------
# Top-level orchestration
# ---------------------------------------------------------------------------
def load_all_raw(raw_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load, filter, and concatenate all quarterly files found in raw_dir."""
    raw_dir = Path(raw_dir)
    pairs = discover_files(raw_dir)
    if not pairs:
        raise FileNotFoundError(
            f"No Freddie Mac file pairs found in {raw_dir.resolve()}. "
            f"Expected filenames like 'sample_orig_2018.txt' + "
            f"'sample_svcg_2018.txt' or 'historical_data_2018Q1.txt' + "
            f"'historical_data_time_2018Q1.txt'."
        )

    orig_frames, perf_frames = [], []
    for qtr, orig_path, perf_path in pairs:
        print(f"  Loading {qtr}:")
        orig_q = read_origination(orig_path)
        print(f"    Read {len(orig_q):,} origination rows")
        orig_q_filt = filter_target_population(orig_q)

        perf_q = read_performance(perf_path)
        print(f"    Read {len(perf_q):,} performance rows")
        perf_q_filt = filter_performance_to_loans(
            perf_q, orig_q_filt["loan_seq_num"])

        orig_frames.append(orig_q_filt)
        perf_frames.append(perf_q_filt)

    orig_all = pd.concat(orig_frames, ignore_index=True)
    perf_all = pd.concat(perf_frames, ignore_index=True)

    print(f"\n  Combined: {len(orig_all):,} loans, "
          f"{len(perf_all):,} loan-month observations")
    return orig_all, perf_all
