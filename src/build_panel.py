"""
Build the modeling panel from filtered origination + performance data.

The output is a long-format DataFrame, one row per (loan, month), with:
  - Competing-risk outcome: {0=active, 1=prepaid, 2=defaulted}
  - Balance dynamics: current UPB, scheduled UPB
  - Rate incentive (drives prepayment): orig_rate - current_market_rate
  - Updated equity proxy (drives default): current_ltv using amortization
  - Loan age and calendar time
  - PSA-shaped age basis for prepayment (piecewise linear around month 30)
  - SDA-shaped age basis for default (trapezoid: ramp/peak/decline)
  - Loan-level covariates (credit_score, CLTV, DTI, etc.)

This is the dataset you feed into:
  1. Prepayment logistic regression   → target = prepaid_this_month
  2. Default logistic regression      → target = defaulted_this_month
  3. Competing-risks multinomial      → target = outcome_this_month (0/1/2)

Option (3) is the statistically correct treatment — prepayment and default
compete for the same loan, and modeling them independently double-counts
exposure. The panel supports all three approaches.

Key convention:  'active at start of month' means the loan had not yet
terminated as of the previous month's end. The hazard model's denominator
is these active exposures; the numerator is the terminal-event rows.
"""
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import (
    ZBC_VOLUNTARY_PREPAY, DEFAULT_ZBCS, DLQ_DEFAULT_THRESHOLD,
    SDA_RAMP_END_MONTH, SDA_PEAK_END_MONTH, SDA_DECLINE_END_MONTH,
    SDA_PEAK_CDR, SDA_FLOOR_CDR,
)
from src.fetch_rates import get_market_rate_series
# Canonical SDA curve (matches SIFMA/Bond Market Association Chapter SF)
from src.sda import sda_monthly_mdr as _sda_monthly_mdr


# Loan-level covariates carried into the panel for modeling
LOAN_LEVEL_COVARIATES = [
    "loan_seq_num", "credit_score", "ocltv", "oltv", "odti", "oupb",
    "orig_rate", "first_payment_date", "loan_purpose", "channel",
    "occupancy", "property_type", "state", "num_borrowers",
    "first_time_homebuyer", "num_units",
]


def _prep_dlq_numeric(dlq: pd.Series) -> pd.Series:
    """
    Freddie Mac codes delinquency as '0','1','2',..., 'R' (REO),
    'XX' (unknown), or NaN. Map to nullable Int.
    Non-numeric codes (R, XX) treated as >=3 for our purposes (they
    indicate credit-event trajectories).
    """
    s = dlq.astype(str).str.strip().str.upper()
    s = s.replace({"": None, "NAN": None, "XX": "9", "R": "9"})
    return pd.to_numeric(s, errors="coerce").astype("Int64")


def _psa_age_basis(age: pd.Series) -> tuple[pd.Series, pd.Series]:
    """
    Piecewise-linear basis capturing the PSA prepayment shape.
    PSA assumes a linear ramp from month 1 through month 30, then flat.
      - age_ramp = min(age, 30)       # captures 0-30 ramp slope
      - age_post = max(age - 30, 0)   # captures any drift after seasoning
    """
    age_ramp = age.clip(upper=SDA_RAMP_END_MONTH)
    age_post = (age - SDA_RAMP_END_MONTH).clip(lower=0)
    return age_ramp, age_post


def _sda_age_basis(age: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Trapezoid basis capturing the SDA default hazard shape.
      - def_age_ramp    = linear in [0, 30]  (ramp-up region)
      - def_age_peak    = linear in [30, 60] (peak region; usually flat)
      - def_age_decline = linear in [60, 120] (decline region)
    After month 120 all three saturate, capturing the seasoned floor.
    Fitting separate coefficients on all three lets the data decide the
    shape; a default curve that really is flat in the peak zone will
    estimate a near-zero coefficient on def_age_peak.
    """
    def_age_ramp    = age.clip(upper=SDA_RAMP_END_MONTH)
    def_age_peak    = (age.clip(lower=SDA_RAMP_END_MONTH,
                                upper=SDA_PEAK_END_MONTH)
                       - SDA_RAMP_END_MONTH)
    def_age_decline = (age.clip(lower=SDA_PEAK_END_MONTH,
                                upper=SDA_DECLINE_END_MONTH)
                       - SDA_PEAK_END_MONTH)
    return def_age_ramp, def_age_peak, def_age_decline


def sda_benchmark_mdr(age_months: np.ndarray,
                      sda_multiplier: float = 1.0) -> np.ndarray:
    """Canonical 100% SDA monthly default rate. Delegates to src.sda."""
    return _sda_monthly_mdr(age_months, sda_multiplier)


def build_panel(
    orig: pd.DataFrame,
    perf: pd.DataFrame,
    market_rates: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Build the monthly modeling panel.

    Parameters
    ----------
    orig : DataFrame from load_freddie.load_all_raw(), origination side
    perf : DataFrame from load_freddie.load_all_raw(), performance side
    market_rates : optional DataFrame with columns [yyyymm, rate_pct].
        If None, will fetch via get_market_rate_series().
    """
    if market_rates is None:
        market_rates = get_market_rate_series()
    mkt = market_rates[["yyyymm", "rate_pct"]].rename(
        columns={"rate_pct": "market_rate_pct"})

    # Sort performance by (loan, month) — critical for the sequential logic
    perf = perf.sort_values(["loan_seq_num", "report_period"]).reset_index(drop=True)

    # --- Outcome flags ----------------------------------------------------
    perf["prepaid_this_month"] = (
        perf["zero_balance_code"] == ZBC_VOLUNTARY_PREPAY).astype(int)

    perf["defaulted_this_month"] = (
        perf["zero_balance_code"].isin(DEFAULT_ZBCS)).astype(int)

    # Keep the old name too for backward compatibility with existing code
    perf["credit_event_this_month"] = perf["defaulted_this_month"]

    # COMPETING-RISKS TARGET: exactly one of 0/1/2 per row.
    #   0 = active (loan survived this month)
    #   1 = prepaid (voluntary prepayment terminal event)
    #   2 = defaulted (credit-loss terminal event: ZBC 02/03/09)
    # This is the target for a multinomial logistic that jointly models
    # both hazards on the same exposure. It prevents the double-counting
    # that occurs when prepayment and default are modeled independently.
    perf["outcome_this_month"] = np.select(
        [perf["prepaid_this_month"] == 1,
         perf["defaulted_this_month"] == 1],
        [1, 2],
        default=0,
    ).astype(int)

    perf["dlq_num"] = _prep_dlq_numeric(perf["dlq_status"])
    perf["seriously_dlq"] = (
        perf["dlq_num"].fillna(0) >= DLQ_DEFAULT_THRESHOLD).astype(int)

    # Active at start of month = didn't terminate in a prior month.
    # The first row where zero_balance_code is non-empty is the terminal event;
    # all prior rows are 'active at start'. We include the terminal row itself
    # as an "exposure" for the hazard model.
    perf["terminated"] = (perf["zero_balance_code"].fillna("") != "").astype(int)

    # --- Merge in market rates -------------------------------------------
    perf = perf.merge(
        mkt, left_on="report_period", right_on="yyyymm", how="left"
    ).drop(columns=["yyyymm"])

    # --- Merge in loan-level covariates ----------------------------------
    covars = orig[LOAN_LEVEL_COVARIATES].copy()
    perf = perf.merge(covars, on="loan_seq_num", how="inner",
                      suffixes=("", "_orig"))

    # --- Derived features -------------------------------------------------
    # Rate incentive in percentage points:  positive = borrower could refi cheaper
    perf["rate_incentive_pp"] = perf["orig_rate"] - perf["market_rate_pct"]

    # Log loan size — heavy tail in dollar values
    perf["log_oupb"] = np.log(perf["oupb"])

    # Calendar year-month for seasonality or cohort effects if wanted
    perf["calendar_year"] = (perf["report_period"] // 100).astype("Int64")
    perf["calendar_month"] = (perf["report_period"] % 100).astype("Int64")

    # PSA-style age basis for prepayment hazard
    perf["age_ramp"], perf["age_post"] = _psa_age_basis(perf["loan_age"])

    # SDA-style age basis for default hazard — trapezoid shape.
    # Fit coefficients on all three pieces let the default curve take
    # whatever shape the data prefers, while retaining interpretability
    # in terms of the industry-standard SDA curve.
    (perf["def_age_ramp"],
     perf["def_age_peak"],
     perf["def_age_decline"]) = _sda_age_basis(perf["loan_age"])

    # Updated LTV proxy — critical default driver.
    # Ideal: current_upb / current_property_value, where property value
    # rolls forward with an HPI index. We don't have per-loan HPI, so use
    # original value (oupb / oltv * 100) as property value proxy, and
    # current_upb as the numerator. This captures amortization-driven
    # equity build-up, the dominant equity driver over 15-year terms.
    # A future extension would multiply the denominator by state-level HPI.
    # Guard against zero or missing oltv (sentinel already became NaN).
    with np.errstate(divide="ignore", invalid="ignore"):
        original_property_value = perf["oupb"] / (perf["oltv"] / 100.0)
        perf["current_ltv"] = (
            perf["current_upb"] / original_property_value * 100.0
        ).clip(lower=0, upper=200)
    # For terminated rows current_upb is 0; fill with last-observed value
    # so the covariate stays valid on the terminal-event row.
    perf["current_ltv"] = (
        perf.groupby("loan_seq_num")["current_ltv"]
            .ffill()
            .fillna(perf["oltv"].astype(float))
    )

    # --- Keep only columns needed for modeling ---------------------------
    panel_cols = [
        # Identifiers
        "loan_seq_num", "report_period", "calendar_year", "calendar_month",
        # Exposure / loan timing
        "loan_age", "remaining_months",
        # Outcomes (binary + multinomial)
        "prepaid_this_month", "defaulted_this_month",
        "credit_event_this_month",       # alias of defaulted_this_month
        "outcome_this_month",            # 0=active, 1=prepaid, 2=defaulted
        "seriously_dlq", "dlq_num", "zero_balance_code", "terminated",
        # Age bases for hazard modeling
        "age_ramp", "age_post",              # PSA-shape for prepayment
        "def_age_ramp", "def_age_peak", "def_age_decline",  # SDA-shape for default
        # Balance & rate dynamics
        "current_upb", "current_rate", "market_rate_pct", "rate_incentive_pp",
        "current_ltv",
        # Loan-level covariates
        "credit_score", "ocltv", "oltv", "odti", "oupb", "log_oupb",
        "orig_rate", "first_payment_date", "loan_purpose", "channel",
        "occupancy", "property_type", "state", "num_borrowers",
        "first_time_homebuyer", "num_units",
    ]
    panel = perf[panel_cols].reset_index(drop=True)

    return panel


def summarize_panel(panel: pd.DataFrame) -> None:
    """Print a sanity report after panel construction."""
    n_loans = panel["loan_seq_num"].nunique()
    n_rows = len(panel)
    print(f"\n  PANEL SUMMARY")
    print(f"  {'='*56}")
    print(f"  Loans:                      {n_loans:>10,}")
    print(f"  Loan-month observations:    {n_rows:>10,}")
    print(f"  Mean observations per loan: {n_rows/n_loans:>10.1f}")
    print(f"  Prepayments observed:       "
          f"{panel['prepaid_this_month'].sum():>10,}  "
          f"({panel['prepaid_this_month'].mean()*100:.3f}% of months)")
    print(f"  Defaults observed:          "
          f"{panel['defaulted_this_month'].sum():>10,}  "
          f"({panel['defaulted_this_month'].mean()*100:.3f}% of months)")
    print(f"  Competing-risk mix:         "
          f"active={ (panel['outcome_this_month']==0).sum():,}  "
          f"prepaid={(panel['outcome_this_month']==1).sum():,}  "
          f"defaulted={(panel['outcome_this_month']==2).sum():,}")
    print(f"  Report period range:        "
          f"{panel['report_period'].min()}  ..  {panel['report_period'].max()}")
    print(f"  Loan age range (months):    "
          f"{panel['loan_age'].min()}  ..  {panel['loan_age'].max()}")
    print(f"  Rate incentive range (pp):  "
          f"{panel['rate_incentive_pp'].min():.2f}  ..  "
          f"{panel['rate_incentive_pp'].max():.2f}")
    print(f"  Current LTV range:          "
          f"{panel['current_ltv'].min():.1f}%  ..  "
          f"{panel['current_ltv'].max():.1f}%")
    print(f"  Credit score range:         "
          f"{int(panel['credit_score'].min())}  ..  "
          f"{int(panel['credit_score'].max())}")

    # PSA ramp check — empirical prepayment rate by loan age
    print(f"\n  EMPIRICAL PREPAYMENT RATE BY LOAN AGE  (CPR, annualized)")
    age_bins = [0, 6, 12, 18, 24, 30, 36, 48, 60, 120, 200]
    prepay_ramp = (panel.groupby(pd.cut(panel["loan_age"],
                                        bins=age_bins, right=False),
                                 observed=False)
                         ["prepaid_this_month"]
                         .agg(["mean", "count"])
                         .dropna())
    prepay_ramp["cpr_annualized_pct"] = (
        (1 - (1 - prepay_ramp["mean"]) ** 12) * 100)
    prepay_ramp.columns = ["smm", "exposures", "cpr_ann_%"]
    print(prepay_ramp.to_string())

    # SDA curve check — empirical default rate by loan age vs 100% SDA
    print(f"\n  EMPIRICAL DEFAULT RATE BY LOAN AGE  (CDR, annualized) "
          f"vs 100% SDA benchmark")
    default_ramp = (panel.groupby(pd.cut(panel["loan_age"],
                                         bins=age_bins, right=False),
                                  observed=False)
                          ["defaulted_this_month"]
                          .agg(["mean", "count"])
                          .dropna())
    default_ramp["cdr_empirical_pct"] = (
        (1 - (1 - default_ramp["mean"]) ** 12) * 100)
    # 100% SDA benchmark at each retained bin's midpoint
    retained_mids = np.array([
        (iv.left + iv.right) / 2 for iv in default_ramp.index
    ])
    sda_mdr = sda_benchmark_mdr(retained_mids, sda_multiplier=1.0)
    default_ramp["cdr_100sda_%"] = (1 - (1 - sda_mdr) ** 12) * 100
    # Empirical / 100% SDA = portfolio's SDA speed multiplier
    default_ramp["sda_multiple"] = (
        default_ramp["cdr_empirical_pct"]
        / default_ramp["cdr_100sda_%"].where(
            default_ramp["cdr_100sda_%"] > 0, np.nan))
    default_ramp.columns = ["mdr", "exposures",
                            "cdr_empirical_%", "cdr_100sda_%",
                            "sda_multiple"]
    print(default_ramp[["exposures", "cdr_empirical_%",
                        "cdr_100sda_%", "sda_multiple"]].to_string())
    overall_sda = (default_ramp["cdr_empirical_%"].mean() /
                   default_ramp["cdr_100sda_%"].mean() * 100)
    print(f"\n  Portfolio-average SDA multiplier: ~{overall_sda:.0f}% SDA")
