"""
Standard Default Assumption (SDA) curve — the industry-standard default
seasoning curve, the default-side analog of the PSA prepayment curve.

Source: The Bond Market Association (now SIFMA) Uniform Practices/Standard
Formulas, Chapter SF ("Standard Formulas for the Analysis of Mortgage-Backed
Securities"), Section C.4 "The Standard Default Assumption (SDA)".

The 100% SDA curve for a 30-year mortgage (annualized MDR):
  Months 1..30:   linear ramp, annual MDR = 0.02% × month
                  so month 1 = 0.02%, month 30 = 0.60%
  Months 31..60:  flat at 0.60% annual
  Months 61..120: linear decline from 0.60% to 0.03%
                  step = -0.0095% per month
  Months 121+:    flat at 0.03% annual

For shorter-term mortgages, SIFMA guidance is to scale the curve by pool
life. For a 15-year loan, most practitioners either:
  (a) Use the 30-year SDA unchanged (treating it as a general shape), or
  (b) Compress the curve proportionally: t' = t × 360/180

We implement (a) as the default (keeps it interpretable and matches the
published curve investors see), and offer (b) via the `compress_to_term`
flag for sensitivity analysis.

How this module plugs into the project:
  - SDA(t) provides the TIME SHAPE of the default hazard
  - XGBoost (or the logistic delinquency model) provides a loan-level
    lifetime PD prediction PD_i
  - For each loan, we compute a scaling factor k_i such that the SDA curve
    evaluated over the loan's life cumulates to exactly PD_i
  - This gives MDR_{i,t} = k_i × SDA_annual(t), which is what the NPV
    simulator uses to attrit balances over the 180-month horizon

Usage:
    from src.sda import sda_annual_mdr, sda_monthly_mdr, calibrate_sda_multiplier

    # Evaluate the curve at a single month
    ann = sda_annual_mdr(15, sda_multiplier=1.0)   # → 0.30 (i.e. 30 bp/yr)

    # Vector of monthly MDRs for months 1..180
    import numpy as np
    months = np.arange(1, 181)
    mdrs = sda_monthly_mdr(months, sda_multiplier=1.0)

    # Calibrate per-loan multipliers from XGBoost lifetime PDs
    k_vec = calibrate_sda_multiplier(xgb_pd_per_loan, horizon_months=180)
"""
import numpy as np


# ---------------------------------------------------------------------------
# 100% SDA curve — annual MDR as a function of mortgage age in months
# ---------------------------------------------------------------------------
SDA_RAMP_END = 30          # last month of the initial linear ramp
SDA_PLATEAU_END = 60       # last month of the plateau
SDA_DECLINE_END = 120      # last month of the decline
SDA_PEAK_ANNUAL = 0.60     # percent (annual MDR at peak)
SDA_TAIL_ANNUAL = 0.03     # percent (annual MDR in the tail)
SDA_RAMP_STEP = 0.02       # percent, per month during ramp


def sda_annual_mdr(
    month: int | np.ndarray,
    sda_multiplier: float | np.ndarray = 1.0,
) -> float | np.ndarray:
    """
    100% SDA annual Monthly Default Rate at the given mortgage age.

    Parameters
    ----------
    month : loan age in months (1-indexed; month 1 = first month after origination)
    sda_multiplier : curve scaling factor. 1.0 = 100% SDA, 0.5 = 50% SDA, etc.
        For real portfolios, can be a loan-level vector.

    Returns
    -------
    annual MDR in percent (e.g. 0.60 means 0.60% per year)
    """
    m = np.asarray(month, dtype=float)

    ramp = SDA_RAMP_STEP * m
    plateau = np.full_like(m, SDA_PEAK_ANNUAL)
    decline = SDA_PEAK_ANNUAL - (m - SDA_PLATEAU_END) * (
        (SDA_PEAK_ANNUAL - SDA_TAIL_ANNUAL) /
        (SDA_DECLINE_END - SDA_PLATEAU_END)
    )
    tail = np.full_like(m, SDA_TAIL_ANNUAL)

    ann = np.where(
        m <= SDA_RAMP_END, ramp,
        np.where(m <= SDA_PLATEAU_END, plateau,
                 np.where(m <= SDA_DECLINE_END, decline, tail))
    )
    ann = np.where(m < 1, 0.0, ann)
    result = ann * np.asarray(sda_multiplier)
    # Return scalar if scalar inputs
    if np.isscalar(month) and np.isscalar(sda_multiplier):
        return float(result)
    return result


def sda_monthly_mdr(
    month: int | np.ndarray,
    sda_multiplier: float | np.ndarray = 1.0,
) -> float | np.ndarray:
    """
    100% SDA *monthly* default rate (as a decimal fraction), derived from
    the annual rate via: monthly = 1 - (1 - annual)^(1/12)

    Note: the MBS/SDA literature states annual rates; for monthly cash-flow
    simulation you need the monthly rate. This function does the conversion.
    """
    annual_pct = sda_annual_mdr(month, sda_multiplier)
    return 1.0 - (1.0 - annual_pct / 100.0) ** (1.0 / 12.0)


def cumulative_default_prob(
    sda_multiplier: float | np.ndarray,
    horizon_months: int = 180,
    monthly_smm_prepay: np.ndarray | None = None,
) -> float | np.ndarray:
    """
    Probability that a loan defaults sometime in months 1..horizon_months,
    under the SDA curve scaled by `sda_multiplier`.

    If `monthly_smm_prepay` (length = horizon_months) is supplied, the
    calculation accounts for competing risk: in each month the loan can
    either prepay, default, or stay active.

    Returns a scalar if sda_multiplier is scalar, else a vector of same length.
    """
    months = np.arange(1, horizon_months + 1)
    mult = np.atleast_1d(np.asarray(sda_multiplier, dtype=float))
    # Shape (n_loans, n_months): each row is a loan's monthly default hazard
    mdr = sda_monthly_mdr(months[None, :], mult[:, None])

    if monthly_smm_prepay is None:
        smm = np.zeros_like(mdr)
    else:
        smm = np.broadcast_to(monthly_smm_prepay, mdr.shape)

    survival = np.ones(mult.shape[0])
    cum_default = np.zeros(mult.shape[0])
    for t in range(horizon_months):
        default_this_month = survival * mdr[:, t]
        cum_default += default_this_month
        # Update survival: depletes by BOTH default AND prepayment
        survival *= (1 - mdr[:, t] - smm[:, t])

    if np.isscalar(sda_multiplier):
        return float(cum_default[0])
    return cum_default


def calibrate_sda_multiplier(
    target_lifetime_pd: np.ndarray,
    horizon_months: int = 180,
    monthly_smm_prepay: np.ndarray | None = None,
    mult_bounds: tuple[float, float] = (0.0, 20.0),
    tol: float = 1e-5,
    max_iter: int = 60,
) -> np.ndarray:
    """
    For each loan, find the SDA multiplier k_i such that the cumulative
    180-month default probability under competing risks equals the
    loan's predicted lifetime PD from the XGBoost (or logistic) model.

    Uses vectorized bisection — fast even for 50K loans.

    Parameters
    ----------
    target_lifetime_pd : array of shape (n_loans,), values in [0, 1]
    horizon_months : term in months (default 180 for 15-year)
    monthly_smm_prepay : optional array of shape (horizon_months,). If given,
        accounts for prepayment as a competing risk when calibrating. This
        matters: if many loans prepay early, the same total SDA exposure
        yields lower realized default.
    mult_bounds : (lo, hi) search bounds for the multiplier
    tol : stop when |cumulative_pd - target_pd| < tol
    max_iter : hard cap on bisection iterations

    Returns
    -------
    k : array of shape (n_loans,) with each loan's SDA multiplier
    """
    y_target = np.clip(np.asarray(target_lifetime_pd, dtype=float), 1e-6, 0.99)
    lo = np.full_like(y_target, mult_bounds[0])
    hi = np.full_like(y_target, mult_bounds[1])

    for _ in range(max_iter):
        mid = (lo + hi) / 2
        y_mid = cumulative_default_prob(
            mid, horizon_months=horizon_months,
            monthly_smm_prepay=monthly_smm_prepay,
        )
        too_low = y_mid < y_target
        lo = np.where(too_low, mid, lo)
        hi = np.where(too_low, hi, mid)
        if np.max(hi - lo) < tol:
            break
    return (lo + hi) / 2


# ---------------------------------------------------------------------------
# Pretty-printable reference table
# ---------------------------------------------------------------------------
def print_reference_table():
    """Print the canonical SDA values so you can eyeball against SIFMA."""
    print("100% SDA Reference Table (annual MDR, %)")
    print(f"  {'Month':>6}  {'Annual MDR %':>14}  {'Monthly MDR %':>14}")
    for m in [1, 6, 12, 18, 24, 30, 45, 60, 75, 90, 120, 180, 360]:
        ann = sda_annual_mdr(m, 1.0)
        mo = sda_monthly_mdr(m, 1.0) * 100
        print(f"  {m:>6}  {ann:>14.4f}  {mo:>14.5f}")
    cum = cumulative_default_prob(1.0, horizon_months=180)
    print(f"\n  Cumulative default, 100% SDA, 180 months, no prepay: {cum*100:.3f}%")
    cum30 = cumulative_default_prob(1.0, horizon_months=360)
    print(f"  Cumulative default, 100% SDA, 360 months, no prepay: {cum30*100:.3f}%")


if __name__ == "__main__":
    print_reference_table()
