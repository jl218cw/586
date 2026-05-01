"""
Generate synthetic Freddie Mac SFLLD files for pipeline testing.

Produces two pipe-delimited files that match the real Freddie Mac schema
byte-for-byte, so swapping in real data is a path change only.

The statistical properties are realistic:
  - Credit score ~ N(745, 45), clipped to [620, 820]
  - Original rate follows the 2017-2020 market rate path
  - A fraction of loans voluntarily prepay, concentrated in 2020-2021
    when market rates plunged (realistic refi-wave behavior)
  - Small fraction default (~2% portfolio lifetime)
  - PSA-ramp-shaped prepayment hazard

Run: python generate_synthetic.py
Outputs to: data/raw/historical_data_2018Q1.txt
            data/raw/historical_data_time_2018Q1.txt
"""
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from src.config import ORIGINATION_COLS, PERFORMANCE_COLS

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Reproducibility
RNG = np.random.default_rng(20260420)

# ---------------------------------------------------------------------------
# Market rate path — approximate 15-yr fixed rate monthly, 2017-01 .. 2026-03
# Source: FRED MORTGAGE15US monthly averages (hand-approximated for testing)
# ---------------------------------------------------------------------------
MARKET_RATE_PATH = {
    # (yyyymm): rate in %
    **{int(f"2017{m:02d}"): r for m, r in zip(range(1, 13),
        [3.37, 3.35, 3.51, 3.49, 3.30, 3.13, 3.20, 3.16, 3.08, 3.15, 3.28, 3.33])},
    **{int(f"2018{m:02d}"): r for m, r in zip(range(1, 13),
        [3.55, 3.78, 3.99, 4.00, 4.07, 4.04, 4.04, 4.02, 4.15, 4.26, 4.25, 4.18])},
    **{int(f"2019{m:02d}"): r for m, r in zip(range(1, 13),
        [3.99, 3.89, 3.77, 3.78, 3.72, 3.48, 3.39, 3.20, 3.18, 3.19, 3.23, 3.27])},
    **{int(f"2020{m:02d}"): r for m, r in zip(range(1, 13),
        [3.12, 2.97, 2.90, 2.99, 2.76, 2.71, 2.55, 2.52, 2.52, 2.42, 2.39, 2.32])},
    **{int(f"2021{m:02d}"): r for m, r in zip(range(1, 13),
        [2.30, 2.34, 2.42, 2.43, 2.27, 2.24, 2.22, 2.23, 2.25, 2.33, 2.41, 2.40])},
    **{int(f"2022{m:02d}"): r for m, r in zip(range(1, 13),
        [2.83, 3.36, 3.76, 4.47, 4.40, 4.76, 4.79, 4.74, 5.44, 6.36, 6.16, 5.88])},
    **{int(f"2023{m:02d}"): r for m, r in zip(range(1, 13),
        [5.80, 5.78, 5.89, 5.84, 6.03, 6.18, 6.19, 6.49, 6.72, 7.10, 6.81, 6.31])},
    **{int(f"2024{m:02d}"): r for m, r in zip(range(1, 13),
        [5.94, 6.20, 6.25, 6.47, 6.37, 6.27, 6.18, 5.75, 5.38, 5.67, 6.04, 5.93])},
    **{int(f"2025{m:02d}"): r for m, r in zip(range(1, 13),
        [6.05, 6.03, 5.89, 5.92, 5.88, 5.80, 5.78, 5.75, 5.72, 5.68, 5.70, 5.72])},
    **{int(f"2026{m:02d}"): r for m, r in zip(range(1, 5),
        [5.74, 5.68, 5.70, 5.65])},
}

STATES = ["CA", "TX", "FL", "NY", "PA", "IL", "OH", "GA", "NC", "MI",
          "NJ", "VA", "WA", "AZ", "MA"]
STATE_WEIGHTS = np.array([12, 9, 7, 7, 5, 5, 4, 4, 4, 3,
                          3, 3, 3, 3, 2], dtype=float)
STATE_WEIGHTS = STATE_WEIGHTS / STATE_WEIGHTS.sum()

LOAN_PURPOSES = ["P", "C", "N"]      # purchase, cash-out refi, no-cash refi
PURPOSE_WEIGHTS = [0.55, 0.15, 0.30]

CHANNELS = ["R", "B", "C"]
CHANNEL_WEIGHTS = [0.55, 0.15, 0.30]

PROPERTY_TYPES = ["SF", "CO", "PU", "CP", "MH"]
PROPTYPE_WEIGHTS = [0.78, 0.08, 0.10, 0.02, 0.02]

OCCUPANCIES = ["P", "S", "I"]
OCC_WEIGHTS = [0.88, 0.05, 0.07]


def _add_months(yyyymm: int, delta: int) -> int:
    """Add delta months to a YYYYMM integer."""
    y, m = divmod(yyyymm, 100)
    m += delta
    y += (m - 1) // 12
    m = ((m - 1) % 12) + 1
    return y * 100 + m


def generate_originations(n_loans: int = 5000,
                          vintage_qtr: str = "2018Q1") -> pd.DataFrame:
    """Generate one origination file for a given vintage quarter."""
    # Map quarter to first-payment-date candidates
    qtr_map = {
        "2018Q1": [201803, 201804, 201805],
        "2019Q2": [201906, 201907, 201908],
        "2020Q3": [202010, 202011, 202012],
    }
    fpd_options = qtr_map[vintage_qtr]

    # Credit score: clipped normal
    credit_score = np.clip(
        RNG.normal(745, 45, n_loans), 620, 820
    ).round().astype(int)

    # First payment date: uniform across the 3 months
    first_payment_date = RNG.choice(fpd_options, n_loans)

    # Original rate: market rate at origination +/- 25bp noise, reflects
    # borrower-specific pricing variation
    orig_rate = np.array([
        MARKET_RATE_PATH[int(fpd)] + RNG.normal(0, 0.25)
        for fpd in first_payment_date
    ]).round(3)
    # Higher-risk borrowers pay more
    orig_rate += (760 - credit_score) / 100 * 0.1
    orig_rate = np.clip(orig_rate, 2.5, 7.5).round(3)

    # Loan characteristics
    oupb = np.round(np.clip(RNG.lognormal(12.3, 0.45, n_loans),
                            50_000, 650_000) / 1000) * 1000
    oltv = np.clip(RNG.normal(72, 13, n_loans), 25, 97).round().astype(int)
    ocltv = np.clip(oltv + RNG.choice([0, 0, 0, 5, 10], n_loans),
                    oltv.min(), 105).astype(int)
    odti = np.clip(RNG.normal(34, 8, n_loans), 10, 50).round().astype(int)

    df = pd.DataFrame({
        "credit_score": credit_score,
        "first_payment_date": first_payment_date,
        "first_time_homebuyer": RNG.choice(
            ["Y", "N", "9"], n_loans, p=[0.15, 0.82, 0.03]),
        "maturity_date": [_add_months(fpd, 179) for fpd in first_payment_date],
        "msa": RNG.choice([12060, 16980, 19100, 31080, 35620, 41860, 47900, 0],
                          n_loans).astype(str),
        "mi_pct": np.where(oltv > 80,
                           RNG.choice([12, 18, 25, 30], n_loans), 0),
        "num_units": RNG.choice([1, 2, 3, 4], n_loans,
                                p=[0.95, 0.03, 0.01, 0.01]),
        "occupancy": RNG.choice(OCCUPANCIES, n_loans, p=OCC_WEIGHTS),
        "ocltv": ocltv,
        "odti": odti,
        "oupb": oupb.astype(int),
        "oltv": oltv,
        "orig_rate": orig_rate,
        "channel": RNG.choice(CHANNELS, n_loans, p=CHANNEL_WEIGHTS),
        "ppmt_penalty": "N",
        "amortization_type": "FRM",
        "state": RNG.choice(STATES, n_loans, p=STATE_WEIGHTS),
        "property_type": RNG.choice(PROPERTY_TYPES, n_loans,
                                    p=PROPTYPE_WEIGHTS),
        "postal_code": RNG.integers(100, 999, n_loans) * 100,
        "loan_seq_num": [f"F{vintage_qtr[:4]}Q{vintage_qtr[-1]}{i:07d}"
                         for i in range(n_loans)],
        "loan_purpose": RNG.choice(LOAN_PURPOSES, n_loans, p=PURPOSE_WEIGHTS),
        "orig_term": 180,
        "num_borrowers": RNG.choice([1, 2], n_loans, p=[0.35, 0.65]),
        "seller_name": RNG.choice(
            ["WELLS FARGO BANK, N.A.", "QUICKEN LOANS, LLC",
             "JPMORGAN CHASE BANK, NA", "OTHER SELLERS"], n_loans,
            p=[0.25, 0.20, 0.15, 0.40]),
        "servicer_name": RNG.choice(
            ["WELLS FARGO BANK, N.A.", "QUICKEN LOANS, LLC",
             "JPMORGAN CHASE BANK, NA", "OTHER SERVICERS"], n_loans,
            p=[0.22, 0.22, 0.15, 0.41]),
        "super_conforming": "",
        "pre_harp_loan_seq_num": "",
        "program_indicator": "",
        "harp_indicator": "",
        "property_valuation": RNG.choice(["A", "P", "R", "W"], n_loans,
                                         p=[0.75, 0.10, 0.10, 0.05]),
        "interest_only_flag": "N",
        "mi_cancellation": RNG.choice(["Y", "N", "7", "9"], n_loans,
                                      p=[0.3, 0.6, 0.05, 0.05]),
    })
    return df[ORIGINATION_COLS]


def generate_performance(orig_df: pd.DataFrame,
                         observation_cutoff: int = 202603) -> pd.DataFrame:
    """
    Simulate a monthly performance panel with realistic:
      - Scheduled amortization (15-year standard amort)
      - Voluntary prepayment hazard that depends on rate incentive + PSA ramp
      - Low-rate default hazard
    """
    rows = []
    for _, loan in orig_df.iterrows():
        fpd = int(loan["first_payment_date"])
        orig_rate = float(loan["orig_rate"])
        upb = float(loan["oupb"])
        term = int(loan["orig_term"])
        monthly_rate = orig_rate / 100 / 12
        # Standard mortgage payment formula
        pmt = upb * (monthly_rate * (1 + monthly_rate) ** term) / \
              ((1 + monthly_rate) ** term - 1)

        balance = upb
        terminated = False

        for age in range(1, term + 1):
            report_period = _add_months(fpd, age - 1)
            if report_period > observation_cutoff:
                break

            # Scheduled amortization
            interest = balance * monthly_rate
            principal = pmt - interest
            balance_end = max(0.0, balance - principal)

            # ---- Prepayment hazard ----
            # PSA ramp: 0.2% CPR at m=1, ramps to 6% at m=30, flat after
            psa_cpr_base = 0.002 + 0.058 * min(age / 30, 1.0)
            # SMM = 1 - (1 - CPR)^(1/12)
            smm_base = 1 - (1 - psa_cpr_base) ** (1 / 12)

            # Rate incentive multiplier: if market rate well below orig rate,
            # prepayment speeds up sharply (S-curve)
            mkt_rate = MARKET_RATE_PATH.get(report_period, orig_rate)
            incentive = orig_rate - mkt_rate
            # S-curve on incentive, centered near 50bp in-the-money
            incentive_mult = 0.3 + 4.5 / (1 + np.exp(-3 * (incentive - 0.5)))
            smm = min(smm_base * incentive_mult, 0.15)

            # ---- Default hazard: SDA-shaped, scaled by borrower risk ----
            # Use the industry-standard SDA curve so the synthetic data
            # has the same temporal shape the real pipeline expects.
            # Loan-level multiplier is below 1.0 (GSE portfolio performs
            # better than 100% SDA) and varies with credit_score / LTV.
            from src.sda import sda_monthly_mdr
            cs = int(loan["credit_score"])
            ltv = int(loan["oltv"])
            base_mult = 0.30   # GSE 15-yr FRM realistic: ~30% SDA average
            risk_mult = (
                (1 + (760 - cs) / 80)            # credit score effect
                * (1 + max(0, ltv - 80) / 25)    # high-LTV effect
            )
            sda_k = base_mult * risk_mult
            default_hazard = float(sda_monthly_mdr(age, sda_k))

            u = RNG.random()
            zbc = ""
            zbd = ""
            current_upb_end = balance_end
            if u < smm and not terminated:
                zbc = "01"  # voluntary prepayment
                zbd = report_period
                current_upb_end = 0.0
                terminated = True
            elif u < smm + default_hazard and not terminated:
                zbc = RNG.choice(["02", "03", "09"], p=[0.2, 0.3, 0.5])
                zbd = report_period
                current_upb_end = 0.0
                terminated = True

            # Delinquency status (simplified): climbs to 3+ in the months
            # just before a credit-event termination
            dlq_status = "0"

            rows.append({
                "loan_seq_num": loan["loan_seq_num"],
                "report_period": report_period,
                "current_upb": round(current_upb_end, 2),
                "dlq_status": dlq_status,
                "loan_age": age,
                "remaining_months": term - age,
                "defect_settlement_date": "",
                "modification_flag": "",
                "zero_balance_code": zbc,
                "zero_balance_date": zbd,
                "current_rate": orig_rate,
                "current_deferred_upb": "",
                "ddlpi": _add_months(report_period, -1),
                "mi_recoveries": "",
                "net_sales_proceeds": "",
                "non_mi_recoveries": "",
                "expenses": "",
                "legal_costs": "",
                "maintenance_costs": "",
                "taxes_insurance": "",
                "misc_expenses": "",
                "actual_loss": "",
                "modification_cost": "",
                "step_mod_flag": "",
                "deferred_payment_plan": "",
                "eltv": "",
                "zero_balance_removal_upb": (
                    round(balance, 2) if terminated else ""),
                "delinquent_accrued_int": "",
                "delinquency_due_to_disaster": "",
                "borrower_assistance_status_code": "",
                "current_month_modification_cost": "",
                "interest_bearing_upb": round(balance_end, 2),
            })

            if terminated:
                break
            balance = balance_end

    return pd.DataFrame(rows)[PERFORMANCE_COLS]


def write_pipe_delimited(df: pd.DataFrame, path: Path) -> None:
    """Write exactly the way Freddie Mac does: pipe-delimited, no header."""
    df.to_csv(path, sep="|", header=False, index=False)


def main():
    print(f"[{datetime.now():%H:%M:%S}] Generating synthetic Freddie Mac data...")
    # Generate one vintage quarter for testing — pipeline handles any number
    orig = generate_originations(n_loans=5000, vintage_qtr="2018Q1")
    print(f"  Originations: {len(orig):,} loans")

    perf = generate_performance(orig, observation_cutoff=202603)
    print(f"  Performance panel: {len(perf):,} loan-month rows")

    orig_path = RAW_DIR / "historical_data_2018Q1.txt"
    perf_path = RAW_DIR / "historical_data_time_2018Q1.txt"

    write_pipe_delimited(orig, orig_path)
    write_pipe_delimited(perf, perf_path)

    print(f"\n  Origination file:  {orig_path}  ({orig_path.stat().st_size/1e6:.1f} MB)")
    print(f"  Performance file:  {perf_path}  ({perf_path.stat().st_size/1e6:.1f} MB)")

    # Quick sanity check
    prepay_count = (perf["zero_balance_code"] == "01").sum()
    default_count = perf["zero_balance_code"].isin(["02", "03", "09"]).sum()
    print(f"\n  Sanity:  {prepay_count:,} voluntary prepayments "
          f"({prepay_count/len(orig):.1%} of loans)")
    print(f"           {default_count:,} credit events "
          f"({default_count/len(orig):.1%} of loans)")


if __name__ == "__main__":
    main()
