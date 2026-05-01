"""
Forward cash flow simulation for NPV-based loan pricing optimization.

All three risk functions depend on APR:
  1. PREPAYMENT (estimated):  logistic on rate_incentive = APR - market_rate
  2. DEFAULT (assumed):       SDA(t) × k_i × exp(δ·(APR - R_base))
  3. RESPONSE (assumed):      1 / (1 + exp(γ·(APR - R_mkt - s)))

Citations for assumed parameters (use in your report):
  Default sensitivity (δ):
    Deng, Quigley & Van Order (2000). "Mortgage Terminations, Heterogeneity
    and the Exercise of Mortgage Options." Econometrica, 68(2).
    δ ≈ 0.10–0.18 (10–18% PD increase per 100bp rate rise).

  Response rate (γ, s):
    Allen, Clark & Houde (2019). "Search Frictions and Market Power in
    Negotiated-Price Markets." JPE, 127(4).
    γ ≈ 3–5 per pp, s ≈ 0.5pp.
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Callable

from src.sda import sda_monthly_mdr


@dataclass
class EconomicAssumptions:
    """All assumed parameters with defensible defaults and citations."""
    # Cost / discount
    cost_of_funds_annual: float = 0.045      # 10yr Tsy + 30bp
    discount_rate_annual: float = 0.05
    origination_cost: float = 10_000.0       # MBA Quarterly Report
    lgd: float = 0.25                        # GSE post-2010 standard

    # Default: MDR(t, APR) = SDA(t) × k_i × exp(δ·(APR - R_base))
    # δ=0.15 → 15% PD increase per 100bp. Cite Deng et al. (2000).
    default_apr_sensitivity: float = 0.15

    # Response: Resp = 1 / (1 + exp(γ·(APR - R_mkt - s)))
    # γ=4, s=0.5 → 88% acceptance at market, 50% at market+50bp, 12% at market+100bp
    # Cite Allen, Clark & Houde (2019).
    response_gamma: float = 4.0
    response_shift: float = 0.5

    horizon_months: int = 180


def default_rate_monthly(loan_age, apr_pct, market_rate_orig_pct,
                         sda_multiplier, assumptions):
    """MDR(t, APR) = SDA(t) × k_i × exp(δ·(APR - R_base))"""
    base_mdr = sda_monthly_mdr(loan_age, sda_multiplier)
    stress = np.exp(assumptions.default_apr_sensitivity
                    * (apr_pct - market_rate_orig_pct))
    return base_mdr * stress


def response_rate(apr_pct, market_rate_pct, assumptions):
    """Resp(APR) = 1 / (1 + exp(γ·(APR - R_mkt - s)))"""
    spread = apr_pct - market_rate_pct - assumptions.response_shift
    return 1.0 / (1.0 + np.exp(assumptions.response_gamma * spread))


def simulate_loan_npv(loan_amount, apr_pct, sda_multiplier,
                      monthly_smm_prepay, market_rate_orig_pct,
                      assumptions=EconomicAssumptions()):
    """Simulate monthly cash flows and return NPV dict."""
    T = assumptions.horizon_months
    mr = apr_pct / 100 / 12
    md = (1 + assumptions.discount_rate_annual) ** (1/12) - 1
    mc = (1 + assumptions.cost_of_funds_annual) ** (1/12) - 1

    pmt = loan_amount * (mr * (1+mr)**T) / ((1+mr)**T - 1)
    months = np.arange(1, T+1)
    mdr = default_rate_monthly(months, apr_pct, market_rate_orig_pct,
                               sda_multiplier, assumptions)
    smm = np.clip(monthly_smm_prepay[:T], 0, 0.95)

    balance, survival, total_pv = loan_amount, 1.0, 0.0
    for t in range(T):
        if balance < 0.01:
            break
        interest = balance * mr
        principal = min(pmt - interest, balance)
        net_margin = balance * (mr - mc)
        exp_loss = balance * mdr[t] * assumptions.lgd
        exp_cf = survival * (net_margin + principal - exp_loss)
        total_pv += exp_cf / (1 + md) ** (t + 1)
        survival *= max(0.0, 1 - mdr[t] - smm[t])
        balance = max(0.0, balance - principal)

    npv = total_pv - assumptions.origination_cost
    resp = response_rate(apr_pct, market_rate_orig_pct, assumptions)
    return {
        "apr_pct": apr_pct,
        "npv_dollar": npv,
        "npv_per_dollar": npv / loan_amount,
        "expected_response": float(resp),
        "unconditional_npv": float(resp) * npv,
    }


def sweep_apr_brackets(loan_amount, sda_multiplier, market_rate_pct,
                       smm_builder, apr_grid=None,
                       assumptions=EconomicAssumptions()):
    """
    Evaluate NPV across APR candidates for one loan.

    smm_builder: callable(apr_pct) → 180-month SMM array from fitted model.
    Returns DataFrame sorted by unconditional_npv descending.
    """
    if apr_grid is None:
        apr_grid = np.arange(max(market_rate_pct - 0.50, 1.0),
                             market_rate_pct + 2.01, 0.25)
    results = []
    for apr in apr_grid:
        r = simulate_loan_npv(loan_amount, apr, sda_multiplier,
                              smm_builder(apr), market_rate_pct, assumptions)
        results.append(r)
    return pd.DataFrame(results).sort_values("unconditional_npv",
                                            ascending=False).reset_index(drop=True)
