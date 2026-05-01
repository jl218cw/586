"""
Freddie Mac Single-Family Loan-Level Dataset (SFLLD) configuration.

Schema based on the SFLLD General User Guide (current release).
Files are pipe-delimited ('|'), no header row, no quoting.
Source: https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset
"""

# =============================================================================
# ORIGINATION FILE SCHEMA (32 fields, one row per loan)
# =============================================================================
ORIGINATION_COLS = [
    "credit_score",              # 1.  3-digit FICO, 9999 = NA
    "first_payment_date",        # 2.  YYYYMM
    "first_time_homebuyer",      # 3.  Y / N / 9
    "maturity_date",             # 4.  YYYYMM
    "msa",                       # 5.  MSA code or blank
    "mi_pct",                    # 6.  Mortgage insurance %
    "num_units",                 # 7.  1-4
    "occupancy",                 # 8.  P=primary, I=investor, S=second
    "ocltv",                     # 9.  Original combined LTV
    "odti",                      # 10. Original DTI
    "oupb",                      # 11. Original unpaid principal balance
    "oltv",                      # 12. Original LTV
    "orig_rate",                 # 13. Original interest rate (%)
    "channel",                   # 14. R=retail, B=broker, C=correspondent, T=TPO
    "ppmt_penalty",              # 15. Y / N
    "amortization_type",         # 16. FRM / ARM
    "state",                     # 17. Property state (2-char)
    "property_type",             # 18. SF/CO/CP/MH/PU
    "postal_code",               # 19. 3-digit ZIP prefix
    "loan_seq_num",              # 20. Loan ID (merge key)
    "loan_purpose",              # 21. P=purchase, C=cash-out refi, N=no-cash refi
    "orig_term",                 # 22. Original loan term in months (180 = 15-yr)
    "num_borrowers",             # 23. 1 / 2 / ...
    "seller_name",               # 24. Free text
    "servicer_name",             # 25. Free text
    "super_conforming",          # 26. Y / blank
    "pre_harp_loan_seq_num",     # 27. Link to pre-HARP loan if applicable
    "program_indicator",         # 28. H=HARP / F=HFA / blank
    "harp_indicator",            # 29. Y / blank
    "property_valuation",        # 30. A=appraisal, P=PIW, R=GSE-waiver, W=ACE
    "interest_only_flag",        # 31. Always N in standard dataset
    "mi_cancellation",           # 32. Y / N / 7 / 9
]

# =============================================================================
# MONTHLY PERFORMANCE FILE SCHEMA (32 fields, one row per loan-month)
# =============================================================================
PERFORMANCE_COLS = [
    "loan_seq_num",              # 1.  Loan ID (merge key)
    "report_period",             # 2.  YYYYMM of monthly reporting period
    "current_upb",               # 3.  Current actual UPB
    "dlq_status",                # 4.  Delinquency status: 0,1,2,3+,... or R,XX
    "loan_age",                  # 5.  Months since first payment date
    "remaining_months",          # 6.  Remaining months to legal maturity
    "defect_settlement_date",    # 7.  YYYYMM or blank
    "modification_flag",         # 8.  Y / blank
    "zero_balance_code",         # 9.  01=prepaid, 02=3rd party sale, 03=short sale,
                                 #     06=repurchase, 09=REO, 15=NPL sale, 96=removal
    "zero_balance_date",         # 10. YYYYMM of terminal event
    "current_rate",              # 11. Current interest rate (%)
    "current_deferred_upb",      # 12. For modified loans
    "ddlpi",                     # 13. Due date of last paid installment YYYYMM
    "mi_recoveries",             # 14. $
    "net_sales_proceeds",        # 15. $ or 'C' = covered
    "non_mi_recoveries",         # 16. $
    "expenses",                  # 17. $
    "legal_costs",               # 18. $
    "maintenance_costs",         # 19. $
    "taxes_insurance",           # 20. $
    "misc_expenses",             # 21. $
    "actual_loss",               # 22. $ (computed loss)
    "modification_cost",         # 23. $
    "step_mod_flag",             # 24. Y / blank
    "deferred_payment_plan",     # 25. Flag for forbearance
    "eltv",                      # 26. Estimated current LTV (HPI-updated)
    "zero_balance_removal_upb",  # 27. UPB at zero-balance event
    "delinquent_accrued_int",    # 28. $
    "delinquency_due_to_disaster", # 29. Y / blank
    "borrower_assistance_status_code", # 30. F=forbearance, R=repayment, T=trial mod, blank
    "current_month_modification_cost", # 31. $
    "interest_bearing_upb",      # 32. UPB excluding deferred amounts
]

# =============================================================================
# FILTER CONSTANTS
# =============================================================================

# 15-year fixed-rate mortgage originations from 2017-2020
# Why this window: old enough for PSA ramp to fully develop (>60 months observed),
# spans 2020-2021 refi boom (huge rate incentive) + 2022-2025 rising-rate era
# (prepayment burnout), so the regression can identify the incentive response.
TARGET_ORIG_TERM = 180          # 15 years x 12 months
TARGET_AMORT_TYPE = "FRM"
TARGET_VINTAGE_MIN = 201701     # Jan 2017 first payment
TARGET_VINTAGE_MAX = 202012     # Dec 2020 first payment

# =============================================================================
# ZERO BALANCE CODE SEMANTICS
# =============================================================================
ZBC_VOLUNTARY_PREPAY = "01"
ZBC_THIRD_PARTY_SALE = "02"
ZBC_SHORT_SALE_CO = "03"
ZBC_REPURCHASE = "06"
ZBC_REO = "09"
ZBC_NPL_SALE = "15"
ZBC_REMOVAL = "96"

# Credit events that count as "default" (terminal, due to credit deterioration)
DEFAULT_ZBCS = {ZBC_THIRD_PARTY_SALE, ZBC_SHORT_SALE_CO, ZBC_REO}

# Delinquency status threshold for "default" when loan is still active
# (Basel-style: 90+ days past due = 3+ missed payments)
DLQ_DEFAULT_THRESHOLD = 3

# =============================================================================
# SDA (Standard Default Assumption) curve — industry benchmark for defaults
# =============================================================================
# Published by the Bond Market Association. 100% SDA is defined as:
#   Month  1: CDR =  0.02%
#   Months 1-30:   linear ramp from 0.02% to 0.60%
#   Months 30-60:  flat at 0.60%
#   Months 60-120: linear decline from 0.60% to 0.03%
#   Months 120+:   flat at 0.03%
# CDR = annualized default rate. Convert to monthly MDR via:
#   MDR = 1 - (1 - CDR)^(1/12)
# We use this as a (a) benchmark to validate our fitted default curve,
# and (b) a natural basis for a piecewise-linear age spline.
SDA_RAMP_END_MONTH = 30         # Peak default zone starts here
SDA_PEAK_END_MONTH = 60         # Decline starts here
SDA_DECLINE_END_MONTH = 120     # Mature seasoning by here
SDA_PEAK_CDR = 0.0060           # 0.60% annual at peak (100% SDA)
SDA_FLOOR_CDR = 0.0003          # 0.03% annual floor (100% SDA)

# =============================================================================
# DATA TYPE MAP (applied after reading as strings)
# =============================================================================
# We read the raw files as strings first to handle the many sentinel values
# (9999, 999, empty), then coerce with explicit NaN handling.
NUMERIC_ORIG_COLS = ["credit_score", "mi_pct", "num_units", "ocltv", "odti",
                     "oupb", "oltv", "orig_rate", "orig_term", "num_borrowers"]

NUMERIC_PERF_COLS = ["current_upb", "loan_age", "remaining_months",
                     "current_rate", "current_deferred_upb", "mi_recoveries",
                     "non_mi_recoveries", "expenses", "actual_loss", "eltv",
                     "zero_balance_removal_upb", "interest_bearing_upb"]

# Sentinel values Freddie Mac uses for "not available"
NA_SENTINELS = {"9999", "999", "", " ", "NA", "N/A"}
