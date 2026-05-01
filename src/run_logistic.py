"""
Prepayment Logistic Regression — Estimation and in-sample diagnostics.
TSM model for IDS/Math 586 final project.
Train: 2017 + 2018 + 2020 vintages

Usage: python -m src.run_logistic
"""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, statsmodels.api as sm, json
from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve
from pathlib import Path

OUT = Path("results/logistic"); OUT.mkdir(parents=True, exist_ok=True)

# ── 1. Load panel and restrict to at-risk observations ──
panel = pd.read_parquet("data/processed/panel_monthly.parquet")
panel = panel.sort_values(["loan_seq_num","report_period"])
panel["cum_terminated"] = panel.groupby("loan_seq_num")["terminated"].cumsum().shift(1).fillna(0)
at_risk = panel[panel["cum_terminated"]==0].copy()
at_risk["rate_incentive_sq"] = at_risk["rate_incentive_pp"]**2
at_risk["vintage_year"] = at_risk["first_payment_date"].astype(str).str[:4].astype(int)

print(f"At-risk panel: {len(at_risk):,} rows, {at_risk['prepaid_this_month'].sum():,} events")

# ── 2. Training set (2019 holdout handled separately in Section 4.3) ──
train = at_risk[at_risk["vintage_year"].isin([2017,2018,2020])].copy()
print(f"Train: {len(train):,} rows ({train['prepaid_this_month'].sum():,} events)")

# ── 3. Build feature matrix ──
cat_cols = ["loan_purpose","channel"]
cont_features = ["age_ramp","age_post","rate_incentive_pp","rate_incentive_sq",
                 "credit_score","oltv","log_oupb"]

def build_X(df):
    X = df[cont_features].copy().reset_index(drop=True)
    for col in cat_cols:
        dums = pd.get_dummies(df[col], prefix=col, drop_first=True, dtype=float).reset_index(drop=True)
        X = pd.concat([X, dums], axis=1)
    month_dum = pd.get_dummies(df["calendar_month"].astype(str), prefix="month",
                               drop_first=True, dtype=float).reset_index(drop=True)
    X = pd.concat([X, month_dum], axis=1)
    return sm.add_constant(X).astype(float)

X_train = build_X(train)
y_train = train["prepaid_this_month"].values.astype(float)
print(f"Features: {X_train.shape[1]}")

# ── 4. Fit logistic regression ──
print("\nFitting (Newton's method)...")
result = sm.Logit(y_train, X_train).fit(method="newton", maxiter=100, disp=1)
print(result.summary())

# ── 5. Save model summary ──
with open(OUT/"model_summary.txt","w") as f:
    f.write(str(result.summary()))

# ── 6. Coefficient table ──
coef_df = pd.DataFrame({
    "coefficient": result.params,
    "std_error": result.bse,
    "z_statistic": result.tvalues,
    "p_value": result.pvalues,
    "odds_ratio": np.exp(result.params),
})
coef_df.to_csv(OUT/"coefficients.csv")

# ── 7. In-sample metrics ──
y_pred_train = result.predict(X_train)
auc_train = roc_auc_score(y_train, y_pred_train)
brier_train = brier_score_loss(y_train, y_pred_train)

print(f"\nIn-sample AUC:   {auc_train:.4f}")
print(f"In-sample Brier: {brier_train:.6f}")

# ── 8. In-sample calibration by decile ──
cal = pd.DataFrame({"y_true": y_train, "y_pred": y_pred_train})
cal["decile"] = pd.qcut(cal["y_pred"], 10, labels=False, duplicates="drop")
cal_table = cal.groupby("decile").agg(
    n=("y_true","count"), events=("y_true","sum"),
    mean_predicted=("y_pred","mean"), mean_actual=("y_true","mean"),
).reset_index()
cal_table["ratio"] = cal_table["mean_actual"]/cal_table["mean_predicted"]
cal_table.to_csv(OUT/"calibration_decile.csv", index=False)
print("\nIn-sample calibration by decile:")
print(cal_table.to_string(index=False))

# ── 9. In-sample CPR by loan age ──
cpr = pd.DataFrame({"loan_age": train["loan_age"].values, "y_true": y_train, "y_pred": y_pred_train})
cpr["age_bin"] = pd.cut(cpr["loan_age"], bins=[0,6,12,18,24,30,36,48,60,120], right=False)
cpr_table = cpr.groupby("age_bin", observed=True).agg(
    n=("y_true","count"), actual_smm=("y_true","mean"), predicted_smm=("y_pred","mean"),
).reset_index()
cpr_table["actual_cpr"] = (1-(1-cpr_table["actual_smm"])**12)*100
cpr_table["predicted_cpr"] = (1-(1-cpr_table["predicted_smm"])**12)*100
cpr_table.to_csv(OUT/"cpr_curve_comparison.csv", index=False)
print("\nIn-sample CPR by age:")
print(cpr_table.to_string(index=False))

# ── 10. In-sample CPR by rate incentive ──
inc = pd.DataFrame({"ri": train["rate_incentive_pp"].values, "y_true": y_train, "y_pred": y_pred_train})
inc["inc_bin"] = pd.cut(inc["ri"], bins=[-4,-2,-1,-0.5,0,0.25,0.5,0.75,1.0,1.5,3.0])
inc_table = inc.groupby("inc_bin", observed=True).agg(
    n=("y_true","count"), actual_smm=("y_true","mean"), predicted_smm=("y_pred","mean"),
).reset_index()
inc_table["actual_cpr"] = (1-(1-inc_table["actual_smm"])**12)*100
inc_table["predicted_cpr"] = (1-(1-inc_table["predicted_smm"])**12)*100
inc_table.to_csv(OUT/"cpr_by_incentive.csv", index=False)
print("\nIn-sample CPR by rate incentive:")
print(inc_table.to_string(index=False))

# ── 11. In-sample ROC curve ──
fpr, tpr, _ = roc_curve(y_train, y_pred_train)
pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(OUT/"roc_curve.csv", index=False)

# ── 12. Save metrics and model specification ──
metrics = {
    "model": "Logistic Regression (statsmodels, newton)",
    "train_vintages": [2017, 2018, 2020],
    "train_rows": int(len(train)),
    "train_events": int(y_train.sum()),
    "n_features": int(X_train.shape[1]),
    "auc_train": round(auc_train, 4),
    "brier_train": round(brier_train, 6),
    "pseudo_r2_mcfadden": round(float(result.prsquared), 4),
    "log_likelihood": round(float(result.llf), 2),
    "aic": round(float(result.aic), 2),
    "bic": round(float(result.bic), 2),
}
with open(OUT/"metrics.json","w") as f:
    json.dump(metrics, f, indent=2)

with open(OUT/"model_specification.json","w") as f:
    json.dump({
        "feature_names": list(X_train.columns),
        "coefficients": {k: round(v,8) for k,v in result.params.to_dict().items()},
    }, f, indent=2)

print(f"\nAll outputs saved to {OUT}/")
