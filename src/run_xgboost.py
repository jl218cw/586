"""
Prepayment XGBoost — Estimation and in-sample diagnostics.
ML model for IDS/Math 586 final project.
Train: 2017 + 2018 + 2020 vintages

Usage: python -m src.run_xgboost
"""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, json
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve
from pathlib import Path

OUT = Path("results/xgboost"); OUT.mkdir(parents=True, exist_ok=True)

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
cont = ["age_ramp","age_post","rate_incentive_pp","rate_incentive_sq",
        "credit_score","oltv","odti","log_oupb","loan_age","calendar_month"]
cats = ["loan_purpose","channel","occupancy","property_type",
        "first_time_homebuyer","num_units","num_borrowers"]

def build_X(df):
    X = df[cont].copy().reset_index(drop=True)
    for c in cats:
        d = pd.get_dummies(df[c].astype(str), prefix=c, drop_first=True, dtype=float).reset_index(drop=True)
        X = pd.concat([X, d], axis=1)
    return X.fillna(-9999).astype(float)

X_train = build_X(train)
y_train = train["prepaid_this_month"].values.astype(int)

spw_raw = (y_train==0).sum()/(y_train==1).sum()
spw = np.sqrt(spw_raw)
print(f"Features: {X_train.shape[1]} | scale_pos_weight: {spw:.2f} (sqrt of {spw_raw:.0f})")

# ── 4. Fit XGBoost ──
print("\nTraining XGBoost...")
model = XGBClassifier(
    n_estimators=500, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
    eval_metric="auc", random_state=42, n_jobs=-1, verbosity=0,
    tree_method="hist",
)
model.fit(X_train, y_train, verbose=0)

# ── 5. In-sample predictions and metrics ──
y_pred_train = model.predict_proba(X_train)[:,1]
auc_train = roc_auc_score(y_train, y_pred_train)
brier_train = brier_score_loss(y_train, y_pred_train)

print(f"\nIn-sample AUC:   {auc_train:.4f}")
print(f"In-sample Brier: {brier_train:.6f}")

# ── 6. Feature importance ──
imp = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
imp.reset_index().rename(columns={"index":"feature",0:"importance"}).to_csv(
    OUT/"feature_importance.csv", index=False)
print(f"\nTop 15 features:")
print(imp.head(15).round(4).to_string())

# ── 7. In-sample calibration by decile ──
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

# ── 8. In-sample CPR by loan age ──
cpr = pd.DataFrame({"loan_age": train["loan_age"].values, "y_true": y_train, "y_pred": y_pred_train})
cpr["age_bin"] = pd.cut(cpr["loan_age"], bins=[0,6,12,18,24,30,36,48,60,120], right=False)
cpr_table = cpr.groupby("age_bin", observed=True).agg(
    n=("y_true","count"), actual_smm=("y_true","mean"), predicted_smm=("y_pred","mean"),
).reset_index()
cpr_table["actual_cpr"] = (1-(1-cpr_table["actual_smm"])**12)*100
cpr_table["predicted_cpr"] = (1-(1-cpr_table["predicted_smm"])**12)*100
cpr_table.to_csv(OUT/"cpr_curve_comparison.csv", index=False)

# ── 9. In-sample CPR by rate incentive ──
inc = pd.DataFrame({"ri": train["rate_incentive_pp"].values, "y_true": y_train, "y_pred": y_pred_train})
inc["inc_bin"] = pd.cut(inc["ri"], bins=[-4,-2,-1,-0.5,0,0.25,0.5,0.75,1.0,1.5,3.0])
inc_table = inc.groupby("inc_bin", observed=True).agg(
    n=("y_true","count"), actual_smm=("y_true","mean"), predicted_smm=("y_pred","mean"),
).reset_index()
inc_table["actual_cpr"] = (1-(1-inc_table["actual_smm"])**12)*100
inc_table["predicted_cpr"] = (1-(1-inc_table["predicted_smm"])**12)*100
inc_table.to_csv(OUT/"cpr_by_incentive.csv", index=False)

# ── 10. In-sample ROC curve ──
fpr, tpr, _ = roc_curve(y_train, y_pred_train)
pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(OUT/"roc_curve.csv", index=False)

# ── 11. Save metrics ──
metrics = {
    "model": "XGBoost (gradient-boosted trees)",
    "train_vintages": [2017, 2018, 2020],
    "train_rows": int(len(train)),
    "train_events": int(y_train.sum()),
    "n_features": int(X_train.shape[1]),
    "auc_train": round(auc_train, 4),
    "brier_train": round(brier_train, 6),
    "scale_pos_weight": round(spw, 2),
}
with open(OUT/"metrics.json","w") as f:
    json.dump(metrics, f, indent=2)

print(f"\nAll outputs saved to {OUT}/")
