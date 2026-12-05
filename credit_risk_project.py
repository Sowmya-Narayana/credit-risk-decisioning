# %% [markdown]
# # Credit Risk with a Profit-Based Approval Cutoff
# **Data:** Home Credit Default Risk (Kaggle) — 307,511 real consumer-loan applications.
#
# **Business question:** *Which applicants should we approve so the loan book makes the most money —
# not just so the model is "accurate"?*
#
# Steps
# 1. Build features from the application + the borrower's history (credit bureau, past applications, past instalments)
# 2. Predict the probability of default (PD) with two models
# 3. Turn PD into a decision: find the approval cutoff that maximises profit
# 4. Segment analysis: which borrower groups are under- / over-priced
# 5. Fairness check and downturn stress test
#
# Set DATA_DIR to the folder that holds the Kaggle CSVs.

# %%
import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve

warnings.filterwarnings("ignore")
DATA_DIR = os.environ.get("DATA_DIR", "data")
OUT = os.environ.get("OUT_DIR", "results")
os.makedirs(OUT, exist_ok=True)
SEED = 42
RESULTS = {}

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10, "axes.titleweight": "bold"})
BLUE, RED, GREY, GREEN = "#1f5fa8", "#c0392b", "#8c8c8c", "#2e8b57"

# %% [markdown]
# ## 1. Load the main application table
# One row = one loan application. `TARGET` = 1 if the client had payment difficulties
# (late by more than X days on at least one of the first Y instalments), else 0.
# This is the "default" label we predict.

# %%
app = pd.read_csv(f"{DATA_DIR}/application_train.csv")
print(app.shape, "default rate:", round(app.TARGET.mean(), 4))
RESULTS["n_rows"] = int(len(app))
RESULTS["default_rate"] = float(app.TARGET.mean())
# Kaggle's application_test.csv = a separate batch of applicants with no outcome yet.
# We build the same features for them so we can monitor population drift later (advanced notebook).
app_new = pd.read_csv(f"{DATA_DIR}/application_test.csv")
app_new["TARGET"] = np.nan
app = pd.concat([app.assign(IS_NEW=0), app_new.assign(IS_NEW=1)], ignore_index=True)
del app_new

# %% [markdown]
# ### Clean known data issues and engineer ratio features
# * `DAYS_EMPLOYED = 365243` is a placeholder (≈1,000 years) used for pensioners/unemployed → set to missing + flag.
# * Days are stored as negative numbers counted back from the application date → convert to years.
# * Ratios lenders actually use: loan-to-income, instalment-to-income (affordability), loan term.

# %%
app["EMPLOYED_ANOMALY"] = (app.DAYS_EMPLOYED == 365243).astype(int)
app.loc[app.DAYS_EMPLOYED == 365243, "DAYS_EMPLOYED"] = np.nan
app["AGE_YEARS"] = -app.DAYS_BIRTH / 365.25
app["YEARS_EMPLOYED"] = -app.DAYS_EMPLOYED / 365.25
app["CREDIT_TO_INCOME"] = app.AMT_CREDIT / app.AMT_INCOME_TOTAL
app["ANNUITY_TO_INCOME"] = app.AMT_ANNUITY / app.AMT_INCOME_TOTAL
app["CREDIT_TERM_MONTHS"] = app.AMT_CREDIT / app.AMT_ANNUITY
app["CREDIT_TO_GOODS"] = app.AMT_CREDIT / app.AMT_GOODS_PRICE
app["INCOME_PER_PERSON"] = app.AMT_INCOME_TOTAL / app.CNT_FAM_MEMBERS
ext = app[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
app["EXT_MEAN"] = ext.mean(axis=1)
app["EXT_MIN"] = ext.min(axis=1)
app["EXT_STD"] = ext.std(axis=1)

# %% [markdown]
# ## 2. Borrower history features
# A lender's best predictor of future behaviour is past behaviour. We summarise three history tables
# to one row per applicant (`SK_ID_CURR`).
#
# **Credit bureau** (loans at other lenders)

# %%
bur = pd.read_csv(f"{DATA_DIR}/bureau.csv",
                  usecols=["SK_ID_CURR", "CREDIT_ACTIVE", "DAYS_CREDIT", "CREDIT_DAY_OVERDUE",
                           "AMT_CREDIT_MAX_OVERDUE", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT",
                           "AMT_CREDIT_SUM_OVERDUE", "CNT_CREDIT_PROLONG"])
bur["IS_ACTIVE"] = (bur.CREDIT_ACTIVE == "Active").astype(int)
bur["IS_OVERDUE"] = (bur.CREDIT_DAY_OVERDUE > 0).astype(int)
bur_agg = bur.groupby("SK_ID_CURR").agg(
    BUR_N_LOANS=("DAYS_CREDIT", "size"),
    BUR_N_ACTIVE=("IS_ACTIVE", "sum"),
    BUR_YEARS_SINCE_LAST=("DAYS_CREDIT", lambda s: -s.max() / 365.25),
    BUR_TOTAL_DEBT=("AMT_CREDIT_SUM_DEBT", "sum"),
    BUR_TOTAL_CREDIT=("AMT_CREDIT_SUM", "sum"),
    BUR_ANY_OVERDUE=("IS_OVERDUE", "max"),
    BUR_MAX_OVERDUE_AMT=("AMT_CREDIT_MAX_OVERDUE", "max"),
    BUR_N_PROLONG=("CNT_CREDIT_PROLONG", "sum"),
)
bur_agg["BUR_DEBT_RATIO"] = bur_agg.BUR_TOTAL_DEBT / bur_agg.BUR_TOTAL_CREDIT.replace(0, np.nan)
del bur

# %% [markdown]
# **Previous applications at Home Credit** (how often were they refused?)

# %%
prev = pd.read_csv(f"{DATA_DIR}/previous_application.csv",
                   usecols=["SK_ID_CURR", "NAME_CONTRACT_STATUS", "AMT_APPLICATION", "AMT_CREDIT",
                            "DAYS_DECISION", "CNT_PAYMENT"])
prev["REFUSED"] = (prev.NAME_CONTRACT_STATUS == "Refused").astype(int)
prev["APPROVED"] = (prev.NAME_CONTRACT_STATUS == "Approved").astype(int)
prev["GOT_LESS"] = (prev.AMT_CREDIT < prev.AMT_APPLICATION).astype(int)
prev_agg = prev.groupby("SK_ID_CURR").agg(
    PREV_N_APPS=("REFUSED", "size"),
    PREV_REFUSAL_RATE=("REFUSED", "mean"),
    PREV_N_APPROVED=("APPROVED", "sum"),
    PREV_SHARE_GOT_LESS=("GOT_LESS", "mean"),
    PREV_MEAN_TERM=("CNT_PAYMENT", "mean"),
    PREV_YEARS_SINCE_LAST=("DAYS_DECISION", lambda s: -s.max() / 365.25),
)
del prev

# %% [markdown]
# **Instalment payments on previous Home Credit loans** — the 723 MB table is read in chunks to keep memory low.
# Late = paid after the due date; short = paid less than due.

# %%
parts = []
for ch in pd.read_csv(f"{DATA_DIR}/installments_payments.csv", chunksize=2_000_000,
                      usecols=["SK_ID_CURR", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT"]):
    ch["DAYS_LATE"] = (ch.DAYS_ENTRY_PAYMENT - ch.DAYS_INSTALMENT).clip(lower=0)
    ch["LATE"] = (ch.DAYS_LATE > 0).astype(int)
    ch["SHORT"] = (ch.AMT_PAYMENT < ch.AMT_INSTALMENT - 1).astype(int)
    parts.append(ch.groupby("SK_ID_CURR").agg(n=("LATE", "size"), late=("LATE", "sum"), short=("SHORT", "sum"),
                                              days_late_sum=("DAYS_LATE", "sum"), days_late_max=("DAYS_LATE", "max")))
ins = pd.concat(parts).groupby(level=0).agg({"n": "sum", "late": "sum", "short": "sum",
                                              "days_late_sum": "sum", "days_late_max": "max"})
ins_agg = pd.DataFrame({
    "INS_N_PAYMENTS": ins.n,
    "INS_LATE_SHARE": ins.late / ins.n,
    "INS_SHORT_SHARE": ins.short / ins.n,
    "INS_AVG_DAYS_LATE": ins.days_late_sum / ins.n,
    "INS_MAX_DAYS_LATE": ins.days_late_max,
})
del parts, ins

df = app.merge(bur_agg, left_on="SK_ID_CURR", right_index=True, how="left") \
        .merge(prev_agg, left_on="SK_ID_CURR", right_index=True, how="left") \
        .merge(ins_agg, left_on="SK_ID_CURR", right_index=True, how="left")
df["HAS_BUREAU"] = df.BUR_N_LOANS.notna().astype(int)
df["BUR_DEBT_TO_INCOME"] = df.BUR_TOTAL_DEBT / df.AMT_INCOME_TOTAL
df_new = df[df.IS_NEW == 1].drop(columns=["IS_NEW", "TARGET"]).reset_index(drop=True)
df = df[df.IS_NEW == 0].drop(columns="IS_NEW").reset_index(drop=True)
df["TARGET"] = df.TARGET.astype(int)
print(df.shape, df_new.shape)

# %% [markdown]
# ## 3. Feature set
# **Deliberately excluded:** `CODE_GENDER` (a protected characteristic — lenders should not price on it)
# and the ID. Gender is kept aside only to *audit* fairness later.

# %%
EXCLUDE = {"SK_ID_CURR", "TARGET", "CODE_GENDER", "DAYS_BIRTH", "DAYS_EMPLOYED"}
is_num = {c: pd.api.types.is_numeric_dtype(df[c]) for c in df.columns}
cat_cols = [c for c in df.columns if not is_num[c] and c not in EXCLUDE]
num_cols = [c for c in df.columns if is_num[c] and c not in EXCLUDE]
X = df[num_cols + cat_cols].copy()
for c in cat_cols:
    X[c] = X[c].astype("category")
y = df.TARGET.values
print(len(num_cols), "numeric +", len(cat_cols), "categorical features")
RESULTS["n_features"] = len(num_cols) + len(cat_cols)

# 60% train / 20% calibration / 20% test (test is never touched until the end)
idx = np.arange(len(df))
i_tr, i_tmp = train_test_split(idx, test_size=0.4, stratify=y, random_state=SEED)
i_cal, i_te = train_test_split(i_tmp, test_size=0.5, stratify=y[i_tmp], random_state=SEED)
print(len(i_tr), len(i_cal), len(i_te))

# %% [markdown]
# ## 4. Models
# **Model A — Logistic regression (scorecard-style).** The classic, explainable bank model.
# **Model B — Gradient boosting.** Many small decision trees, each fixing the previous ones' mistakes.
# Usually more accurate; we then *calibrate* it so a predicted 10% really means ~10% of such borrowers default.

# %%
logit_feats = num_cols
logit = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      LogisticRegression(max_iter=2000, C=0.1, class_weight=None))
Xl = X[logit_feats].replace([np.inf, -np.inf], np.nan)
logit.fit(Xl.iloc[i_tr], y[i_tr])
p_logit_te = logit.predict_proba(Xl.iloc[i_te])[:, 1]

Xg = X.replace([np.inf, -np.inf], np.nan)
gbm = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=600, max_leaf_nodes=31, min_samples_leaf=100,
                                     l2_regularization=1.0, categorical_features="from_dtype",
                                     early_stopping=True, validation_fraction=0.15, n_iter_no_change=40,
                                     random_state=SEED)
gbm.fit(Xg.iloc[i_tr], y[i_tr])
raw_cal = gbm.predict_proba(Xg.iloc[i_cal])[:, 1]
iso = IsotonicRegression(out_of_bounds="clip").fit(raw_cal, y[i_cal])
p_te = iso.predict(gbm.predict_proba(Xg.iloc[i_te])[:, 1])
y_te = y[i_te]

def ks(y_true, p):
    fpr, tpr, _ = roc_curve(y_true, p)
    return float(np.max(tpr - fpr))

for name, p in [("logit", p_logit_te), ("gbm", p_te)]:
    auc = roc_auc_score(y_te, p)
    RESULTS[f"{name}_auc"] = float(auc)
    RESULTS[f"{name}_gini"] = float(2 * auc - 1)
    RESULTS[f"{name}_ks"] = ks(y_te, p)
    RESULTS[f"{name}_brier"] = float(brier_score_loss(y_te, p))
    print(name, "AUC", round(auc, 4), "Gini", round(2 * auc - 1, 4), "KS", round(ks(y_te, p), 4))
RESULTS["gbm_iterations"] = int(gbm.n_iter_)

# %% [markdown]
# ### Charts: ROC and calibration

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for name, p, col in [("Logistic regression", p_logit_te, GREY), ("Gradient boosting (calibrated)", p_te, BLUE)]:
    fpr, tpr, _ = roc_curve(y_te, p)
    ax[0].plot(fpr, tpr, color=col, label=f"{name}  AUC={roc_auc_score(y_te, p):.3f}")
ax[0].plot([0, 1], [0, 1], ls=":", color="black", lw=0.8)
ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (test set)")
ax[0].legend(frameon=False, fontsize=8)
bins = pd.qcut(p_te, 10, duplicates="drop")
cal = pd.DataFrame({"p": p_te, "y": y_te}).groupby(bins, observed=True).mean()
ax[1].plot(cal.p, cal.y, "o-", color=BLUE)
m = max(cal.p.max(), cal.y.max()) * 1.05
ax[1].plot([0, m], [0, m], ls=":", color="black", lw=0.8)
ax[1].set(xlabel="Predicted default probability", ylabel="Actual default rate", title="Calibration (10 risk deciles)")
plt.tight_layout(); plt.savefig(f"{OUT}/01_roc_calibration.png"); plt.close()

# %% [markdown]
# ### What drives risk? (permutation importance on a sample of the test set)

# %%
from sklearn.inspection import permutation_importance
samp = np.random.RandomState(SEED).choice(len(i_te), 20000, replace=False)
pi = permutation_importance(gbm, Xg.iloc[i_te[samp]], y_te[samp], scoring="roc_auc", n_repeats=3,
                            random_state=SEED, n_jobs=1)
imp = pd.Series(pi.importances_mean, index=Xg.columns).sort_values(ascending=False).head(12)
imp.to_csv(f"{OUT}/feature_importance_top12.csv")
fig, ax = plt.subplots(figsize=(7, 4))
imp[::-1].plot.barh(ax=ax, color=BLUE)
ax.set(title="Top 12 risk drivers (drop in AUC when shuffled)", xlabel="AUC drop")
plt.tight_layout(); plt.savefig(f"{OUT}/02_feature_importance.png"); plt.close()
RESULTS["top_features"] = imp.round(4).to_dict()

# %% [markdown]
# ## 5. From probability to decision: the profit-based cutoff
# AUC tells us the model ranks borrowers well. It does **not** tell us whom to approve.
#
# **Cost matrix (per 1 unit of currency lent):** (the dataset does not state its currency, so amounts are in 'currency units')
#
# | | Borrower repays | Borrower defaults |
# |---|---|---|
# | **Approve** | + margin *m* (interest earned, net of funding & operating cost) | − LGD (share of the loan lost) |
# | **Reject** | 0 (lost profit = opportunity cost *m*) | 0 (loss avoided) |
#
# Base-case assumptions (stated, then stress-tested): **m = 12%**, **LGD = 50%**.
#
# Expected profit of approving a borrower with default probability *p* on loan amount *A*:
# `A × [(1 − p) × m − p × LGD]` → approve only if **p < m / (m + LGD)** = 0.12 / 0.62 ≈ **19.4%**.
#
# We check this break-even rule empirically by scanning every cutoff on the test set.

# %%
M, LGD = 0.12, 0.50
A_te = df.AMT_CREDIT.values[i_te]

def portfolio_profit(p, y_true, amount, cutoff, m=M, lgd=LGD):
    approve = p < cutoff
    gain = np.where(y_true == 0, m * amount, -lgd * amount)
    return float((gain * approve).sum()), float(approve.mean()), float(y_true[approve].mean()) if approve.any() else 0.0

cutoffs = np.round(np.arange(0.01, 0.61, 0.005), 3)
scan = pd.DataFrame([(c, *portfolio_profit(p_te, y_te, A_te, c)) for c in cutoffs],
                    columns=["cutoff", "profit", "approval_rate", "default_rate_approved"])
best = scan.loc[scan.profit.idxmax()]
approve_all = portfolio_profit(p_te, y_te, A_te, 1.01)
naive = portfolio_profit(p_te, y_te, A_te, 0.50)
theory_cut = M / (M + LGD)
theory = portfolio_profit(p_te, y_te, A_te, theory_cut)

RESULTS.update({
    "margin": M, "lgd": LGD, "breakeven_pd": theory_cut,
    "best_cutoff": float(best.cutoff), "best_profit": float(best.profit), "best_approval": float(best.approval_rate),
    "best_default_rate": float(best.default_rate_approved),
    "approve_all_profit": approve_all[0], "approve_all_default_rate": approve_all[2],
    "naive50_profit": naive[0], "naive50_approval": naive[1],
    "theory_profit": theory[0], "theory_approval": theory[1],
    "uplift_vs_approve_all_pct": (best.profit / approve_all[0] - 1) * 100,
    "uplift_vs_naive50_pct": (best.profit / naive[0] - 1) * 100,
    "test_rows": int(len(i_te)), "test_total_lent": float(A_te.sum()),
})
scan.to_csv(f"{OUT}/cutoff_scan.csv", index=False)
print(f"Best cutoff {best.cutoff:.3f} | approval {best.approval_rate:.1%} | profit {best.profit/1e6:,.1f}M "
      f"vs approve-all {approve_all[0]/1e6:,.1f}M (+{RESULTS['uplift_vs_approve_all_pct']:.1f}%)")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(scan.cutoff, scan.profit / 1e9, color=BLUE, lw=2)
ax.axhline(approve_all[0] / 1e9, color=GREY, ls="--", lw=1)
ax.text(0.6, approve_all[0] / 1e9 - 0.05, "Approve everyone", va="top", ha="right", color=GREY, fontsize=8)
ax.axvline(best.cutoff, color=GREEN, ls=":", lw=1)
ax.annotate(f"Best cutoff: PD < {best.cutoff:.1%}\nApprove {best.approval_rate:.0%} of applicants",
            xy=(best.cutoff, best.profit / 1e9), xytext=(best.cutoff + 0.1, best.profit / 1e9 * 0.75),
            arrowprops=dict(arrowstyle="->", color=GREEN), color=GREEN, fontsize=9)
ax.set(xlabel="Approval cutoff (approve if predicted default probability is below this)",
       ylabel="Portfolio profit (billion currency units, test set)", title="Profit vs approval cutoff")
plt.tight_layout(); plt.savefig(f"{OUT}/03_profit_vs_cutoff.png"); plt.close()

# %% [markdown]
# ### Sensitivity: how does the best cutoff move if margin or LGD assumptions change?

# %%
sens = []
for m in [0.08, 0.12, 0.16]:
    for lgd in [0.40, 0.50, 0.60]:
        prof = [portfolio_profit(p_te, y_te, A_te, c, m, lgd)[0] for c in cutoffs]
        j = int(np.argmax(prof))
        base = portfolio_profit(p_te, y_te, A_te, 1.01, m, lgd)[0]
        sens.append({"margin": m, "lgd": lgd, "best_cutoff": cutoffs[j], "theory_cutoff": round(m / (m + lgd), 3),
                     "approval_rate": float((p_te < cutoffs[j]).mean()),
                     "uplift_vs_approve_all_pct": (prof[j] - base) / abs(base) * 100})
sens = pd.DataFrame(sens)
sens.to_csv(f"{OUT}/sensitivity.csv", index=False)
print(sens.round(3))
RESULTS["sensitivity"] = sens.round(4).to_dict(orient="records")

# %% [markdown]
# ## 6. Segment analysis: who is under- or over-priced?
# Today every borrower pays the same margin (12%), so safer groups quietly subsidise riskier ones.
# For each group we ask: **what margin would it need to earn the same profit per unit lent as the portfolio average?**
#
# Portfolio average profit per unit lent: π = (1 − d̄) × m − d̄ × LGD, with d̄ = overall default rate.
# Fair margin for a group with default rate d: **m_fair = (π + d × LGD) / (1 − d)**.
# * m_fair well above 12% → **under-priced** (the group earns less than it should for its risk)
# * m_fair well below 12% → **over-priced** (room to cut its rate and win market share)
# * We also show the pure break-even margin, m_be = LGD × d / (1 − d), where profit is exactly zero.
#
# Uses actual outcomes across all 307k loans so every group has enough borrowers (groups under 1,000 are dropped).

# %%
seg = df[["TARGET", "AMT_CREDIT", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_CONTRACT_TYPE",
          "OCCUPATION_TYPE", "AGE_YEARS", "EXT_MEAN", "CREDIT_TO_INCOME"]].copy()
seg["AGE_BAND"] = pd.cut(seg.AGE_YEARS, [0, 25, 35, 45, 55, 100], labels=["<25", "25-34", "35-44", "45-54", "55+"])
seg["EXT_SCORE_BAND"] = pd.qcut(seg.EXT_MEAN, 5, labels=["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"])
seg["LOAN_TO_INCOME"] = pd.cut(seg.CREDIT_TO_INCOME, [0, 2, 4, 6, 100], labels=["<2x", "2-4x", "4-6x", ">6x"])
D_BAR = df.TARGET.mean()
PI_AVG = (1 - D_BAR) * M - D_BAR * LGD
RESULTS["portfolio_profit_per_100"] = 100 * PI_AVG
rows = []
for dim in ["EXT_SCORE_BAND", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "AGE_BAND", "LOAN_TO_INCOME",
            "NAME_CONTRACT_TYPE", "OCCUPATION_TYPE"]:
    g = seg.groupby(dim, observed=True).agg(n=("TARGET", "size"), default_rate=("TARGET", "mean"),
                                            amount=("AMT_CREDIT", "sum"))
    for k, r in g.iterrows():
        if r.n < 1000:
            continue
        d = r.default_rate
        rows.append({"dimension": dim, "segment": str(k), "borrowers": int(r.n), "default_rate": d,
                     "breakeven_margin": LGD * d / (1 - d),
                     "fair_margin": (PI_AVG + d * LGD) / (1 - d),
                     "profit_per_100_lent": 100 * ((1 - d) * M - d * LGD)})
segtab = pd.DataFrame(rows)
segtab["pricing_gap_pts"] = (segtab.fair_margin - M) * 100
segtab["verdict"] = np.where(segtab.pricing_gap_pts > 1, "UNDER-priced",
                     np.where(segtab.pricing_gap_pts < -1, "Over-priced", "Roughly fair"))
segtab.to_csv(f"{OUT}/segment_pricing.csv", index=False)
print(segtab.sort_values("fair_margin", ascending=False).round(3).to_string())
RESULTS["segments"] = segtab.round(4).to_dict(orient="records")

plot = segtab[segtab.dimension.isin(["EXT_SCORE_BAND", "NAME_INCOME_TYPE", "AGE_BAND", "LOAN_TO_INCOME"])].copy()
plot["label"] = plot.dimension.map({"EXT_SCORE_BAND": "Bureau score", "NAME_INCOME_TYPE": "Income type",
                                    "AGE_BAND": "Age", "LOAN_TO_INCOME": "Loan/income"}) + ": " + plot.segment
plot = plot.sort_values("fair_margin")
fig, ax = plt.subplots(figsize=(8, 6))
cols = [RED if v == "UNDER-priced" else (GREEN if v == "Over-priced" else GREY) for v in plot.verdict]
ax.barh(plot.label, plot.fair_margin * 100, color=cols)
ax.axvline(M * 100, color="black", ls="--", lw=1)
ax.text(M * 100 + 0.2, -0.9, "everyone pays 12% today", fontsize=8, va="bottom")
ax.set_ylim(-1, len(plot))
ax.set(xlabel="Fair margin to earn the portfolio-average return (%)",
       title="Risk-based pricing gap (red = under-priced, green = over-priced)")
ax.tick_params(axis="y", labelsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/04_segment_pricing.png"); plt.close()

# %% [markdown]
# ## 7. Fairness check (gender and age) at the chosen cutoff
# Three questions per group:
# * **Approval rate** — are some groups approved much less often? (Four-fifths rule: a group's rate below 80% of
#   the best group's rate is a red flag.)
# * **Good-borrower approval rate** (equal opportunity) — among people who *would have repaid*, are they approved equally?
# * **Default rate among approved** — is the model equally accurate across groups?

# %%
te = df.iloc[i_te][["CODE_GENDER", "AGE_YEARS"]].copy()
te["p"] = p_te; te["y"] = y_te; te["approved"] = te.p < best.cutoff
te["AGE_BAND"] = pd.cut(te.AGE_YEARS, [0, 25, 35, 45, 55, 100], labels=["<25", "25-34", "35-44", "45-54", "55+"])
te = te[te.CODE_GENDER.isin(["M", "F"])]
fair = []
for dim in ["CODE_GENDER", "AGE_BAND"]:
    g = te.groupby(dim, observed=True)
    t = pd.DataFrame({
        "borrowers": g.size(),
        "actual_default_rate": g.y.mean(),
        "approval_rate": g.approved.mean(),
        "good_borrower_approval_rate": te[te.y == 0].groupby(dim, observed=True).approved.mean(),
        "default_rate_if_approved": te[te.approved].groupby(dim, observed=True).y.mean(),
    })
    t["approval_ratio_vs_best"] = t.approval_rate / t.approval_rate.max()
    t.insert(0, "dimension", dim)
    fair.append(t.reset_index().rename(columns={dim: "group"}))
fair = pd.concat(fair)
fair.to_csv(f"{OUT}/fairness.csv", index=False)
print(fair.round(3))
RESULTS["fairness"] = fair.round(4).astype({"group": str}).to_dict(orient="records")

# %% [markdown]
# ## 8. Downturn stress test
# In a recession more borrowers default and recoveries fall. We shock the *existing* approved book:
# * **Mild:** default odds × 1.5, LGD 55%
# * **Severe:** default odds × 2.5, LGD 65%
#
# Odds shock: new PD = odds×k / (1 + odds×k), where odds = p / (1 − p). We compare expected profit for
# (a) approve-everyone and (b) our cutoff policy, and the cutoff the bank *should* move to.

# %%
def shock(p, k):
    o = p / (1 - p) * k
    return o / (1 + o)

stress = []
for name, k, lgd in [("Base case", 1.0, 0.50), ("Mild downturn", 1.5, 0.55), ("Severe downturn", 2.5, 0.65)]:
    ps = shock(p_te, k)
    exp_gain = (1 - ps) * M * A_te - ps * lgd * A_te
    pol = p_te < best.cutoff
    new_cut = M / (M + lgd)
    reopt = ps < new_cut
    stress.append({"scenario": name, "odds_multiplier": k, "lgd": lgd,
                   "expected_default_rate_all": float(ps.mean()),
                   "profit_approve_all": float(exp_gain.sum()),
                   "profit_current_cutoff": float(exp_gain[pol].sum()),
                   "expected_loss_current_cutoff": float((ps * lgd * A_te)[pol].sum()),
                   "reoptimised_pd_cutoff_on_stressed_pd": new_cut,
                   "approval_rate_reoptimised": float(reopt.mean()),
                   "profit_reoptimised": float(exp_gain[reopt].sum())})
stress = pd.DataFrame(stress)
stress.to_csv(f"{OUT}/stress_test.csv", index=False)
print(stress.round(3))
RESULTS["stress"] = stress.round(4).to_dict(orient="records")

fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(stress)); w = 0.27
ax.bar(x - w, stress.profit_approve_all / 1e9, w, color=GREY, label="Approve everyone")
ax.bar(x, stress.profit_current_cutoff / 1e9, w, color=BLUE, label=f"Model cutoff (PD < {best.cutoff:.1%})")
ax.bar(x + w, stress.profit_reoptimised / 1e9, w, color=GREEN, label="Cutoff re-optimised for downturn")
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x, stress.scenario)
ax.set(ylabel="Expected profit (billion currency units, test set)", title="Downturn stress test")
ax.legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/05_stress_test.png"); plt.close()

# %%
with open(f"{OUT}/results.json", "w") as f:
    json.dump(RESULTS, f, indent=2, default=float)

# Save everything the advanced notebook needs, so it does not have to rebuild features or retrain
import pickle
X_new = df_new[num_cols + cat_cols].copy()
for c in cat_cols:
    X_new[c] = pd.Categorical(X_new[c], categories=X[c].cat.categories)
X_new = X_new.replace([np.inf, -np.inf], np.nan)
os.makedirs(f"{OUT}/cache", exist_ok=True)
with open(f"{OUT}/cache/model_and_data.pkl", "wb") as f:
    pickle.dump({"Xg": Xg, "X_new": X_new, "y": y, "i_tr": i_tr, "i_cal": i_cal, "i_te": i_te,
                 "gbm": gbm, "iso": iso, "p_te": p_te, "best_cutoff": float(best.cutoff),
                 "meta": df[["SK_ID_CURR", "AMT_CREDIT", "AMT_ANNUITY", "CODE_GENDER", "AGE_YEARS"]],
                 "num_cols": num_cols, "cat_cols": cat_cols, "M": M, "LGD": LGD}, f)
print("done")
