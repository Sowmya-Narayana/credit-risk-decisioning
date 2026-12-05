# %% [markdown]
# # Part 2 — Taking the credit model to production standard
# Run `credit_risk_project` first: it saves the trained model and features to `results/cache/`.
#
# | # | Upgrade | Business question |
# |---|---|---|
# | 1 | Reason codes | *Why* was this applicant declined? (lenders must tell customers) |
# | 2 | Price-sensitive pricing | What rate should each risk band pay if customers can walk away? |
# | 3 | Expected credit loss & capital | How much must we set aside, and which loans earn their capital? |
# | 4 | Monitoring | Is the next batch of applicants different from what the model learned on? |
# | 5 | Reject inference | Is a model trained only on past *approved* loans biased — and can we fix it? |

# %%
import os, json, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
OUT = os.environ.get("OUT_DIR", "results")
SEED = 42
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10, "axes.titleweight": "bold"})
BLUE, RED, GREY, GREEN, AMBER = "#1f5fa8", "#c0392b", "#8c8c8c", "#2e8b57", "#d68910"

C = pickle.load(open(f"{OUT}/cache/model_and_data.pkl", "rb"))
Xg, X_new, y = C["Xg"], C["X_new"], C["y"]
i_tr, i_cal, i_te = C["i_tr"], C["i_cal"], C["i_te"]
gbm, iso, p_te, CUT = C["gbm"], C["iso"], C["p_te"], C["best_cutoff"]
meta, M, LGD = C["meta"], C["M"], C["LGD"]
A_te = meta.AMT_CREDIT.values[i_te]
y_te = y[i_te]
X_te = Xg.iloc[i_te].reset_index(drop=True)
R = {}

def pd_of(X):
    """Calibrated probability of default."""
    return iso.predict(gbm.predict_proba(X)[:, 1])

# %% [markdown]
# ## 1. Reason codes for declined applicants
# Regulators (e.g. US ECOA/Reg B; RBI's Fair Practices Code in India) expect lenders to tell a declined customer
# the main reasons. Gradient boosting is a "black box", so we explain each decision like this:
#
# 1. Group the 150 features into ~12 reasons a customer can understand.
# 2. For a declined applicant, swap one group of their values for those of a *typical approved applicant*.
# 3. The drop in predicted default probability = how much that reason pushed them towards decline.
# 4. Report the 3 biggest.
#
# Age is a legal model input in many markets but usually **cannot be given as a decline reason** — we show it
# separately so compliance can see how much it matters.

# %%
cols = list(Xg.columns)
def grp(*prefixes, exact=()):
    return [c for c in cols if c.startswith(prefixes) or c in exact]

GROUPS = {
    "Low external credit scores": grp("EXT_"),
    "Late or short payments on past loans": grp("INS_"),
    "High debt or overdue amounts at other lenders": grp("BUR_", exact=("HAS_BUREAU",)),
    "Previous applications refused or cut": grp("PREV_"),
    "Long repayment term / large instalment": ["CREDIT_TERM_MONTHS", "AMT_ANNUITY", "ANNUITY_TO_INCOME"],
    "Loan large relative to income": ["CREDIT_TO_INCOME", "AMT_CREDIT", "AMT_INCOME_TOTAL", "INCOME_PER_PERSON"],
    "Loan exceeds price of goods financed": ["CREDIT_TO_GOODS", "AMT_GOODS_PRICE"],
    "Short time in current job": ["YEARS_EMPLOYED", "EMPLOYED_ANOMALY", "NAME_INCOME_TYPE", "OCCUPATION_TYPE",
                                  "ORGANIZATION_TYPE"],
    "Recent change of ID, phone or address": ["DAYS_ID_PUBLISH", "DAYS_REGISTRATION", "DAYS_LAST_PHONE_CHANGE"],
    "Many recent credit enquiries": grp("AMT_REQ_CREDIT_BUREAU"),
    "Education level": ["NAME_EDUCATION_TYPE"],
    "Age (not a permitted decline reason)": ["AGE_YEARS"],
}
GROUPS = {k: [c for c in v if c in cols] for k, v in GROUPS.items()}

appr = Xg.iloc[i_tr][iso.predict(gbm.predict_proba(Xg.iloc[i_tr])[:, 1]) < CUT]
ref = {}
for c in cols:
    ref[c] = appr[c].mode().iloc[0] if isinstance(appr[c].dtype, pd.CategoricalDtype) else appr[c].median()

dec_idx = np.where(p_te >= CUT)[0]
Xd = X_te.iloc[dec_idx].reset_index(drop=True)
base = p_te[dec_idx]
raw_base = gbm.predict_proba(Xd)[:, 1]
# Rank reasons on the smooth (uncalibrated) model output; the calibrated PD is a step function and creates ties.
contrib, cal_after = {}, {}
for name, gcols in GROUPS.items():
    Xm = Xd.copy()
    for c in gcols:
        if isinstance(Xm[c].dtype, pd.CategoricalDtype):
            Xm[c] = pd.Categorical([ref[c]] * len(Xm), categories=Xm[c].cat.categories)
        else:
            Xm[c] = ref[c]
    raw_after = gbm.predict_proba(Xm)[:, 1]
    contrib[name] = raw_base - raw_after
    cal_after[name] = iso.predict(raw_after)
contrib, cal_after = pd.DataFrame(contrib), pd.DataFrame(cal_after)

permitted = contrib.drop(columns="Age (not a permitted decline reason)")
top3 = permitted.apply(lambda r: list(r[r > 0].sort_values(ascending=False).index[:3]), axis=1)
first = top3.map(lambda l: l[0] if l else "None identified")
reason_share = first.value_counts(normalize=True)
any_top3 = pd.Series([r for l in top3 for r in l]).value_counts() / len(top3)
age_top3 = (contrib.rank(axis=1, ascending=False)["Age (not a permitted decline reason)"] <= 3).mean()
# Would fixing the #1 reason alone flip the decision (calibrated PD falls below the cutoff)?
flip = np.array([cal_after.iloc[i][first[i]] < CUT if first[i] in cal_after.columns else False
                 for i in range(len(first))])
R["reasons"] = {"n_declined": int(len(dec_idx)), "primary_reason_share": reason_share.round(4).to_dict(),
                "in_top3_share": any_top3.round(4).to_dict(), "age_in_top3_share": float(age_top3),
                "flip_if_primary_fixed": float(flip.mean())}
print(reason_share.round(3)); print(any_top3.round(3))
print("Age would be a top-3 driver for", round(age_top3 * 100, 1), "% of declines; flip", flip.mean())

# three example letters: one per most common primary reason
examples = []
for reason in reason_share.index[:3]:
    i = int(np.where(first.values == reason)[0][0])
    examples.append({"applicant_id": int(meta.SK_ID_CURR.values[i_te][dec_idx[i]]), "predicted_pd": float(base[i]),
                     "reasons": top3[i], "impact_pts_raw_score": [float(permitted.iloc[i][r] * 100) for r in top3[i]]})
R["reason_examples"] = examples
pd.DataFrame(examples).to_csv(f"{OUT}/reason_code_examples.csv", index=False)

fig, ax = plt.subplots(figsize=(8.5, 4.4))
t3 = any_top3[any_top3 >= 0.01].sort_values()
prim = reason_share.reindex(t3.index).fillna(0)
yy = np.arange(len(t3))
ax.barh(yy + 0.2, t3.values * 100, 0.4, color="#9dbbe0", label="Among top-3 reasons")
ax.barh(yy - 0.2, prim.values * 100, 0.4, color=BLUE, label="Main (#1) reason")
for i in range(len(t3)):
    ax.text(t3.values[i] * 100 + 0.5, yy[i] + 0.2, f"{t3.values[i]:.0%}", va="center", fontsize=7)
    ax.text(prim.values[i] * 100 + 0.5, yy[i] - 0.2, f"{prim.values[i]:.0%}", va="center", fontsize=7)
ax.set_yticks(yy, t3.index, fontsize=8)
ax.set(xlabel="% of declined applicants", title=f"Why applicants were declined ({len(dec_idx):,} declined test applicants)")
ax.legend(frameon=False, fontsize=8, loc="lower right")
plt.tight_layout(); plt.savefig(f"{OUT}/06_reason_codes.png"); plt.close()

# %% [markdown]
# ## 2. Risk-based pricing when customers can walk away
# In Part 1 everyone paid a 12% margin and every approved customer took the loan. In reality a higher rate
# means fewer customers accept — and **safer customers are more price-sensitive** because other lenders compete for them.
#
# **Take-up model (assumption):** share of approved customers who accept at margin *m*:
# `take_up(m) = 1 / (1 + exp(k × (m − m₀)))`, set so that 70% accept at today's 12%.
# Price sensitivity *k* falls from 30 (safest band) to 10 (riskiest band). At 70% take-up, +1 point of margin
# costs ≈ k × 0.21 points of take-up: ~6 points for the safest band, ~2 for the riskiest.
#
# For each of 10 risk bands we search margins from 2% to 40% for the one that maximises
# `take_up(m) × Σ amount × [(1 − PD) × m − PD × LGD]`. A band is declined if no margin makes money.

# %%
TAKE_UP_AT_12 = 0.70
band = pd.qcut(p_te, 10, labels=False)
margins = np.round(np.arange(0.02, 0.4001, 0.0025), 4)

def take_up(m, k):
    m0 = M + np.log(TAKE_UP_AT_12 / (1 - TAKE_UP_AT_12)) / k
    return 1 / (1 + np.exp(k * (m - m0)))

def pricing(k_safe=30, k_risky=10):
    rows = []
    for b in range(10):
        msk = band == b
        p, A = p_te[msk], A_te[msk]
        k = k_safe + (k_risky - k_safe) * b / 9
        prof_m = np.array([take_up(m, k) * (A * ((1 - p) * m - p * LGD)).sum() for m in margins])
        j = int(np.argmax(prof_m))
        best_m, best_p = margins[j], prof_m[j]
        if best_p <= 0:
            best_m, best_p = np.nan, 0.0
        uni_ok = p < CUT  # uniform policy: 12% for applicants under the Part-1 cutoff
        uni = take_up(M, k) * (A[uni_ok] * ((1 - p[uni_ok]) * M - p[uni_ok] * LGD)).sum()
        rows.append({"band": b + 1, "pd_range": f"{p.min():.1%}-{p.max():.1%}", "avg_pd": float(p.mean()),
                     "applicants": int(msk.sum()), "k": k,
                     "uniform_margin": M, "uniform_takeup": float(take_up(M, k)) if uni_ok.any() else 0.0,
                     "uniform_share_approved": float(uni_ok.mean()), "uniform_profit": float(uni),
                     "optimal_margin": best_m,
                     "optimal_takeup": float(take_up(best_m, k)) if best_p > 0 else 0.0,
                     "optimal_profit": float(best_p),
                     "uniform_volume": float(take_up(M, k) * A[uni_ok].sum()),
                     "optimal_volume": float(take_up(best_m, k) * A.sum()) if best_p > 0 else 0.0})
    return pd.DataFrame(rows)

price = pricing()
price.to_csv(f"{OUT}/pricing_by_band.csv", index=False)
tot = price[["uniform_profit", "optimal_profit", "uniform_volume", "optimal_volume"]].sum()
sens_rows = []
for ks, kr, lab in [(15, 5, "Half as price-sensitive"), (30, 10, "Base case"), (60, 20, "Twice as price-sensitive")]:
    t = pricing(ks, kr)[["uniform_profit", "optimal_profit"]].sum()
    sens_rows.append({"scenario": lab, "uplift_pct": float((t.optimal_profit / t.uniform_profit - 1) * 100)})
R["pricing"] = {"uniform_profit": float(tot.uniform_profit), "optimal_profit": float(tot.optimal_profit),
                "uplift_pct": float((tot.optimal_profit / tot.uniform_profit - 1) * 100),
                "uniform_volume": float(tot.uniform_volume), "optimal_volume": float(tot.optimal_volume),
                "volume_change_pct": float((tot.optimal_volume / tot.uniform_volume - 1) * 100),
                "bands": price.round(4).to_dict(orient="records"), "sensitivity": sens_rows}
print(price[["band", "pd_range", "uniform_takeup", "optimal_margin", "optimal_takeup"]].round(3).to_string())
print(R["pricing"]["uplift_pct"], R["pricing"]["volume_change_pct"], sens_rows)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].bar(price.band, price.optimal_margin * 100, color=BLUE, label="Profit-maximising margin")
ax[0].axhline(M * 100, color="black", ls="--", lw=1, label="Uniform 12% today")
ax[0].set(xlabel="Risk band (1 = safest, 10 = riskiest)", ylabel="Margin (%)", title="Optimal margin by risk band")
ax[0].set_xticks(price.band); ax[0].legend(frameon=False, fontsize=8)
w = 0.38
ax[1].bar(price.band - w / 2, price.uniform_profit / 1e6, w, color=GREY, label="Uniform 12% + cutoff")
ax[1].bar(price.band + w / 2, price.optimal_profit / 1e6, w, color=GREEN, label="Risk-based pricing")
ax[1].axhline(0, color="black", lw=0.6)
ax[1].set(xlabel="Risk band", ylabel="Expected profit (million units)", title="Profit by band")
ax[1].set_xticks(price.band); ax[1].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/07_pricing.png"); plt.close()

# %% [markdown]
# ## 3. Expected credit loss (IFRS 9 / Ind AS 109) and regulatory capital (Basel IRB)
# **Expected credit loss (ECL)** — the money set aside today for losses we expect:
# `ECL = PD × LGD × EAD` (EAD = exposure at default, here the loan amount).
# * Stage 1 (performing): 12-month ECL. We treat the model's PD as a 12-month PD.
# * We also show **lifetime ECL** — what Stage 2 (significant increase in risk) would require:
#   lifetime PD ≈ 1 − (1 − PD)^(term in years).
#
# **Capital** — the equity buffer regulators require against *unexpected* loss. Basel IRB formula for
# "other retail" exposures, with correlation R that falls as PD rises:
# `K = LGD × [Φ( (Φ⁻¹(PD) + √R·Φ⁻¹(0.999)) / √(1−R) ) − PD]`, capital = K × EAD.
#
# **RAROC** (risk-adjusted return on capital) = expected profit ÷ capital. Compare with a 15% hurdle
# (a typical cost of equity) to see which grades really pay for themselves.

# %%
appr_m = p_te < CUT
p_a = np.clip(p_te[appr_m], 0.0005, 0.9999)       # Basel PD floor 0.05%
A_a = A_te[appr_m]
term_years = np.clip(np.nan_to_num(X_te.CREDIT_TERM_MONTHS.values[appr_m], nan=24) / 12, 1, None)

def irb_k(pd_, lgd):
    w = (1 - np.exp(-35 * pd_)) / (1 - np.exp(-35))
    r = 0.03 * w + 0.16 * (1 - w)
    return lgd * (norm.cdf((norm.ppf(pd_) + np.sqrt(r) * norm.ppf(0.999)) / np.sqrt(1 - r)) - pd_)

ecl12 = p_a * LGD * A_a
ecl_life = (1 - (1 - p_a) ** term_years) * LGD * A_a
K = irb_k(p_a, LGD)
capital = K * A_a
exp_profit = A_a * ((1 - p_a) * M - p_a * LGD)
HURDLE = 0.15

grade_edges = [0, 0.01, 0.025, 0.05, 0.10, CUT]
grade_names = ["A (<1%)", "B (1-2.5%)", "C (2.5-5%)", "D (5-10%)", f"E (10-{CUT:.1%})"]
grade = pd.cut(p_a, grade_edges, labels=grade_names, include_lowest=True)
ecl_tab = pd.DataFrame({"grade": grade, "A": A_a, "p": p_a, "ecl12": ecl12, "ecl_life": ecl_life,
                        "cap": capital, "prof": exp_profit}).groupby("grade", observed=True).agg(
    loans=("A", "size"), exposure=("A", "sum"), avg_pd=("p", "mean"), ecl12=("ecl12", "sum"),
    ecl_life=("ecl_life", "sum"), capital=("cap", "sum"), profit=("prof", "sum"))
ecl_tab["ecl12_coverage"] = ecl_tab.ecl12 / ecl_tab.exposure
ecl_tab["lifetime_coverage"] = ecl_tab.ecl_life / ecl_tab.exposure
ecl_tab["capital_pct"] = ecl_tab.capital / ecl_tab.exposure
ecl_tab["raroc"] = ecl_tab.profit / ecl_tab.capital
ecl_tab["meets_hurdle"] = ecl_tab.raroc >= HURDLE
ecl_tab.to_csv(f"{OUT}/ecl_capital_by_grade.csv")
print(ecl_tab.round(4).to_string())

# Same book in the severe downturn from Part 1 (default odds x2.5, LGD 65%)
o = p_a / (1 - p_a) * 2.5
p_s = o / (1 + o)
ecl12_s = (p_s * 0.65 * A_a).sum()
R["ecl"] = {"exposure": float(A_a.sum()), "ecl12": float(ecl12.sum()), "ecl12_coverage": float(ecl12.sum() / A_a.sum()),
            "ecl_lifetime": float(ecl_life.sum()), "lifetime_coverage": float(ecl_life.sum() / A_a.sum()),
            "capital": float(capital.sum()), "capital_pct": float(capital.sum() / A_a.sum()),
            "rwa_density": float(capital.sum() * 12.5 / A_a.sum()),
            "raroc_total": float(exp_profit.sum() / capital.sum()), "hurdle": HURDLE,
            "ecl12_severe": float(ecl12_s), "ecl12_severe_increase_pct": float((ecl12_s / ecl12.sum() - 1) * 100),
            "by_grade": ecl_tab.reset_index().astype({"grade": str}).round(4).to_dict(orient="records")}
print({k: v for k, v in R["ecl"].items() if k != "by_grade"})

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
g = ecl_tab.reset_index()
ax[0].bar(np.arange(len(g)) - 0.2, g.ecl12_coverage * 100, 0.4, color=AMBER, label="12-month ECL")
ax[0].bar(np.arange(len(g)) + 0.2, g.capital_pct * 100, 0.4, color=BLUE, label="Basel IRB capital")
ax[0].set_xticks(np.arange(len(g)), g.grade.astype(str), fontsize=8)
ax[0].set(ylabel="% of exposure", title="Provisions and capital by grade"); ax[0].legend(frameon=False, fontsize=8)
cols_r = [GREEN if v else RED for v in g.meets_hurdle]
ax[1].bar(np.arange(len(g)), g.raroc * 100, color=cols_r)
ax[1].axhline(HURDLE * 100, color="black", ls="--", lw=1)
ax[1].text(len(g) - 0.5, HURDLE * 100, " 15% hurdle", fontsize=8, va="bottom", ha="right")
ax[1].set_xticks(np.arange(len(g)), g.grade.astype(str), fontsize=8)
ax[1].set(ylabel="RAROC (%)", title="Return on regulatory capital by grade")
plt.tight_layout(); plt.savefig(f"{OUT}/08_ecl_capital_raroc.png"); plt.close()

# %% [markdown]
# ## 4. Monitoring: is the new applicant population drifting?
# Kaggle's `application_test.csv` is a separate batch of 48,744 applicants. We compare it with the training
# population using the **Population Stability Index (PSI)**:
# `PSI = Σ (new% − old%) × ln(new% / old%)` over 10 bins set on the training data.
# Rule of thumb: < 0.10 stable · 0.10-0.25 monitor · > 0.25 investigate / retrain.
#
# We then simulate an early-recession shift (external scores 10% lower, incomes 10% lower) to show the
# alert firing.

# %%
def psi(old, new, bins=10):
    old, new = np.asarray(old, float), np.asarray(new, float)
    o_nan, n_nan = np.isnan(old).mean(), np.isnan(new).mean()
    old, new = old[~np.isnan(old)], new[~np.isnan(new)]
    edges = np.unique(np.quantile(old, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    o = np.histogram(old, edges)[0] / max(len(old), 1) * (1 - o_nan)
    n = np.histogram(new, edges)[0] / max(len(new), 1) * (1 - n_nan)
    o, n = np.append(o, o_nan), np.append(n, n_nan)
    o, n = np.clip(o, 1e-4, None), np.clip(n, 1e-4, None)
    return float(((n - o) * np.log(n / o)).sum())

X_old = Xg.iloc[i_tr]
p_old = iso.predict(gbm.predict_proba(X_old)[:, 1])
p_new = pd_of(X_new)
num_feats = [c for c in Xg.columns if not isinstance(Xg[c].dtype, pd.CategoricalDtype)]
feat_psi = pd.Series({c: psi(X_old[c], X_new[c]) for c in num_feats}).sort_values(ascending=False)
feat_psi.to_csv(f"{OUT}/psi_by_feature.csv")

X_shock = X_new.copy()
for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_MEAN", "EXT_MIN"]:
    X_shock[c] = X_shock[c] * 0.9
for c in ["AMT_INCOME_TOTAL", "INCOME_PER_PERSON"]:
    X_shock[c] = X_shock[c] * 0.9
X_shock["CREDIT_TO_INCOME"] = X_shock.CREDIT_TO_INCOME / 0.9
X_shock["ANNUITY_TO_INCOME"] = X_shock.ANNUITY_TO_INCOME / 0.9
p_shock = pd_of(X_shock)

R["monitoring"] = {
    "n_new": int(len(X_new)),
    "score_psi_new": psi(p_old, p_new), "score_psi_shock": psi(p_old, p_shock),
    "approval_train": float((p_old < CUT).mean()), "approval_new": float((p_new < CUT).mean()),
    "approval_shock": float((p_shock < CUT).mean()),
    "avg_pd_train": float(p_old.mean()), "avg_pd_new": float(p_new.mean()), "avg_pd_shock": float(p_shock.mean()),
    "features_psi_over_010": int((feat_psi > 0.10).sum()), "features_psi_over_025": int((feat_psi > 0.25).sum()),
    "top_drift": feat_psi.head(8).round(4).to_dict(),
    "ext_mean_psi_shock": psi(X_old.EXT_MEAN, X_shock.EXT_MEAN),
}
print({k: v for k, v in R["monitoring"].items()})

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
top = feat_psi.head(10)[::-1]
ax[0].barh(top.index, top.values, color=[RED if v > 0.25 else (AMBER if v > 0.1 else GREEN) for v in top.values])
ax[0].axvline(0.10, color=AMBER, ls="--", lw=1); ax[0].axvline(0.25, color=RED, ls="--", lw=1)
ax[0].set(xlabel="PSI (new batch vs training)", title="Most-drifted features in the new batch")
ax[0].tick_params(axis="y", labelsize=7)
labels = ["Score:\nnew batch", "Score:\nsim. recession", "External score\nfeature:\nsim. recession"]
vals = [R["monitoring"]["score_psi_new"], R["monitoring"]["score_psi_shock"], R["monitoring"]["ext_mean_psi_shock"]]
ax[1].bar(labels, vals, color=[GREEN if v < 0.1 else (AMBER if v < 0.25 else RED) for v in vals])
for i, v in enumerate(vals):
    ax[1].text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
ax[1].axhline(0.10, color=AMBER, ls="--", lw=1); ax[1].axhline(0.25, color=RED, ls="--", lw=1)
ax[1].text(-0.45, 0.10, "monitor (0.10)", fontsize=8, va="bottom", ha="left", color=AMBER)
ax[1].text(-0.45, 0.25, "investigate (0.25)", fontsize=8, va="bottom", ha="left", color=RED)
ax[1].set(ylabel="PSI", title="Alerts: score vs feature monitoring")
ax[1].tick_params(axis="x", labelsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/09_monitoring_psi.png"); plt.close()

# %% [markdown]
# ## 5. Reject inference: the bias in learning only from approved loans
# **The problem:** a bank only sees repayment outcomes for loans it approved. A new model trained on those
# loans never learns what happens to the kind of people the old policy rejected — and it is then used on
# *everyone* who applies ("through-the-door" population).
#
# **Experiment with a known answer.** Home Credit's data contains outcomes for everyone, so we can recreate
# the problem and measure it:
# 1. A simple "legacy scorecard" (logistic regression on 5 variables) rejects its worst-scored 30% of the training set.
#    We hide their outcomes.
# 2. Train four models and test them all on the full, untouched test set:
#    * **Oracle** — trained with everyone's true outcome (best possible; not available in real life)
#    * **Approved-only** — what most banks actually do
#    * **Fuzzy augmentation** — score the rejects with the approved-only model, add each reject twice:
#      once as a "bad" with weight PD and once as a "good" with weight 1 − PD
#    * **Parcelling** — label each reject "bad" with probability 2 × PD (rejects assumed riskier than the model thinks)
#    * **Test-and-learn** — what leading lenders do: approve a random 10% of would-be rejects, observe how they repay,
#      and add them to the training data. (We also tried up-weighting them ×10 to stand in for all rejects; it made
#      results worse because it amplifies noise in a small sample.) This costs real money if rejects are bad risks,
#      so we report the profit or loss on those experimental loans.
# 3. Compare ranking power (AUC), whether predicted default matches actual default on the rejected-type applicants,
#    and profit at the break-even cutoff.

# %%
legacy_cols = ["EXT_SOURCE_2", "EXT_SOURCE_3", "AGE_YEARS", "CREDIT_TO_INCOME", "ANNUITY_TO_INCOME"]
legacy = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))
legacy.fit(Xg.iloc[i_tr][legacy_cols], y[i_tr])
leg_tr = legacy.predict_proba(Xg.iloc[i_tr][legacy_cols])[:, 1]
leg_te = legacy.predict_proba(X_te[legacy_cols])[:, 1]
REJECT_SHARE = 0.30
thr = np.quantile(leg_tr, 1 - REJECT_SHARE)
acc = leg_tr < thr
rej_region_te = leg_te >= thr

def fit(Xf, yf, w=None):
    m = HistGradientBoostingClassifier(learning_rate=0.08, max_iter=400, max_leaf_nodes=31, min_samples_leaf=100,
                                       l2_regularization=1.0, categorical_features="from_dtype", early_stopping=True,
                                       validation_fraction=0.15, n_iter_no_change=30, random_state=SEED)
    return m.fit(Xf, yf, sample_weight=w)

Xtr, ytr = Xg.iloc[i_tr].reset_index(drop=True), y[i_tr]
models = {}
models["Oracle (all outcomes known)"] = fit(Xtr, ytr)
kgb = fit(Xtr[acc], ytr[acc])
models["Approved-only (typical bank)"] = kgb
p_rej = kgb.predict_proba(Xtr[~acc])[:, 1]
Xa = pd.concat([Xtr[acc], Xtr[~acc], Xtr[~acc]], ignore_index=True)
ya = np.concatenate([ytr[acc], np.ones((~acc).sum()), np.zeros((~acc).sum())])
wa = np.concatenate([np.ones(acc.sum()), p_rej, 1 - p_rej])
models["Fuzzy augmentation"] = fit(Xa, ya, wa)
rng = np.random.RandomState(SEED)
y_parc = (rng.rand((~acc).sum()) < np.clip(2 * p_rej, 0, 1)).astype(int)
models["Parcelling (2x inflation)"] = fit(pd.concat([Xtr[acc], Xtr[~acc]], ignore_index=True),
                                          np.concatenate([ytr[acc], y_parc]))
TEST_SHARE = 0.10
rej_pos = np.where(~acc)[0]
test_pick = rng.choice(rej_pos, int(len(rej_pos) * TEST_SHARE), replace=False)
Xt = pd.concat([Xtr[acc], Xtr.iloc[test_pick]], ignore_index=True)
yt = np.concatenate([ytr[acc], ytr[test_pick]])
models["Test-and-learn (10% of rejects)"] = fit(Xt, yt)
A_tr = meta.AMT_CREDIT.values[i_tr]
test_cost = float(np.where(ytr[test_pick] == 0, M * A_tr[test_pick], -LGD * A_tr[test_pick]).sum())

BE = M / (M + LGD)
ri = []
for name, mdl in models.items():
    p = mdl.predict_proba(X_te)[:, 1]
    appr_ = p < BE
    prof = np.where(y_te == 0, M * A_te, -LGD * A_te)[appr_].sum()
    ri.append({"model": name, "auc_all_applicants": roc_auc_score(y_te, p),
               "auc_rejected_type": roc_auc_score(y_te[rej_region_te], p[rej_region_te]),
               "predicted_default_rejected_type": float(p[rej_region_te].mean()),
               "actual_default_rejected_type": float(y_te[rej_region_te].mean()),
               "approval_rate": float(appr_.mean()), "profit": float(prof)})
ri = pd.DataFrame(ri)
ri["underestimate_pts"] = (ri.actual_default_rejected_type - ri.predicted_default_rejected_type) * 100
o_, k_ = ri.iloc[0], ri.iloc[1]
ri["profit_gap_closed_pct"] = (ri.profit - k_.profit) / (o_.profit - k_.profit) * 100
ri.to_csv(f"{OUT}/reject_inference.csv", index=False)
print(ri.round(4).to_string())
R["reject_inference"] = {"reject_share": REJECT_SHARE, "test_and_learn_loans": int(len(test_pick)),
                         "test_and_learn_profit_on_experiment": test_cost, "actual_default_accepted_train": float(ytr[acc].mean()),
                         "actual_default_rejected_train": float(ytr[~acc].mean()),
                         "results": ri.round(5).to_dict(orient="records")}

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
short = ["Oracle", "Approved\nonly", "Fuzzy\naug.", "Parcel-\nling", "Test &\nlearn"]
pal = [GREY, RED, BLUE, BLUE, GREEN]
ax[0].bar(short, ri.predicted_default_rejected_type * 100, color=pal)
ax[0].axhline(ri.actual_default_rejected_type.iloc[0] * 100, color="black", ls="--", lw=1)
ax[0].text(4.4, ri.actual_default_rejected_type.iloc[0] * 100, "actual", fontsize=8, va="bottom", ha="right")
ax[0].set(ylabel="Avg predicted default (%)", title="Risk of 'rejected-type' applicants")
ax[1].bar(short, ri.profit / 1e9, color=pal)
lo = ri.profit.min() / 1e9
ax[1].set_ylim(lo * 0.97, ri.profit.max() / 1e9 * 1.01)
ax[1].set(ylabel="Profit on all applicants (bn units)", title="Profit at break-even cutoff")
for a in ax:
    a.tick_params(axis="x", labelsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/10_reject_inference.png"); plt.close()

# %%
with open(f"{OUT}/advanced_results.json", "w") as f:
    json.dump(R, f, indent=2, default=float)
print("done")
