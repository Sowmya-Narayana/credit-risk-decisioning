# %% [markdown]
# # Part 3: Climate stress test of the retail loan book
# **Question for a bank's climate-risk committee:** *if the economy shifts away from carbon, or fails to, how much
# more could this loan book lose, which borrowers drive that, and what should we change today?*
#
# **How climate risk reaches consumer loans:** households don't emit much themselves, but their **jobs** may sit in
# carbon-exposed sectors. A carbon price or sudden policy shift cuts incomes and jobs in those sectors, borrowers
# struggle to repay, and defaults rise. This is the *transition risk* channel. *Physical risk* (heat, floods) hits
# outdoor work and the wider economy.
#
# **Approach**
# 1. Map each borrower's employer sector to high / medium / low transition exposure.
# 2. Three scenarios, loosely following the NGFS families (Network for Greening the Financial System, the central
#    banks' standard climate scenarios): **Orderly**, **Disorderly**, **Hot house world**.
# 3. Apply each scenario's income and job-loss shocks to every borrower, recompute their affordability ratios, and
#    **re-score them with the Part 1 credit model**, so each loan gets its own stressed default probability (PD).
# 4. Translate into expected credit loss (ECL), regulatory capital, return on capital (RAROC), approvals and pricing.
# 5. Test how much the answers depend on the sector mapping.
#
# **This is a scenario analysis, not a forecast.** Every shock size below is an assumption, stated so it can be
# challenged. That is also how supervisors' climate stress tests work.
#
# Run `credit_risk_project` first (it saves the model to `results/cache/`).

# %%
import os, json, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

warnings.filterwarnings("ignore")
OUT = os.environ.get("OUT_DIR", "results")
SEED = 42
rng = np.random.RandomState(SEED)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10, "axes.titleweight": "bold"})
BLUE, RED, GREY, GREEN, AMBER, PURPLE = "#1f5fa8", "#c0392b", "#8c8c8c", "#2e8b57", "#d68910", "#7d3c98"
C = pickle.load(open(f"{OUT}/cache/model_and_data.pkl", "rb"))
Xg, gbm, iso, CUT, M, LGD = C["Xg"], C["gbm"], C["iso"], C["best_cutoff"], C["M"], C["LGD"]
i_te, meta = C["i_te"], C["meta"]
X = Xg.iloc[i_te].reset_index(drop=True)
A = meta.AMT_CREDIT.values[i_te]
p_base = iso.predict(gbm.predict_proba(X)[:, 1])
R = {}

def score(Xs):
    return iso.predict(gbm.predict_proba(Xs)[:, 1])

# %% [markdown]
# ## 1. Which borrowers are exposed?
# **Why:** the shock should hit the people whose income depends on carbon-intensive activity, not everyone equally.
#
# | Tier | Employer sectors (as recorded by Home Credit) | Reasoning |
# |---|---|---|
# | **High** | Electricity, Transport (types 1-4), Construction, Industry (types 1-13) | Fossil power, freight, cement/steel-heavy building and manufacturing face carbon pricing first |
# | **Medium** | Agriculture, Trade (types 1-7), Business entities (types 1-3), Self-employed, Housing, Realtor, Hotel, Restaurant | Indirect exposure via energy costs and demand |
# | **Low** | Government, health, education, finance, police/military, postal, telecom, services, other, not stated (mostly pensioners) | Little direct link to carbon-intensive activity |
#
# **Data limit:** Home Credit anonymises manufacturing as "Industry: type 1-13", so we cannot tell steel from
# software. The baseline treats all of them as high; section 6 tests treating half or none of them as high.

# %%
org = X.ORGANIZATION_TYPE.astype(str)
def tier_map(industry_rule="all_high"):
    t = pd.Series("Low", index=org.index)
    med = org.str.startswith(("Trade", "Business Entity")) | org.isin(
        ["Agriculture", "Self-employed", "Housing", "Realtor", "Hotel", "Restaurant"])
    high = org.str.startswith("Transport") | org.isin(["Electricity", "Construction"])
    ind = org.str.startswith("Industry")
    ind_n = org.str.extract(r"type (\d+)")[0].astype(float)
    if industry_rule == "all_high":
        high |= ind
    elif industry_rule == "half_high":
        high |= ind & (ind_n <= 6); med |= ind & (ind_n > 6)
    elif industry_rule == "all_medium":
        med |= ind
    t[med] = "Medium"; t[high] = "High"
    return t.values
TIER = tier_map("all_high")
appr = p_base < CUT
expo = pd.DataFrame({"tier": TIER, "A": A, "appr": appr, "p": p_base}).groupby("tier").agg(
    applicants=("A", "size"), approved=("appr", "sum"), exposure_approved=("A", lambda s: s[appr[s.index]].sum()),
    avg_pd=("p", "mean"))
expo["share_of_approved_exposure"] = expo.exposure_approved / expo.exposure_approved.sum()
R["exposure"] = expo.round(4).reset_index().to_dict(orient="records")
print(expo.round(3))

# %% [markdown]
# ## 2. Model check: does the credit model react to income shocks?
# **Why:** this stress test pushes income shocks *through the credit model*. If the model barely reacts to income, it
# will understate climate risk however large the shocks are. Supervisors call this a **transmission** problem: the
# model was built to rank applicants at approval, not to translate economic shocks into defaults.
#
# We cut every approved borrower's income by 10%, 20% and 40% and measure the change in average PD, then compare with
# the data: how much does the default rate rise from the lowest to the highest affordability decile
# (instalment ÷ income)?

# %%
resp = []
def _shock(Xs, f):
    Xs = Xs.copy()
    for c in ["AMT_INCOME_TOTAL", "INCOME_PER_PERSON"]:
        Xs[c] = Xs[c] * f
    for c in ["CREDIT_TO_INCOME", "ANNUITY_TO_INCOME", "BUR_DEBT_TO_INCOME"]:
        Xs[c] = Xs[c] / f
    return Xs
for c_ in [0.1, 0.2, 0.4, 0.6]:
    p_ = score(_shock(X[appr], 1 - c_))
    resp.append({"income_cut": c_, "avg_pd_change_rel": float(p_.mean() / p_base[appr].mean() - 1)})
ati = X.ANNUITY_TO_INCOME.values
y_all = C["y"][i_te]
dec_ = pd.qcut(ati, 10, labels=False, duplicates="drop")
emp_grad = pd.Series(y_all).groupby(dec_).mean()
R["model_response"] = {"pd_change_by_income_cut": resp,
                       "data_default_rate_lowest_affordability_decile": float(emp_grad.iloc[0]),
                       "data_default_rate_highest_affordability_decile": float(emp_grad.iloc[-1]),
                       "data_default_rate_max_decile": float(emp_grad.max())}
print(R["model_response"])

# %% [markdown]
# **Reading it:** a 40% income cut raises the model's average PD only modestly, and the data agree: at approval, the
# share of income going to instalments barely separates good from bad borrowers (default rates from about 7% to 9% across
# deciles). Income *level* is not what breaks a borrower; **losing the job** is. Home Credit's few unemployed applicants
# defaulted at about 36% (22 people, too few to model). So the scenarios below add a **job-loss overlay**, the standard fix
# in bank stress testing (a "satellite" assumption outside the scoring model): a borrower who loses their job is given a
# PD of at least **35%** (tested from 20% to 50% in section 6).

# %% [markdown]
# ## 3. Scenarios (assumptions)
# Each scenario sets, per tier, an **income cut** for everyone in it and a **job-loss probability**; a borrower who
# loses their job is assumed to keep 40% of income (benefits, severance, a household partner). There is also a
# **macro drag** on all borrowers, a multiplier on default *odds* for effects the model can't see (weaker economy,
# higher prices). Job losers get the PD floor from section 2.
#
# | Scenario | Story | High tier | Medium tier | Low tier | Macro drag |
# |---|---|---|---|---|---|
# | **Orderly** | Carbon price rises steadily and predictably | -5% income, 2% job loss | -2%, 0.5% | none | x1.00 |
# | **Disorderly** | Late, sudden policy shock | -15% income, 8% job loss | -5%, 2% | -1% | x1.20 |
# | **Hot house** | Little transition, rising physical damage | -3% (+ -8% for outdoor sectors) | -3% | -3% | x1.15 |
#
# Outdoor sectors (agriculture, construction, transport) take extra income loss in the hot-house case from heat and
# disruption. Shock sizes are deliberately round so a reviewer can swap in their own.

# %%
SCEN = {
    "Orderly":    {"High": (0.05, 0.02), "Medium": (0.02, 0.005), "Low": (0.0, 0.0), "macro": 1.00, "outdoor": 0.0},
    "Disorderly": {"High": (0.15, 0.08), "Medium": (0.05, 0.02), "Low": (0.01, 0.0), "macro": 1.20, "outdoor": 0.0},
    "Hot house":  {"High": (0.03, 0.0), "Medium": (0.03, 0.0), "Low": (0.03, 0.0), "macro": 1.15, "outdoor": 0.08},
}
outdoor = (org.isin(["Agriculture", "Construction"]) | org.str.startswith("Transport")).values

def shock_income(Xs, factor):
    """Scale income and recompute every feature built from it."""
    Xs = Xs.copy()
    f = np.asarray(factor, float)
    Xs["AMT_INCOME_TOTAL"] = Xs.AMT_INCOME_TOTAL * f
    Xs["CREDIT_TO_INCOME"] = Xs.CREDIT_TO_INCOME / f
    Xs["ANNUITY_TO_INCOME"] = Xs.ANNUITY_TO_INCOME / f
    Xs["INCOME_PER_PERSON"] = Xs.INCOME_PER_PERSON * f
    Xs["BUR_DEBT_TO_INCOME"] = Xs.BUR_DEBT_TO_INCOME / f
    return Xs

def odds(p, k):
    o = p / (1 - p) * k
    return o / (1 + o)

PD_JOBLOSS = 0.35
def stressed_pd(scen, tier, pd_jobloss=None):
    pd_jobloss = PD_JOBLOSS if pd_jobloss is None else pd_jobloss
    s = SCEN[scen]
    cut = np.array([s[t][0] for t in tier]) + outdoor * s["outdoor"]
    jl = np.array([s[t][1] for t in tier])
    p_keep = score(shock_income(X, 1 - cut))                         # still employed, lower income
    p_lose = np.maximum(score(shock_income(X, 0.4 * (1 - cut))), pd_jobloss) if jl.max() > 0 else p_keep   # job-loss overlay
    return odds((1 - jl) * p_keep + jl * p_lose, s["macro"])

# %% [markdown]
# ## 4. What happens to losses, capital and returns?
# On the **current approved book** (loans with base PD below the Part 1 cutoff of 17.5%):
# * **ECL** (12-month expected credit loss) = PD × LGD × exposure, the money set aside today.
# * **IRB capital** = the Basel "other retail" formula from Part 2, the equity held against unexpected loss.
# * **RAROC** = expected profit ÷ capital, with expected profit = exposure × [(1 − PD) × 12% − PD × 50%].
#
# Recomputing PD borrower by borrower (instead of one multiplier for all) is what lets the results differ by sector.

# %%
def irb_k(pd_, lgd=LGD):
    pd_ = np.clip(pd_, 0.0005, 0.9999)
    w = (1 - np.exp(-35 * pd_)) / (1 - np.exp(-35)); r = 0.03 * w + 0.16 * (1 - w)
    return lgd * (norm.cdf((norm.ppf(pd_) + np.sqrt(r) * norm.ppf(0.999)) / np.sqrt(1 - r)) - pd_)

def book_metrics(p, mask, tier=None):
    a = A[mask]; pp = p[mask]
    ecl = (pp * LGD * a).sum(); cap = (irb_k(pp) * a).sum(); prof = (a * ((1 - pp) * M - pp * LGD)).sum()
    return {"exposure": float(a.sum()), "avg_pd": float(np.average(pp, weights=a)), "ecl": float(ecl),
            "ecl_coverage": float(ecl / a.sum()), "capital": float(cap), "capital_pct": float(cap / a.sum()),
            "expected_profit": float(prof), "raroc": float(prof / cap)}

P = {"Base": p_base}
for sc in SCEN:
    P[sc] = stressed_pd(sc, TIER)
rows = []
for sc, p in P.items():
    rows.append({"scenario": sc, "tier": "All", **book_metrics(p, appr)})
    for t in ["High", "Medium", "Low"]:
        rows.append({"scenario": sc, "tier": t, **book_metrics(p, appr & (TIER == t))})
res = pd.DataFrame(rows)
base = res[res.scenario == "Base"].set_index("tier")
res["ecl_change_pct"] = res.apply(lambda r_: (r_.ecl / base.loc[r_.tier, "ecl"] - 1) * 100, axis=1)
res["capital_change_pct"] = res.apply(lambda r_: (r_.capital / base.loc[r_.tier, "capital"] - 1) * 100, axis=1)
res["profit_change_pct"] = res.apply(lambda r_: (r_.expected_profit / base.loc[r_.tier, "expected_profit"] - 1) * 100, axis=1)
res.to_csv(f"{OUT}/climate_scenarios_by_tier.csv", index=False)
R["scenarios"] = res.round(5).to_dict(orient="records")
print(res[["scenario", "tier", "avg_pd", "ecl", "ecl_change_pct", "capital_change_pct", "raroc"]].round(4).to_string())

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
tiers = ["High", "Medium", "Low"]; scs = list(SCEN)
xx = np.arange(len(tiers))
for i, (sc, c_) in enumerate(zip(scs, [GREEN, RED, AMBER])):
    v_ = [res[(res.scenario == sc) & (res.tier == t)].ecl_change_pct.iloc[0] for t in tiers]
    ax[0].bar(xx + (i - 1) * 0.27, v_, 0.27, color=c_, label=sc)
    for j, v in enumerate(v_):
        ax[0].text(j + (i - 1) * 0.27, v + 1, f"{v:.0f}%", ha="center", fontsize=7)
ax[0].set_xticks(xx, [f"{t} exposure" for t in tiers])
ax[0].set(ylabel="Increase in expected credit loss (%)", title="Who drives the extra losses?")
ax[0].legend(frameon=False, fontsize=8)
for i, (sc, c_) in enumerate(zip(["Base"] + scs, [GREY, GREEN, RED, AMBER])):
    v_ = [res[(res.scenario == sc) & (res.tier == t)].raroc.iloc[0] * 100 for t in tiers]
    ax[1].bar(xx + (i - 1.5) * 0.2, v_, 0.2, color=c_, label=sc)
ax[1].set_xticks(xx, [f"{t} exposure" for t in tiers])
ax[1].set(ylabel="Return on regulatory capital (%)", title="Returns by exposure tier")
ax[1].set_ylim(0, res.raroc.max() * 100 * 1.35)
ax[1].legend(frameon=False, fontsize=8, ncol=4, loc="upper center")
plt.tight_layout(); plt.savefig(f"{OUT}/11_climate_losses_by_tier.png"); plt.close()

# %% [markdown]
# ## 5. What should the bank change? Approvals and pricing
# **Why:** a stress test is only useful if it changes a decision.
# * **Approvals:** if the disorderly scenario's PDs are used for new lending, the same break-even rule from Part 1
#   (approve if PD < 12/62 ≈ 19.4%; Part 1's empirical optimum was 17.5%) approves fewer borrowers in exposed sectors.
#   We report how many fewer, by tier.
# * **Pricing:** the extra margin each tier needs to keep the *same expected profit per unit lent* as today:
#   `new margin = (base profit per unit + stressed PD × LGD) / (1 − stressed PD)`, averaged over approved loans.
# * **Cost of caution:** applying the stressed cutoff today, before any shock happens, gives up profit in the base
#   world. We report that "insurance premium".

# %%
dec = []
p_dis = P["Disorderly"]
appr_dis = p_dis < CUT
for t in ["High", "Medium", "Low", "All"]:
    m_ = (TIER == t) if t != "All" else np.ones(len(TIER), bool)
    a, pb, ps = A[appr & m_], p_base[appr & m_], p_dis[appr & m_]
    base_ppu = ((1 - pb) * M - pb * LGD)
    new_m = (base_ppu + ps * LGD) / (1 - ps)
    dec.append({"tier": t, "approval_base": float(appr[m_].mean()), "approval_disorderly_cutoff": float(appr_dis[m_].mean()),
                "margin_needed": float(np.average(new_m, weights=a)), "margin_add_on_pts": float((np.average(new_m, weights=a) - M) * 100)})
dec = pd.DataFrame(dec)
# cost of applying the stressed cutoff in the base world (realised outcomes on the test set)
y_te = C["y"][i_te]
gain = np.where(y_te == 0, M * A, -LGD * A)
prof_base_policy = float(gain[appr].sum()); prof_caution = float(gain[appr & appr_dis].sum())
R["decisions"] = {"by_tier": dec.round(4).to_dict(orient="records"),
                  "realised_profit_base_policy": prof_base_policy, "realised_profit_if_stressed_cutoff": prof_caution,
                  "cost_of_caution_pct": float((1 - prof_caution / prof_base_policy) * 100),
                  "disorderly_profit_base_policy": float((A * ((1 - p_dis) * M - p_dis * LGD))[appr].sum()),
                  "disorderly_profit_stressed_cutoff": float((A * ((1 - p_dis) * M - p_dis * LGD))[appr & appr_dis].sum())}
R["decisions"]["disorderly_gain_from_caution_pct"] = (R["decisions"]["disorderly_profit_stressed_cutoff"] /
                                                     R["decisions"]["disorderly_profit_base_policy"] - 1) * 100
print(dec.round(4)); print({k: v for k, v in R["decisions"].items() if k != "by_tier"})

# %% [markdown]
# ## 6. How sensitive is this to the assumptions?
# **Why:** the shock sizes are assumptions. In the disorderly scenario we vary (a) the job-loss rate for high-exposure
# borrowers from 0% to 20% and (b) the PD given to job losers (20%, 35%, 50%), and trace the extra ECL on the approved book.

# %%
sens = []
for jl_h in [0.0, 0.04, 0.08, 0.12, 0.16, 0.20]:
    for pdj in [0.20, 0.35, 0.50]:
        SCEN["_tmp"] = dict(SCEN["Disorderly"]); SCEN["_tmp"]["High"] = (SCEN["Disorderly"]["High"][0], jl_h)
        p_ = stressed_pd("_tmp", TIER, pdj)
        sens.append({"high_job_loss": jl_h, "pd_jobloss": pdj,
                     "ecl_change_pct": (book_metrics(p_, appr)["ecl"] / base.loc["All", "ecl"] - 1) * 100,
                     "high_tier_ecl_change_pct": (book_metrics(p_, appr & (TIER == "High"))["ecl"] / base.loc["High", "ecl"] - 1) * 100})
SCEN.pop("_tmp")
sens = pd.DataFrame(sens)
R["sensitivity_income_cut"] = sens.round(3).to_dict(orient="records")

# %% [markdown]
# ## 7. How sensitive is this to the sector mapping?
# Industry types are anonymised, so we rerun the disorderly scenario with them treated as all high (baseline),
# half high (types 1-6 high, 7-13 medium) and all medium.

# %%
rob = []
for rule in ["all_high", "half_high", "all_medium"]:
    t_ = tier_map(rule)
    p_ = stressed_pd("Disorderly", t_)
    m_all = book_metrics(p_, appr)
    rob.append({"industry_mapping": rule, "high_tier_share_of_exposure": float(A[appr & (t_ == "High")].sum() / A[appr].sum()),
                "ecl_change_pct": (m_all["ecl"] / base.loc["All", "ecl"] - 1) * 100,
                "capital_change_pct": (m_all["capital"] / base.loc["All", "capital"] - 1) * 100})
rob = pd.DataFrame(rob)
R["mapping_robustness"] = rob.round(4).to_dict(orient="records")
print(sens.round(2)); print(rob.round(3))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for pdj, c_ in [(0.20, GREEN), (0.35, RED), (0.50, PURPLE)]:
    s_ = sens[sens.pd_jobloss == pdj]
    ax[0].plot(s_.high_job_loss * 100, s_.high_tier_ecl_change_pct, marker="o", color=c_, label=f"Job losers' PD = {pdj:.0%}")
ax[0].axvline(8, color=GREY, ls="--", lw=0.8)
ax[0].text(8.3, sens.high_tier_ecl_change_pct.max() * 0.95, "disorderly\nassumption", fontsize=7)
ax[0].set(xlabel="Job-loss rate among high-exposure borrowers (%)", ylabel="High-exposure borrowers: ECL increase (%)",
          title="Sensitivity to job-loss assumptions")
ax[0].legend(frameon=False, fontsize=8)
labs = {"all_high": "Industry = all high", "half_high": "Industry = half high", "all_medium": "Industry = all medium"}
ax[1].bar([labs[r_] for r_ in rob.industry_mapping], rob.ecl_change_pct, color=[RED, AMBER, GREY])
for i, v in enumerate(rob.ecl_change_pct):
    ax[1].text(i, v + 0.5, f"+{v:.0f}%", ha="center", fontsize=9)
ax[1].set(ylabel="Disorderly: increase in ECL (%)", title="Sensitivity to the sector mapping")
ax[1].tick_params(axis="x", labelsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/12_climate_sensitivity.png"); plt.close()

# %%
with open(f"{OUT}/climate_results.json", "w") as f:
    json.dump(R, f, indent=2, default=float)
print("done")
