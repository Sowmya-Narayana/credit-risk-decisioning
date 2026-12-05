# Credit risk: who to lend to, and at what price

I'm Sowmya, a Business Analytics student at IISc ([portfolio](https://sowmya-narayana-portfolio.netlify.app/credit.html)). This is a credit-risk project I built on Home Credit's public loan data. I started with a default model and kept going until I had something closer to what a lending team would actually use.

## Why I picked this

I wanted to learn how a bank goes from "this person might default" to "approve, at this rate". The modelling part is well covered online. What I found less of was the next step: choosing the cutoff with money in mind, pricing the risk, working out provisions and capital, and checking the model still holds up in a bad year. So that's where I spent most of my time.

My first attempt used the German Credit dataset. It's small, and the copy I had didn't even have the default column, so I switched to Home Credit, which is much bigger and closer to real lending data.

## Questions I wanted to answer

1. Which applicants should be approved to make the most profit? How does that compare with approving everyone, or with the usual 50% cutoff?
2. Which groups are charged too little or too much for their risk?
3. Does the rule treat men and women, or young and older applicants, very differently?
4. Could it actually go live? That means explaining each decline, estimating IFRS 9 provisions and Basel capital, and spotting when the model starts drifting.
5. A bank only sees repayments for loans it approved. How much does that bias the model, and what helps?
6. What happens in a recession, or if the economy shifts away from carbon-heavy jobs?

## The data

I used the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) competition data on Kaggle. Home Credit lends to people with thin or no credit history. The training file has 307,511 applications, and 8.1% of them later had trouble repaying.

| File | What's in it | What I used it for |
|---|---|---|
| `application_train.csv` | One row per application: income, loan amount, annuity, job, family, housing, three external credit scores | Main table, and the `TARGET` column (1 = payment difficulties) |
| `bureau.csv` | The applicant's loans with other lenders | Number of loans, total debt, overdue amounts |
| `previous_application.csv` | Earlier applications to Home Credit | How often they were refused, amount asked vs granted |
| `installments_payments.csv` | Every past instalment, when it was due and when it was paid | Late and short payments |
| `application_test.csv` | Applications without the answer | Not used, since there's nothing to check against |

The data has no interest rates, recoveries or currency. So I assumed a 12% margin and that a default loses half the loan, and I show further down how the answer moves if those numbers change. I haven't uploaded the data itself; the steps to download it are under "How to run".

## What I did

1. **Built the features.** I joined the bureau, previous-application and instalment tables onto each application and summarised them into 150 columns, like the share of past instalments paid late or loan-to-income.
2. **Held data back.** 60% for training, 20% for calibration and 20% for testing. Everything reported below comes from the test set (61,503 applications).
3. **Trained two models.** A logistic regression scorecard as the benchmark, and gradient boosting. I calibrated the boosting model so that a predicted 10% risk really means about 1 in 10 default. The profit maths depends on that.
4. **Picked the cutoff.** With a 12% margin and a 50% loss, a loan pays only if the default risk is under 12 / (12 + 50) = 19.4%. I scanned every cutoff on the test set to check that in practice; it peaked at 17.5%.
5. **Checked pricing and fairness** by score band, gender and age, then ran a mild and a severe downturn.
6. **Part 2:** decline reasons, risk-based pricing, IFRS 9 / Basel numbers, a drift alert, and an experiment on the approved-loans-only bias.
7. **Part 3:** a climate stress test, using income shocks plus a job-loss overlay for borrowers in carbon-heavy sectors.
8. **Wrote it up** as a short memo to an imaginary head of retail lending: [`Credit_Risk_Memo.pdf`](Credit_Risk_Memo.pdf).

![Profit at each approval cutoff: it peaks near the break-even risk level](results/03_profit_vs_cutoff.png)
*Profit at each approval cutoff: it peaks near the break-even risk level.*

## Results (held-out test set: 61,503 applications)

| Policy | Approval rate | Default rate of approved loans | Profit (bn currency units) |
|---|---|---|---|
| Approve everyone | 100% | 8.1% | 2.71 |
| Standard 50% "accuracy" cutoff | 99.5% | 7.8% | 2.74 |
| **Profit-based cutoff (PD < 17.5%)** | **88.2%** | **5.5%** | **2.89 (+6.7%)** |

- **Model:** calibrated gradient boosting, **AUC 0.775** (Gini 0.55, KS 0.42). Benchmark logistic scorecard: AUC 0.757.
- **Pricing:** the lowest bureau-score fifth of borrowers (18.7% default rate) would need a **20.1%** margin to earn the portfolio-average return, but pays 12%. The top fifth (2.5% default) could be cut to about **8.4%**.
- **Fairness:** gender is excluded from the model. The men's approval rate is 0.94 times the women's (passes the 0.80 four-fifths screen). **Under-25s are at 0.78**, which is flagged for review.
- **Stress test:** in a severe downturn, approving everyone earns 0.09bn. The model cutoff keeps 0.98bn. Tightening the cutoff to PD < 15.6% keeps **1.50bn**.

See [`Credit_Risk_Memo.pdf`](Credit_Risk_Memo.pdf) for the one-page memo to a (hypothetical) Head of Retail Lending.

---

## How each number was derived

**1. Default probability (PD).** For each applicant, the model estimates the chance they will have payment difficulties. The model was trained on 60% of the data. Another 20% was used to *calibrate* it, which means adjusting the scores so that "10%" really means about 10% of such borrowers default (see the calibration chart). All results are reported on the last 20%, which the model never saw.

**2. Cost matrix (per 1 unit lent).** These are stated assumptions, because the dataset has no interest rates or recovery data:

| | Borrower repays | Borrower defaults |
|---|---|---|
| Approve | +12% (net margin *m*) | −50% (loss given default, *LGD*) |
| Reject | 0 | 0 |

**3. Break-even rule.** The expected profit of approving is `amount × [(1 − PD) × m − PD × LGD]`. That is positive only when
`PD < m / (m + LGD) = 0.12 / 0.62 = 19.4%`.
Scanning every cutoff on the test set puts the actual best at **17.5%**. The profit curve is almost flat in this range, so the two cutoffs differ by only 0.1% in profit. The theory and the data agree.

**4. Profit uplift.** (2.89 − 2.71) / 2.71 = **+6.7%**, which is 0.18bn more profit on 36.9bn lent.

**5. Sensitivity.** Across margins of 8 / 12 / 16% and LGD of 40 / 50 / 60%, the best cutoff ranges from 12.5% to 28%, and the uplift ranges from +1.3% to +41.3% (`results/sensitivity.csv`). The thinner the margin, the more a good cutoff matters.

**6. Fair margin per segment.** Portfolio-average profit per 100 lent = 100 × [(1 − 0.0807) × 0.12 − 0.0807 × 0.50] = **6.99**.
A segment with default rate *d* earns the same return at `m_fair = (0.0699 + d × 0.50) / (1 − d)`.
Example for the lowest score fifth: (0.0699 + 0.187 × 0.5) / (1 − 0.187) = **20.1%**.

**7. Fairness metrics** (at the 17.5% cutoff, test set):
- *Approval ratio* = a group's approval rate ÷ the highest group's rate. Below 0.80 is a red flag under the "four-fifths rule".
- *Good-borrower approval rate* = the share approved among people who actually repaid. This is the "equal opportunity" check.

**8. Stress test.** A downturn is modelled by multiplying each borrower's default *odds* (PD / (1 − PD)) and raising LGD:
mild = odds × 1.5 with LGD 55%; severe = odds × 2.5 with LGD 65%. The re-optimised cutoff applies the break-even rule to the stressed numbers: 0.12 / (0.12 + 0.65) = 15.6%.

---

## Part 2: Production readiness (`advanced_analysis.ipynb`)

| # | Check | Result |
|---|---|---|
| 1 | **Reason codes**: can we explain each decline? | 3 reasons for each of 7,277 declines. External scores are in the top 3 for 96%, bureau debt for 75%, late past payments for 40%. Fixing the main reason alone flips 94% of decisions. Age is a top-3 driver in only 0.2%. |
| 2 | **Price-sensitive pricing** | Optimal margin rises from 11.8% (safest band) to 33.5% (riskiest). **+13.2% profit** on 10.7% less volume. The range is +5.5% to +47.3% depending on price sensitivity. |
| 3 | **Expected credit loss and capital** | 12-month ECL = **2.6%** of exposure (lifetime 5.2%). Basel IRB capital = 5.7% (risk-weight density 71%, close to the 75% standardised retail weight). ECL rises 190% in a severe downturn. |
| 4 | **Monitoring (PSI)** | The new batch's score is stable (PSI 0.001), but loan term drifted sharply (PSI 1.17). In a simulated recession the **score PSI misses it (0.066) while feature PSI catches it (0.35)**. |
| 5 | **Reject inference** | A model trained on approved loans only underestimates rejected-type risk by 4.6 points and loses 2.6% profit. Fuzzy augmentation didn't help and parcelling over-corrected. **Approving a random 10% of rejects closed 69% of the gap**, and those loans were profitable. |

### How these numbers were derived

**1. Reason codes.** The 150 features are grouped into 12 customer-readable reasons. For each declined applicant, one group at a time is replaced with a typical approved applicant's values (the median, or the most common category). The drop in the model's score measures that reason's impact, and the 3 biggest are reported. Age is calculated but kept out of the reasons, because most fair-lending rules don't allow it as a stated reason. Output: `results/reason_code_examples.csv` (3 sample decline letters).

**2. Pricing.** Take-up is `1 / (1 + e^{k(m − m₀)})`, with m₀ set so that 70% accept at 12%. Price sensitivity *k* runs from 30 (band 1) to 10 (band 10). For example, in band 1 at 70% take-up, +1 point of margin loses about 30 × 0.7 × 0.3 ≈ 6 points of take-up. For each of 10 equal-sized PD bands, we search margins from 2% to 40% to maximise `take-up × Σ amount × [(1 − PD)·m − PD·LGD]`. Comparison: uniform 12% with the Part-1 cutoff, under the same take-up assumption.

**3. ECL and capital.**
- 12-month ECL = PD × 50% × amount, summed over the 54,226 approved test loans: 0.87bn on 33.1bn of exposure = 2.6%.
- Lifetime PD = 1 − (1 − PD)^(term in years).
- Basel IRB, "other retail": correlation R = 0.03·w + 0.16·(1 − w), where w = (1 − e^(−35·PD)) / (1 − e^(−35)). Capital K = LGD × [Φ((Φ⁻¹(PD) + √R·Φ⁻¹(0.999)) / √(1 − R)) − PD]. PD floor is 0.05%.
- RAROC = expected profit ÷ capital. The results (53% to 363%) are implausibly high. That signals the 12% *net* margin assumption is generous, so validate it first.

**4. PSI.** PSI = Σ (new% − old%) × ln(new% / old%), using 10 bins cut at the training-set deciles, plus a bin for missing values. "New" is Kaggle's `application_test.csv` (48,744 applicants with no outcomes). The recession scenario sets external scores and income 10% lower.

**5. Reject inference.** A legacy logistic scorecard (5 variables) rejects its worst 30% of the training set (actual default 15.6%, against 4.8% for those it accepted). All models use the same gradient-boosting settings and are tested on the full test set. "Profit gap closed" = (method − approved-only) ÷ (oracle − approved-only). Test-and-learn adds a random 10% of rejects with their true outcomes. Up-weighting them ×10 made results worse, because it amplifies noise in a small sample.

---

## Part 3: Climate stress test (`climate_stress_test.ipynb`)

**Question for a bank's climate-risk committee:** if the economy shifts away from carbon, or fails to, how much more could this loan book lose, which borrowers drive that, and what should change today?

| | Result |
|---|---|
| Exposure | Borrowers in carbon-exposed sectors (power, transport, construction, industry) are **10%** of the approved book |
| Model-risk finding | Through the credit model alone, a 40% income cut raises average PD by only **4%**. The data agree: default rates range only from 7.6% to 8.9% across affordability deciles. Approval scorecards understate climate risk, so a **job-loss overlay** is added |
| Orderly transition | Book ECL **+3%**; high-exposure ECL +10% |
| Disorderly transition | Book ECL **+30%**, capital +8%. High-exposure ECL **+66%**, return on capital 144% → 88% |
| Hot house world | Book ECL +14%, spread evenly across sectors |
| Decision | **Price, don't ration:** +2.7 pts margin for high exposure, +1.2 for medium, +0.6 for low. Tightening approvals would cost 0.8% of today's profit and still not help in the disorderly case (-0.2%) |
| Robustness | Book-level result barely depends on how the anonymised "Industry" types are mapped (+30% to +28%). The high-tier result depends mainly on job-loss assumptions (see the sensitivity chart) |

### Why I did each step

| Step | Why | Alternative rejected |
|---|---|---|
| Transmit climate risk through **borrowers' jobs** | Consumer borrowers don't emit much, but their income depends on their employer's sector | Applying one multiplier to everyone hides which borrowers drive the risk |
| Re-score each borrower with the credit model | Gives each loan its own stressed PD, so results differ by sector | A flat PD uplift can't inform sector pricing |
| Check whether the model responds to income | A stress test is only as good as its transmission; the check revealed the model barely reacts | Trusting the model's output would have understated the disorderly-case loss |
| Job-loss overlay (a "satellite" assumption) | Job loss, not a lower income level, is what breaks borrowers; this is the standard fix in bank stress tests | Inventing a large income elasticity the data don't support |
| Three NGFS-style scenarios | The language supervisors and banks already use | A single "bad case" gives no sense of the range |
| Sensitivity to mapping and job-loss assumptions | Industry types are anonymised and shock sizes are judgement calls | Presenting one number as if it were certain |
| Pricing vs approval comparison | A committee needs a decision, not just a loss estimate | Stopping at "losses go up by X%" |

### How the numbers were derived
- **Tiers.** ORGANIZATION_TYPE is mapped as follows. High: Electricity, Transport 1–4, Construction, Industry 1–13. Medium: Agriculture, Trade 1–7, Business Entity 1–3, Self-employed, Housing, Realtor, Hotel, Restaurant. Low: everything else.
- **Shocks.** Each borrower's income is multiplied by (1 − cut), and loan-to-income, instalment-to-income, income per person and bureau debt-to-income are recomputed. The borrower is then re-scored with the calibrated gradient-boosting model from Part 1.
- **Stressed PD** = (1 − job-loss rate) × PD(cut income) + job-loss rate × max(PD(income × 0.4), 35%). This is then multiplied on the odds scale by the macro drag.
- **ECL** = PD × 50% × exposure. **Capital** = the Basel IRB "other retail" K × exposure. **RAROC** = exposure × [(1 − PD) × 12% − PD × 50%] ÷ capital. All are calculated on the 54,226 approved test-set loans.
- **Margin add-on** = the margin that keeps expected profit per unit lent unchanged: (base profit per unit + stressed PD × LGD) ÷ (1 − stressed PD) − 12%, exposure-weighted.
- **Cost of caution** compares the realised profit of applying the 17.5% cutoff to disorderly PDs with today's policy, using actual test-set outcomes.

**Limitations:** this is a scenario analysis, not a forecast. Sector codes are anonymised, and job-loss rates are assumptions anchored on 22 unemployed applicants, which is far too few to estimate a rate. Physical risk is captured only through a macro drag and an extra income cut for outdoor work. A real version would use employer NIC codes, sector emissions intensity and labour-market data.

---

## Glossary
- **Default / TARGET:** Home Credit's label. 1 = the client was late beyond a threshold on early instalments.
- **AUC:** the chance that the model ranks a random defaulter as riskier than a random repayer. 0.5 = coin flip, 1.0 = perfect.
- **Gini:** 2 × AUC − 1. This is the version banks usually report.
- **KS:** the biggest gap between the cumulative score distributions of defaulters and repayers. Higher means better separation.
- **Calibration:** whether predicted probabilities match actual default rates.
- **LGD (loss given default):** the share of the loan lost when a borrower defaults, after recoveries.
- **EXT_SOURCE 1–3:** external credit scores supplied with the data. Together they're the strongest predictor.
- **Gradient boosting:** many small decision trees added one at a time, each fixing the errors of the ones before.
- **ECL (expected credit loss):** money set aside now for losses expected later (IFRS 9 in most countries, Ind AS 109 in India).
- **IRB capital:** the equity buffer Basel rules require against *unexpected* losses.
- **RAROC:** risk-adjusted return on capital, i.e. profit ÷ capital needed.
- **PSI (population stability index):** how much a distribution has shifted. Below 0.10 is stable, 0.10–0.25 means monitor, above 0.25 means investigate.
- **Transition / physical risk:** losses from the shift to a low-carbon economy / from climate damage itself.
- **NGFS:** the Network for Greening the Financial System, central banks' standard climate scenarios.
- **Satellite model / overlay:** an assumption or model outside the main credit model, used to translate shocks into defaults.
- **Reject inference:** correcting for the fact that outcomes are only seen for loans that were approved.

## Top risk drivers
External credit scores (by far the biggest), loan term (credit ÷ annuity), age, credit-to-goods-price ratio, annuity size, bureau debt ratio, and the share of past instalments paid late (`results/02_feature_importance.png`).

## Repository
```
credit_risk_project.ipynb   Part 1: model, profit cutoff, segments, fairness, stress test
advanced_analysis.ipynb     Part 2: reason codes, pricing, ECL/capital, monitoring, reject inference
climate_stress_test.ipynb   Part 3: climate transition and physical risk stress test
*.py                        the same code as scripts
Credit_Risk_Memo.pdf        one-page memo + production-readiness and climate stress-test appendices
results/                    charts (01–12) and CSV outputs behind every number
```

## How to run
1. From Kaggle (link above), download `application_train.csv`, `application_test.csv`, `bureau.csv`, `previous_application.csv` and `installments_payments.csv` into a folder called `data/`.
2. `pip install -r requirements.txt`
3. Run `credit_risk_project.ipynb`, then `advanced_analysis.ipynb`, then `climate_stress_test.ipynb` (about 5 minutes each, under 7 GB of RAM). Part 1 saves the model to `results/cache/` for Part 2.

## Limitations
- Margin, LGD and price sensitivity are assumptions, not Home Credit's actual economics. That's why sensitivity ranges are shown throughout.
- The data contains only *approved* loans. Part 2 simulates the resulting bias, but Home Credit's own historical rejects stay unseen.
- Pricing ignores adverse selection (at higher rates, the customers who still accept tend to be riskier).
- The TARGET flag marks payment difficulties, which is broader than a write-off, so a 50% LGD is conservative.
- A real rollout would need regulatory model validation, a monitoring plan and a champion-challenger pilot.
