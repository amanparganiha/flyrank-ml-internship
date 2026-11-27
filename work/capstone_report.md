# Capstone Report — CTR / Engagement Opportunity Scoring

- **Author:** Aman Parganiha
- **Lane:** CTR / Engagement Opportunity Scoring
- **Repo:** https://github.com/amanparganiha/flyrank-ml-internship
- **Paper:** see `submission/paper_url.txt` (source: `docs/index.html`)
- **Date:** 2026-11-27

## 0. Abstract

Which search-visible pages are getting fewer clicks than their Google position normally earns, and which should an editor fix first? Using pseudonymized Google Search Console data from the FlyRank warehouse, I built one row per page per half-month: first-half features, and a second-half label (CTR below the median CTR of the page's position tier). A transparent rule (flag below-tier CTR, rank by missing clicks) was compared against a Random Forest on the same three inputs, using client-grouped validation on March 2026 and a pre-registered, run-once test on the sealed June 2026 month. In June the model ranked the whole list better (ROC AUC 0.764 vs 0.727; client-bootstrap gain +0.037 [+0.027, +0.053]), but it tied the rule at the top of the queue, and its edge shrank as CTR levels shifted between months. The output is a routed action playbook that kept 94% of the rule's at-stake clicks while removing all 135 weak picks from the top 1,000. It is a decision-support queue, not a causal claim that rewrites add clicks.

## 1. Problem framing

- **Decision:** which pages an SEO editor opens first, and what to do with each: rewrite the title/meta, work on ranking first, verify the measurement, or monitor.
- **Unit:** one content page, summarised over a half-month window.
- **Decision moment:** the 15th of the month. Features come from days 1–15, the outcome from day 16 to month end.
- **Output:** a probability per page, a ranked queue, and one action label + reason code per page.
- **Cost of a wrong call:** a false positive wastes editor time on a title that was fine. A false negative leaves a page leaking clicks for another half-month.
- **Why ML helps:** the rule already finds under-capturing pages at the top. A calibrated probability adds confidence, ranks the half of pages the rule scores zero, and makes routing possible.

## 2. Data safety

- **Data:** `fact_content_daily_performance` only, two monthly partitions: March 2026 (development) and June 2026 (sealed test, read only after the pre-registration). Seven columns: date, the two pseudonymous IDs, the GSC availability flag, impressions, clicks, summed position.
- **Excluded:**
  - every second-half number as a feature (it is the label's window);
  - GA4 (available on ~4% of rows; not this lane);
  - `dim_content` snapshot fields (built July 2026, so possibly post-decision information);
  - product flags;
  - the query table (its 90-day window does not align);
  - the `_sample` table (the same month as the sealed test).
- **Leakage checks, all asserted in the notebook:**
  - the timeline (features ≤ day 15 < label);
  - no label-derived input;
  - a planted label-derived column pushes AUC to 1.000, proving the harness sees leaks;
  - scrambling every second-half column moves no prediction (≤ 4e-16, float rounding).
- **Disclosed population choice:** pages need ≥ 100 impressions in the second half too. This drops 2.6% (March) / 6.7% (June) of first-half-eligible pages.
- **Public safety:** IDs are used for joins and grouped splits only, never as features, never printed. Clients appear only as `client_01`-style aliases. The full action-queue CSV carries pseudonymous IDs and is gitignored. The HF token comes from an environment variable and is never printed.

## 3. Baseline

The ML-07 rule, frozen before any model existed:
- **Flag:** a page whose first-half CTR is below the median first-half CTR of its position tier (≤3, ≤10, ≤20, ≤50, >50).
- **Score:** missing clicks = (tier median − page CTR) × impressions.
- No fitted weights. It is a fair comparison because it reads the same three inputs as the final model and is scored on the same pages, labels and metrics.

| | March held-out (9 clients) | June sealed, all (44 clients) |
|---|---|---|
| P@100 / P@1,000 | 0.99 / 0.982 | 0.97 / 0.988 |
| ROC AUC | 0.757 | 0.727 |
| base rate | 0.669 | 0.608 |

## 4. Model / analysis

- **Method:** `rf_3`, a Random Forest (200 trees, min 50 pages/leaf, seed 42) giving the probability of `under_capturing`. It was chosen by 5-fold GroupKFold CV on the 25 March training clients, with a rule written before any test number: *simplest candidate within 0.01 AUC of the best*. Candidates were Logistic Regression, a depth-3 tree, RF on 3 inputs, RF on 5 inputs, and Gradient Boosting.
- **Features:** `impressions_h1`, `ctr_h1`, `avg_position_h1` (the rule's own inputs).
- **Left out on purpose:** `active_days_h1` and `content_age_days` (permutation importance ≈ 0 in ML-08), and every second-half number.
- **Target (one sentence):** `under_capturing = 1` if the page's second-half CTR is below the median first-half CTR of its first-half position tier.
- **Playbook (pre-registered routing):** among rule-flagged pages:
  - ≤ 2 clicks on ≥ 20k impressions → `verify_measurement`;
  - position > 10 → `improve_ranking_first`;
  - probability ≥ 0.7 → `rewrite_title_meta`, ordered by probability × missing clicks;
  - everything else → `monitor`.

## 5. Evaluation

**Split:** three layers:
1. grouped CV on training clients (model choice only);
2. 9 held-out March clients (`GroupShuffleSplit(0.25, seed 42)`);
3. **June 2026, sealed**: everything frozen in `work/outputs/sealed_june_preregistration.json` before June was read; results in `work/outputs/sealed_june_metrics.json`, which records the pre-registration's SHA-256.

| June 2026 (sealed) | rule | model | playbook |
|---|---|---|---|
| P@100 | 0.97 | 0.98 | 0.97 |
| P@1,000 | 0.988 | 0.986 | 0.989 |
| ROC AUC | 0.727 | 0.764 | (queue only) |
| top-1k Jun 16–30 shortfall clicks | 50,880 | 18,980 | 47,789 |
| top-1k weak picks (page 2+ / near-zero clicks) | 135 | 2 | 0 |

**Pre-registered verdicts** (all June / held-out clients in June):
- **H1 (AUC gain > 0): PASS / PASS.** +0.037 [+0.027, +0.053] / +0.023 [+0.008, +0.040].
- **H2 (top-of-queue tie): PASS / PASS.**
- **H3 (playbook ≥ 80% of clicks at ≥ rule precision − 0.02): PASS / PASS.** 94% / 93%.
- **H4 (calibration within 0.05): PASS / PASS.** The same bar would have failed on March held-out (low band 0.08 off), so the pass is partly helped by June's shift.

**Errors:**
- AUC rises from 0.61 on the smallest pages (67% of labels one click from flipping) to 0.93 on 5k+ pages.
- Confident errors are regression to the mean in both directions, and the rule makes them too.
- In June the model is about two points below the rule in the 10–40% bands. Its gain sits in the middle and bottom of the list.

## 6. Interpretation

- **What the model leans on:** first-half CTR, by far (CTR persistence), then impressions (bigger pages have steadier CTR) and position (which line a page is judged against).
- **Negative results:**
  - Page age and active days add nothing.
  - Boosting adds nothing over the forest.
  - The model does **not** beat the rule at the top of the queue.
- **Surprises:**
  - The model's largest June gain is on 13 clients new in June (0.729 vs 0.653).
  - The gain shrank from +0.063 to +0.037 as CTR levels rose between months (tier lines 0.35–0.38% → 0.45–0.60%). The rule re-baselines every month; the model learned March's absolute CTRs. This explanation is plausible, not tested.
- **The useful finding is routing, not raw ranking.** Sending page-2+ and near-zero-click pages to different actions costs ~6% of the clicks at stake and removes every pick where a rewrite is the wrong lever.

## 7. Recommendation

How a FlyRank editor would use this tomorrow:
1. Rebuild the queue on the latest 15 days.
2. Work `rewrite_title_meta` top-down: in June that was 12,696 pages, 84% still under-capturing, holding 65% of all shortfall clicks.
3. Hand `improve_ranking_first` to the content/links owner.
4. Check `verify_measurement` pages in Search Console before touching them.
5. Leave `monitor` alone: its rate is below the base rate.

**No-go list:**
- never auto-publish;
- skip pages edited in the last 30 days;
- never read the probability as a promise of clicks;
- never use the queue to judge a client or writer.

**Retrain triggers:**
- top-1k precision falls below base rate + 0.15;
- calibration drifts > 0.05 in any band with ≥ 500 pages;
- the rewrite share moves ±10 points;
- a new client appears.

**Confidence:** directional, decision-support. Two months; a proxy label on 15/16-day windows; no causal evidence that rewrites add clicks.

## 8. Reproducibility

```bash
git clone https://github.com/amanparganiha/flyrank-ml-internship && cd flyrank-ml-internship
pip install -r requirements.txt            # includes duckdb, scikit-learn, matplotlib
export HF_TOKEN=...                        # a Hugging Face READ token with access to FlyRank/internship-warehouse
jupyter nbconvert --to notebook --execute --inplace work/notebooks/w03_data_contract.ipynb    # ML-04 contract
jupyter nbconvert --to notebook --execute --inplace work/notebooks/w04_baseline_score.ipynb   # ML-07 rule -> baseline_metrics.json
jupyter nbconvert --to notebook --execute --inplace work/notebooks/w05_model.ipynb            # ML-08 model choice -> model_metrics.json
jupyter nbconvert --to notebook --execute --inplace work/notebooks/capstone.ipynb             # sealed June + playbook + figures
```

- **Seed:** 42 everywhere. Rows are sorted by `content_hash_id` so tie-breaks are fixed.
- **Environment:** Python 3.13.9, scikit-learn 1.7.2, pandas 3.0.6, numpy 2.2.6, duckdb 2.0.1, matplotlib 3.11.2. Parallel forests differ by ~1e-16 between runs (float summation order), so the asserts use a 1e-12 tolerance.
- **Sealed-evaluation receipts:**
  - `work/outputs/sealed_june_preregistration.json` (written before June was read);
  - the frame builder: `build_frame()` and section 4b of `capstone.ipynb`;
  - `work/outputs/sealed_june_metrics.json`, which stores the pre-registration's SHA-256.
- **Guard asserts** in every notebook stop a run if the numbers the text describes ever change.

## 9. Acknowledgments & data credit

Built on the FlyRank ML Internship dataset ([flyrank.ai](https://flyrank.ai)): the pseudonymized `FlyRank/internship-warehouse` release, build v20260703.

---

> **Claims checklist:** observed / measured / directional / decision-support language ✔ · no causal claims ✔ · no "predicted Google's algorithm" ✔ · no client-identifying details ✔ · base rate next to every precision ✔ · numbers match the executed notebooks and the committed metrics files ✔
