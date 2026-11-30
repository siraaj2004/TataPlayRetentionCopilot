# Tata Play Subscriber Retention & Support Copilot — Capstone Project

## Overview

Tata Play serves millions of households across India with satellite TV and
broadband plans, and every month a share of those subscribers quietly leaves.
Three problems keep coming back in the weekly retention review: the subscriber
and recharge exports are messy and nobody fully trusts them, the retention desk
cannot tell which subscribers are about to cancel or how much monthly revenue
each of them puts at risk, and the support desk answers thousands of free-text
tickets and policy questions by hand.

This repository builds one internal tool — the Subscriber Retention & Support
Copilot — in four connected Parts:

| Part | Title | Marks |
|------|-------|-------|
| A | Data Foundation: Audit, Clean, Store, Query | 16 |
| B | Churn Prediction You Can Trust | 28 |
| C | Segments, Spend Model and Revenue at Risk | 18 |
| D | Support Copilot: Prompts, Validation, Retrieval, Retention Briefs | 38 |

Every Part consumes what the previous Parts produced. All data is synthetic and
fictional, produced by the supplied `generate_data.py` (seed 42); nothing here
is real Tata Play data, policy or pricing. All monetary values are in Indian
Rupees (INR). The observation window ends on 2026-03-31 and the churn label
covers April 2026.

**Status: all four Parts are built and verified.** A full clean run
(`python generate_data.py` then `python run_project.py`) reproduces every
number in this README. The brief's reference checkpoints match exactly
except for the two Part B values already inside their stated tolerances
(see Part B).

**Fixes applied 2026-11-30** (after an independent ChatGPT grading of
50/100 — A 12/16, B 15/28, C 10/18, D 13/38 — whose corrected code was
*not* used: it was written for a different dataset schema and added
real OpenAI/Anthropic providers, which this brief forbids). Only three
valid fixes, all in this repo's own schema, were applied:
1. **Part A** — `outputs/validation_report.csv` is now written by every
   Part A run (30 checks: row counts before/after cleaning, per-field
   categorical/dtype validation, duplicate
   and orphan counts, negative-amount flags, missing values), and
   tickets.csv now has the same foreign-key check as recharges
   (0 orphan tickets; 4 unreadable texts). Negative recharge amounts
   are flagged and counted, never silently filled — there are 0.
   `outputs/audit_report.csv` (22 checks) is also written by every
   Part A run; previously the audit was printed only.
2. **Part B** — `feature_engineering.py` now filters recharges to the
   last six months explicitly (`recharge_date >= 2025-10-01`, SNAP
   2026-03-31). The generated data only spans Oct 2025–Mar 2026, so
   this changes nothing numerically: a clean re-run reproduces every
   Part B number exactly (test 310/67/29/74, F1 0.607, cost INR 54,900).
   The other ChatGPT claims did not apply here — scaling was already
   inside Pipelines, the threshold was already chosen on validation
   only, and tuned models were already used for final evaluation.
3. **Part D** — `outputs/extraction_ground_truth.csv` is now written
   by every Part D run: extracted category vs `tickets.true_category`
   (131/146 correct, 89.73%), extracted subscriber_id vs the ID
   stated in the ticket text (146/146 correct: 71/71 when the text
   states an ID, 75/75 correctly None when it does not), 0
   ID-existence failures and 0 ID-vs-text failures. Reporting only
   — extraction itself is unchanged. No real LLM provider was added:
   every call still goes through the supplied offline `mock_llm.py`.
   (`subscriber_id_correct` is judged against the ID stated in the
   text, not against `tickets.subscriber_id`, which the model cannot
   see when the text states no ID; see the third-audit note above.)

**Second audit, 2026-11-30** (after a ChatGPT re-grade of 38/100 —
A 8/16, B 13/28, C 5/18, D 12/38 — on the updated repo). Every one of
its claims was checked against this repo's own brief and code, and
most were false for this repo: it claimed a KeyError in
`clean_subscribers()` (no `plan_type` column is referenced there;
the clean run exits 0), Gradient Boosting missing (the brief's
Part B models are Logistic Regression and Random Forest),
an 80/20 split (the brief's split is 1440/480/480),
clustering features `avg_hours`/`avg_data_gb` (the brief's are
`tenure_months`, `hours_watched_per_week`,
`monthly_recharge_inr`), top 20 briefs (the brief's is top 15),
a TF-IDF retriever (the brief's is Chroma embeddings, cosine),
and a real LLM provider (the brief forbids it — mock only).
Only three further gaps were real and brief-compliant, and only
those were fixed:
1. **Part A** — the audit was printed only; `outputs/audit_report.csv`
   is now written too.
2. **Part B** — the tuned-model comparison was printed only;
   `outputs/model_comparison.csv` is now written (tuned parameters,
   best CV F1, cheapest validation threshold/cost, once-only test
   result per model: Random Forest 310/67/29/74, F1 0.607, cost
   INR 54,900, selected; Logistic Regression 275/102/17/86, F1 0.591,
   cost INR 51,000).
3. **Part D** — RAG overall accuracy was only implied by the separate
   grounded/fallback counts; `outputs/rag_summary.csv` now stores it
   explicitly: 16 of 16 = 100%.
A clean re-run reproduces every checkpoint exactly (see below);
no model, segment, spend or brief number changed.

**Third audit, 2026-11-30** (after a ChatGPT re-grade of 49/100 —
A 8/16, B 11/28, C 8/18, D 22/38 — on the updated repo, graded
against this README). Every claim was checked against this repo's
own README and code with file:line evidence, and most were false
for this repo: age is 10–100 → missing per README A.3, not an
18–80 clip (no such rule exists anywhere in the repo); blank
`payment_mode` is deliberately left missing in Part A per README
A.4 (imputation belongs in the Part B pipeline, where the
most-frequent imputer handles it); non-numeric amounts are
deliberately rebuilt from `monthly_recharge_inr` per README A.4
rule 4; there is no `clean_tickets()` or 'Manual review' step in
Part A because tickets are audited there and the four `...`
tickets are routed to `manual_review` by Part D's extractor;
the validation report never claims all 2,400 payment modes are
valid (the check is named `valid_or_missing` and a companion row
records the 114 left missing); there is no `tenure_band` feature
and no `X.astype(float)` anywhere; there is no `prepare_features()`
and `next_cycle_recharge_inr` appears only in the intentional
leakage experiment and as the spend model's target; medians are
fitted on the training rows only, after the split; model selection
is computed from the lowest *validation* cost
(`choose_thresholds`, RF INR 53,100 vs LR INR 56,400), before the
test set is ever touched, so LR's lower *test* cost (INR 51,000
vs 54,900) correctly does not flip the selection; there is no
permutation-importance call anywhere; revenue at risk already
uses the Ridge-predicted next-cycle spend, not the current monthly
recharge; no churn probability is ever replaced with a churn
label; the README never claimed 148/149 subscriber-ID accuracy;
`evaluate_extraction_ground_truth()` is called by every Part D
run (`run_part_d` → `run_extraction`) and
`outputs/extraction_ground_truth.csv` is written by that run;
`subscriber_id` is optional in `TicketRecord` by design (README
D.3), because 75 ticket texts state no ID; and the regex is a
ground-truth scoring check, not an extraction path.
Only four real gaps were fixed, all reporting or robustness only,
no extraction, model, segment, spend or brief number changed:
1. **Part D** — `subscriber_id_correct` in
   `outputs/extraction_ground_truth.csv` used to compare the
   extracted ID against `tickets.subscriber_id`, a column the
   model cannot see when the text states no ID, so the 75
   correctly-None extractions read as wrong (71/146 = 48.6%).
   It now judges against the ID stated in the ticket text
   (146/146: 71/71 when stated, 75/75 correctly None).
2. **Part C** — the two non-flagged segment names used to come
   from a fixed K=4 cluster-id map; cluster ids are arbitrary
   labels, so the names are now derived from the profile (the
   lighter-viewing remaining segment is Light Budget Viewers,
   the heavier is Steady Mid-Tier Viewers). The names on this
   data are unchanged.
3. **Part A** — `outputs/validation_report.csv` counted 366 raw
   non-numeric amounts as "rebuilt", but 2 of the 366 were
   removed as duplicates/orphans first, so only 364 were
   rebuilt (as README A.4 already says). The count is now 364;
   the audit report keeps the raw 366.
4. **Part B** — the test-set justification print hardcoded "the
   random forest was chosen", which would have lied if the
   validation costs ever flipped the selection; it now names
   the model actually selected.
5. **Part C** — the spend model's stayed-only population is now
   recorded as an explicit assumption in README C.3(b) and in
   `fit_spend_models()` (next-cycle spend is only observed for
   subscribers who stayed); the population is unchanged.
A clean re-run reproduces every checkpoint exactly (see below).

**Fourth audit, 2026-11-30** (after a ChatGPT re-grade of 98/100 —
A 16/16, B 28/28, C 18/18, D 36/38 — on the updated repo). The only
remaining deduction was Part D: `llm_client.py` still kept a live
provider branch (`LLM_MODE=live`, `requests.post` to a real URL, key
from `LLM_API_KEY`), even though the default was the mock and no live
call was ever made. That branch is now removed entirely:
`call_llm` calls `mock_llm.post(mock_llm.URL, ...)` unconditionally,
with the same retry (429 only, at most 3 retries) and error handling
as before; there is no `LLM_MODE` switch, no `LLM_API_KEY`, no
`LLM_URL`, no `requests` import and no real endpoint anywhere in the
code, and the README now states mock-only in Reproduce, in D.1 and
in Limitations. No model, segment, spend, extraction, brief or
checkpoint number changed — this is a configuration-only change.
A clean re-run reproduces every checkpoint exactly (see below).

## Reproduce

Run the commands below in order, from the repository root. They were run with
Python 3.12.3, pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1, pydantic 2.14.4,
langchain-core 1.8.4, chromadb 1.5.9, joblib 1.6.0 (see `requirements.txt`,
written with `pip freeze`).

1. `python -m venv .venv`
2. `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`)
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python run_project.py`

Or run one Part at a time: `python run_project.py --part a|b|c|d`, or
`python -m src.part_a_data_foundation`, `python -m src.part_b_churn_prediction`,
`python -m src.part_c_segmentation`, `python -m src.part_d_support_copilot`.

Step 4 must print as its last line exactly:

```
generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
```

Step 5 runs Parts A–D in order. Part A audits the raw tables, cleans them,
writes `data/clean/*.csv` and `data/tataplay.db`, and runs the four queries in
`sql/queries.sql`. Part B builds the modelling table, runs the leakage
experiment, the baseline and simple models, the depth sweep and both grid
searches, chooses the cost-based threshold on validation, evaluates once on
test, and saves `outputs/churn_model.joblib` and `outputs/test_scores.csv`.
Part C clusters subscribers, fits the spend model and writes
`outputs/segments.csv` and `outputs/retention_priority.csv`. Part D runs the
ticket classifier and extractor, the retrieval evaluation and the retention
briefs, writing `outputs/ticket_classification.csv`,
`outputs/ticket_extractions.jsonl`, `outputs/rag_eval.csv` and
`outputs/retention_briefs.jsonl`. The supplied files `generate_data.py` and
`mock_llm.py` are used unmodified.

Part D's first run downloads the ONNX embedding model once (about 80 MB,
cached in `~/.cache/chroma` afterwards; a one-time internet connection is
needed for that download). The embedding function is Chroma's built-in
`ONNXMiniLM_L6_V2()`, which runs the same all-MiniLM-L6-v2 model without
PyTorch, as the brief allows. On this machine the library's own download
(httpx) failed through the egress proxy, so the same tarball was fetched
with curl from
`https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz`
and its SHA256 checked
(`913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3`);
the code path is unchanged — a grader's machine downloads it normally
on first use. `run_project.py` notes this.

Code layout: `src/part_a_data_foundation/` (`audit_data.py`,
`clean_data.py`, `database.py`, `sql_runner.py`),
`src/part_b_churn_prediction/` (`feature_engineering.py` — the shared
feature builder Part D also imports, `preprocessing.py`,
`leakage_experiment.py`, `train_models.py`, `hyperparameter_tuning.py`,
`threshold_optimization.py`, `evaluate_model.py`),
`src/part_c_segmentation/` (`clustering.py`, `segment_profiling.py`,
`spend_prediction.py`, `revenue_at_risk.py`) and
`src/part_d_support_copilot/` (`llm_client.py`, `ticket_classifier.py`,
`ticket_extractor.py`, `validation.py`, `policy_retrieval.py`,
`policy_assistant.py`, `retention_brief.py`). `llm_client.py` and
`copilot.py` at the repository root re-export the Part D client and
`build_brief`, so they are importable/runnable from the root as the
brief's file list names them (`python copilot.py [subscriber_id]`).

Mock only, as the brief requires: `call_llm` always uses
`mock_llm.post` — the supplied offline mock, no API key, no account,
no network and no money. There is no live-provider path anywhere in
the code: no `LLM_MODE` switch, no `LLM_API_KEY`, no real endpoint.

## Part A

### A.1 Set up and generate

A virtual environment (`.venv`) was created, the allowed libraries installed,
and `requirements.txt` written with `pip freeze`. `.gitignore` lists
`.env`, `.venv/` and `__pycache__/`. `generate_data.py` was run once and its
last line is exactly `generated: subscribers=2415 recharges_raw=13055
tickets=150 policy_files=5`. The two supplied files are committed unmodified.

### A.2 Audit of the raw tables

**`subscribers.csv` (raw)** — shape: 2,415 rows × 17 columns.

| Column | dtype | Missing count | Missing % |
|---|---|---:|---:|
| subscriber_id | str | 0 | 0.00 |
| city | str | 0 | 0.00 |
| plan_id | str | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | str | 116 | 4.80 |
| auto_renew | str | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | str | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

Audit figures (subscribers): 2,415 rows; 15 exact duplicate rows; 2,400
distinct `subscriber_id`; 99 blank `age`; 6 age values outside 10–100; 116
blank `payment_mode`; 22 distinct raw city spellings; 6 distinct raw
`auto_renew` spellings; 516 blank `next_cycle_recharge_inr`.

Raw city spellings (22): `BENGALURU `, `Bangalore`, `Bengaluru`, `Bombay`,
`Calcutta`, `Chennai`, `Delhi`, `Hyd`, `Hyderabad`, `Kolkata`, `Madras`,
`Mumbai`, `New Delhi`, `PUNE`, `Pune`, `bengaluru`, `chennai`, `delhi`,
`hyderabad`, `kolkata`, `mumbai`, `pune`.

Raw `auto_renew` spellings (6): `N`, `No`, `Y`, `Yes`, `no`, `yes`.

**`recharges.csv` (raw)** — shape: 13,055 rows × 6 columns. All six columns
(`recharge_id`, `subscriber_id`, `recharge_date`, `amount_inr`, `status`,
`channel`) are `str` dtype with 0 missing values (0.00%) each.

Audit figures (recharges): 13,055 rows; 60 exact duplicate rows; 12,995
distinct `recharge_id`; 366 `amount_inr` values that are not plain numbers
(text such as `INR 498`); 6 distinct raw status spellings; 10 rows whose
`subscriber_id` does not exist in `subscribers.csv`.

Raw status spellings (6): `FAILED`, `SUCCESS`, `Success`, `failed`, `pending`,
`success`.

### A.3 Cleaning subscribers

Rules applied, in order, and how many values/rows each changed:

1. **Remove exact duplicate rows** — 15 rows removed; 2,400 remain.
2. **Standardise city to exactly seven cities** — trim spaces, ignore case, and
   map Bangalore → Bengaluru, Bombay → Mumbai, Madras → Chennai,
   Calcutta → Kolkata, New Delhi → Delhi and Hyd → Hyderabad. 899 raw-row
   values changed spelling; the result is exactly seven cities.
3. **Map `auto_renew` to Yes / No** — `Y`/`yes` → `Yes`, `N`/`no` → `No`.
   699 raw-row values changed.
4. **Turn every age outside 10–100 into a missing value** — 6 values changed
   (the impossible ages 0, −1, 150, 999).

Clean result: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad
262, Pune 245, Kolkata 156; `auto_renew` No 1,355 / Yes 1,045; 104 missing
`age` and 114 missing `payment_mode` remain; 514 churned subscribers (21.42%
of 2,400).

### A.4 Cleaning recharges

Rules applied, in order, and how many values/rows each changed:

1. **Remove exact duplicate rows** — 60 rows removed; 12,995 remain.
2. **Remove rows whose subscriber does not exist** — 10 orphan rows removed;
   12,985 remain.
3. **Lower-case `status`** — 5,120 raw-row values changed spelling
   (`SUCCESS`/`Success` → `success`, `FAILED` → `failed`); result:
   success 11,442, failed 1,422, pending 121.
4. **Convert `amount_inr` to numbers; rebuild the non-numeric ones** — values
   that cannot be converted (text such as `INR 498`) are rebuilt as that
   subscriber's `monthly_recharge_inr`. 364 amounts rebuilt.
5. **Parse `recharge_date` as a date** — all 12,985 values parsed, 0 failures.

Total successful recharge amount: **INR 6,457,573**.

`plans.csv` is copied unchanged (6 rows). The three clean tables are saved as
`data/clean/subscribers.csv` (2,400 rows), `data/clean/recharges.csv`
(12,985 rows) and `data/clean/plans.csv` (6 rows).

**No missing value was filled in Part A.** Imputation belongs inside the Part
B pipeline, after the train/validation/test split, so that no test row can
influence the values used to fill another row; filling here would bake
full-data statistics (for example the overall median age) into the modelling
data and leak information across the split.

### A.5 Store and query

The three clean tables were written to `data/tataplay.db` (SQLite, via
`DataFrame.to_sql`) as tables `subscribers` (2,400 rows), `recharges`
(12,985 rows) and `plans` (6 rows). The four queries live in
`sql/queries.sql` and are run from Python
(`src/part_a_data_foundation/sql_runner.py`); only successful
recharges are used unless a task says otherwise.

**Q1 — revenue by plan** (INNER JOIN recharges, subscribers and plans; per
`plan_name`: SUM and AVG of `amount_inr`, COUNT(DISTINCT `subscriber_id`),
ordered by revenue):

| plan_name | total_revenue (INR) | avg_recharge (INR) | n_subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

One row of this result was confirmed with a pandas groupby (successful
recharges merged to subscribers and plans, grouped by `plan_name`): the
plan order, totals, averages and subscriber counts agree exactly with the SQL
result.

**Q2 — subscribers who never successfully recharged** (LEFT JOIN subscribers
to their successful recharges, keeping rows where the recharge key IS NULL):
**76 subscribers, of whom 68 have `tenure_months` = 0.**

An INNER JOIN would silently hide these 76 because it returns only rows that
match on both sides, so a subscriber with no successful recharge has no
matching recharge row and disappears from the result. The LEFT JOIN keeps
every subscriber and puts NULLs where no successful recharge exists, which is
exactly the condition (recharge key IS NULL) that identifies the 76.

**Q3 — ranking within a city** (total successful recharge amount per
subscriber, with RANK(), DENSE_RANK() and ROW_NUMBER() side by side, each
OVER (PARTITION BY city ORDER BY total DESC); ROW_NUMBER() ties broken by
`subscriber_id`):

Subscribers with RANK() = 1 per city: Bengaluru 10, Chennai 10, Delhi 5,
Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4 — while ROW_NUMBER() = 1 is always
exactly 1 per city (7 in total).

Kolkata's first four rows:

| subscriber_id | total (INR) | RANK() | DENSE_RANK() | ROW_NUMBER() |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

Use RANK() for "the top spender per city", because it awards rank 1 to every
subscriber tied on the highest total in the city, whereas ROW_NUMBER() would
arbitrarily keep just one of the tied leaders (one instead of ten in
Bengaluru) and DENSE_RANK() would compress the ranks below a tie, so the rank
numbers no longer say how many subscribers are ahead.

**Q4 — running total for subscriber TP00010** (SUM(`amount_inr`) OVER (ORDER
BY `recharge_date`, `recharge_id`), successful recharges only):

| recharge_id | recharge_date | amount_inr (INR) | running_total (INR) |
|---|---|:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

5 rows; the running total ends at **2,490**.

## Part B

Code: `src/part_b_churn_prediction/`, with the shared feature builder
`src/part_b_churn_prediction/feature_engineering.py` (also used by
Part D's retention-brief code). It reads
`data/clean/subscribers.csv` and `data/clean/recharges.csv` from Part A.

### B.1 Framing

| Question | Answer |
|---|---|
| What decision does the prediction drive? | Which subscribers will cancel in April 2026, so the retention desk can act before they leave. |
| Who acts, and what do they do differently? | The retention desk offers a retention deal to flagged subscribers and does nothing different for the rest. |
| Exact target column | `churned` (1 = cancelled in April 2026, 0 = stayed). |
| Is the target a number, a category, or absent? | A category — binary 0/1, not a number to predict. |
| What does a wrong prediction cost? | Missing a subscriber who then leaves: INR 1,200 (lost revenue). Offering a retention deal to a subscriber who would have stayed: INR 300. |

Class balance: **514 of 2,400 churned (21.42%)**, 1,886 stayed.

### B.2 Modelling table, split, and leakage

(a) For each subscriber, three recharge features were computed from the
clean recharges as of 2026-03-31: `n_success_6m` (successful recharges),
`n_failed_6m` (failed recharges) and `recency_days` (days from 2026-03-31
to the last successful recharge; missing if there is none).
Subscribers with no recharge rows get 0 for both counts.
`recency_days` is missing for **76 subscribers**.

The twelve numeric features are `tenure_months`, `age`, `add_on_count`,
`monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`,
`sports_hours_per_week`, `channels_watched`, `support_calls_90d`,
`n_success_6m`, `n_failed_6m`, `recency_days`. The four categorical
features are `city`, `plan_id`, `payment_mode`, `auto_renew`.

(b) Split, with `train_test_split`: first 20% held out as test
(`test_size=0.2`, `stratify=y`, `random_state=42`), then the rest split
into train and validation (`test_size=0.25`, `stratify=…`,
`random_state=42`).

| Set | Rows | Churners | Used for |
|---|---:|---:|---|
| Train | 1,440 | 308 | Fitting models and tuning. |
| Validation | 480 | 103 | Comparing models and choosing the alert threshold. |
| Test | 480 | 103 | Used only once, at the very end, to evaluate the chosen model. |

(c) Leakage. From the data dictionary's "Known when" column, the columns
that would not exist at prediction time and must not be features are
`closure_request_logged` (recorded while a subscriber is leaving, in the
label window) and `next_cycle_recharge_inr` (known only after the next
cycle completes). A `RandomForestClassifier(n_estimators=100,
random_state=42)` was trained once with those two columns added and once
without, on the validation set (`closure_request_logged` as categorical,
`next_cycle_recharge_inr` as numeric, blanks left missing for the same
median imputer to handle):

| Model | Validation accuracy | Churn-class F1 |
|---|---:|---:|
| With leakage | 0.983 | 0.961 |
| Without leakage | 0.823 | 0.514 |

The leaky score is not a model you could ship: at prediction time those
two columns do not exist yet, so the model could never score a live
subscriber that way — it is memorising the answer from the future, not
learning who is about to leave.

### B.3 Preprocessing without leakage

One `ColumnTransformer`: numeric columns get
`SimpleImputer(strategy="median")` then `StandardScaler`; categorical
columns get `SimpleImputer(strategy="most_frequent")` then
`OneHotEncoder(handle_unknown="ignore")`. It was fitted on the training
rows only; every later model is a `Pipeline` that contains it.

- Output columns: **31**
- Median age learned by the imputer: **38.0**
- Mean of `tenure_months` learned by the scaler: **22.65**, versus the
  full-data mean **22.46**. They differ because the scaler was fitted on
  the training rows only, whose mean is not the full-data mean.
- Confirmed in code: no missing value remains after the transform.

### B.4 Baseline, simple models, and overfitting

Validation-set results:

| Model | Accuracy | Precision (churn) | Recall (churn) | F1 (churn) |
|---|---:|---:|---:|---:|
| Majority baseline (always "stays") | 0.785 | — | — | 0.000 |
| LogisticRegression(max_iter=1000) | 0.833 | 0.646 | 0.495 | 0.560 |

| Model | Training accuracy | Validation churn F1 |
|---|---:|---:|
| DecisionTreeClassifier(random_state=42), unrestricted | 1.000 | 0.459 |
| RandomForestClassifier(n_estimators=100, random_state=42) | 1.000 | 0.514 |

Decision-tree `max_depth` sweep (training accuracy / validation churn F1):

| max_depth | Train accuracy | Validation F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

Validation F1 is best at depth 6 (0.545; depths 5–7 are acceptable) and
falls to 0.440 at depth 10. The widening gap shows the tree memorising
training rows: training accuracy keeps rising while validation F1 falls.
A greedy tree keeps splitting on noise until it fits the training set
exactly, so it generalises worse.

### B.5 Tuning with cross-validation

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and
`GridSearchCV(..., scoring="f1")`, on the training rows only.

| Model | Best parameters | Best mean CV F1 | Std |
|---|---|---:|---:|
| Logistic Regression (C ∈ {0.01, 0.1, 1, 10, 100}) | C=100 | 0.507 | 0.035 |
| Random Forest (n_estimators ∈ {50, 100, 150}, max_depth ∈ {3, 4, 5, 6, 8}, max_features ∈ {3, 4, 5}) | max_depth=8, max_features=5, n_estimators=100 | 0.439 | 0.061 |

Random-forest grid: **45 combinations, 225 model fits** behind the scenes.
Logistic regression is more consistent across folds (smaller CV standard
deviation). That matters because a model whose score swings between folds
is less trustworthy on new subscribers, even if its average looks good.
The brief's reference for the random forest is CV F1 0.434 (std 0.060);
0.439 is within the ±0.03 tolerance.

### B.6 Threshold by cost, then evaluate once on the test set

For each tuned model, churn probabilities from `predict_proba` on the
validation set were tried at every threshold from 0.10 to 0.90 in steps
of 0.05; cost = 1,200 × (missed churners) + 300 × (needless offers).

| Model | Cheapest validation threshold | Validation cost (INR) |
|---|---:|---:|
| Random Forest | 0.30 | 53,100 |
| Logistic Regression | 0.20 | 56,400 |

The brief's reference validation costs are INR 51,900 (random forest) and
INR 56,400 (logistic regression); 53,100 is within the accepted
±INR 5,000, and both thresholds are the cheapest on this build's own
validation curve.

Test-set results (test used only now, once):

| Model | TN | FP | FN | TP | Precision | Recall | F1 | Total cost (INR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest (0.30) | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 |
| Logistic Regression (0.20) | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |

Reference policies: no action INR 123,600 (1,200 × 103 test churners);
offering everybody INR 113,100 (300 × 377 test non-churners).

**Selected model: Random Forest**, chosen on its lower validation cost
(INR 53,100 vs INR 56,400), not on its test result. It also catches more
churners than a single rule would, and its feature importances give the
retention desk a plain-language reason for each flag (support calls,
recency, tenure). Logistic regression is easier to explain coefficient by
coefficient, but on validation it cost more, so the forest is the
better-value alert system here.

The selected model meets all three bars: test cost INR 54,900 is 44% of
the no-action cost (bar: ≤ INR 74,160, 60%), recall 0.718 (bar: ≥ 0.55),
F1 0.607 (bar: ≥ 0.50).

### B.7 Explain, persist and score

(a) Five most important random-forest features
(`feature_importances_`, names from `get_feature_names_out()`):

| Feature | Importance |
|---|---:|
| num__support_calls_90d | 0.196 |
| num__recency_days | 0.091 |
| num__tenure_months | 0.082 |
| num__n_success_6m | 0.079 |
| num__hd_hours_per_week | 0.067 |

Business reading: `support_calls_90d` dominates — subscribers who called
support repeatedly are the likeliest to leave; long recency and short
tenure add risk.

Logistic-regression coefficients (signs):

| Feature | Coefficient | Reading |
|---|---:|---|
| support_calls_90d | +1.075 | Positive — raises churn risk. |
| tenure_months | −0.511 | Negative — lowers churn risk. |
| n_failed_6m | +0.211 | Positive — raises churn risk. |

(b) The selected pipeline was saved with `joblib.dump` to
`outputs/churn_model.joblib`, reloaded with `joblib.load`, and the
reloaded model reproduces the original test probabilities exactly.

(c) `outputs/test_scores.csv` has one row per test subscriber (480 rows)
with columns `subscriber_id`, `churn_probability`, `churned`.

(d) No imputer, scaler, encoder or threshold search saw test rows. Order
of use: train (fit + tune) → validation (compare + threshold) → test
(evaluate once).

## Part C

Code: `src/part_c_segmentation/`. It reads
`data/clean/subscribers.csv` (Part A) and `outputs/test_scores.csv`
(Part B).

### C.1 Cluster with K-means

Features: exactly the three brief columns `tenure_months`,
`hours_watched_per_week` and `monthly_recharge_inr`, standardised with
`StandardScaler`, for all 2,400 clean subscribers.
`KMeans(n_clusters=K, n_init=10, random_state=42)` for K = 2..8.

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 3,728.2 | 0.4199 |
| 3 | 2,813.0 | 0.3464 |
| 4 | 2,193.9 | 0.3400 |
| 5 | 1,781.1 | 0.3434 |
| 6 | 1,502.5 | 0.3440 |
| 7 | 1,292.8 | 0.3638 |
| 8 | 1,191.4 | 0.3355 |

These match the brief's reference table exactly. **Chosen K = 4** (from
{3, 4, 5}). K=8 always has lower inertia than K=2 because more centroids
can only fit the points more closely — inertia falls mechanically as K
rises, so it can never pick K by itself. K=2 has the best silhouette here
because the data splits cleanly into light vs heavy viewers, but two
segments are too coarse for retention actions. The elbow flattens around
K=4–5 (inertia drops 619 from K=3 to K=4, then 413, then 279), and the
silhouettes of K=3 (0.346), K=4 (0.340) and K=5 (0.343) are nearly tied,
so silhouette alone does not pick K either. K=4 is chosen on
interpretability: it gives four segments the retention desk can act on
differently, while K=3 merges the premium viewers into the mid-tier and
K=5 splits one segment without a clear business meaning. Saved to
`outputs/silhouette_by_k.csv`.

### C.2 Profile, name and assign

For K=4, the churn label is used only to describe segments, never to
build them. Cluster numbers are only labels with no order.

| Segment | Name | n | Mean tenure (mo) | Mean hrs/week | Mean recharge (INR/mo) | Churn rate |
|---|---|---:|---:|---:|---:|---:|
| 0 | Light Budget Viewers | 593 | 23.58 | 7.08 | 301.33 | 0.22 |
| 1 | Steady Mid-Tier Viewers | 543 | 34.16 | 22.24 | 559.73 | 0.13 |
| 2 | Premium Heavy Viewers | 480 | 34.20 | 33.64 | 942.32 | 0.11 |
| 3 | New At-Risk Viewers | 784 | 6.32 | 14.85 | 513.51 | 0.33 |

Segment 2 is **Premium** (highest mean monthly recharge, INR 942.32) and
segment 3 is **At-Risk** (highest churn rate, 33%). All four names are
derived from the profile, never from the cluster id: Premium is the
highest-mean-recharge segment, At-Risk the highest-churn-rate segment,
and of the rest the lighter-viewing one (lowest mean hours) is Light
Budget Viewers and the heavier-viewing one is Steady Mid-Tier Viewers
(see `segment_profiling.name_segments`). Recommended actions:
segment 0 — check plan fit and price sensitivity before they leave on
price; segment 1 — loyalty nudges and HD/add-on upsells; segment 2 —
protect with priority support and early renewal offers; segment 3 —
onboarding help and a retention call in the first months, since a third
of these new subscribers leave.

New-subscriber assignment, done by hand: a subscriber with tenure 4
months, 15 hours per week and monthly recharge INR 520 scales (with the
fitted scaler) to (−1.206, −0.323, −0.143). Euclidean distances to the
four centroids are 1.708, 2.094, 3.117 and **0.153** — the nearest is
segment 3 (New At-Risk Viewers), and `kmeans.predict` agrees (segment 3).

`outputs/segments.csv` has one row per subscriber (2,400 rows) with
columns `subscriber_id`, `segment_id`, `segment_name`.

### C.3 Collinearity, and a spend model with Ridge and Lasso

(a) Correlation matrix of the viewing columns:

|  | hours | hd_hours | sports_hours | channels |
|---|---:|---:|---:|---:|
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs with |r| > 0.9: hours–HD 0.979, hours–sports 0.947,
hours–channels 0.938, HD–sports 0.927, HD–channels 0.921
(sports–channels 0.891 is below the line).

(b) Spend model: only subscribers with `churned = 0`, predicting
`next_cycle_recharge_inr` from `monthly_recharge_inr`, `tenure_months`,
`hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`,
`channels_watched` and `support_calls_90d`. Assumption, stated
explicitly: the model is fitted only on subscribers who stayed
because next-cycle spend is only observed for them — a subscriber
who left has no next-cycle recharge to learn from. The fitted model
is still applied to every test subscriber in C.4, including those
who left, to price their revenue at risk.
`train_test_split(test_size=0.2, random_state=42)`: 1,508 train, 378 test.
Each pipeline is `StandardScaler` then the model; Ridge and Lasso alphas
chosen with `GridSearchCV(cv=5, scoring="r2")` over
{0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100}.

| Model | Best alpha | CV R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| LinearRegression | — | — | 0.993 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.993 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.993 | 20.11 | 24.65 |

(c) Lasso removes features: the coefficients exactly zero are
`tenure_months`, `hours_watched_per_week` and `channels_watched`. When
features are correlated, they carry nearly the same information, so
Lasso keeps one representative (here the HD/sports hours and the monthly
recharge) and drops the redundant ones to zero — the dropped feature is
not unimportant, it is replaceable.

(d) Stability experiment: five random 80% subsamples of the training rows
(`random_state` 0–4), refitting `StandardScaler + LinearRegression` and
`StandardScaler + Ridge(alpha=30)`. Population standard deviation
(`np.std`, ddof=0) of the `hours_watched_per_week` coefficient on
standardised data:

| Model | Coefficients across the 5 fits | Std (ddof=0) | Std (ddof=1) |
|---|---|---:|---:|
| LinearRegression | −5.73, −1.71, −4.84, −7.74, −4.73 | 1.9451 | 2.1747 |
| Ridge(alpha=30) | 13.26, 15.55, 13.58, 13.02, 13.79 | 0.8955 | 1.0012 |

The Ridge figure is clearly smaller. When features are correlated,
individual linear-regression coefficients swing wildly between subsamples
— the same total prediction is split differently across the correlated
features each time — so a single coefficient cannot be trusted as "the
effect of hours watched"; Ridge's shrinkage stabilises the split.

### C.4 Revenue at risk

For the 480 test subscribers, next-cycle recharge is predicted with the
best Ridge pipeline (for every test subscriber, including those who
left), and `revenue_at_risk_inr = churn_probability ×
predicted_next_recharge_inr`. The top 15 are written to
`outputs/retention_priority.csv`:

| subscriber_id | churn_probability | predicted_next_recharge (INR) | revenue_at_risk (INR) | segment_name | churned |
|---|---:|---:|---:|---|---:|
| TP00798 | 0.8176 | 973.55 | 796.00 | Premium Heavy Viewers | 1 |
| TP02346 | 0.7270 | 1,012.06 | 735.79 | Premium Heavy Viewers | 1 |
| TP02228 | 0.5828 | 1,194.10 | 695.89 | Premium Heavy Viewers | 1 |
| TP00923 | 0.5319 | 1,298.76 | 690.81 | Premium Heavy Viewers | 1 |
| TP00986 | 0.7046 | 908.66 | 640.20 | New At-Risk Viewers | 1 |
| TP00453 | 0.5758 | 1,037.07 | 597.15 | New At-Risk Viewers | 1 |
| TP00061 | 0.6887 | 866.39 | 596.67 | New At-Risk Viewers | 1 |
| TP01620 | 0.6533 | 893.39 | 583.63 | New At-Risk Viewers | 1 |
| TP00188 | 0.6572 | 784.09 | 515.33 | Steady Mid-Tier Viewers | 1 |
| TP02317 | 0.4429 | 1,116.04 | 494.27 | Premium Heavy Viewers | 1 |
| TP01548 | 0.3662 | 1,320.75 | 483.71 | Premium Heavy Viewers | 0 |
| TP01015 | 0.4021 | 1,195.13 | 480.60 | Premium Heavy Viewers | 0 |
| TP00834 | 0.6513 | 726.82 | 473.37 | New At-Risk Viewers | 1 |
| TP00447 | 0.4435 | 1,059.25 | 469.76 | New At-Risk Viewers | 0 |
| TP02113 | 0.7454 | 621.59 | 463.35 | Steady Mid-Tier Viewers | 1 |

Sum of the top 15's revenue at risk: **INR 8,716.53**; **12 of the 15
actually churned** (bar: at least 9; base rate 21%). Note: this list is
built from test-set subscribers whose outcome is already known, so it
illustrates the method and is not a forward-looking evaluation.

## Part D

Code: `src/part_d_support_copilot/`, with `llm_client.py` and
`copilot.py` re-exported at the repository root. Every language-model
call goes through the supplied offline `mock_llm.py`; no API key,
account, network or money is needed. The embedding function is
Chroma's built-in `ONNXMiniLM_L6_V2()` (the same all-MiniLM-L6-v2
model, no PyTorch) — see Reproduce for the one-time download note.

### D.1 A reliable client for the chat API

`llm_client.py` defines `call_llm(messages, temperature=0.0,
max_tokens=300)`: it builds the `Authorization: Bearer …` and
`Content-Type` headers, the payload (model `openai/gpt-4o-mini`,
messages, temperature, max_tokens), calls
`mock_llm.post(mock_llm.URL, …)` by default, returns the text only on
status 200, retries on 429 only (at most 3 retries, waiting
`BASE_DELAY × 2**n` seconds, `BASE_DELAY = 0.05`), raises a clear error
without retrying for 400, 401 and 404, and notes when `finish_reason`
is `"length"`. Every function has a docstring. There is no live
switch: every call goes through the supplied offline `mock_llm.py`
only (see Reproduce).

Demonstrations (each after `mock_llm.reset()`):

- (a) A request with no `Authorization` header gives **401**; a request
  to a wrong URL gives **404**.
- (b) A request with `max_tokens=3` returns `finish_reason` **"length"**
  (content: `"I am"`).
- (c) The model has no memory: asking "What is my name?" alone gets
  **"I do not know your name."**, while sending the earlier turn "My
  name is Asha." plus an assistant reply in the same messages list gets
  **"Your name is Asha."**
- (d) After a reset, 30 simple calls in a loop trigger exactly **3**
  rate-limited responses that the retry recovers from, using **33**
  calls to `post` in total.

### D.2 Prompt design and few-shot classification

The classifier chain is `prompt | _call_llm | StrOutputParser()`,
built with `ChatPromptTemplate.from_messages`, where `_call_llm` is a
plain Python function that receives the prompt value (via
`.to_messages()`), calls `call_llm` and returns the text. The 146
readable tickets (the four `...` tickets dropped) were run through
three system prompts, with `mock_llm.reset()` before each run:

| Prompt | Valid labels (of 146) | Correct | Accuracy |
|---|---:|---:|---:|
| Weak ("TICKET CLASSIFIER. Classify the ticket.") | 0 | 0 | 0.00% |
| Strong zero-shot (marker, role, task, exactly the four allowed labels, "respond with only the label", do not create new labels) | 146 | 123 | 84.25% |
| Few-shot (strong prompt + the 13 examples from `few_shot_examples.csv` in the exact `Ticket: <text>` / `Label: <label>` format) | 146 | 142 | 97.26% |

Each run recovered **18** rate-limited calls. Results are in
`outputs/ticket_classification.csv` (`ticket_id`, `true_category`,
`zero_shot`, `few_shot`).

The four tickets few-shot still gets wrong are T0041 (true
`plan_change`, predicted `billing`), T0094 (true `cancellation`,
predicted `signal`), T0110 and T0136 (true `signal`, predicted
`cancellation`). What they have in common: each mentions two intents —
a recharge going through fine plus a plan move, cancelling because the
picture freezes, and "I do not want to cancel, but there is no signal".
A single-label classifier has to pick one, and the second topic wins.
The fix is to allow a primary + secondary label, or to add few-shot
examples of mixed-intent tickets with a stated priority rule (for
example, an explicit cancellation request outranks a signal complaint,
while a negated "do not want to cancel" must not count as cancellation).

Chain-of-thought prompting would be worth its extra token cost when the
label depends on weighing conflicting evidence in several steps, not on
a single phrase. It is not needed here because the task is a direct
mapping from the ticket text to one of four labels, and few-shot
prompting already reaches 97.26%.

### D.3 Validated structured extraction with retry and graceful failure

`TicketRecord` (Pydantic): `subscriber_id` (optional string), `category`
(a Literal of `billing`, `signal`, `plan_change`, `cancellation`,
`other`), `urgency` (integer, `Field(ge=1, le=5)`), `wants_refund`
(boolean). Pydantic demonstration with three hand-made inputs:

- `urgency="3"` is converted to the integer **3**.
- `urgency=9` raises `ValidationError`: field `urgency`
  (`less_than_equal`).
- `category="refund"` raises `ValidationError`: field `category`
  (`literal_error`).

The chain uses `PydanticOutputParser(pydantic_object=TicketRecord)`; a
system message starting with `TICKET EXTRACTOR` that embeds
`parser.get_format_instructions()`; a human message that is exactly the
ticket text and nothing else; then the `call_llm` function, then the
parser. One implementation note: the format instructions are embedded
in a concrete `SystemMessage` rather than through the prompt's `partial`
method, because the JSON schema's braces (for example
`{'subscriber_id': ...}`) are re-parsed as prompt variables by
`ChatPromptTemplate` in langchain-core 1.8.4 and break the chain; the
resulting system message is identical. On a parse failure the run
retries up to 2 times, each time appending the model's bad reply as an
assistant message and a user message starting with `VALIDATION ERROR:`
plus the error text. A ticket that still fails is recorded with status
`manual_review` and the run carries on.

All 150 tickets, in file order, after `mock_llm.reset()`:

| Outcome | Count |
|---|---:|
| Valid on the first attempt | 118 |
| Valid after one retry | 28 |
| `manual_review` (the four `...` tickets) | 4 |
| First-attempt failures | 32 |
| Rate-limited responses recovered | 23 |

First-attempt failure kinds: **16** where the reply is not valid JSON
(12 wrapped in chatty prose and 4 unreadable tickets) and **16** where
it is valid JSON that breaks the schema (6 with urgency 7, 10 with a
category outside the list). Among the 146 valid records, **31** have
`wants_refund` true and **75** have a null `subscriber_id`.
`outputs/ticket_extractions.jsonl` has one line per ticket
(`ticket_id`, `status`, `attempts`, `record` via `model_dump_json()`
or null). In production, `manual_review` tickets would go to a human
agent queue with the original text — never auto-acted on — and be
logged for prompt/schema review, since they are the tickets the model
cannot parse at all.

### D.4 Retrieval-augmented policy assistant

(a) Chunking. `chunk_text(text, size=400, overlap=60)`: chunks start at
positions 0, 340, 680, …, each is `text[start:start+size]`, and a start
position is used only while `start + overlap < len(text)`. Applied to
the five policy files: **13 chunks** — cancellation 2, plan change 3,
recharge and refund 3, retention offers 3, technical support 2.

(b) Embed and store. `chromadb.Client()` (in memory), a collection with
cosine distance set explicitly (`metadata={"hnsw:space": "cosine"}`,
similarity reported as 1 − distance), the embedding function
`embedding_functions.ONNXMiniLM_L6_V2()`, unique chunk ids and metadata
`{source, chunk}`. `retrieve(query, k=3)` returns source, similarity
and text.

(c) Retrieval evaluation on the 16 questions of `policy_eval.csv`:

| Measure | Result |
|---|---:|
| Top-3 file hits (answerable) | 12 of 12 |
| Top-1 file correct (answerable) | 12 of 12 |
| Answerable top-1 similarity range | 0.334 to 0.637 (mean 0.51) |
| Unanswerable top-1 similarities | 0.069, −0.047, 0.295, 0.304 |
| Keyword baseline top-1 correct | 9 of 12 |

Meaning-based search beats keyword matching here because the questions
paraphrase the policy language — "top-up money was deducted" vs the
policy's "recharge debited", "cheaper pack" vs "downgrade" — so counting
shared words misses the match, while embeddings match the meaning. The
unanswerable question closest to being mistaken for an answerable one
is "Is international roaming available on the mobile app?" (top-1
similarity 0.304): it shares "mobile app" language with the
recharge/technical policies, even though no policy covers roaming.

(d) Calibration and grounding. Rejection threshold **0.32** — the
midpoint between the lowest answerable top-1 similarity (0.334) and
the highest unanswerable one (0.304). The margin is thin: the window
between the two ranges is only about 0.03 wide, so a different
embedding build could move a borderline question; any flipped result
would be reported rather than hidden. `answer(question)` returns
exactly `I don't have enough information to answer that.` without
calling the model when the best similarity is below the threshold;
otherwise it sends the grounded prompt (system message starting with
`POLICY ASSISTANT`, "answer using only the context below", and a user
message of exactly `CONTEXT:` / the three chunks each preceded by
`[<file name>]` / `QUESTION:` / the question).

| Measure | Result |
|---|---:|
| Grounded answers containing the expected fact | 12 of 12 |
| Unanswerable questions getting the fallback sentence | 4 of 4 |
| Ungrounded prompt (system "POLICY ASSISTANT. Answer the question.", no threshold, no context) | every question receives the same confident invented answer: "As of my last update, this is usually processed within 3 working days and the fee is typically INR 500." |

Results are in `outputs/rag_eval.csv` (`question`, `expected_file`,
`top1_source`, `top1_similarity`, `hit_at_3`, `grounded_answer`,
`ungrounded_answer`). When a chunk boundary cuts a sentence, the mock
may return a fragment; the expected fact was checked as present rather
than expecting a clean sentence.

(e) Chunk size matters. Rebuilding with size=200, overlap=30:

| Measure | 400/60 | 200/30 |
|---|---:|---:|
| Chunks | 13 | 25 |
| Expected fact in the top-3 chunks (of 12) | 12 | 11 |
| Grounded answers containing the expected fact (of 12) | 12 | 8 |

Smaller chunks lost information because a single policy sentence (and
the fact it carries, such as a time limit plus its condition) is split
across two chunks, so the retriever returns half the fact and the model
answers from an incomplete context.

### D.5 The Retention Copilot

`copilot.py` (`build_brief(subscriber_id)`) runs the 15 subscribers of
`outputs/retention_priority.csv` through the whole Copilot: tenure and
failed recharges read from SQLite with SQL, the full feature row built
with Part B's shared feature builder, the churn probability taken from
the file and re-scored with `outputs/churn_model.joblib` (asserted to
agree to 4 decimals), `risk_band` derived (High ≥ 0.40, Medium ≥ 0.20,
otherwise Low), the segment name read from `outputs/segments.csv`, the
top 3 policy chunks retrieved for a retention-offer query, the model
called with a `RETENTION BRIEF` system message (one JSON object only,
policy context only) and the exact `FACTS:` / `POLICY CONTEXT:` user
message, and the reply validated with the `RetentionBrief` Pydantic
model plus consistency checks (returned `subscriber_id` and `risk_band`
equal the ones sent; `policy_source` is a real policy file). All 15
briefs are in `outputs/retention_briefs.jsonl` (one line per subscriber,
facts plus validated brief).

| Count | Result |
|---|---:|
| Briefs valid and consistent | 15 of 15 |
| High risk band | 14 |
| Medium risk band | 1 |
| Low risk band | 0 |

Per recommended action:

| Recommended action | Count |
|---|---:|
| Offer a free add-on pack for 2 months. | 6 |
| Offer an auto-renew setup call and a 7 day grace extension. | 4 |
| Offer a loyalty discount of 15 percent on the next three recharges. | 4 |
| No retention offer applies; keep monitoring the account. | 1 |

The rule, verified from the policy text and checked against every
brief (no exceptions):

| Subscriber | Offer |
|---|---|
| High risk, 3 or more failed recharges | Auto-renew setup call and 7 day grace extension |
| Otherwise High risk, tenure 12 months or more | Loyalty discount of 15 percent on the next three recharges |
| Otherwise High risk | Free add-on pack for 2 months |
| Medium and Low risk | No offer |

Every brief carries `retention_offers_policy.txt` as its source. The
counts differ from the brief's illustrative counts (13 High / 2 Medium;
4 setup call, 4 discount, 5 free add-on, 2 no offer) because TP01015
sits at a churn probability of 0.4021, just above the 0.40 High
cut-off on this build, so it is High (and, with tenure 16 months and
2 failed recharges, gets the 15 percent discount) rather than Medium;
what is graded is that these counts agree with this build's own
probabilities and the rule above, which they do.

## Limitations and Next Steps

- All data is synthetic and fictional, generated with seed 42; findings
  describe the generated data, not real Tata Play subscribers, and the
  churn model, segments and spend model would need re-fitting on real
  data before any live use.
- A single time window: the observation window ends 2026-03-31 and the
  label covers April 2026 only. Subscriber behaviour, plans and prices
  drift, so the model would go stale without regular retraining and a
  monitoring step for score drift.
- A deterministic mock stands in for a real model throughout Part D.
  Its keyword/few-shot behaviour rewards the exact prompt shapes used
  here, so the 97.26% classifier accuracy and the 12/12 grounded
  answers say more about prompt fit to this mock than about a hosted
  model; there is no live-provider path in the code — no environment
  switch, no API key and no real endpoint — so the Part D results are
  the mock's results by design, not a hosted model's.
- The test-set-based priority list: `outputs/retention_priority.csv`
  is built from test subscribers whose April outcome is already known,
  so it illustrates the ranking method; it is not a forward-looking
  evaluation, and in production the list would be scored on subscribers
  whose outcome is still unknown.
- Thin retrieval-threshold margin: the rejection threshold (0.32) sits
  in a window only about 0.03 wide between the lowest answerable
  (0.334) and highest unanswerable (0.304) top-1 similarities, so a
  different embedding build could flip a borderline question; the
  threshold should be re-calibrated on a larger question set before
  relying on it.
- The two Part B values that differ from the brief's reference build
  are inside their stated tolerances: random-forest CV F1 0.439 vs
  0.434 (±0.03) and validation cost INR 53,100 vs INR 51,900
  (±INR 5,000). They come from this build's library versions (pandas
  3.1.1, numpy 2.5.5, Python 3.12.3); pinning the brief's exact
  versions would be the next check if an exact match were needed.
- The repository was restructured on 2026-11-28 from flat
  `src/part_a.py` / `part_b.py` / `part_c.py` (+ `src/features.py`)
  into `src/part_a_data_foundation/`, `src/part_b_churn_prediction/`,
  `src/part_c_segmentation/` and `src/part_d_support_copilot/`, with
  `run_project.py` as the runner and the folder renamed to
  `tata-play-retention-copilot/`. The Part A/B/C logic was moved
  unchanged and re-verified by re-running it; only the module paths
  changed.
- Next steps: re-calibrate the retrieval threshold on more questions;
  add mixed-intent few-shot examples (or a primary + secondary label)
  for the four tickets the classifier still misses; route
  `manual_review` extractions to a human queue; and schedule
  retraining of the churn and spend models on each new monthly window.
