# IEEE-CIS fraud detection

This project ranks e-commerce transactions for fraud review. The final selected model is a **LightGBM classifier with engineered transaction-history features**. At a budget of **1,181 alerts** on the last **118,108 labeled transactions**, it found **1,090 of 4,064 frauds**. A reconstruction of the reference project found **1,034** at the same budget. The saved model bundles, evaluation reports, and figures are included. Run `python restore_models.py` to reconstruct the exact original model files and verify SHA-256 checksums before inference. Raw and processed competition data are kept locally; download the official dataset and follow the feature pipeline.

Start with the [final comparison](reports/round5/comparison.json), [evaluation figures](reports/figures/), or [exploratory analysis](reports/phase1_eda.html).

## Project layout

| Location | Responsibility |
|---|---|
| [src/analysis](src/analysis/) | Audit the transaction and identity tables, inspect missing values, and measure weekly fraud rates and history coverage. |
| [src/features](src/features/) | Build the base feature table and the Round 2 and Round 5 extensions. |
| [src/training](src/training/) | Fit categorical mappings, train the anomaly detector and classifiers, perform chronological validation, and save model bundles. |
| [src/evaluation](src/evaluation/) | Refit the reference method, score saved candidates, compare cycles, and regenerate the figures. |
| `data/raw/` | Obtain the original competition CSV files locally. |
| `data/processed/` | Regenerate three aligned Parquet datasets locally. Join extensions using TransactionID. |
| [models/phase3](models/phase3/), [models/round2](models/round2/), [models/round5](models/round5/) | First training cycle, second cycle, and final cycle. Each directory contains a model bundle and its development validation report. |
| [reports](reports/) | EDA, missingness profiles, feature coverage, holdout comparisons, and [PNG figures](reports/figures/). |
| [tests](tests/) | Regression checks for historical features. |
| [examples](examples/), [models/legacy](models/legacy/) | Final inference example and earlier compatible model artifacts. |
| [backend branch](../../tree/backend) | Earlier FastAPI service and API tests. |

## Data and time splits

The [IEEE-CIS Fraud Detection competition](https://www.kaggle.com/competitions/ieee-fraud-detection) provides separate transaction and identity tables. The target is `isFraud`. A left join on `TransactionID` retains purchases without an identity record. The loader normalizes the test identity column prefix from `id-` to `id_`.

| Partition | Rows | Use |
|---|---:|---|
| Development | 472,432 | EDA, model fitting and time-ordered validation |
| Labeled holdout | 118,108 | Comparison of frozen model bundles |
| Kaggle test | 506,691 | Unlabeled transactions with prepared features |

The labeled data contain 590,540 transactions and 20,663 frauds (3.50%). The development period ends before `TransactionDT = 12192900`. Transactions sharing that second enter the holdout together. The Kaggle test period starts roughly 30 days after the labeled period ends.

Weekly fraud prevalence ranged from 2.07% to 5.07% in development. Product C had an 11.33% fraud rate, while W had 2.07%. All development transactions for W lacked identity records, so an apparent relationship between missing identity and fraud can reflect the product mix. See the [EDA tables](reports/phase1_eda.html) and [column-level missingness report](reports/phase1_missingness.csv).

## Feature engineering

1. **Base table.** Preserve transaction and identity fields, derive hour and relative weekday, count missing fields, and compute prior frequencies for selected device and email fields. For card/address keys, record historical counts, previous mean amount, amount-to-mean ratio, and elapsed time since the last transaction. The base pipeline produces 23 derived fields.
2. **Round 2.** Define an anchor day as the transaction day minus D1. Adding this to the card/address key gave 53.08% of development transactions a strictly earlier match. Using D1 directly gave 47.74%. The extension includes 16 fields covering anchored history, relative-day features, fractional amount and email-domain agreement.
3. **Round 5.** Extend Round 2 with 20 more fields. Card/address/purchaser-email history covers 59.60% of development transactions. Card/address history using a D10 anchor covers 41.27%. Other additions summarize match flags and differences between time-delta fields. The final extension has 36 columns of features plus the transaction ID. [Round 5 coverage](reports/round5/eda.json)

For a transaction at time *t*, historical windows include observations from *t − window* up to, and excluding, *t*. This avoids counting the transaction itself or another transaction recorded in the same second. A complete but previously unseen key has zero prior transactions. An incomplete key has an unknown count. Historical features use observable transaction attributes and exclude fraud labels.

## Training and anomaly detection

Each cycle compares LightGBM on raw predictors, LightGBM with the cycle’s engineered features, and a hybrid that adds an Isolation Forest score. Round 2 and Round 5 use the raw predictor set plus their respective feature extension for the engineered classifier. Isolation Forest uses seven inputs describing amount, unusual spending relative to past activity, transaction velocity, elapsed time, and missingness. Missing detector inputs are imputed using its training period.

The first 10% of development initializes the detector. Each later block receives anomaly scores from a detector fitted on earlier observations. For supervised models, category mappings are learned in each training window and an unseen category maps to a missing value. Two expanding temporal folds validate on the 50–75% and 75–100% portions of development. The first cycle uses 200 boosting rounds, Round 2 uses 520, and Round 5 uses 720.

Selection uses **mean average precision (AP)** across the two validation periods. AP summarizes how well confirmed frauds rank across recall levels. ROC-AUC measures ranking across the two classes. A separate review-budget metric counts confirmed frauds among the top 1% of scored transactions. The budget is applied within each evaluation period. For tied scores, earlier transactions take precedence, followed by transaction ID.

| Selected candidate | Development mean AP | Mean ROC-AUC | Frauds found in 2,362 validation alerts |
|---|---:|---:|---:|
| First cycle, raw LightGBM | 0.6026 | 0.9136 | 2,221 |
| Round 2, hybrid | 0.6245 | 0.9167 | 2,248 |
| Round 5, engineered LightGBM | 0.6262 | 0.9158 | 2,243 |

The Round 5 hybrid caught 2,249 frauds at the development review budget and achieved mean AP of 0.6242. The engineered classifier won the preselected AP criterion. All candidates are retained in the [Round 5 bundle parts](models/round5/models.joblib.parts/). Its dictionary contains the models, selected-model name, ordered feature lists, category mappings, and anomaly detector. [Validation details](models/round5/validation.json)

![Average precision for the two chronological validation periods](reports/figures/development-folds.png)

## Holdout results

| Candidate | AP | ROC-AUC | Frauds among 1,181 alerts |
|---|---:|---:|---:|
| Reference method refitted locally | 0.5500 | 0.9202 | 1,034 |
| First cycle selected model | 0.5792 | 0.9181 | 1,083 |
| Round 2 hybrid | 0.6071 | 0.9246 | 1,088 |
| Round 2 engineered, without anomaly score | 0.6166 | 0.9258 | **1,096** |
| Round 5 selected model | **0.6166** | 0.9220 | 1,090 |

Round 5’s 1,090 confirmed frauds correspond to **92.29% precision** and **26.82% recall** at this budget. Round 2 engineered recovered six more frauds at the same budget. Its AP and the final model’s AP round to the same four decimals. The reference notebook reported AP of 0.5550 in its own 80/20 experiment. The local reference reconstruction trains on the older transactions using the notebook’s 193 boosting rounds. Its predictions supply the equal-budget comparison.

The holdout had already been evaluated before Round 5. These numbers describe performance on that historical period. A newly labeled later period would provide an independent final-cycle estimate. [Original holdout evaluation](reports/phase4_holdout.json) · [Final-cycle comparison](reports/round5/comparison.json)

![Average precision and ROC-AUC on the labeled holdout](reports/figures/holdout-ranking.png)

![Fraud cases found at a fixed review budget](reports/figures/holdout-alerts.png)

## Run the project

Run commands from the project root. For a fresh installation on Linux, create an environment and install the [pinned dependencies](requirements.txt).

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### Inspect saved results

After restoring the bundled models and regenerating the local Parquet files, these commands score the previous and final selected models and run the regression tests. The comparison checks the transaction count, time boundary, matching validation periods and agreement with the saved Round 2 holdout metrics.

```bash
.venv/bin/python restore_models.py
.venv/bin/python -m src.evaluation.compare
.venv/bin/python -m pytest -q
```

To regenerate the three PNG figures from the saved JSON reports, use a Python environment with Matplotlib. 

```bash
.venv/bin/python -m src.evaluation.figures
```

### Rebuild from raw data

Place the five competition files in `data/raw/`: `train_transaction.csv`, `train_identity.csv`, `test_transaction.csv`, `test_identity.csv`, and `sample_submission.csv`. The following commands regenerate the corresponding local feature tables, model bundles, and reports. Training uses CPU threads and retains the specified round counts for comparable experiments.

```bash
.venv/bin/python -m src.analysis.eda
.venv/bin/python -m src.features.base
.venv/bin/python -m src.features.round2
.venv/bin/python -m src.features.round5

.venv/bin/python -m src.training.train --rounds 200
.venv/bin/python -m src.training.train --round2 --rounds 520
.venv/bin/python -m src.training.train --round5 --rounds 720

.venv/bin/python -m src.evaluation.holdout
.venv/bin/python -m src.evaluation.compare
.venv/bin/python -m src.evaluation.figures
```

### Score transactions with the final bundle

The final classifier expects prepared features. This example returns risk scores for the first ten stored transactions. The transaction ID joins the base and extension tables. The selected-model key chooses the classifier recorded at training time.

```python
from pathlib import Path
import joblib
import pyarrow.parquet as pq
from src.training.train import predict_bundle

root = Path.cwd()
data = root / "data/processed"
base = pq.ParquetFile(data / "phase2_features.parquet").read_row_group(0).slice(0, 10).to_pandas()
extra = pq.read_table(
    data / "round5_features.parquet",
    filters=[("TransactionID", "in", base.TransactionID.tolist())],
).to_pandas()
frame = base.merge(extra, on="TransactionID", validate="one_to_one")
bundle = joblib.load(root / "models/round5/models.joblib")
scores = predict_bundle(bundle, frame)[bundle["selected_model"]]
print(frame[["TransactionID"]].assign(risk_score=scores))
```

### Earlier FastAPI demo

The preserved API is in the [backend branch](../../tree/backend) and serves the earlier 429-feature model under `models/legacy/`. Check out that branch before running the commands below. Use the Python example above to reproduce final-cycle inference. Start the demo from the project root, open the interactive documentation at `http://127.0.0.1:8000/docs`, then run the client in a second terminal.

```bash
.venv/bin/python -m uvicorn api:app --host 127.0.0.1 --port 8000
# Second terminal
.venv/bin/python examples/legacy_client.py
```

The demo exposes health, ordered feature names, and prediction through `GET /`, `GET /features`, and `POST /predict`. Its historical threshold and evaluation report belong to the earlier experiment. Final-cycle evaluation uses the fixed review budget documented above.

## Regenerate the synthetic showcase

After restoring the model bundles, run `python generate_showcase.py` from the AI branch root. It generates `showcase-output/data.js` using deterministic fictional features and the original Round 5 model. The dashboard is in the frontend and frontend-deploy branches.
