# NTI · Fraud Intelligence

Machine learning for prioritizing suspicious e-commerce payments under a limited fraud-review budget. The project uses the IEEE-CIS Fraud Detection dataset, chronological validation, engineered transaction history and LightGBM models.

## Highlights

- Time-safe historical features, category mappings and Isolation Forest experiments.
- Three training rounds and a saved final engineered LightGBM classifier.
- On the previously evaluated 118,108-row holdout, Round 5 caught 1,090 of 4,064 frauds at a budget of 1,181 alerts (92.29% alert precision, ROC-AUC 0.9220).
- FastAPI endpoints for the earlier legacy classifier, with named features and validation.
- Responsive client showcase dashboard with 180 synthetic transactions scored offline using the original Round 5 classifier, review budgets, search, filters, transaction details, persistent review decisions, CSV export and historical evaluation charts.

## Repository branches

| Branch | Contents |
|---|---|
| [frontend](../../tree/frontend) | Dashboard source, fixtures, charts and local launcher |
| [frontend-deploy](../../tree/frontend-deploy) | Complete static showcase ready for Vercel |
| [backend](../../tree/backend) | FastAPI service, legacy fitted model, client and API tests |
| [ai](../../tree/ai) | Feature engineering, training, evaluation, reports, model artifacts and reconstruction instructions |

## Deploy the showcase

Import this repository into Vercel and select **frontend-deploy**. Use Framework Preset **Other**, root directory **.**, output directory **public**, and leave install/build commands and environment variables empty. The dashboard opens directly and uses browser-local review decisions. No database or API setup is required.

## Data and evaluation

Model scores in the showcase are precomputed from fictional input features, and relative priority tiers are calculated from the batch ranking. Review decisions are illustrative. The evaluation charts and metrics are from the original project reports. The raw competition dataset and processed Parquet tables are kept locally; obtain the dataset from the [official competition](https://www.kaggle.com/competitions/ieee-fraud-detection) and use the AI branch feature pipelines to regenerate the inputs.
