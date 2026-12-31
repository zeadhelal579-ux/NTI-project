"""Train phase 3 models using only the development period."""
import argparse
import json
import os
import tempfile
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/processed/phase2_features.parquet"
OUTPUT = ROOT / "models/phase3"
ANOMALY = "anomaly_score"
ALERT_RATE = 0.01


def load_development():
    source = pq.ParquetFile(INPUT)
    meta = json.loads(source.schema_arrow.metadata[b"phase2"])
    frame = pq.read_table(INPUT, filters=[("split", "=", "development")]).to_pandas()
    frame = frame.sort_values(["TransactionDT", "TransactionID"], ignore_index=True)
    if (frame.TransactionDT >= meta["holdout_start_second"]).any():
        raise ValueError("A holdout timestamp appeared in development")
    return frame, meta


def time_boundary(seconds, fraction):
    return int(np.searchsorted(seconds, seconds[int(len(seconds) * fraction)]))


def fit_categories(frame, categorical):
    return {col: sorted(frame[col].dropna().unique().tolist()) for col in categorical}


def encode(frame, categories):
    columns = {}
    for col in frame:
        values = frame[col]
        if col in categories:
            codes = pd.Index(categories[col]).get_indexer(values)
            columns[col] = np.where(codes >= 0, codes, np.nan).astype("float32")
        else:
            columns[col] = values.to_numpy(dtype="float32", na_value=np.nan)
    return pd.DataFrame(columns, index=frame.index)


def fit_detector(frame, threads):
    detector = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        IsolationForest(n_estimators=128, max_samples=512, random_state=42, n_jobs=threads),
    )
    return detector.fit(frame)


def anomaly_scores(detector, frame):
    return -detector.score_samples(frame)


def predict_bundle(bundle, frame, threads=1):
    """Score a phase 2 frame using the phase 3 training mappings."""
    feature_columns = bundle["feature_columns"]
    base = [col for col in feature_columns["hybrid_lightgbm"] if col != ANOMALY]
    scores = anomaly_scores(bundle["detector"], frame[bundle["anomaly_columns"]])
    encoded = encode(frame[base], bundle["categories"]).assign(anomaly_score=scores)
    return {"isolation_forest": scores, **{
        name: model.predict(encoded[feature_columns[name]], num_threads=threads)
        for name, model in bundle["models"].items()
    }}


def evaluate(labels, scores):
    # Stable tie-breaking uses earlier transactions, then TransactionID within a second.
    budget = max(1, int(len(labels) * ALERT_RATE))
    order = np.argsort(-scores, kind="stable")[:budget]
    frauds = int(labels.sum())
    caught = int(labels[order].sum())
    return {"average_precision": float(average_precision_score(labels, scores)),
            "roc_auc": float(roc_auc_score(labels, scores)),
            "alerts": budget, "frauds_caught": caught, "frauds": frauds,
            "recall_at_budget": caught / frauds, "precision_at_budget": caught / budget}


def train_models(x_train, labels, variants, categories, threads, rounds):
    models = {}
    for name, cols in variants.items():
        data = lgb.Dataset(x_train[cols], label=labels,
                           categorical_feature=[c for c in cols if c in categories])
        models[name] = lgb.train(
            {"objective": "binary", "learning_rate": 0.065, "num_leaves": 127,
             "min_data_in_leaf": 70, "feature_fraction": 0.85, "bagging_fraction": 0.85,
             "bagging_freq": 1, "lambda_l2": 1.0, "max_bin": 63, "seed": 42,
             "deterministic": True, "force_col_wise": True, "num_threads": threads,
             "verbosity": -1},
            data, num_boost_round=rounds,
        )
        print(f"  trained {name}", flush=True)
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=min(os.cpu_count() or 1, 8))
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--round2", action="store_true", help="Include the round 2 feature sidecar")
    parser.add_argument("--round5", action="store_true", help="Use the final cycle feature sidecar")
    args = parser.parse_args()
    if args.round2 and args.round5:
        parser.error("Choose one cycle")
    cycle = "round5" if args.round5 else "round2"
    output = ROOT / "models" / cycle if args.round2 or args.round5 else OUTPUT

    frame, meta = load_development()
    if args.round2 or args.round5:
        side = pd.read_parquet(INPUT.with_name(f"{cycle}_features.parquet")).set_index("TransactionID")
        extra = side.loc[frame.TransactionID]
        if not extra.index.is_unique or len(extra) != len(frame):
            raise ValueError("Invalid round 2 feature alignment")
        meta["feature_groups"][cycle] = list(extra)
        frame = pd.concat([frame, extra.reset_index(drop=True)], axis=1)
        del side, extra
    seconds = frame.TransactionDT.to_numpy()
    labels = frame.isFraud.to_numpy(dtype="int8")
    predictors = frame.drop(columns=meta["excluded_from_predictors"])
    engineered = {c for cols in meta["feature_groups"].values() for c in cols}
    base = [c for c in predictors if c not in engineered]
    extended = list(predictors.columns)
    if args.round2 or args.round5:
        extended = base + meta["feature_groups"][cycle]
    variants = {"raw_lightgbm": base, "engineered_lightgbm": extended,
                "hybrid_lightgbm": extended + [ANOMALY]}
    anomaly_input = predictors[meta["anomaly_candidates"]]
    categorical = [c for c in meta["raw_categorical"] if c in predictors]

    # Scores for supervised training rows also come from earlier-only detectors.
    warmup, second_block, first_validation, middle_validation = [
        time_boundary(seconds, fraction) for fraction in (.10, .30, .50, .75)]
    boundaries = [warmup, second_block, first_validation, middle_validation, len(frame)]
    scores = np.full(len(frame), np.nan, dtype="float32")
    folds = []
    for start, end in zip(boundaries, boundaries[1:]):
        detector = fit_detector(anomaly_input.iloc[:start], args.threads)
        scores[start:end] = anomaly_scores(detector, anomaly_input.iloc[start:end])
        if start < first_validation:
            continue
        print(f"Temporal fold {len(folds) + 1}: {start-warmup:,} fit / {end-start:,} validation", flush=True)
        train = predictors.iloc[warmup:start]
        categories = fit_categories(train, categorical)
        train = encode(train, categories).assign(anomaly_score=scores[warmup:start])
        validation = encode(predictors.iloc[start:end], categories).assign(anomaly_score=scores[start:end])
        models = train_models(train, labels[warmup:start], variants, categories, args.threads, args.rounds)
        metrics = {"isolation_forest": evaluate(labels[start:end], scores[start:end])}
        for name, model in models.items():
            metrics[name] = evaluate(labels[start:end], model.predict(validation[variants[name]], num_threads=args.threads))
        folds.append({"training_rows": start - warmup, "validation_rows": end - start,
                      "validation_start_second": int(seconds[start]), "validation_end_second": int(seconds[end-1]),
                      "metrics": metrics})
        print(metrics, flush=True)
        del train, validation, models

    means = {name: {"mean_average_precision": float(np.mean(
                        [f["metrics"][name]["average_precision"] for f in folds])),
                    "mean_roc_auc": float(np.mean([f["metrics"][name]["roc_auc"] for f in folds])),
                    **{metric: sum(f["metrics"][name][metric] for f in folds)
                       for metric in ("alerts", "frauds_caught", "frauds")}}
             for name in [*variants, "isolation_forest"]}
    selected = max(variants, key=lambda name: means[name]["mean_average_precision"])
    print(f"Selected by development AP: {selected}. Refitting on development.", flush=True)
    categories = fit_categories(predictors.iloc[warmup:], categorical)
    train = encode(predictors.iloc[warmup:], categories).assign(anomaly_score=scores[warmup:])
    final_models = train_models(train, labels[warmup:], variants, categories, args.threads, args.rounds)
    final_detector = fit_detector(anomaly_input, args.threads)

    report = {"development_rows": len(frame), "detector_warmup_rows": warmup,
              "supervised_refit_rows": len(frame) - warmup, "rounds": args.rounds,
              "holdout_start_second": meta["holdout_start_second"], "alert_rate": ALERT_RATE,
              "folds": folds, "summary": means, "selected_model": selected}
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as staging:
        directory = Path(staging)
        joblib.dump({"models": final_models, "detector": final_detector, "categories": categories,
                     "feature_columns": variants, "anomaly_columns": meta["anomaly_candidates"],
                     "selected_model": selected, "holdout_start_second": meta["holdout_start_second"]},
                    directory / "models.joblib", compress=3)
        (directory / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (directory / "models.joblib").replace(output / "models.joblib")
        (directory / "validation.json").replace(output / "validation.json")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
