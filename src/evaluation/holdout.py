"""Evaluate frozen candidates and a development-only reconstruction of the notebook baseline."""
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.training import train as training
ROOT = training.ROOT
RAW = ROOT / "data/raw"
REPORT = ROOT / "reports/phase4_holdout.json"


def original_reference(holdout_ids):
    # Cell 261 in the reference notebook reports 193 rounds at the 80/20 split.
    identity = pd.read_csv(RAW / "train_identity.csv")
    pieces = []
    for chunk in pd.read_csv(RAW / "train_transaction.csv", chunksize=20000):
        floats = chunk.select_dtypes("float64").columns.difference(["TransactionAmt"])
        chunk = chunk.astype({c: "float32" for c in floats})
        pieces.append(chunk)
    data = pd.concat(pieces, ignore_index=True)
    del pieces
    data = data.merge(identity, on="TransactionID", how="left", validate="one_to_one").sort_values("TransactionDT")
    before = data.TransactionDT < 12192900
    keep = data.loc[before].isna().mean().le(.85)
    data = data.loc[:, keep]
    for col in ["ProductCD", "card4", "card6", "M4", "DeviceType"]:
        data[col] = pd.Categorical(data[col], categories=sorted(data.loc[before, col].dropna().unique()))
    data = pd.get_dummies(data, columns=["ProductCD", "card4", "card6", "M4", "DeviceType"],
                          drop_first=True, dtype="int8")
    for col in ["P_emaildomain", "R_emaildomain", "DeviceInfo"]:
        counts = data.loc[before,col].value_counts(dropna=False)
        data[col] = data[col].map(counts)
        data.loc[~before,col] = data.loc[~before,col].fillna(0)
    browser = data.id_31.fillna("Unknown")
    vocab = sorted(set(browser[before]) | {"Unknown"})
    data["id_31"] = pd.Categorical(browser.where(browser.isin(vocab), "Unknown"), categories=vocab).codes
    for col in data.select_dtypes(exclude="number").columns:
        data[col] = data[col].map({"T":1,"F":0,"Found":1,"NotFound":0,"New":0})
    data["TransactionHour"] = data.TransactionDT // 3600 % 24
    data["TransactionDay"] = data.TransactionDT // 86400 % 7
    # Joining via vectorized string operations propagates absent key components.
    def key(cols):
        value = data[cols[0]].astype("string")
        for col in cols[1:]:
            value = value + "_" + data[col].astype("string")
        return value
    for name, keys in [("card1", ["card1"]), ("uid", ["card1","addr1","D1"]),
                       ("uid2", ["card1","card2","addr1","P_emaildomain"])]:
        group = key(keys)
        stats = data.loc[before,"TransactionAmt"].groupby(group[before]).agg(["mean","std","size"])
        mean = group.map(stats["mean"])
        ratio = data.TransactionAmt / mean
        if name != "card1":
            count = group.map(stats["size"])
            data[name+"_count"] = count.where(before, count.fillna(0))
        if name != "uid2":
            std = group.map(stats["std"])
            data[name+"_amt_std"] = std.where(before, std.fillna(data.loc[before,"TransactionAmt"].std()))
            data[name+"_amt_mean"] = mean.where(before, mean.fillna(data.loc[before,"TransactionAmt"].mean()))
        else:
            data[name+"_amt_mean"] = mean
            data["time_since_last_uid_txn"] = data.TransactionDT.groupby([before,group]).diff().fillna(-1)
        data["TransactionAmt_to_mean_"+name] = ratio.where(before, ratio.fillna(1))
    labels = data.pop("isFraud").to_numpy()
    ids = data.pop("TransactionID").to_numpy()
    n = before.sum()
    y = labels[:n]
    params = dict(objective="binary", learning_rate=.05, num_leaves=256, min_child_samples=50,
                  subsample=.8, subsample_freq=1, colsample_bytree=.8, reg_alpha=.1, reg_lambda=.1,
                  scale_pos_weight=(y==0).sum()/y.sum(), random_state=42, num_threads=8, verbosity=-1)
    suffix = ["card1_amt_mean", "card1_amt_std", "TransactionAmt_to_mean_card1",
              "uid_count", "uid_amt_mean", "uid_amt_std", "TransactionAmt_to_mean_uid",
              "uid2_count", "uid2_amt_mean", "TransactionAmt_to_mean_uid2", "time_since_last_uid_txn"]
    data = data[[c for c in data if c not in suffix] + suffix]
    matrix = lgb.Dataset(data.iloc[:n].astype("float32"), label=y)
    model = lgb.train(params, matrix, num_boost_round=193)
    scores = pd.Series(model.predict(data.iloc[n:].astype("float32"), num_threads=8), index=ids[n:])
    assert scores.index.is_unique and len(scores) == len(holdout_ids)
    return scores.loc[holdout_ids].to_numpy()


def main():
    frame = pq.read_table(training.INPUT, filters=[("split","=","holdout")]).to_pandas()
    frame = frame.sort_values(["TransactionDT","TransactionID"], ignore_index=True)
    extra = pd.read_parquet(training.INPUT.with_name("round2_features.parquet")).set_index("TransactionID")
    frame = frame.join(extra, on="TransactionID", validate="one_to_one")
    labels = frame.isFraud.to_numpy(dtype=int)
    assert len(labels)==118108 and frame.TransactionDT.min()==12192900
    scores = {}
    for folder in ("phase3","round2"):
        bundle = joblib.load(ROOT / "models" / folder / "models.joblib")
        predictions = training.predict_bundle(bundle, frame, threads=8)
        scores[folder] = predictions[bundle["selected_model"]]
        if folder=="round2":
            scores["round2_without_anomaly"] = predictions["engineered_lightgbm"]
            scores["isolation_forest"] = predictions["isolation_forest"]
    ids = frame.TransactionID.to_numpy()
    del bundle, predictions, frame, extra
    scores["reference_retrained"] = original_reference(ids)
    metrics = {name: training.evaluate(labels, pred) for name,pred in scores.items()}
    report = {"holdout_rows":len(labels), "frauds":int(labels.sum()), "alert_rate":training.ALERT_RATE,
              "reference_reported":{"average_precision":.5550,"roc_auc":.9179,"rounds":193},
              "metrics":metrics}
    REPORT.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
