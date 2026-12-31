"""Build the time-safe phase 2 dataset from both raw transaction streams."""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
OUTPUT = ROOT / "data/processed/phase2_features.parquet"
ID, TIME, AMOUNT = "TransactionID", "TransactionDT", "TransactionAmt"
CUTOFF = 12192900  # Phase 1: first second of the reserved final period
WINDOWS = {"1h": 3600, "1d": 86400, "7d": 604800}
KEYS = {"card_addr": ["card1", "addr1"], "card_addr_d1": ["card1", "addr1", "D1"]}
FREQUENCIES = ["P_emaildomain", "R_emaildomain", "DeviceInfo", "id_31"]
TEXT = {"ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "DeviceInfo", "DeviceType",
        *(f"M{i}" for i in range(1, 10)),
        *(f"id_{i}" for i in (12, 15, 16, 23, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 38))}
AUX = [ID, TIME, "split", "isFraud"]


def prior_features(rows, keys, prefix, amounts=True):
    """Search a timeline ordered by key then second. Missing keys have no history estimate."""
    complete = rows[keys].notna().all(axis=1)
    data = rows.loc[complete, [*keys, TIME, AMOUNT]].sort_values([*keys, TIME])
    # Each complete key occupies one contiguous interval in this ordering.
    groups = data.groupby(keys, sort=False).ngroup().to_numpy(dtype="int64")
    second = data[TIME].to_numpy(dtype="int64")
    times = np.rec.fromarrays([groups, second], names=["group_id", "second"])
    left = np.searchsorted(times, times, side="left")
    start = np.searchsorted(groups, groups, side="left")
    count = left - start
    out = {prefix + "_prior_count": count}
    if amounts:
        for window, seconds in WINDOWS.items():
            lower = times.copy()
            lower.second -= seconds
            out[f"{prefix}_count_{window}"] = left - np.searchsorted(times, lower, side="left")
        values = data[AMOUNT].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite transaction amount")
        totals = np.r_[0., np.cumsum(values)]
        means = np.divide(totals[left] - totals[start], count,
                          out=np.full(len(count), np.nan), where=count > 0)
        out[prefix + "_prior_amt_mean"] = means
        out[prefix + "_amt_ratio"] = np.divide(values, means, out=np.full(len(count), np.nan),
                                               where=means > 0)
        out[prefix + "_seconds_since_last"] = np.where(count > 0, second - second[left - 1], np.nan)
    return pd.DataFrame(out, index=data.index, dtype="float32").reindex(rows.index)


def load_history():
    streams, identities = [], {}
    cols = [ID, TIME, AMOUNT, "card1", "addr1", "D1", "P_emaildomain", "R_emaildomain"]
    for name in ("train", "test"):
        ident = pd.read_csv(RAW / f"{name}_identity.csv")
        ident.columns = ident.columns.str.replace(r"^id-", "id_", regex=True)
        identities[name] = ident.set_index(ID)
        tx = pd.read_csv(RAW / f"{name}_transaction.csv", usecols=cols).set_index(ID)
        if not tx.index.is_unique or not identities[name].index.is_unique:
            raise ValueError(f"Duplicate transaction or identity keys in {name}")
        if not ident[ID].isin(tx.index).all() or tx[TIME].isna().any():
            raise ValueError(f"Invalid identity keys or transaction time in {name}")
        streams.append(tx.join(identities[name][["DeviceInfo", "id_31"]]))
    if streams[0][TIME].max() >= streams[1][TIME].min():
        raise ValueError("Expected Kaggle test to follow labeled data")
    timeline = pd.concat(streams, verify_integrity=True)
    blocks = [prior_features(timeline, cols, key) for key, cols in KEYS.items()]
    for col in FREQUENCIES:
        blocks.append(prior_features(timeline, [col], col, amounts=False))
    return pd.concat(blocks, axis=1), identities


def build_batch(tx, ident, history, name):
    tx = tx.set_index(ID)
    raw = tx.join(ident, validate="one_to_one")
    labels = raw.pop("isFraud").astype("int8") if name == "train" else pd.Series(pd.NA, index=raw.index, dtype="Int8")
    missing = raw.isna().sum(axis=1)
    # Keep category strings losslessly so phase 3 can fit its encoder on each training fold.
    numeric = [c for c in raw if c not in TEXT and c != TIME]
    categories = raw.columns.intersection(sorted(TEXT))
    raw = pd.concat([raw[[TIME]], raw[numeric].astype("float32"),
                     raw[categories].astype("string")], axis=1).copy()
    raw["TransactionHour"] = ((raw[TIME] // 3600) % 24).astype("int8")
    raw["TransactionDay"] = ((raw[TIME] // 86400) % 7).astype("int8")
    raw["has_identity"] = raw.index.isin(ident.index).astype("int8")
    raw["missing_fields"] = missing.astype("int16")
    raw["missing_identity_fields"] = raw[ident.columns].isna().sum(axis=1).astype("int8")
    raw["split"] = np.where(raw[TIME] < CUTOFF, "development", "holdout") if name == "train" else "kaggle_test"
    raw["isFraud"] = labels.astype("Int8")
    return raw.join(history.loc[raw.index]).reset_index()


def main():
    history, identities = load_history()
    metadata = {"holdout_start_second": CUTOFF, "excluded_from_predictors": AUX,
                "categorical_fit": "Fit category mappings using only the training portion of each fold.",
                "history": "All observable transactions strictly before t, without labels. Windows include t-window.",
                "feature_groups": {"time": ["TransactionHour", "TransactionDay"],
                                   "missingness": ["has_identity", "missing_fields", "missing_identity_fields"],
                                   **{k: [f"{k}_{suffix}" for suffix in
                                          ["prior_count", "count_1h", "count_1d", "count_7d",
                                           "prior_amt_mean", "amt_ratio", "seconds_since_last"]] for k in KEYS},
                                   "frequency": [col + "_prior_count" for col in FREQUENCIES]},
                "anomaly_candidates": [AMOUNT, "card_addr_amt_ratio", "card_addr_count_1h",
                                       "card_addr_count_1d", "card_addr_count_7d",
                                       "card_addr_seconds_since_last", "missing_fields"],
                "raw_categorical": sorted(TEXT)}
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent) as staging:
        temporary = Path(staging) / OUTPUT.name
        writer = None
        try:
            for name in ("train", "test"):
                for tx in pd.read_csv(RAW / f"{name}_transaction.csv", chunksize=20000, low_memory=False):
                    frame = build_batch(tx, identities[name], history, name)
                    for _, part in frame.groupby("split", sort=False):
                        table = pa.Table.from_pandas(part, preserve_index=False)
                        if writer is None:
                            schema = table.schema.with_metadata({b"phase2": json.dumps(metadata).encode()})
                            writer = pq.ParquetWriter(temporary, schema, compression="zstd")
                        writer.write_table(table.select(schema.names).cast(schema))
        finally:
            if writer is not None:
                writer.close()
        saved = pq.ParquetFile(temporary)
        if saved.metadata.num_rows != len(history):
            raise ValueError("Incomplete phase 2 dataset")
        temporary.replace(OUTPUT)
    print(f"{OUTPUT}: {saved.metadata.num_rows:,} rows, {saved.metadata.num_columns} columns")


if __name__ == "__main__":
    main()
