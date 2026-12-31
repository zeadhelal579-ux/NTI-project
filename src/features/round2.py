"""Round 2: discover repeat coverage on development, then build a keyed feature sidecar."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.features import base as phase2
ROOT = Path(__file__).resolve().parents[2]
BASE = phase2.OUTPUT
SIDE = BASE.with_name("round2_features.parquet")
KEY = ["card1", "addr1", "anchor_day"]
DELTAS = [1, 3, 4, 5, 10, 11, 15]


def add_anchor(frame):
    frame = frame.copy()
    day = frame.TransactionDT // 86400
    frame["anchor_day"] = day - frame.D1
    return frame


def main():
    cols = ["TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr1",
            "P_emaildomain", "R_emaildomain", *(f"D{i}" for i in DELTAS)]
    dev = add_anchor(pq.read_table(BASE, columns=cols, filters=[("split", "=", "development")]).to_pandas())
    findings = {}
    for label, key in [("raw_D1", ["card1", "addr1", "D1"]), ("anchored_D1", KEY)]:
        earliest = dev.groupby(key).TransactionDT.transform("min")
        findings[label] = {"prior_coverage": float(dev.TransactionDT.gt(earliest).mean())}
    report_dir = ROOT / "reports/round2"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "eda.json").write_text(json.dumps(findings, indent=2))
    print("Phase 1:", findings, flush=True)
    del dev
    data = add_anchor(pq.read_table(BASE, columns=cols).to_pandas()).set_index("TransactionID")
    if not data.index.is_unique:
        raise ValueError("Repeated TransactionID in phase 2 data")
    features = phase2.prior_features(data, KEY, "anchored")
    for i in DELTAS:
        features[f"D{i}_relative_day"] = (data[f"D{i}"] - data.TransactionDT // 86400).astype("float32")
    features["amount_millis"] = np.rint(data.TransactionAmt.astype(float)*1000).mod(1000).astype("float32")
    features["same_email_domain"] = data.P_emaildomain.eq(data.R_emaildomain).where(
        data.P_emaildomain.notna() & data.R_emaildomain.notna()).astype("float32")
    path = SIDE.with_suffix(".tmp.parquet")
    features.reset_index().to_parquet(path, index=False)
    path.replace(SIDE)
    print("Phase 2:", features.shape, flush=True)


if __name__ == "__main__":
    main()
