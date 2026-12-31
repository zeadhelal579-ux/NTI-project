"""Measure history coverage, then extend round 2 with strictly prior behavioral signals."""
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.features import base as prior
from src.features import round2 as previous
KEYS = {"card_email": ["card1", "addr1", "P_emaildomain"],
        "card_d10": ["card1", "addr1", "d10_anchor"]}
COLS = ["TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr1",
        "P_emaildomain", "D10", "D1", "D15", "D8", "D9", *[f"M{i}" for i in (1,2,3,5,6,7,8,9)]]


def read_rows(development=False):
    filters = [("split", "=", "development")] if development else None
    rows = pq.read_table(prior.OUTPUT, columns=COLS, filters=filters).to_pandas().set_index("TransactionID")
    rows["d10_anchor"] = rows.TransactionDT // 86400 - rows.D10
    return rows


def main():
    dev = read_rows(True)
    findings = {}
    for name, key in KEYS.items():
        first = dev.groupby(key).TransactionDT.transform("min")
        findings[name] = {"complete": float(dev[key].notna().all(axis=1).mean()),
                          "prior_coverage": float(dev.TransactionDT.gt(first).mean())}
    folder = prior.ROOT / "reports/round5"
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "eda.json").write_text(json.dumps(findings, indent=2))
    print("Development coverage", findings, flush=True)
    del dev
    rows = read_rows()
    blocks = [pd.read_parquet(previous.SIDE).set_index("TransactionID")]
    if not rows.index.is_unique or not rows.index.equals(blocks[0].index):
        raise ValueError("Feature IDs differ")
    for name, keys in KEYS.items():
        blocks.append(prior.prior_features(rows, keys, name))
    flags = rows[[c for c in COLS if c.startswith("M")]]
    extras = pd.DataFrame({
        "match_true_count": flags.eq("T").sum(axis=1),
        "match_false_count": flags.eq("F").sum(axis=1),
        "match_known_count": flags.notna().sum(axis=1),
        "d1_minus_d10": rows.D1 - rows.D10,
        "d1_minus_d15": rows.D1 - rows.D15,
        "d8_fraction_minus_d9": rows.D8.mod(1) - rows.D9,
    }, index=rows.index)
    result = pd.concat([*blocks, extras.astype("float32")], axis=1)
    output = previous.SIDE.with_name("round5_features.parquet")
    temporary = output.with_suffix(".tmp.parquet")
    result.reset_index().to_parquet(temporary, index=False)
    temporary.replace(output)
    print("Prepared", result.shape, flush=True)


if __name__ == "__main__":
    main()
