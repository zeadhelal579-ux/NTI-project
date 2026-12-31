"""Compare the frozen final cycle with the previous champion on the same periods."""
import json

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.training import train
ROOT = train.ROOT


def main():
    holdout = pq.read_table(train.INPUT, filters=[("split", "=", "holdout")]).to_pandas()
    holdout.sort_values(["TransactionDT", "TransactionID"], inplace=True, ignore_index=True)
    if len(holdout) != 118108 or holdout.TransactionDT.min() != 12192900:
        raise ValueError("Unexpected holdout period")
    report = {}
    periods = []
    for name in ["round2", "round5"]:
        folder = ROOT / "models" / name
        validation = json.loads((folder / "validation.json").read_text())
        periods.append([(f["validation_start_second"], f["validation_end_second"], f["validation_rows"])
                        for f in validation["folds"]])
        bundle = joblib.load(folder / "models.joblib")
        chosen = validation["selected_model"]
        assert chosen == bundle["selected_model"]
        side = pd.read_parquet(train.INPUT.with_name(f"{name}_features.parquet")).set_index("TransactionID")
        selected = side.loc[holdout.TransactionID]
        frame = pd.concat([holdout, selected.reset_index(drop=True)], axis=1)
        predictions = train.predict_bundle(bundle, frame, threads=6)
        if not all(np.isfinite(scores).all() for scores in predictions.values()):
            raise ValueError("Invalid scores")
        report[name] = {"selected": chosen, "development": validation["summary"][chosen],
                        "previously_evaluated_holdout": train.evaluate(holdout.isFraud.to_numpy(dtype=int),
                                                                      predictions[chosen])}
    assert periods[0] == periods[1]
    ref = json.loads((ROOT / "reports/phase4_holdout.json").read_text())["metrics"]
    assert report["round2"]["previously_evaluated_holdout"] == ref["round2"]
    report["reference_retrained_holdout"] = ref["reference_retrained"]
    path = ROOT / "reports/round5/comparison.json"
    path.write_text(json.dumps(report, indent=2))
    print(path.read_text())


if __name__ == "__main__":
    main()
