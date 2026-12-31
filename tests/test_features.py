import numpy as np
import pandas as pd

from src.features import base as features


def test_history_matches_strict_time_reference():
    rows = pd.DataFrame({
        "card1": [2, 1, 1, 1, 1, 1, 1, 1, None],
        "addr1": [3, 3, 3, 3, 3, 3, 3, 3, 3],
        "TransactionDT": [1, 1, 1, 3601, 3602, 86401, 604801, 604802, 2],
        "TransactionAmt": [80., 10., 20., 0., 40., 90., 100., 10., 12.],
    }).sample(frac=1, random_state=5)
    keys = ["card1", "addr1"]
    result = features.prior_features(rows, keys, "key")
    for index, row in rows.iterrows():
        if row[keys].isna().any():
            assert result.loc[index].isna().all()
            continue
        prior = rows.loc[(rows[keys] == row[keys]).all(axis=1) &
                         (rows.TransactionDT < row.TransactionDT)]
        expected = [len(prior)]
        for window in features.WINDOWS.values():
            expected.append((prior.TransactionDT >= row.TransactionDT - window).sum())
        mean = prior.TransactionAmt.mean()
        expected.extend([mean, row.TransactionAmt / mean if mean > 0 else np.nan,
                         row.TransactionDT - prior.TransactionDT.max()])
        np.testing.assert_allclose(result.loc[index], expected, equal_nan=True)
    prefix = rows.loc[rows.TransactionDT < 86401]
    pd.testing.assert_frame_equal(features.prior_features(prefix, keys, "key"), result.loc[prefix.index])
