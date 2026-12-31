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
if len(scores) != len(frame) or not all(0 <= value <= 1 for value in scores):
    raise ValueError("Missing or invalid model scores")
print(f"Scored {len(scores)} rows with the selected model. No transaction details exported.")
