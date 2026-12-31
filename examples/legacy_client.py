import json
from pathlib import Path
from typing import Any, Dict, Optional
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = ROOT / "models" / "legacy" / "evaluation_report.json"
DEFAULT_API_URL = "http://127.0.0.1:8000"


def load_evaluation_summary() -> Optional[Dict[str, Any]]:
    """Read evaluation metrics if available."""
    if not REPORT_PATH.exists():
        return None
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))


def post_json(url: str, payload: Dict[str, Any], timeout: float = 10.0) -> Dict[str, Any]:
    """Send a JSON POST request and return the parsed response."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(url: str, timeout: float = 5.0) -> Dict[str, Any]:
    """Send a GET request and return the parsed response."""
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_demo(api_url: str = DEFAULT_API_URL) -> None:
    report = load_evaluation_summary()
    if report:
        print("Saved evaluation report:", report)

    try:
        root_info = get_json(f"{api_url}/")
        print("API root status:", root_info)

        feat_info = get_json(f"{api_url}/features")
        model_names = feat_info.get("names", [])

        sample_features: Dict[str, Optional[float]] = {}
        if "TransactionAmt" in model_names:
            sample_features["TransactionAmt"] = 150.0
        if "card1" in model_names:
            sample_features["card1"] = 10000.0
        if not sample_features and model_names:
            sample_features[model_names[0]] = 1.0

        sample_payload = {
            "features": sample_features,
            "allow_missing": True,
        }
        prediction = post_json(f"{api_url}/predict", sample_payload)
        print("Prediction response:", prediction)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(f"HTTP {exc.code} from API: {body}")
    except urllib.error.URLError as exc:
        print(f"Could not reach API at {api_url}: {exc.reason}")


if __name__ == "__main__":
    run_demo()