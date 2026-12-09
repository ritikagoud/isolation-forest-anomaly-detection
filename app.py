"""Flask service: CSV upload, example datasets, and Isolation Forest detection."""
from __future__ import annotations

import io
import threading
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

import anomaly

ROOT = Path(__file__).parent
EXAMPLES_DIR = ROOT / "examples"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_ROWS = 50_000
MAX_CACHED_DATASETS = 20

EXAMPLES = {
    "clusters_2d": ("Two clusters + outliers", "Two Gaussian blobs with 30 scattered outliers. The easiest case to see."),
    "card_transactions": ("Card transactions", "2,000 payments, 2% fraud: large amounts, odd hours, far from home."),
    "sensor_readings": ("Factory sensors", "1,500 units with correlated readings; 3% drift out of spec."),
}


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message, self.status = message, status


class DatasetStore:
    """Small thread-safe LRU cache so sliders can re-run detection without re-uploading."""

    def __init__(self, capacity: int):
        self._items: OrderedDict[str, pd.DataFrame] = OrderedDict()
        self._capacity, self._lock = capacity, threading.Lock()

    def add(self, frame: pd.DataFrame) -> str:
        dataset_id = uuid.uuid4().hex
        with self._lock:
            self._items[dataset_id] = frame
            while len(self._items) > self._capacity:
                self._items.popitem(last=False)
        return dataset_id

    def get(self, dataset_id: str) -> pd.DataFrame:
        with self._lock:
            if dataset_id not in self._items:
                raise ApiError("Dataset not found (it may have expired). Upload the file again.", 404)
            self._items.move_to_end(dataset_id)
            return self._items[dataset_id]


def create_app() -> Flask:
    app = Flask(__name__, static_folder="static", static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    store = DatasetStore(MAX_CACHED_DATASETS)

    def register_dataset(raw: pd.DataFrame, name: str) -> dict:
        if len(raw) < anomaly.MIN_ROWS:
            raise ApiError(f"Need at least {anomaly.MIN_ROWS} rows; found {len(raw)}.")
        if len(raw) > MAX_ROWS:
            raise ApiError(f"Too many rows ({len(raw):,}). The limit is {MAX_ROWS:,}.")
        numeric, ignored = anomaly.parse_numeric_frame(raw)
        if numeric.empty:
            raise ApiError("No numeric columns found. Isolation Forest needs at least one.")
        numeric = numeric.reset_index(drop=True)
        records = numeric.round(6).astype(object).where(numeric.notna(), None)
        return {
            "dataset_id": store.add(numeric), "name": name, "rows": len(numeric),
            "columns": list(numeric.columns), "ignored_columns": ignored,
            "data": {col: records[col].tolist() for col in numeric.columns},
        }

    @app.errorhandler(ApiError)
    def handle_api_error(err: ApiError):
        return jsonify(error=err.message), err.status

    @app.errorhandler(413)
    def handle_too_large(_):
        return jsonify(error=f"File too large. The limit is {MAX_UPLOAD_BYTES // 1024 // 1024} MB."), 413

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    @app.get("/healthz")
    def healthz():
        return jsonify(status="ok")

    @app.get("/api/examples")
    def list_examples():
        return jsonify([{"id": key, "name": name, "description": desc} for key, (name, desc) in EXAMPLES.items()])

    @app.post("/api/examples/<example_id>")
    def load_example(example_id: str):
        if example_id not in EXAMPLES:
            raise ApiError("Unknown example dataset.", 404)
        return jsonify(register_dataset(pd.read_csv(EXAMPLES_DIR / f"{example_id}.csv"), EXAMPLES[example_id][0]))

    @app.post("/api/upload")
    def upload():
        file = request.files.get("file")
        if file is None or not file.filename:
            raise ApiError("Choose a CSV file to upload.")
        try:
            raw = pd.read_csv(io.BytesIO(file.read()), skipinitialspace=True)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
            raise ApiError(f"Could not read the file as CSV: {exc}") from exc
        return jsonify(register_dataset(raw, file.filename))

    @app.post("/api/detect")
    def run_detection():
        body = request.get_json(silent=True) or {}
        frame = store.get(str(body.get("dataset_id", "")))

        features = body.get("features") or []
        unknown = [f for f in features if f not in frame.columns]
        if not features or unknown:
            raise ApiError("Select at least one valid feature column." if not features
                           else f"Unknown feature column(s): {', '.join(map(str, unknown))}")

        contamination = body.get("contamination", "auto")
        if contamination != "auto":
            if isinstance(contamination, bool) or not isinstance(contamination, (int, float)) or not 0 < contamination <= 0.5:
                raise ApiError("Contamination must be 'auto' or a number in (0, 0.5].")
        n_estimators = body.get("n_estimators", 100)
        if isinstance(n_estimators, bool) or not isinstance(n_estimators, int) or not 1 <= n_estimators <= 1000:
            raise ApiError("n_estimators must be an integer between 1 and 1000.")

        X_frame = frame[features]
        valid = X_frame.notna().all(axis=1).to_numpy()
        if valid.sum() < anomaly.MIN_ROWS:
            raise ApiError("Too few complete rows for the selected features (missing values are skipped).")

        result = anomaly.detect(X_frame.to_numpy()[valid], contamination, n_estimators)

        scores = np.full(len(frame), np.nan)
        flags = np.full(len(frame), np.nan)
        scores[valid], flags[valid] = result.scores, result.is_anomaly
        response = {
            "scores": [None if np.isnan(s) else round(float(s), 4) for s in scores],
            "labels": [None if np.isnan(f) else int(f) for f in flags],
            "threshold": round(result.threshold, 4),
            "n_scored": int(valid.sum()), "n_skipped": int((~valid).sum()),
            "n_anomalies": int(result.is_anomaly.sum()),
        }

        label_column = body.get("label_column")
        if label_column:
            if label_column not in frame.columns or label_column in features:
                raise ApiError("The label column must be an existing column that is not a feature.")
            truth = frame[label_column].to_numpy()[valid]
            if np.isnan(truth).any():
                raise ApiError("The label column has missing values in the scored rows.")
            response["metrics"] = anomaly.evaluate_against_truth(truth, result.is_anomaly)
        return jsonify(response)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True, port=5000)
