"""API and algorithm tests (run with pytest)."""
import io

import numpy as np
import pytest

import anomaly
from app import create_app


@pytest.fixture()
def client():
    return create_app().test_client()


def load_example(client, name="clusters_2d"):
    response = client.post(f"/api/examples/{name}")
    assert response.status_code == 200
    return response.get_json()


def test_example_datasets_load_with_numeric_columns(client):
    dataset = load_example(client, "card_transactions")
    assert "transaction_id" in dataset["ignored_columns"]
    assert "amount_usd" in dataset["columns"]


def test_detection_flags_requested_share_and_scores_are_bounded(client):
    dataset = load_example(client)
    body = {"dataset_id": dataset["dataset_id"], "features": ["x", "y"], "contamination": 0.05, "n_estimators": 100}
    result = client.post("/api/detect", json=body).get_json()
    assert abs(result["n_anomalies"] / result["n_scored"] - 0.05) < 0.01
    assert all(0 < s <= 1 for s in result["scores"])
    flagged = [s for s, l in zip(result["scores"], result["labels"]) if l == 1]
    normal = [s for s, l in zip(result["scores"], result["labels"]) if l == 0]
    assert min(flagged) >= max(normal)


def test_planted_outliers_are_found_with_ground_truth(client):
    dataset = load_example(client)
    body = {"dataset_id": dataset["dataset_id"], "features": ["x", "y"], "contamination": 0.032,
            "n_estimators": 200, "label_column": "is_outlier"}
    metrics = client.post("/api/detect", json=body).get_json()["metrics"]
    assert metrics["recall"] > 0.6 and metrics["precision"] > 0.6


def test_more_contamination_flags_more_points(client):
    dataset = load_example(client)
    counts = [client.post("/api/detect", json={"dataset_id": dataset["dataset_id"], "features": ["x", "y"],
                                               "contamination": c, "n_estimators": 50}).get_json()["n_anomalies"]
              for c in (0.01, 0.05, 0.2)]
    assert counts == sorted(counts) and counts[0] < counts[-1]


def test_csv_upload_skips_rows_with_missing_values(client):
    rows = ["a,b,name"] + [f"{i % 7},{(i * 3) % 11},row{i}" for i in range(60)] + ["1,,bad", ",2,bad"]
    response = client.post("/api/upload", data={"file": (io.BytesIO("\n".join(rows).encode()), "t.csv")},
                           content_type="multipart/form-data")
    dataset = response.get_json()
    assert dataset["columns"] == ["a", "b"] and dataset["ignored_columns"] == ["name"]
    result = client.post("/api/detect", json={"dataset_id": dataset["dataset_id"], "features": ["a", "b"],
                                              "contamination": 0.1, "n_estimators": 20}).get_json()
    assert result["n_skipped"] == 2 and result["scores"][-1] is None


@pytest.mark.parametrize("override, fragment", [
    ({"contamination": 0.9}, "Contamination"),
    ({"contamination": True}, "Contamination"),
    ({"n_estimators": 0}, "n_estimators"),
    ({"features": []}, "feature"),
    ({"features": ["nope"]}, "Unknown"),
    ({"label_column": "x"}, "label column"),
])
def test_invalid_parameters_return_400(client, override, fragment):
    dataset = load_example(client)
    body = {"dataset_id": dataset["dataset_id"], "features": ["x", "y"], "contamination": 0.05, "n_estimators": 50}
    response = client.post("/api/detect", json={**body, **override})
    assert response.status_code == 400 and fragment in response.get_json()["error"]


def test_unknown_dataset_returns_404(client):
    response = client.post("/api/detect", json={"dataset_id": "missing", "features": ["x"]})
    assert response.status_code == 404


def test_upload_rejects_non_numeric_and_missing_files(client):
    assert client.post("/api/upload").status_code == 400
    text_only = io.BytesIO(("name\n" + "\n".join(f"n{i}" for i in range(20))).encode())
    response = client.post("/api/upload", data={"file": (text_only, "t.csv")}, content_type="multipart/form-data")
    assert response.status_code == 400 and "numeric" in response.get_json()["error"]


def test_anomaly_scores_rank_obvious_outlier_highest():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (300, 2)), [[15, 15]]])
    assert anomaly.detect(X, 0.01, 100).scores.argmax() == 300
