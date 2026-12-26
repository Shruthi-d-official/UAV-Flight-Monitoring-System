"""Focused tests for generated UAV project outputs."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_preprocessing_outputs() -> None:
    inventory = pd.read_csv(
        PROJECT_ROOT
        / "reports"
        / "preprocessing_summary"
        / "preprocessing_inventory.csv",
        dtype={"lap_id": str},
    )
    assert inventory.shape[0] == 111
    assert inventory["telemetry_status"].eq("processed").sum() == 111
    assert inventory["gps_status"].eq("processed").sum() == 102
    assert inventory["alignment_status"].eq("processed").sum() == 102
    assert inventory["gps_status"].eq("telemetry_only").sum() == 8
    assert inventory["gps_status"].eq("gps_insufficient").sum() == 1


def test_feature_and_model_ready_outputs() -> None:
    feature_root = PROJECT_ROOT / "data" / "processed" / "features"
    aligned_features = list((feature_root / "aligned").glob("*.parquet"))
    telemetry_features = list(
        (feature_root / "telemetry").glob("*.parquet")
    )
    assert len(aligned_features) == 102
    assert len(telemetry_features) == 9

    model_ready = PROJECT_ROOT / "data" / "processed" / "model_ready"
    split = pd.read_csv(
        model_ready / "flight_split.csv", dtype={"lap_id": str}
    )
    assert split["split"].value_counts().to_dict() == {
        "train": 77,
        "validation": 17,
        "test": 17,
    }
    split_sets = {
        name: set(split.loc[split["split"] == name, "lap_id"])
        for name in ("train", "validation", "test")
    }
    assert split_sets["train"].isdisjoint(split_sets["validation"])
    assert split_sets["train"].isdisjoint(split_sets["test"])
    assert split_sets["validation"].isdisjoint(split_sets["test"])

    feature_columns = json.loads(
        (model_ready / "feature_columns.json").read_text(encoding="utf-8")
    )
    assert len(feature_columns) == 108


def test_prediction_outputs() -> None:
    prediction_root = (
        PROJECT_ROOT / "data" / "processed" / "predictions"
    )
    isolation = pd.read_parquet(
        prediction_root / "isolation_forest_predictions.parquet"
    )
    lstm = pd.read_parquet(
        prediction_root / "lstm_autoencoder_predictions.parquet"
    )
    assert len(isolation) == 430965
    assert len(lstm) == 429550
    assert isolation["anomaly_flag"].isin([0, 1]).all()
    assert lstm["anomaly_flag"].isin([0, 1]).all()


def test_report_files_exist() -> None:
    expected = [
        PROJECT_ROOT / "reports" / "eda" / "eda_report.md",
        PROJECT_ROOT
        / "reports"
        / "feature_engineering"
        / "feature_report.md",
        PROJECT_ROOT
        / "reports"
        / "model_preparation"
        / "model_data_report.md",
        PROJECT_ROOT
        / "reports"
        / "isolation_forest"
        / "isolation_forest_report.md",
        PROJECT_ROOT
        / "reports"
        / "model_evaluation"
        / "evaluation_report.md",
        PROJECT_ROOT
        / "reports"
        / "lstm_autoencoder"
        / "lstm_autoencoder_report.md",
        PROJECT_ROOT
        / "reports"
        / "model_comparison"
        / "model_comparison_report.md",
        PROJECT_ROOT
        / "reports"
        / "explainability"
        / "explainability_report.md",
    ]
    assert all(path.exists() for path in expected)


def test_dashboard_import() -> None:
    module = importlib.import_module("dashboard.app")
    assert callable(module.main)


def test_dashboard_raw_upload_inference() -> None:
    module = importlib.import_module("dashboard.app")
    model_objects = module.load_model_objects()
    raw = pd.read_csv(
        PROJECT_ROOT
        / "data"
        / "processed"
        / "telemetry"
        / "Lap001.csv",
        nrows=100,
    )
    predictions, scaled = module.run_inference(
        raw,
        "Raw telemetry/aligned",
        model_objects,
    )
    assert predictions.shape == (100, 4)
    assert scaled.shape == (100, 108)
    assert predictions["timestamp_us"].notna().all()
    assert predictions["anomaly_flag"].isin([0, 1]).all()
