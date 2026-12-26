"""Train Isolation Forest models for unsupervised UAV anomaly detection.

The models are trained only on training flights. Validation and test flights
are used for prediction, not training. No anomaly labels are created.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_READY = PROJECT_ROOT / "data" / "processed" / "model_ready"
DEFAULT_PREDICTION_ROOT = PROJECT_ROOT / "data" / "processed" / "predictions"
DEFAULT_MODEL_ROOT = PROJECT_ROOT / "models" / "isolation_forest"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "isolation_forest"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Isolation Forest on training flights."
    )
    parser.add_argument(
        "--model-ready",
        type=Path,
        default=DEFAULT_MODEL_READY,
        help="Directory containing model-ready train/validation/test files.",
    )
    parser.add_argument(
        "--prediction-root",
        type=Path,
        default=DEFAULT_PREDICTION_ROOT,
        help="Directory for prediction outputs.",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=DEFAULT_MODEL_ROOT,
        help="Directory for trained model files.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Directory for Isolation Forest reports.",
    )
    parser.add_argument(
        "--contaminations",
        nargs="+",
        type=float,
        default=[0.01, 0.03, 0.05, 0.10],
        help="Contamination settings to compare.",
    )
    parser.add_argument(
        "--selected-contamination",
        type=float,
        default=0.05,
        help="Contamination used for the primary model and predictions.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed.",
    )
    return parser.parse_args()


def read_model_ready(model_ready: Path) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    list[str],
]:
    train = pd.read_parquet(model_ready / "train.parquet")
    validation = pd.read_parquet(model_ready / "validation.parquet")
    test = pd.read_parquet(model_ready / "test.parquet")
    flight_split = pd.read_csv(
        model_ready / "flight_split.csv", dtype={"lap_id": str}
    )
    feature_columns = json.loads(
        (model_ready / "feature_columns.json").read_text(encoding="utf-8")
    )
    return train, validation, test, flight_split, feature_columns


def train_model(
    train_values: np.ndarray,
    contamination: float,
    random_state: int,
) -> IsolationForest:
    model = IsolationForest(
        n_estimators=150,
        max_samples=256,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(train_values)
    return model


def predictions_for_model(
    model: IsolationForest,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    anomaly_score = -model.decision_function(values)
    prediction = model.predict(values)
    anomaly_flag = (prediction == -1).astype(int)
    return anomaly_score, anomaly_flag, prediction


def experiment_summary(
    contamination: float,
    anomaly_score: np.ndarray,
    anomaly_flag: np.ndarray,
) -> dict[str, Any]:
    return {
        "contamination": contamination,
        "anomaly_count": int(anomaly_flag.sum()),
        "anomaly_percentage": float(anomaly_flag.mean() * 100),
        "mean_anomaly_score": float(anomaly_score.mean()),
        "median_anomaly_score": float(np.median(anomaly_score)),
        "minimum_anomaly_score": float(anomaly_score.min()),
        "maximum_anomaly_score": float(anomaly_score.max()),
        "p95_anomaly_score": float(np.percentile(anomaly_score, 95)),
        "p99_anomaly_score": float(np.percentile(anomaly_score, 99)),
    }


def flight_summary(
    predictions: pd.DataFrame,
    selected_contamination: float,
) -> pd.DataFrame:
    rows = []
    for lap_id, group in predictions.groupby("lap_id", sort=True):
        rows.append(
            {
                "lap_id": lap_id,
                "split": group["split"].iloc[0],
                "rows": len(group),
                "anomaly_count": int(group["anomaly_flag"].sum()),
                "anomaly_percentage": float(
                    group["anomaly_flag"].mean() * 100
                ),
                "mean_anomaly_score": float(group["anomaly_score"].mean()),
                "median_anomaly_score": float(
                    group["anomaly_score"].median()
                ),
                "maximum_anomaly_score": float(
                    group["anomaly_score"].max()
                ),
                "contamination": selected_contamination,
            }
        )
    return pd.DataFrame(rows)


def markdown_report(
    model_ready: Path,
    prediction_root: Path,
    model_root: Path,
    report_dir: Path,
    experiment: pd.DataFrame,
    flight_summary_df: pd.DataFrame,
    selected_contamination: float,
) -> str:
    selected = experiment[
        experiment["contamination"] == selected_contamination
    ].iloc[0]
    anomaly_rows = int(flight_summary_df["anomaly_count"].sum())
    total_rows = int(flight_summary_df["rows"].sum())
    highest_flights = flight_summary_df.sort_values(
        "anomaly_percentage", ascending=False
    ).head(10)

    lines = [
        "# Isolation Forest Report",
        "",
        "## Scope",
        "",
        f"- Model-ready data: `{model_ready}`",
        f"- Prediction output: `{prediction_root}`",
        f"- Model output: `{model_root}`",
        f"- Report directory: `{report_dir}`",
        "- The model is unsupervised.",
        "- Training used training flights only.",
        "- No verified anomaly labels are available.",
        "- Anomalies are potential unusual observations, not confirmed faults.",
        "",
        "## Model configuration",
        "",
        "- Algorithm: Isolation Forest",
        "- Trees: 150",
        "- Maximum samples per tree: 256",
        "- Random state: 42",
        "- Primary contamination: "
        f"{selected_contamination:.2f}",
        "",
        "## Contamination experiment",
        "",
        "| Contamination | Anomalies | Percentage | Median score |",
        "|---|---:|---:|---:|",
    ]
    for row in experiment.itertuples(index=False):
        lines.append(
            f"| {row.contamination:.2f} | {row.anomaly_count} | "
            f"{row.anomaly_percentage:.3f}% | "
            f"{row.median_anomaly_score:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Primary model results",
            "",
            f"- Total observations: {total_rows}",
            f"- Potential anomalies: {anomaly_rows}",
            f"- Potential anomaly percentage: "
            f"{anomaly_rows / total_rows * 100:.3f}%",
            f"- Mean anomaly score: {selected['mean_anomaly_score']:.6f}",
            f"- Median anomaly score: "
            f"{selected['median_anomaly_score']:.6f}",
            f"- 95th percentile score: "
            f"{selected['p95_anomaly_score']:.6f}",
            f"- 99th percentile score: "
            f"{selected['p99_anomaly_score']:.6f}",
            "",
            "Higher anomaly scores indicate observations farther from the "
            "training distribution.",
            "",
            "## Highest flight-wise anomaly percentages",
            "",
        ]
    )

    for row in highest_flights.itertuples(index=False):
        lines.append(
            f"- Lap{row.lap_id}: {row.anomaly_percentage:.3f}% "
            f"({row.anomaly_count}/{row.rows})"
        )

    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            "- Isolation Forest identifies unusual patterns relative to the "
            "training flights.",
            "- No verified fault labels are available.",
            "- A high anomaly score does not independently confirm a hardware "
            "failure.",
            "- Contamination changes the decision threshold but not the "
            "underlying anomaly score.",
            "",
            "## Generated files",
            "",
            "- `isolation_forest_model.joblib`: primary trained model.",
            "- `isolation_forest_predictions.parquet`: per-observation scores.",
            "- `isolation_forest_experiment.csv`: contamination comparison.",
            "- `flight_anomaly_summary.csv`: per-Lap anomaly distribution.",
            "- `isolation_forest_report.md`: this report.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    model_ready = args.model_ready.resolve()
    prediction_root = args.prediction_root.resolve()
    model_root = args.model_root.resolve()
    report_dir = args.report_dir.resolve()

    prediction_root.mkdir(parents=True, exist_ok=True)
    model_root.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    train, validation, test, flight_split, feature_columns = read_model_ready(
        model_ready
    )
    all_data = pd.concat(
        [train, validation, test],
        ignore_index=True,
    )
    split_map = flight_split.set_index("lap_id")["split"].to_dict()
    all_data["split"] = all_data["lap_id"].map(split_map)

    train_values = train[feature_columns].to_numpy()
    all_values = all_data[feature_columns].to_numpy()

    experiment_rows: list[dict[str, Any]] = []
    models: dict[float, IsolationForest] = {}
    selected_predictions: pd.DataFrame | None = None

    for contamination in sorted(set(args.contaminations)):
        model = train_model(
            train_values,
            contamination,
            args.random_state,
        )
        models[contamination] = model
        anomaly_score, anomaly_flag, _ = predictions_for_model(
            model, all_values
        )
        experiment_rows.append(
            experiment_summary(contamination, anomaly_score, anomaly_flag)
        )
        if contamination == args.selected_contamination:
            selected_predictions = pd.DataFrame(
                {
                    "lap_id": all_data["lap_id"].astype(str),
                    "timestamp_us": all_data["timestamp_us"],
                    "split": all_data["split"],
                    "anomaly_score": anomaly_score,
                    "anomaly_flag": anomaly_flag,
                    "contamination": contamination,
                }
            )

    if selected_predictions is None:
        raise ValueError(
            "Selected contamination is not included in --contaminations."
        )
    if args.selected_contamination not in models:
        raise ValueError("Selected model was not trained.")

    joblib.dump(
        models[args.selected_contamination],
        model_root / "isolation_forest_model.joblib",
    )
    selected_predictions.to_parquet(
        prediction_root / "isolation_forest_predictions.parquet",
        index=False,
        engine="pyarrow",
    )

    experiment_df = pd.DataFrame(experiment_rows)
    experiment_df.to_csv(
        report_dir / "isolation_forest_experiment.csv", index=False
    )
    flight_df = flight_summary(
        selected_predictions,
        args.selected_contamination,
    )
    flight_df.to_csv(
        report_dir / "flight_anomaly_summary.csv", index=False
    )

    report = markdown_report(
        model_ready,
        prediction_root,
        model_root,
        report_dir,
        experiment_df,
        flight_df,
        args.selected_contamination,
    )
    (report_dir / "isolation_forest_report.md").write_text(
        report, encoding="utf-8"
    )

    print(
        f"Isolation Forest complete: "
        f"{len(selected_predictions)} observations predicted."
    )
    print(f"Model saved to: {model_root}")


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        UnicodeError,
        ValueError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
    ) as error:
        print(f"Isolation Forest training failed: {error}", file=sys.stderr)
        raise SystemExit(1)
