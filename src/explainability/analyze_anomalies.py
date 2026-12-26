"""Explain Isolation Forest flags with descriptive feature and sensor analysis.

This script does not claim causation. It summarizes feature differences
between flagged and unflagged observations.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_READY = PROJECT_ROOT / "data" / "processed" / "model_ready"
DEFAULT_PREDICTION_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "predictions"
    / "isolation_forest_predictions.parquet"
)
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "explainability"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Explain Isolation Forest anomaly flags."
    )
    parser.add_argument(
        "--model-ready",
        type=Path,
        default=DEFAULT_MODEL_READY,
        help="Directory containing model-ready datasets.",
    )
    parser.add_argument(
        "--prediction-file",
        type=Path,
        default=DEFAULT_PREDICTION_FILE,
        help="Isolation Forest prediction file.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Directory for explainability reports.",
    )
    return parser.parse_args()


def sensor_family(feature: str) -> str:
    if feature.startswith("vbat"):
        return "battery"
    if feature.startswith("amperage"):
        return "current"
    if feature.startswith("BaroAlt"):
        return "barometric_altitude"
    if feature.startswith("rssi"):
        return "signal"
    if feature.startswith("gyroADC"):
        return "gyroscope"
    if feature.startswith("accSmooth"):
        return "accelerometer"
    if feature.startswith("attitude"):
        return "attitude"
    if feature.startswith("motor"):
        return "motor"
    if feature.startswith("GPS_"):
        return "gps"
    if feature.startswith("nav"):
        return "navigation"
    return "other"


def load_data(
    model_ready: Path,
    prediction_file: Path,
) -> tuple[pd.DataFrame, list[str]]:
    frames = [
        pd.read_parquet(model_ready / f"{split}.parquet")
        for split in ("train", "validation", "test")
    ]
    features = pd.concat(frames, ignore_index=True)
    predictions = pd.read_parquet(prediction_file)
    feature_columns = json.loads(
        (model_ready / "feature_columns.json").read_text(encoding="utf-8")
    )
    if len(features) != len(predictions):
        raise ValueError(
            "Feature and prediction row counts do not match."
        )
    features["anomaly_flag"] = predictions["anomaly_flag"].astype(int)
    features["lap_id"] = predictions["lap_id"].astype(str)
    features["timestamp_us"] = predictions["timestamp_us"]
    return features, feature_columns


def feature_importance(
    features: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    rows = []
    flagged = features[features["anomaly_flag"] == 1]
    unflagged = features[features["anomaly_flag"] == 0]

    for feature in feature_columns:
        flagged_values = flagged[feature].dropna()
        unflagged_values = unflagged[feature].dropna()
        if flagged_values.empty or unflagged_values.empty:
            continue
        flagged_mean = float(flagged_values.mean())
        unflagged_mean = float(unflagged_values.mean())
        pooled_std = float(
            np.sqrt(
                (
                    (len(flagged_values) - 1) * flagged_values.var(ddof=1)
                    + (len(unflagged_values) - 1)
                    * unflagged_values.var(ddof=1)
                )
                / (len(flagged_values) + len(unflagged_values) - 2)
            )
        )
        standardized_difference = (
            (flagged_mean - unflagged_mean) / pooled_std
            if pooled_std > 0
            else np.nan
        )
        rows.append(
            {
                "feature": feature,
                "sensor_family": sensor_family(feature),
                "flagged_mean": flagged_mean,
                "unflagged_mean": unflagged_mean,
                "mean_difference": flagged_mean - unflagged_mean,
                "standardized_mean_difference": standardized_difference,
                "absolute_standardized_mean_difference": abs(
                    standardized_difference
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(
        "absolute_standardized_mean_difference",
        ascending=False,
    )


def sensor_summary(feature_df: pd.DataFrame) -> pd.DataFrame:
    return (
        feature_df.groupby("sensor_family", as_index=False)
        .agg(
            feature_count=("feature", "count"),
            mean_absolute_effect=(
                "absolute_standardized_mean_difference",
                "mean",
            ),
            max_absolute_effect=(
                "absolute_standardized_mean_difference",
                "max",
            ),
        )
        .sort_values("mean_absolute_effect", ascending=False)
    )


def unusual_period_comparison(
    features: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[pd.DataFrame, str]:
    flight_counts = (
        features.groupby("lap_id")["anomaly_flag"]
        .mean()
        .sort_values(ascending=False)
    )
    lap_id = str(flight_counts.index[0]).zfill(3)
    flight = features[features["lap_id"] == lap_id]
    rows = []
    for feature in feature_columns:
        flagged = flight.loc[
            flight["anomaly_flag"] == 1, feature
        ].dropna()
        unflagged = flight.loc[
            flight["anomaly_flag"] == 0, feature
        ].dropna()
        if flagged.empty or unflagged.empty:
            continue
        rows.append(
            {
                "lap_id": lap_id,
                "feature": feature,
                "flagged_mean": float(flagged.mean()),
                "unflagged_mean": float(unflagged.mean()),
                "mean_difference": float(flagged.mean() - unflagged.mean()),
                "flagged_std": float(flagged.std()),
                "unflagged_std": float(unflagged.std()),
            }
        )
    return pd.DataFrame(rows), lap_id


def markdown_report(
    report_dir: Path,
    feature_df: pd.DataFrame,
    sensor_df: pd.DataFrame,
    period_df: pd.DataFrame,
    lap_id: str,
) -> str:
    top_features = feature_df.head(15)
    top_sensors = sensor_df.head(10)
    period_top = period_df.assign(
        absolute_difference=period_df["mean_difference"].abs()
    ).sort_values("absolute_difference", ascending=False).head(10)

    lines = [
        "# Explainability Report",
        "",
        "## Scope",
        "",
        f"- Report directory: `{report_dir}`",
        "- Explainability is descriptive.",
        "- It does not establish causation or confirm hardware faults.",
        "",
        "## Feature effects",
        "",
        "The feature effect is the standardized difference between flagged "
        "and unflagged observations.",
        "",
    ]
    for row in top_features.itertuples(index=False):
        lines.append(
            f"- `{row.feature}` ({row.sensor_family}): "
            f"{row.standardized_mean_difference:.3f}."
        )

    lines.extend(
        [
            "",
            "## Sensor-level summary",
            "",
        ]
    )
    for row in top_sensors.itertuples(index=False):
        lines.append(
            f"- {row.sensor_family}: mean absolute effect "
            f"{row.mean_absolute_effect:.3f}, max "
            f"{row.max_absolute_effect:.3f}."
        )

    lines.extend(
        [
            "",
            f"## Lap{lap_id} unusual-versus-typical periods",
            "",
            "This comparison uses the flight with the highest Isolation Forest "
            "anomaly percentage.",
            "",
        ]
    )
    for row in period_top.itertuples(index=False):
        lines.append(
            f"- `{row.feature}`: flagged mean "
            f"{row.flagged_mean:.3f}, unflagged mean "
            f"{row.unflagged_mean:.3f}, difference "
            f"{row.mean_difference:.3f}."
        )

    lines.extend(
        [
            "",
            "## SHAP status",
            "",
            "SHAP was not used for the primary report because a generic "
            "KernelExplainer would require expensive per-observation model "
            "evaluations on 108 features, while the available feature-effect "
            "analysis already provides a direct descriptive explanation.",
            "",
            "## Interpretation limits",
            "",
            "- Feature importance is a descriptive difference, not a causal "
            "effect.",
            "- A feature with a large difference can be correlated with other "
            "features.",
            "- The model may flag unusual but non-faulty behavior.",
            "- Sensor-level effects should not be interpreted as component "
            "failure evidence.",
            "",
            "## Generated files",
            "",
            "- `feature_importance.csv`",
            "- `sensor_analysis.csv`",
            "- `typical_vs_unusual.csv`",
            "- `explainability_report.md`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    model_ready = args.model_ready.resolve()
    prediction_file = args.prediction_file.resolve()
    report_dir = args.report_dir.resolve()
    report_dir.mkdir(parents=True, exist_ok=True)

    features, feature_columns = load_data(model_ready, prediction_file)
    feature_df = feature_importance(features, feature_columns)
    sensor_df = sensor_summary(feature_df)
    period_df, lap_id = unusual_period_comparison(
        features, feature_columns
    )

    feature_df.to_csv(
        report_dir / "feature_importance.csv", index=False
    )
    sensor_df.to_csv(report_dir / "sensor_analysis.csv", index=False)
    period_df.to_csv(
        report_dir / "typical_vs_unusual.csv", index=False
    )
    report = markdown_report(
        report_dir,
        feature_df,
        sensor_df,
        period_df,
        lap_id,
    )
    (report_dir / "explainability_report.md").write_text(
        report, encoding="utf-8"
    )

    print(
        f"Explainability complete for Lap{lap_id}, "
        f"{len(feature_df)} features."
    )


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
        print(f"Explainability analysis failed: {error}", file=sys.stderr)
        raise SystemExit(1)
