"""Prepare model-ready UAV data with flight-wise splitting.

The script selects numerical features, fits imputation and scaling on training
flights only, and writes separate train, validation, and test Parquet files.
No machine-learning model is trained.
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
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FEATURE_ROOT = PROJECT_ROOT / "data" / "processed" / "features"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed" / "model_ready"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "model_preparation"

BASE_PARAMETERS = [
    "vbat (V)",
    "amperage (A)",
    "BaroAlt (cm)",
    "rssi",
    "gyroADC[0]",
    "accSmooth[0]",
    "attitude[0]",
    "motor[0]",
    "GPS_speed (m/s)",
    "GPS_altitude",
    "navVel[0]",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare flight-wise model-ready UAV data."
    )
    parser.add_argument(
        "--feature-root",
        type=Path,
        default=DEFAULT_FEATURE_ROOT,
        help="Feature root containing aligned and telemetry directories.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Output directory for model-ready Parquet files.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Directory for model-preparation reports.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for deterministic flight-wise splitting.",
    )
    return parser.parse_args()


def feature_columns(frame: pd.DataFrame) -> list[str]:
    columns: list[str] = []
    for parameter in BASE_PARAMETERS:
        if parameter not in frame.columns:
            continue
        columns.append(parameter)
        for suffix in (
            "__rate_of_change",
            "__rolling_mean_5",
            "__rolling_std_5",
            "__rolling_min_5",
            "__rolling_max_5",
            "__rolling_var_5",
            "__rolling_mean_20",
            "__rolling_std_20",
            "__rolling_min_20",
            "__rolling_max_20",
            "__rolling_var_20",
        ):
            column = f"{parameter}{suffix}"
            if column in frame.columns:
                columns.append(column)
    return columns


def discover_feature_files(feature_root: Path) -> list[Path]:
    paths: list[Path] = []
    for kind in ("aligned", "telemetry"):
        directory = feature_root / kind
        if not directory.exists():
            raise FileNotFoundError(f"Feature directory not found: {directory}")
        paths.extend(sorted(directory.glob("*.parquet")))
    return paths


def lap_id_from_path(path: Path) -> str:
    name = path.name.replace("Lap", "").replace("_features", "")
    name = name.replace(".parquet", "")
    if not name.isdigit():
        raise ValueError(f"Cannot parse Lap ID from feature file: {path.name}")
    return name.zfill(3)


def timestamp_column(frame: pd.DataFrame) -> pd.Series:
    if "gps_time_us" in frame.columns:
        return pd.to_numeric(frame["gps_time_us"], errors="coerce")
    if "time (us)" in frame.columns:
        return pd.to_numeric(frame["time (us)"], errors="coerce")
    raise ValueError("No source timestamp column is available.")


def load_flights(
    feature_files: list[Path],
) -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    frames: list[pd.DataFrame] = []
    selected_columns: list[str] | None = None
    source_files: dict[str, str] = {}

    for path in feature_files:
        lap_id = lap_id_from_path(path)
        frame = pd.read_parquet(path)
        columns = feature_columns(frame)
        if selected_columns is None:
            selected_columns = columns
        else:
            selected_columns = [
                column for column in selected_columns if column in columns
            ]

        frame = frame.copy()
        frame["lap_id"] = lap_id
        frame["timestamp_us"] = timestamp_column(frame)
        frame = frame[["lap_id", "timestamp_us"] + selected_columns]
        frames.append(frame)
        source_files[lap_id] = path.name

    if not frames:
        raise ValueError("No feature files were found.")
    if selected_columns is None:
        raise ValueError("No selected feature columns were found.")
    return pd.concat(frames, ignore_index=True), selected_columns, source_files


def split_flights(
    lap_ids: list[str],
    random_state: int,
) -> tuple[list[str], list[str], list[str]]:
    train_laps, remaining = train_test_split(
        lap_ids,
        test_size=0.30,
        random_state=random_state,
        shuffle=True,
    )
    validation_laps, test_laps = train_test_split(
        remaining,
        test_size=0.50,
        random_state=random_state,
        shuffle=True,
    )
    return (
        sorted(train_laps),
        sorted(validation_laps),
        sorted(test_laps),
    )


def prepare_split(
    frame: pd.DataFrame,
    lap_ids: list[str],
    feature_columns_list: list[str],
    imputer: SimpleImputer,
    scaler: StandardScaler,
) -> pd.DataFrame:
    subset = frame[frame["lap_id"].isin(lap_ids)].copy()
    values = subset[feature_columns_list].replace(
        [np.inf, -np.inf], np.nan
    )
    transformed = scaler.transform(imputer.transform(values))
    transformed_frame = pd.DataFrame(
        transformed,
        columns=feature_columns_list,
        index=subset.index,
    )
    return pd.concat(
        [subset[["lap_id", "timestamp_us"]], transformed_frame],
        axis=1,
    )


def markdown_report(
    feature_root: Path,
    output_root: Path,
    report_dir: Path,
    flight_split: pd.DataFrame,
    feature_columns_list: list[str],
    train_rows: int,
    validation_rows: int,
    test_rows: int,
) -> str:
    split_counts = flight_split["split"].value_counts()
    return "\n".join(
        [
            "# Model Data Preparation Report",
            "",
            "## Scope",
            "",
            f"- Feature root: `{feature_root}`",
            f"- Model-ready root: `{output_root}`",
            f"- Report directory: `{report_dir}`",
            "- No machine-learning model was trained.",
            "- No anomaly labels were created.",
            "- No interpolation was performed.",
            "",
            "## Flight-wise split",
            "",
            f"- Training flights: {int(split_counts.get('train', 0))}",
            f"- Validation flights: "
            f"{int(split_counts.get('validation', 0))}",
            f"- Test flights: {int(split_counts.get('test', 0))}",
            "",
            "The split is performed on unique Lap IDs before row-level data is "
            "selected. A flight cannot appear in more than one split.",
            "",
            "## Feature selection",
            "",
            f"- Selected feature columns: {len(feature_columns_list)}",
            "",
            "The selected features include the original numerical parameter "
            "values and its 5-row/20-row rolling mean, standard deviation, "
            "minimum, maximum, variance, and rate-of-change features.",
            "",
            "The selected parameters cover battery voltage, current, barometric "
            "altitude, signal strength, gyroscope, accelerometer, attitude, "
            "motor output, GPS speed and altitude, and navigation velocity.",
            "",
            "## Missing and invalid values",
            "",
            "- Infinite values are converted to missing values.",
            "- Median imputation is fitted only on training flights.",
            "- The imputer is applied to validation and test flights.",
            "- The original feature files are not modified.",
            "",
            "Median imputation is used instead of interpolation because the "
            "source values are not guaranteed to be a continuous sequence and "
            "the task requires no fabricated observations.",
            "",
            "## Scaling",
            "",
            "- StandardScaler is fitted only on training flights.",
            "- Validation and test flights use the training-fitted scaler.",
            "- Lap IDs and timestamps are preserved separately.",
            "",
            "## Output rows",
            "",
            f"- Training rows: {train_rows}",
            f"- Validation rows: {validation_rows}",
            f"- Test rows: {test_rows}",
            "",
            "## Generated files",
            "",
            "- `train.parquet`, `validation.parquet`, `test.parquet`",
            "- `imputer.joblib`",
            "- `scaler.joblib`",
            "- `feature_columns.json`",
            "- `flight_split.csv`",
            "- `model_data_report.md`",
            "",
        ]
    )


def main() -> None:
    args = parse_args()
    feature_root = args.feature_root.resolve()
    output_root = args.output_root.resolve()
    report_dir = args.report_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    feature_files = discover_feature_files(feature_root)
    all_data, selected_columns, source_files = load_flights(feature_files)

    lap_ids = sorted(all_data["lap_id"].unique())
    train_laps, validation_laps, test_laps = split_flights(
        lap_ids, args.random_state
    )

    split_rows = [
        {"lap_id": lap_id, "split": "train"}
        for lap_id in train_laps
    ]
    split_rows.extend(
        {"lap_id": lap_id, "split": "validation"}
        for lap_id in validation_laps
    )
    split_rows.extend(
        {"lap_id": lap_id, "split": "test"}
        for lap_id in test_laps
    )
    flight_split = pd.DataFrame(split_rows).sort_values("lap_id")

    train_frame = all_data[all_data["lap_id"].isin(train_laps)].copy()
    train_values = train_frame[selected_columns].replace(
        [np.inf, -np.inf], np.nan
    )
    imputer = SimpleImputer(strategy="median")
    train_imputed = imputer.fit_transform(train_values)
    scaler = StandardScaler()
    scaler.fit(train_imputed)

    train_output = prepare_split(
        all_data,
        train_laps,
        selected_columns,
        imputer,
        scaler,
    )
    validation_output = prepare_split(
        all_data,
        validation_laps,
        selected_columns,
        imputer,
        scaler,
    )
    test_output = prepare_split(
        all_data,
        test_laps,
        selected_columns,
        imputer,
        scaler,
    )

    train_output.to_parquet(
        output_root / "train.parquet", index=False, engine="pyarrow"
    )
    validation_output.to_parquet(
        output_root / "validation.parquet", index=False, engine="pyarrow"
    )
    test_output.to_parquet(
        output_root / "test.parquet", index=False, engine="pyarrow"
    )
    joblib.dump(imputer, output_root / "imputer.joblib")
    joblib.dump(scaler, output_root / "scaler.joblib")
    (output_root / "feature_columns.json").write_text(
        json.dumps(selected_columns, indent=2),
        encoding="utf-8",
    )
    flight_split.to_csv(output_root / "flight_split.csv", index=False)

    report = markdown_report(
        feature_root,
        output_root,
        report_dir,
        flight_split,
        selected_columns,
        len(train_output),
        len(validation_output),
        len(test_output),
    )
    (report_dir / "model_data_report.md").write_text(report, encoding="utf-8")

    print(
        f"Prepared {len(lap_ids)} flights: "
        f"{len(train_laps)} train, {len(validation_laps)} validation, "
        f"{len(test_laps)} test."
    )
    print(f"Model-ready outputs written to: {output_root}")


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
        print(f"Model data preparation failed: {error}", file=sys.stderr)
        raise SystemExit(1)
