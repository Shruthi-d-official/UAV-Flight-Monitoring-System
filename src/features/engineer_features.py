"""Create per-Lap rolling UAV features without crossing flight boundaries.

Aligned recordings provide GPS and telemetry features together. Telemetry-only
recordings are processed separately. No interpolation or missing-value
replacement is performed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"
DEFAULT_FEATURE_ROOT = PROJECT_ROOT / "data" / "processed" / "features"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "feature_engineering"

WINDOW_SIZES = (5, 20)

CORE_PARAMETERS = [
    "vbat (V)",
    "amperage (A)",
    "BaroAlt (cm)",
    "rssi",
    "gyroADC[0]",
    "gyroADC[1]",
    "gyroADC[2]",
    "accSmooth[0]",
    "accSmooth[1]",
    "accSmooth[2]",
    "attitude[0]",
    "attitude[1]",
    "attitude[2]",
    "motor[0]",
]

GPS_PARAMETERS = [
    "GPS_speed (m/s)",
    "GPS_altitude",
    "GPS_velned[0]",
    "GPS_velned[1]",
    "GPS_velned[2]",
    "GPS_hdop",
    "GPS_eph",
    "GPS_epv",
]

NAVIGATION_PARAMETERS = [
    "navVel[0]",
    "navVel[1]",
    "navVel[2]",
    "navAcc[0]",
    "navAcc[1]",
    "navAcc[2]",
]

STATE_COLUMNS = [
    "navState",
    "navFlags",
    "flightModeFlags (flags)",
    "stateFlags (flags)",
    "failsafePhase (flags)",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create per-Lap rolling features from processed UAV data."
    )
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=DEFAULT_PROCESSED_ROOT,
        help="Processed root containing telemetry and aligned directories.",
    )
    parser.add_argument(
        "--feature-root",
        type=Path,
        default=DEFAULT_FEATURE_ROOT,
        help="Directory for generated feature files.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Directory for feature-engineering reports.",
    )
    return parser.parse_args()


def lap_id_from_file(path: Path) -> str:
    name = path.name.replace("Lap", "").replace("_aligned", "")
    name = name.replace("_gps", "").replace(".csv", "")
    if not name.isdigit():
        raise ValueError(f"Cannot parse Lap ID from file: {path.name}")
    return name.zfill(3)


def read_csv_files(directory: Path) -> dict[str, pd.DataFrame]:
    recordings: dict[str, pd.DataFrame] = {}
    if not directory.exists():
        raise FileNotFoundError(f"Required directory not found: {directory}")
    for path in sorted(directory.glob("*.csv")):
        lap_id = lap_id_from_file(path)
        recordings[lap_id] = pd.read_csv(path, low_memory=False)
    return recordings


def feature_columns(
    frame: pd.DataFrame, parameters: list[str]
) -> list[str]:
    available = [column for column in parameters if column in frame.columns]
    return available


def create_rolling_features(
    frame: pd.DataFrame,
    parameters: list[str],
) -> pd.DataFrame:
    output = frame.copy()
    numeric = output[parameters].apply(pd.to_numeric, errors="coerce")
    derived_columns: dict[str, pd.Series] = {}

    for column in parameters:
        series = numeric[column]
        derived_columns[f"{column}__rate_of_change"] = series.diff()
        for window in WINDOW_SIZES:
            rolling = series.rolling(window=window, min_periods=1)
            derived_columns[f"{column}__rolling_mean_{window}"] = rolling.mean()
            derived_columns[f"{column}__rolling_std_{window}"] = rolling.std()
            derived_columns[f"{column}__rolling_min_{window}"] = rolling.min()
            derived_columns[f"{column}__rolling_max_{window}"] = rolling.max()
            derived_columns[f"{column}__rolling_var_{window}"] = rolling.var()

    return pd.concat(
        [output, pd.DataFrame(derived_columns, index=output.index)],
        axis=1,
    )


def selected_output_columns(
    frame: pd.DataFrame,
    parameters: list[str],
    kind: str,
) -> list[str]:
    identifiers = ["lap_id"]
    if kind == "aligned":
        identifiers.extend(
            [
                "gps_time_us",
                "gps_timestamp_seconds",
                "telemetry_time_us",
                "telemetry_timestamp_seconds",
            ]
        )
    else:
        identifiers.extend(["time (us)", "timestamp_seconds"])

    state_columns = [
        column for column in STATE_COLUMNS if column in frame.columns
    ]
    derived_columns = [
        column for column in frame.columns if "__" in column
    ]
    return [
        column
        for column in identifiers
        + parameters
        + state_columns
        + derived_columns
        if column in frame.columns
    ]


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False, engine="pyarrow")


def feature_inventory_row(
    lap_id: str,
    source_kind: str,
    source_file: str,
    source_rows: int,
    output_file: str,
    parameters: list[str],
    feature_columns_count: int,
    status: str,
    error_message: str = "",
) -> dict[str, Any]:
    return {
        "lap_id": lap_id,
        "source_kind": source_kind,
        "source_file": source_file,
        "source_rows": source_rows,
        "feature_output_file": output_file,
        "parameters_used": " | ".join(parameters),
        "feature_columns_count": feature_columns_count,
        "status": status,
        "error_message": error_message,
    }


def markdown_report(
    processed_root: Path,
    feature_root: Path,
    report_dir: Path,
    inventory: pd.DataFrame,
    errors: list[dict[str, str]],
) -> str:
    processed = inventory[inventory["status"] == "processed"]
    aligned = processed[processed["source_kind"] == "aligned"]
    telemetry = processed[processed["source_kind"] == "telemetry"]

    lines = [
        "# Feature Engineering Report",
        "",
        "## Scope",
        "",
        f"- Processed data root: `{processed_root}`",
        f"- Feature output root: `{feature_root}`",
        f"- Report directory: `{report_dir}`",
        "- Every Lap was processed independently.",
        "- Rolling windows cannot cross Lap boundaries.",
        "- Original timestamps and source units are preserved.",
        "- Missing values are not replaced.",
        "- No interpolation or artificial labels are used.",
        "",
        "## Processing counts",
        "",
        f"- Aligned feature files: {len(aligned)}",
        f"- Telemetry-only feature files: {len(telemetry)}",
        f"- Total feature flights: {len(processed)}",
        "",
        "Lap033–Lap040 and Lap068 use telemetry-only feature files.",
        "",
        "## Feature design",
        "",
        "For each available numeric parameter:",
        "",
        "- Rolling mean for 5-row and 20-row windows.",
        "- Rolling standard deviation for 5-row and 20-row windows.",
        "- Rolling minimum and maximum for both windows.",
        "- Rolling variance for both windows.",
        "- Current-row minus previous-row rate of change.",
        "",
        "The default rolling calculation is trailing and includes the current "
        "row. It does not use future observations.",
        "",
        "The 5-row and 20-row windows are intentionally expressed in rows "
        "rather than seconds because the source recordings have different "
        "sampling rates:",
        "",
        "- GPS is approximately 5 Hz.",
        "- Telemetry is approximately 61.7 Hz.",
        "",
        "For aligned files, the GPS row is the anchor and telemetry values are "
        "nearest-matched from preprocessing.",
        "",
        "## Parameters",
        "",
        "Telemetry/control parameters:",
        "",
        f"- {', '.join(CORE_PARAMETERS)}",
        "",
        "GPS parameters:",
        "",
        f"- {', '.join(GPS_PARAMETERS)}",
        "",
        "Navigation parameters:",
        "",
        f"- {', '.join(NAVIGATION_PARAMETERS)}",
        "",
        "Navigation and flight-mode state columns are retained without "
        "replacement or encoding.",
        "",
        "## Output format",
        "",
        "Feature files are stored as compressed Parquet files for efficient "
        "storage. Each file contains one Lap only.",
        "",
        "## Validation",
        "",
        f"- Total source rows processed: "
        f"{int(processed['source_rows'].sum())}",
        f"- Median feature column count: "
        f"{float(processed['feature_columns_count'].median()):.1f}",
        "",
    ]

    if errors:
        lines.append("## Source errors")
        lines.append("")
        for error in errors:
            lines.append(f"- `{error['file']}`: {error['error']}")
        lines.append("")

    lines.extend(
        [
            "## Generated files",
            "",
            "- `data/processed/features/aligned/`: one feature file per "
            "aligned Lap.",
            "- `data/processed/features/telemetry/`: one feature file per "
            "telemetry-only Lap.",
            "- `feature_inventory.csv`: per-Lap source and output status.",
            "- `feature_report.md`: this report.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    processed_root = args.processed_root.resolve()
    feature_root = args.feature_root.resolve()
    report_dir = args.report_dir.resolve()
    report_dir.mkdir(parents=True, exist_ok=True)

    aligned_dir = processed_root / "aligned"
    telemetry_dir = processed_root / "telemetry"
    aligned_output_dir = feature_root / "aligned"
    telemetry_output_dir = feature_root / "telemetry"

    aligned = read_csv_files(aligned_dir)
    telemetry = read_csv_files(telemetry_dir)

    inventory: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for lap_id, frame in sorted(aligned.items()):
        parameters = feature_columns(
            frame, CORE_PARAMETERS + GPS_PARAMETERS + NAVIGATION_PARAMETERS
        )
        try:
            feature_frame = create_rolling_features(frame, parameters)
            selected = selected_output_columns(feature_frame, parameters, "aligned")
            feature_frame = feature_frame[selected]
            output_path = aligned_output_dir / f"Lap{lap_id}_features.parquet"
            write_parquet(feature_frame, output_path)
            inventory.append(
                feature_inventory_row(
                    lap_id,
                    "aligned",
                    f"Lap{lap_id}_aligned.csv",
                    len(frame),
                    output_path.name,
                    parameters,
                    len(feature_frame.columns),
                    "processed",
                )
            )
        except (
            OSError,
            ValueError,
            pd.errors.ParserError,
            pd.errors.EmptyDataError,
        ) as error:
            errors.append({"file": f"Lap{lap_id}", "error": str(error)})
            inventory.append(
                feature_inventory_row(
                    lap_id,
                    "aligned",
                    f"Lap{lap_id}_aligned.csv",
                    len(frame),
                    "",
                    parameters,
                    0,
                    "error",
                    str(error),
                )
            )

    telemetry_only_laps = sorted(set(telemetry) - set(aligned))
    for lap_id in telemetry_only_laps:
        frame = telemetry[lap_id]
        parameters = feature_columns(
            frame, CORE_PARAMETERS + GPS_PARAMETERS + NAVIGATION_PARAMETERS
        )
        try:
            feature_frame = create_rolling_features(frame, parameters)
            selected = selected_output_columns(
                feature_frame, parameters, "telemetry"
            )
            feature_frame = feature_frame[selected]
            output_path = telemetry_output_dir / f"Lap{lap_id}_features.parquet"
            write_parquet(feature_frame, output_path)
            inventory.append(
                feature_inventory_row(
                    lap_id,
                    "telemetry",
                    f"Lap{lap_id}.csv",
                    len(frame),
                    output_path.name,
                    parameters,
                    len(feature_frame.columns),
                    "processed",
                )
            )
        except (
            OSError,
            ValueError,
            pd.errors.ParserError,
            pd.errors.EmptyDataError,
        ) as error:
            errors.append({"file": f"Lap{lap_id}", "error": str(error)})
            inventory.append(
                feature_inventory_row(
                    lap_id,
                    "telemetry",
                    f"Lap{lap_id}.csv",
                    len(frame),
                    "",
                    parameters,
                    0,
                    "error",
                    str(error),
                )
            )

    inventory_df = pd.DataFrame(inventory)
    inventory_df.to_csv(report_dir / "feature_inventory.csv", index=False)
    report = markdown_report(
        processed_root,
        feature_root,
        report_dir,
        inventory_df,
        errors,
    )
    (report_dir / "feature_report.md").write_text(report, encoding="utf-8")

    print(
        f"Feature engineering complete: "
        f"{int(inventory_df['status'].eq('processed').sum())} flights."
    )
    print(f"Feature outputs written to: {feature_root}")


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
        print(f"Feature engineering failed: {error}", file=sys.stderr)
        raise SystemExit(1)
