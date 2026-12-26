"""Preprocess the Speedybee UAV dataset without modifying source files.

The pipeline creates per-Lap telemetry, GPS, and timestamp-aligned CSV files.
It preserves original timestamps in microseconds and adds timestamp_seconds
only as an analysis convenience.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "Speedybee DataSet"
DEFAULT_PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "preprocessing_summary"

TIMESTAMP_COLUMN = "time (us)"
TIMESTAMP_SECONDS_COLUMN = "timestamp_seconds"
LAP_PATTERN = re.compile(r"^Lap(?P<lap>\d{3})(?:_gps)?", re.IGNORECASE)
GPS_MARKERS = {
    "GPS_fixType",
    "GPS_numSat",
    "GPS_coord[0]",
    "GPS_coord[1]",
}
TELEMETRY_MARKERS = {
    "loopIteration",
    "axisRate[0]",
    "vbat (V)",
    "BaroAlt (cm)",
}
CATEGORICAL_COLUMNS = {
    "flightModeFlags (flags)",
    "stateFlags (flags)",
    "failsafePhase (flags)",
    "navState",
    "navFlags",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess Speedybee GPS and telemetry recordings per Lap."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Dataset root containing processed/GPS and processed/telemetry.",
    )
    parser.add_argument(
        "--gps-dir",
        type=Path,
        default=None,
        help="GPS source directory; defaults to <dataset-root>/processed/GPS.",
    )
    parser.add_argument(
        "--telemetry-dir",
        type=Path,
        default=None,
        help="Telemetry source directory; defaults to <dataset-root>/processed/telemetry.",
    )
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=DEFAULT_PROCESSED_ROOT,
        help="Output root containing telemetry, gps, and aligned directories.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Directory for preprocessing reports.",
    )
    parser.add_argument(
        "--minimum-gps-rows",
        type=int,
        default=100,
        help="Minimum GPS rows required for a GPS recording to be processed.",
    )
    parser.add_argument(
        "--alignment-tolerance-factor",
        type=float,
        default=0.5,
        help="Nearest-match tolerance as a factor of median GPS interval.",
    )
    return parser.parse_args()


def resolve_source_dir(
    dataset_root: Path, override: Path | None, relative: str
) -> Path:
    if override is not None:
        return override if override.is_absolute() else dataset_root / override
    return dataset_root / relative


def ensure_output_is_separate(dataset_root: Path, output_root: Path) -> None:
    dataset_root = dataset_root.resolve()
    output_root = output_root.resolve()
    if output_root == dataset_root or dataset_root in output_root.parents:
        raise ValueError(
            f"Output directory must not be inside the source dataset: {output_root}"
        )


def lap_id_from_name(path: Path) -> str | None:
    match = LAP_PATTERN.match(path.name)
    return match.group("lap") if match else None


def detect_schema(columns: list[str]) -> str:
    column_set = set(columns)
    if GPS_MARKERS.issubset(column_set):
        return "gps"
    if TELEMETRY_MARKERS.issubset(column_set):
        return "telemetry"
    return "unknown"


def discover_sources(gps_dir: Path, telemetry_dir: Path) -> dict[str, Any]:
    sources: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, str]] = []

    for directory in (gps_dir, telemetry_dir):
        for path in sorted(directory.iterdir()):
            if not path.is_file() or path.suffix.lower() != ".csv":
                continue
            lap_id = lap_id_from_name(path)
            if lap_id is None:
                errors.append(
                    {
                        "file": str(path),
                        "error": "Filename does not contain a Lap identifier.",
                    }
                )
                continue
            try:
                frame = pd.read_csv(path, low_memory=False)
            except (
                OSError,
                UnicodeError,
                pd.errors.ParserError,
                pd.errors.EmptyDataError,
                ValueError,
            ) as error:
                errors.append({"file": str(path), "error": str(error)})
                continue

            kind = detect_schema([str(column) for column in frame.columns])
            if kind == "unknown":
                errors.append(
                    {
                        "file": str(path),
                        "error": "Columns do not match GPS or telemetry schema.",
                    }
                )
                continue

            key = f"{lap_id}:{kind}"
            if key in sources:
                errors.append(
                    {
                        "file": str(path),
                        "error": f"Duplicate {kind} source for Lap{lap_id}.",
                    }
                )
                continue
            sources[key] = {
                "lap_id": lap_id,
                "kind": kind,
                "path": path,
                "source_directory": directory.name,
                "frame": frame,
            }

    return {"sources": sources, "errors": errors}


def numeric_timestamp(frame: pd.DataFrame) -> pd.Series:
    if TIMESTAMP_COLUMN not in frame.columns:
        raise ValueError(f"Required timestamp column is missing: {TIMESTAMP_COLUMN}")
    return pd.to_numeric(frame[TIMESTAMP_COLUMN], errors="coerce")


def timestamp_statistics(timestamp: pd.Series) -> dict[str, Any]:
    valid = timestamp.dropna()
    if valid.empty:
        return {
            "timestamp_min_us": np.nan,
            "timestamp_max_us": np.nan,
            "timestamp_seconds_min": np.nan,
            "timestamp_seconds_max": np.nan,
            "median_interval_us": np.nan,
            "median_frequency_hz": np.nan,
        }

    intervals = valid.sort_values().diff().dropna()
    positive_intervals = intervals[intervals > 0]
    median_interval = (
        float(positive_intervals.median()) if not positive_intervals.empty else np.nan
    )
    minimum = float(valid.min())
    maximum = float(valid.max())
    return {
        "timestamp_min_us": minimum,
        "timestamp_max_us": maximum,
        "timestamp_seconds_min": minimum / 1_000_000,
        "timestamp_seconds_max": maximum / 1_000_000,
        "median_interval_us": median_interval,
        "median_frequency_hz": (
            1_000_000 / median_interval
            if pd.notna(median_interval) and median_interval > 0
            else np.nan
        ),
    }


def quality_metrics(
    frame: pd.DataFrame, kind: str, source_file: str
) -> dict[str, Any]:
    timestamp = numeric_timestamp(frame)
    original_timestamp = frame[TIMESTAMP_COLUMN]
    missing_timestamp_count = int(original_timestamp.isna().sum())
    invalid_timestamp_count = int(
        (original_timestamp.notna() & timestamp.isna()).sum()
    )
    duplicate_timestamp_count = int(timestamp.duplicated(keep="first").sum())

    invalid_numeric_count = 0
    invalid_numeric_columns: list[str] = []
    for column in frame.columns:
        if column == TIMESTAMP_COLUMN or column in CATEGORICAL_COLUMNS:
            continue
        original = frame[column]
        numeric = pd.to_numeric(original, errors="coerce")
        column_invalid_count = int(
            (original.notna() & numeric.isna()).sum()
        )
        invalid_numeric_count += column_invalid_count
        if column_invalid_count:
            invalid_numeric_columns.append(
                f"{column} ({column_invalid_count})"
            )

    gps_invalid_coordinate_count = 0
    if kind == "gps":
        latitude = pd.to_numeric(frame["GPS_coord[0]"], errors="coerce")
        longitude = pd.to_numeric(frame["GPS_coord[1]"], errors="coerce")
        gps_invalid_coordinate_count = int(
            (
                (latitude.notna() & ((latitude < -90) | (latitude > 90)))
                | (
                    longitude.notna()
                    & ((longitude < -180) | (longitude > 180))
                )
            ).sum()
        )

    missing_count = int(frame.isna().sum().sum())
    cell_count = int(frame.size)
    flag_missing_count = 0
    flag_missing_percentage = 0.0
    if "flightModeFlags (flags)" in frame.columns:
        flag_missing_count = int(
            frame["flightModeFlags (flags)"].isna().sum()
        )
        flag_missing_percentage = (
            flag_missing_count / len(frame) * 100 if len(frame) else 0.0
        )

    stats = timestamp_statistics(timestamp)
    return {
        "source_file": source_file,
        "recording_type": kind,
        "source_rows": len(frame),
        "source_columns": len(frame.columns),
        "missing_value_count": missing_count,
        "missing_value_percentage": (
            missing_count / cell_count * 100 if cell_count else 0.0
        ),
        "invalid_numeric_value_count": invalid_numeric_count,
        "invalid_numeric_columns": " | ".join(invalid_numeric_columns),
        "missing_timestamp_count": missing_timestamp_count,
        "invalid_timestamp_count": invalid_timestamp_count,
        "duplicate_timestamp_count": duplicate_timestamp_count,
        "gps_invalid_coordinate_count": gps_invalid_coordinate_count,
        "flightModeFlags_missing_count": flag_missing_count,
        "flightModeFlags_missing_percentage": flag_missing_percentage,
        **stats,
    }


def add_timestamp_seconds(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    timestamp = numeric_timestamp(output)
    output[TIMESTAMP_SECONDS_COLUMN] = timestamp / 1_000_000
    return output


def write_output(
    frame: pd.DataFrame, output_dir: Path, file_name: str
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / file_name
    frame.to_csv(output_path, index=False)
    return output_path


def align_flight(
    gps_frame: pd.DataFrame,
    telemetry_frame: pd.DataFrame,
    lap_id: str,
    tolerance_factor: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    gps_timestamp = numeric_timestamp(gps_frame)
    telemetry_timestamp = numeric_timestamp(telemetry_frame)

    gps_valid = gps_frame[gps_timestamp.notna()].copy()
    gps_valid["gps_time_us"] = gps_timestamp[gps_timestamp.notna()]
    gps_valid["gps_timestamp_seconds"] = (
        gps_valid["gps_time_us"] / 1_000_000
    )
    gps_valid = gps_valid.sort_values("gps_time_us")

    telemetry_valid = telemetry_frame[telemetry_timestamp.notna()].copy()
    telemetry_valid["telemetry_time_us"] = telemetry_timestamp[
        telemetry_timestamp.notna()
    ]
    telemetry_valid["telemetry_timestamp_seconds"] = (
        telemetry_valid["telemetry_time_us"] / 1_000_000
    )
    telemetry_valid = telemetry_valid.sort_values("telemetry_time_us")

    gps_interval = timestamp_statistics(gps_timestamp)["median_interval_us"]
    if pd.isna(gps_interval) or gps_interval <= 0:
        raise ValueError(
            f"Lap{lap_id}: cannot calculate a positive median GPS interval."
        )
    tolerance_us = int(round(gps_interval * tolerance_factor))

    gps_columns = [
        column
        for column in gps_valid.columns
        if column not in {TIMESTAMP_COLUMN, TIMESTAMP_SECONDS_COLUMN}
    ]
    telemetry_columns = [
        column
        for column in telemetry_valid.columns
        if column not in {TIMESTAMP_COLUMN, TIMESTAMP_SECONDS_COLUMN}
    ]

    # merge_asof uses the lower-rate GPS timestamps as anchors and finds the
    # nearest telemetry timestamp. It does not interpolate or force exact matches.
    aligned = pd.merge_asof(
        gps_valid[gps_columns].sort_values("gps_time_us"),
        telemetry_valid[telemetry_columns].sort_values("telemetry_time_us"),
        left_on="gps_time_us",
        right_on="telemetry_time_us",
        direction="nearest",
        tolerance=tolerance_us,
    )

    aligned.insert(0, "lap_id", lap_id)
    aligned["timestamp_difference_us"] = (
        aligned["telemetry_time_us"] - aligned["gps_time_us"]
    )
    aligned["abs_timestamp_difference_us"] = aligned[
        "timestamp_difference_us"
    ].abs()
    aligned["timestamp_match_status"] = np.where(
        aligned["telemetry_time_us"].notna(), "matched", "unmatched"
    )

    matched = int(aligned["telemetry_time_us"].notna().sum())
    exact_matches = int((aligned["timestamp_difference_us"] == 0).sum())
    absolute_differences = aligned["abs_timestamp_difference_us"].dropna()
    stats = {
        "aligned_rows": len(aligned),
        "matched_rows": matched,
        "unmatched_rows": len(aligned) - matched,
        "alignment_tolerance_us": tolerance_us,
        "median_abs_timestamp_difference_us": (
            float(absolute_differences.median())
            if not absolute_differences.empty
            else np.nan
        ),
        "max_abs_timestamp_difference_us": (
            float(absolute_differences.max())
            if not absolute_differences.empty
            else np.nan
        ),
        "exact_timestamp_matches": exact_matches,
    }
    return aligned, stats


def inventory_row(
    lap_id: str,
    telemetry_source: dict[str, Any] | None,
    gps_source: dict[str, Any] | None,
    telemetry_status: str,
    gps_status: str,
    telemetry_output: Path | None,
    gps_output: Path | None,
    aligned_output: Path | None,
    alignment_status: str,
    alignment_stats: dict[str, Any],
) -> dict[str, Any]:
    return {
        "lap_id": lap_id,
        "telemetry_source_file": (
            telemetry_source["path"].name if telemetry_source else ""
        ),
        "telemetry_source_rows": (
            len(telemetry_source["frame"]) if telemetry_source else None
        ),
        "telemetry_status": telemetry_status,
        "telemetry_output_file": (
            telemetry_output.name if telemetry_output else ""
        ),
        "gps_source_file": gps_source["path"].name if gps_source else "",
        "gps_source_rows": len(gps_source["frame"]) if gps_source else None,
        "gps_status": gps_status,
        "gps_output_file": gps_output.name if gps_output else "",
        "alignment_status": alignment_status,
        "aligned_output_file": aligned_output.name if aligned_output else "",
        "aligned_rows": alignment_stats.get("aligned_rows"),
        "matched_rows": alignment_stats.get("matched_rows"),
        "unmatched_rows": alignment_stats.get("unmatched_rows"),
        "alignment_tolerance_us": alignment_stats.get(
            "alignment_tolerance_us"
        ),
        "median_abs_timestamp_difference_us": alignment_stats.get(
            "median_abs_timestamp_difference_us"
        ),
        "max_abs_timestamp_difference_us": alignment_stats.get(
            "max_abs_timestamp_difference_us"
        ),
        "exact_timestamp_matches": alignment_stats.get(
            "exact_timestamp_matches"
        ),
    }


def summary_markdown(
    dataset_root: Path,
    processed_root: Path,
    report_dir: Path,
    inventory: pd.DataFrame,
    quality: pd.DataFrame,
    source_errors: list[dict[str, str]],
) -> str:
    telemetry_processed = int(
        inventory["telemetry_status"].eq("processed").sum()
    )
    gps_processed = int(inventory["gps_status"].eq("processed").sum())
    aligned = int(inventory["alignment_status"].eq("processed").sum())
    telemetry_only = int(
        inventory["gps_status"].eq("telemetry_only").sum()
    )
    insufficient = int(
        inventory["gps_status"].eq("gps_insufficient").sum()
    )
    inventory_laps = set(inventory["lap_id"].astype(str))
    unavailable = sum(
        1 for lap in range(112, 121) if f"{lap:03d}" not in inventory_laps
    )
    missing_flags = quality[
        (quality["recording_type"] == "telemetry")
        & (quality["flightModeFlags_missing_count"] > 0)
    ].sort_values("lap_id")
    invalid_numeric = quality[
        quality["invalid_numeric_value_count"] > 0
    ].sort_values("lap_id")
    gps_quality = quality[
        (quality["recording_type"] == "gps")
        & (quality["processing_status"] == "processed")
    ]
    telemetry_quality = quality[
        (quality["recording_type"] == "telemetry")
        & (quality["processing_status"] == "processed")
    ]
    gps_median_interval = gps_quality["median_interval_us"].median()
    telemetry_median_interval = telemetry_quality[
        "median_interval_us"
    ].median()
    gps_median_frequency = gps_quality["median_frequency_hz"].median()
    telemetry_median_frequency = telemetry_quality[
        "median_frequency_hz"
    ].median()

    aligned_rows = inventory[inventory["alignment_status"] == "processed"]
    matched = int(aligned_rows["matched_rows"].sum())
    unmatched = int(aligned_rows["unmatched_rows"].sum())
    exact = int(aligned_rows["exact_timestamp_matches"].sum())
    median_diff = (
        float(aligned_rows["median_abs_timestamp_difference_us"].median())
        if not aligned_rows.empty
        else np.nan
    )

    lines = [
        "# Preprocessing Summary",
        "",
        "## Scope",
        "",
        f"- Source dataset: `{dataset_root}`",
        f"- Processed output root: `{processed_root}`",
        f"- Report directory: `{report_dir}`",
        "- Original source files were read-only.",
        "- Flights were processed independently.",
        "- No interpolation, artificial labels, or ML models were used.",
        "",
        "## Processing counts",
        "",
        f"- Telemetry recordings successfully processed: {telemetry_processed}",
        f"- GPS recordings successfully processed: {gps_processed}",
        f"- Timestamp-aligned recordings successfully created: {aligned}",
        f"- Telemetry-only flights retained: {telemetry_only}",
        f"- GPS recordings marked insufficient: {insufficient}",
        f"- Unavailable Lap IDs: {unavailable}",
        "",
        "Lap033–Lap040 are retained as telemetry-only recordings because "
        "their GPS files contain only headers.",
        "",
        "Lap068 GPS is marked insufficient because it contains only five rows.",
        "Lap068 telemetry is processed.",
        "",
        "Lap112–Lap120 are not included because no processed source files "
        "exist for those Lap IDs.",
        "",
        "## Timestamp handling",
        "",
        "- `time (us)` is retained in every processed source file.",
        "- `timestamp_seconds` is added as `time (us) / 1,000,000`.",
        "- Aligned files use `gps_time_us`, `gps_timestamp_seconds`, "
        "`telemetry_time_us`, and `telemetry_timestamp_seconds`.",
        "",
        "Nearest timestamp matching is more appropriate than resampling here:",
        "",
        "- GPS is approximately 5 Hz and telemetry is approximately 61.7 Hz.",
        "- GPS timestamps are used as anchors, so each GPS row is matched to "
        "the nearest telemetry row.",
        "- The tolerance is half the median positive GPS interval for that Lap.",
        "- Exact timestamp equality is not required.",
        "- A telemetry row is not created by interpolation.",
        "- Unmatched GPS rows remain in the aligned file with empty telemetry "
        "fields and `timestamp_match_status = unmatched`.",
        "",
        "Alignment evidence:",
        "",
        (
            f"- Median GPS source interval: {gps_median_interval:.3f} us "
            f"({gps_median_frequency:.6f} Hz)"
            if pd.notna(gps_median_interval)
            else "- Median GPS source interval: unavailable"
        ),
        (
            f"- Median telemetry source interval: "
            f"{telemetry_median_interval:.3f} us "
            f"({telemetry_median_frequency:.6f} Hz)"
            if pd.notna(telemetry_median_interval)
            else "- Median telemetry source interval: unavailable"
        ),
        f"- Matched GPS rows: {matched}",
        f"- Unmatched GPS rows: {unmatched}",
        f"- Exact timestamp matches: {exact}",
        (
            f"- Median absolute timestamp difference across aligned rows: "
            f"{median_diff:.3f} us"
            if pd.notna(median_diff)
            else "- Median absolute timestamp difference: unavailable"
        ),
        "",
        "## Data quality",
        "",
        "The quality report includes missing values, invalid numeric values, "
        "invalid timestamps, invalid GPS coordinates, duplicate timestamps, "
        "and missing `flightModeFlags (flags)` values.",
        "",
        f"- Missing source values: {int(quality['missing_value_count'].sum())}",
        f"- Invalid numeric source values: "
        f"{int(quality['invalid_numeric_value_count'].sum())}",
        f"- Missing timestamps: "
        f"{int(quality['missing_timestamp_count'].sum())}",
        f"- Invalid timestamps: "
        f"{int(quality['invalid_timestamp_count'].sum())}",
        f"- Duplicate timestamps: "
        f"{int(quality['duplicate_timestamp_count'].sum())}",
        f"- Invalid GPS coordinates: "
        f"{int(quality['gps_invalid_coordinate_count'].sum())}",
        "",
    ]

    if not missing_flags.empty:
        lines.append("Affected `flightModeFlags (flags)` recordings:")
        lines.append("")
        for row in missing_flags.itertuples(index=False):
            lines.append(
                f"- Lap{row.lap_id}: {row.flightModeFlags_missing_count} "
                f"missing values ({row.flightModeFlags_missing_percentage:.6f}%)."
            )
        lines.append("")

    if not invalid_numeric.empty:
        lines.append("Invalid numeric values:")
        lines.append("")
        for row in invalid_numeric.itertuples(index=False):
            lines.append(
                f"- Lap{row.lap_id} {row.recording_type}: "
                f"{row.invalid_numeric_value_count} invalid value(s) in "
                f"{row.invalid_numeric_columns}."
            )
        lines.append("")

    if source_errors:
        lines.append("Source-file errors:")
        lines.append("")
        for error in source_errors:
            lines.append(f"- `{error['file']}`: {error['error']}")
        lines.append("")

    lines.extend(
        [
            "## Generated files",
            "",
            "- `data/processed/telemetry/`: one CSV per processed telemetry Lap.",
            "- `data/processed/gps/`: one CSV per valid GPS Lap.",
            "- `data/processed/aligned/`: one nearest-matched CSV per valid "
            "GPS/telemetry pair.",
            "- `preprocessing_inventory.csv`: per-Lap processing and alignment "
            "status.",
            "- `data_quality_report.csv`: per-source quality evidence.",
            "- `preprocessing_report.md`: this report.",
            "",
            "## Important script sections",
            "",
            "- `discover_sources`: identifies GPS and telemetry by schema, so "
            "`Lap068.csv` in the GPS directory is recognized as telemetry.",
            "- `quality_metrics`: reports missing, invalid, and duplicate values "
            "without replacing them.",
            "- `add_timestamp_seconds`: adds a seconds column while retaining "
            "`time (us)`.",
            "- `align_flight`: uses `pandas.merge_asof` with nearest matching "
            "and a half-GPS-interval tolerance.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    gps_dir = resolve_source_dir(dataset_root, args.gps_dir, "processed/GPS")
    telemetry_dir = resolve_source_dir(
        dataset_root, args.telemetry_dir, "processed/telemetry"
    )
    processed_root = args.processed_root.resolve()
    report_dir = args.report_dir.resolve()

    if args.minimum_gps_rows < 1:
        raise ValueError("--minimum-gps-rows must be at least 1.")
    if args.alignment_tolerance_factor <= 0:
        raise ValueError("--alignment-tolerance-factor must be greater than 0.")
    if not gps_dir.exists():
        raise FileNotFoundError(f"GPS source directory not found: {gps_dir}")
    if not telemetry_dir.exists():
        raise FileNotFoundError(
            f"Telemetry source directory not found: {telemetry_dir}"
        )
    ensure_output_is_separate(dataset_root, processed_root)

    telemetry_output_dir = processed_root / "telemetry"
    gps_output_dir = processed_root / "gps"
    aligned_output_dir = processed_root / "aligned"
    telemetry_output_dir.mkdir(parents=True, exist_ok=True)
    gps_output_dir.mkdir(parents=True, exist_ok=True)
    aligned_output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    discovery = discover_sources(gps_dir, telemetry_dir)
    sources = discovery["sources"]
    source_errors = discovery["errors"]

    lap_ids = sorted(
        {
            key.split(":")[0]
            for key in sources
        }
    )
    quality_rows: list[dict[str, Any]] = []
    inventory_rows: list[dict[str, Any]] = []

    for lap_id in lap_ids:
        telemetry_source = sources.get(f"{lap_id}:telemetry")
        gps_source = sources.get(f"{lap_id}:gps")
        telemetry_status = "unavailable"
        gps_status = "unavailable"
        alignment_status = "not_aligned"
        telemetry_output: Path | None = None
        gps_output: Path | None = None
        aligned_output: Path | None = None
        alignment_stats: dict[str, Any] = {}

        if telemetry_source is not None:
            try:
                telemetry_frame = telemetry_source["frame"]
                telemetry_quality = quality_metrics(
                    telemetry_frame,
                    "telemetry",
                    telemetry_source["path"].name,
                )
                telemetry_quality.update(
                    {
                        "lap_id": lap_id,
                        "processing_status": "processed",
                        "output_file": f"Lap{lap_id}.csv",
                        "error_message": "",
                    }
                )
                telemetry_output_frame = add_timestamp_seconds(telemetry_frame)
                telemetry_output_frame.insert(0, "lap_id", lap_id)
                telemetry_output = write_output(
                    telemetry_output_frame,
                    telemetry_output_dir,
                    f"Lap{lap_id}.csv",
                )
                telemetry_status = "processed"
            except (
                OSError,
                UnicodeError,
                pd.errors.ParserError,
                pd.errors.EmptyDataError,
                ValueError,
            ) as error:
                telemetry_status = "error"
                telemetry_quality = {
                    "lap_id": lap_id,
                    "source_file": telemetry_source["path"].name,
                    "recording_type": "telemetry",
                    "processing_status": "error",
                    "output_file": "",
                    "error_message": str(error),
                }
                source_errors.append(
                    {"file": str(telemetry_source["path"]), "error": str(error)}
                )
            quality_rows.append(telemetry_quality)

        if gps_source is not None:
            gps_frame = gps_source["frame"]
            try:
                gps_quality = quality_metrics(
                    gps_frame, "gps", gps_source["path"].name
                )
                gps_rows = len(gps_frame)
                if gps_rows == 0:
                    gps_status = "telemetry_only"
                    gps_quality.update(
                        {
                            "lap_id": lap_id,
                            "processing_status": gps_status,
                            "output_file": "",
                            "error_message": "",
                        }
                    )
                elif gps_rows < args.minimum_gps_rows:
                    gps_status = "gps_insufficient"
                    gps_quality.update(
                        {
                            "lap_id": lap_id,
                            "processing_status": gps_status,
                            "output_file": "",
                            "error_message": (
                                f"GPS rows ({gps_rows}) are below minimum "
                                f"({args.minimum_gps_rows})."
                            ),
                        }
                    )
                else:
                    gps_output_frame = add_timestamp_seconds(gps_frame)
                    gps_output_frame.insert(0, "lap_id", lap_id)
                    gps_output = write_output(
                        gps_output_frame,
                        gps_output_dir,
                        f"Lap{lap_id}_gps.csv",
                    )
                    gps_status = "processed"
                    gps_quality.update(
                        {
                            "lap_id": lap_id,
                            "processing_status": gps_status,
                            "output_file": gps_output.name,
                            "error_message": "",
                        }
                    )
            except (
                OSError,
                UnicodeError,
                pd.errors.ParserError,
                pd.errors.EmptyDataError,
                ValueError,
            ) as error:
                gps_status = "error"
                gps_quality = {
                    "lap_id": lap_id,
                    "source_file": gps_source["path"].name,
                    "recording_type": "gps",
                    "processing_status": "error",
                    "output_file": "",
                    "error_message": str(error),
                }
                source_errors.append(
                    {"file": str(gps_source["path"]), "error": str(error)}
                )
            quality_rows.append(gps_quality)

        if (
            telemetry_status == "processed"
            and gps_status == "processed"
        ):
            try:
                aligned_frame, alignment_stats = align_flight(
                    gps_source["frame"],
                    telemetry_source["frame"],
                    lap_id,
                    args.alignment_tolerance_factor,
                )
                aligned_output = write_output(
                    aligned_frame,
                    aligned_output_dir,
                    f"Lap{lap_id}_aligned.csv",
                )
                alignment_status = "processed"
            except (
                OSError,
                pd.errors.ParserError,
                ValueError,
            ) as error:
                alignment_status = "error"
                source_errors.append(
                    {
                        "file": f"Lap{lap_id}",
                        "error": f"Alignment failed: {error}",
                    }
                )
        elif gps_status == "telemetry_only":
            alignment_status = "not_aligned_telemetry_only"
        elif gps_status == "gps_insufficient":
            alignment_status = "not_aligned_insufficient_gps"
        elif gps_status == "unavailable":
            alignment_status = "not_aligned_missing_gps"

        inventory_rows.append(
            inventory_row(
                lap_id,
                telemetry_source,
                gps_source,
                telemetry_status,
                gps_status,
                telemetry_output,
                gps_output,
                aligned_output,
                alignment_status,
                alignment_stats,
            )
        )

    inventory = pd.DataFrame(inventory_rows)
    quality = pd.DataFrame(quality_rows)
    inventory.to_csv(report_dir / "preprocessing_inventory.csv", index=False)
    quality.to_csv(report_dir / "data_quality_report.csv", index=False)

    report = summary_markdown(
        dataset_root,
        processed_root,
        report_dir,
        inventory,
        quality,
        source_errors,
    )
    (report_dir / "preprocessing_report.md").write_text(
        report, encoding="utf-8"
    )

    print(
        f"Processed {len(inventory)} Lap IDs: "
        f"{int(inventory['telemetry_status'].eq('processed').sum())} telemetry, "
        f"{int(inventory['gps_status'].eq('processed').sum())} GPS, "
        f"{int(inventory['alignment_status'].eq('processed').sum())} aligned."
    )
    print(f"Reports written to: {report_dir}")


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        UnicodeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        ValueError,
    ) as error:
        print(f"Preprocessing failed: {error}", file=sys.stderr)
        raise SystemExit(1)
