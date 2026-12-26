"""Inspect the Speedybee UAV dataset without modifying source files.

The script reads CSV/XLS/XLSX recordings, identifies GPS and telemetry schemas,
matches flights by Lap identifier, and writes reproducible inspection reports.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "Speedybee DataSet"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "dataset_inspection"
SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
LAP_PATTERN = re.compile(r"^Lap(?P<lap>\d{3})", re.IGNORECASE)
TIMESTAMP_COLUMN = "time (us)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect GPS and telemetry recordings and create report files."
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
        help="GPS directory; defaults to <dataset-root>/processed/GPS.",
    )
    parser.add_argument(
        "--telemetry-dir",
        type=Path,
        default=None,
        help="Telemetry directory; defaults to <dataset-root>/processed/telemetry.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Directory for generated inspection reports.",
    )
    return parser.parse_args()


def resolve_input_dir(dataset_root: Path, override: Path | None, relative: str) -> Path:
    if override is not None:
        return override if override.is_absolute() else dataset_root / override
    return dataset_root / relative


def read_table(path: Path) -> pd.DataFrame:
    """Use pandas' CSV or Excel reader according to the original extension."""
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, low_memory=False)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported input format: {path.suffix}")


def detect_schema(columns: list[str]) -> str:
    """Classify by observed column markers rather than directory name."""
    column_set = set(columns)
    gps_markers = {"GPS_fixType", "GPS_numSat", "GPS_coord[0]", "GPS_coord[1]"}
    telemetry_markers = {"loopIteration", "axisRate[0]", "vbat (V)", "BaroAlt (cm)"}
    if gps_markers.issubset(column_set):
        return "gps"
    if telemetry_markers.issubset(column_set):
        return "telemetry"
    return "unknown"


def lap_id(path: Path) -> str | None:
    match = LAP_PATTERN.match(path.name)
    return match.group("lap") if match else None


def unit_from_column(column: str) -> str:
    match = re.search(r"\(([^()]*)\)\s*$", column)
    return match.group(1) if match else "not explicit"


def timestamp_statistics(frame: pd.DataFrame) -> dict[str, Any]:
    """Calculate timestamp ranges and sampling frequency in original microseconds."""
    if TIMESTAMP_COLUMN not in frame.columns:
        return {
            "timestamp_column": "",
            "timestamp_min_us": None,
            "timestamp_max_us": None,
            "timestamp_duration_s": None,
            "median_interval_us": None,
            "median_frequency_hz": None,
            "mean_interval_us": None,
            "interval_std_us": None,
            "timestamp_duplicate_rows": 0,
        }

    timestamp = pd.to_numeric(frame[TIMESTAMP_COLUMN], errors="coerce").dropna()
    timestamp_duplicates = int(frame[TIMESTAMP_COLUMN].duplicated().sum())
    if timestamp.empty:
        return {
            "timestamp_column": TIMESTAMP_COLUMN,
            "timestamp_min_us": None,
            "timestamp_max_us": None,
            "timestamp_duration_s": None,
            "median_interval_us": None,
            "median_frequency_hz": None,
            "mean_interval_us": None,
            "interval_std_us": None,
            "timestamp_duplicate_rows": timestamp_duplicates,
        }

    timestamps = timestamp.sort_values()
    intervals = timestamps.diff().dropna()
    positive_intervals = intervals[intervals > 0]
    median_interval = (
        float(positive_intervals.median()) if not positive_intervals.empty else None
    )
    min_timestamp = float(timestamps.min())
    max_timestamp = float(timestamps.max())
    return {
        "timestamp_column": TIMESTAMP_COLUMN,
        "timestamp_min_us": min_timestamp,
        "timestamp_max_us": max_timestamp,
        "timestamp_duration_s": (max_timestamp - min_timestamp) / 1_000_000,
        "median_interval_us": median_interval,
        "median_frequency_hz": (
            1_000_000 / median_interval if median_interval and median_interval > 0 else None
        ),
        "mean_interval_us": (
            float(positive_intervals.mean()) if not positive_intervals.empty else None
        ),
        "interval_std_us": (
            float(positive_intervals.std()) if len(positive_intervals) > 1 else None
        ),
        "timestamp_duplicate_rows": timestamp_duplicates,
    }


def analyze_file(path: Path, source_directory: str) -> dict[str, Any]:
    frame = read_table(path)
    columns = [str(column) for column in frame.columns]
    detected_kind = detect_schema(columns)
    timestamp_stats = timestamp_statistics(frame)
    dtypes = {str(column): str(dtype) for column, dtype in frame.dtypes.items()}
    missing_counts = frame.isna().sum()
    return {
        "lap_id": lap_id(path),
        "source_directory": source_directory,
        "file_name": path.name,
        "path": str(path),
        "extension": path.suffix.lower(),
        "detected_kind": detected_kind,
        "row_count": len(frame),
        "column_count": len(frame.columns),
        "duplicate_rows": int(frame.duplicated().sum()),
        "missing_value_count": int(missing_counts.sum()),
        "missing_value_percentage": (
            float(missing_counts.sum() / frame.size * 100) if frame.size else 0.0
        ),
        "column_names": " | ".join(columns),
        "data_types": " | ".join(
            f"{column}: {dtypes[column]}" for column in columns
        ),
        "frame": frame,
        "timestamp_stats": timestamp_stats,
    }


def file_inventory_row(record: dict[str, Any]) -> dict[str, Any]:
    stats = record["timestamp_stats"]
    return {
        "lap_id": record["lap_id"],
        "source_directory": record["source_directory"],
        "file_name": record["file_name"],
        "path": record["path"],
        "extension": record["extension"],
        "detected_kind": record["detected_kind"],
        "row_count": record["row_count"],
        "column_count": record["column_count"],
        "timestamp_column": stats["timestamp_column"],
        "timestamp_min_us": stats["timestamp_min_us"],
        "timestamp_max_us": stats["timestamp_max_us"],
        "timestamp_duration_s": stats["timestamp_duration_s"],
        "median_interval_us": stats["median_interval_us"],
        "median_frequency_hz": stats["median_frequency_hz"],
        "mean_interval_us": stats["mean_interval_us"],
        "interval_std_us": stats["interval_std_us"],
        "duplicate_rows": record["duplicate_rows"],
        "timestamp_duplicate_rows": stats["timestamp_duplicate_rows"],
        "missing_value_count": record["missing_value_count"],
        "missing_value_percentage": record["missing_value_percentage"],
        "column_names": record["column_names"],
        "data_types": record["data_types"],
    }


def missing_rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    frame = record["frame"]
    missing_counts = frame.isna().sum()
    rows = []
    for column in frame.columns:
        missing_count = int(missing_counts[column])
        rows.append(
            {
                "lap_id": record["lap_id"],
                "detected_kind": record["detected_kind"],
                "source_directory": record["source_directory"],
                "file_name": record["file_name"],
                "column": str(column),
                "unit": unit_from_column(str(column)),
                "data_type": str(frame[column].dtype),
                "missing_count": missing_count,
                "row_count": len(frame),
                "missing_percentage": (
                    float(missing_count / len(frame) * 100) if len(frame) else 0.0
                ),
            }
        )
    return rows


def timestamp_values(record: dict[str, Any]) -> set[float]:
    frame = record["frame"]
    if TIMESTAMP_COLUMN not in frame.columns:
        return set()
    return set(pd.to_numeric(frame[TIMESTAMP_COLUMN], errors="coerce").dropna())


def flight_row(
    lap: str,
    gps_record: dict[str, Any] | None,
    telemetry_record: dict[str, Any] | None,
) -> dict[str, Any]:
    gps_stats = gps_record["timestamp_stats"] if gps_record else {}
    telemetry_stats = telemetry_record["timestamp_stats"] if telemetry_record else {}
    gps_values = timestamp_values(gps_record) if gps_record else set()
    telemetry_values = timestamp_values(telemetry_record) if telemetry_record else set()

    overlap_start = None
    overlap_end = None
    overlap_duration_s = None
    gps_overlap_percentage = None
    telemetry_overlap_percentage = None
    exact_timestamp_matches = 0
    if gps_record and telemetry_record:
        exact_timestamp_matches = len(gps_values.intersection(telemetry_values))
        gps_start = gps_stats["timestamp_min_us"]
        gps_end = gps_stats["timestamp_max_us"]
        telemetry_start = telemetry_stats["timestamp_min_us"]
        telemetry_end = telemetry_stats["timestamp_max_us"]
        if (
            gps_start is not None
            and gps_end is not None
            and telemetry_start is not None
            and telemetry_end is not None
        ):
            overlap_start = max(gps_start, telemetry_start)
            overlap_end = min(gps_end, telemetry_end)
            if overlap_start <= overlap_end:
                overlap_duration_s = (overlap_end - overlap_start) / 1_000_000
                gps_duration = gps_stats["timestamp_duration_s"]
                telemetry_duration = telemetry_stats["timestamp_duration_s"]
                gps_overlap_percentage = (
                    overlap_duration_s / gps_duration * 100
                    if gps_duration and gps_duration > 0
                    else None
                )
                telemetry_overlap_percentage = (
                    overlap_duration_s / telemetry_duration * 100
                    if telemetry_duration and telemetry_duration > 0
                    else None
                )

    return {
        "lap_id": lap,
        "gps_file": gps_record["file_name"] if gps_record else "",
        "telemetry_file": telemetry_record["file_name"] if telemetry_record else "",
        "gps_rows": gps_record["row_count"] if gps_record else None,
        "telemetry_rows": telemetry_record["row_count"] if telemetry_record else None,
        "gps_timestamp_min_us": gps_stats.get("timestamp_min_us"),
        "gps_timestamp_max_us": gps_stats.get("timestamp_max_us"),
        "gps_duration_s": gps_stats.get("timestamp_duration_s"),
        "gps_median_interval_us": gps_stats.get("median_interval_us"),
        "gps_median_frequency_hz": gps_stats.get("median_frequency_hz"),
        "telemetry_timestamp_min_us": telemetry_stats.get("timestamp_min_us"),
        "telemetry_timestamp_max_us": telemetry_stats.get("timestamp_max_us"),
        "telemetry_duration_s": telemetry_stats.get("timestamp_duration_s"),
        "telemetry_median_interval_us": telemetry_stats.get("median_interval_us"),
        "telemetry_median_frequency_hz": telemetry_stats.get(
            "median_frequency_hz"
        ),
        "overlap_start_us": overlap_start,
        "overlap_end_us": overlap_end,
        "overlap_duration_s": overlap_duration_s,
        "gps_overlap_percentage": gps_overlap_percentage,
        "telemetry_overlap_percentage": telemetry_overlap_percentage,
        "exact_timestamp_matches": exact_timestamp_matches,
        "gps_missing_value_percentage": (
            gps_record["missing_value_percentage"] if gps_record else None
        ),
        "telemetry_missing_value_percentage": (
            telemetry_record["missing_value_percentage"] if telemetry_record else None
        ),
        "gps_duplicate_rows": gps_record["duplicate_rows"] if gps_record else None,
        "telemetry_duplicate_rows": (
            telemetry_record["duplicate_rows"] if telemetry_record else None
        ),
    }


def representative_columns(
    record: dict[str, Any], limit: int
) -> list[tuple[str, str, str]]:
    frame = record["frame"]
    return [
        (str(column), str(frame[column].dtype), unit_from_column(str(column)))
        for column in frame.columns[:limit]
    ]


def selected_columns(
    record: dict[str, Any], columns: list[str]
) -> list[tuple[str, str, str]]:
    frame = record["frame"]
    return [
        (column, str(frame[column].dtype), unit_from_column(column))
        for column in columns
        if column in frame.columns
    ]


def format_column_table(columns: list[tuple[str, str, str]]) -> str:
    lines = [
        "| Column | Pandas dtype | Unit |",
        "|---|---|---|",
    ]
    for column, dtype, unit in columns:
        lines.append(f"| `{column}` | `{dtype}` | {unit} |")
    return "\n".join(lines)


def summary_markdown(
    dataset_root: Path,
    gps_dir: Path,
    telemetry_dir: Path,
    report_dir: Path,
    records: list[dict[str, Any]],
    flight_rows: list[dict[str, Any]],
    missing_rows_data: list[dict[str, Any]],
    readme_path: Path,
) -> str:
    gps_records = [record for record in records if record["detected_kind"] == "gps"]
    telemetry_records = [
        record for record in records if record["detected_kind"] == "telemetry"
    ]
    gps_location_count = sum(
        record["source_directory"] == "GPS" for record in records
    )
    telemetry_location_count = sum(
        record["source_directory"] == "telemetry" for record in records
    )
    gps_laps = {record["lap_id"] for record in gps_records if record["lap_id"]}
    telemetry_laps = {
        record["lap_id"] for record in telemetry_records if record["lap_id"]
    }
    gps_only = sorted(gps_laps - telemetry_laps)
    telemetry_only = sorted(telemetry_laps - gps_laps)
    matched = sorted(gps_laps.intersection(telemetry_laps))
    raw_log_count = (
        len(
            [
                path
                for path in (dataset_root / "rawdata").glob("*")
                if path.is_file()
            ]
        )
        if (dataset_root / "rawdata").exists()
        else 0
    )

    readme_text = readme_path.read_text(encoding="utf-8", errors="replace")
    circuit_match = re.search(r"(\d[\d,]* m circuit)", readme_text)
    flight_match = re.search(r"(\d+) flights", readme_text, re.IGNORECASE)
    pitot_match = re.search(
        r"Flights\s+(\d+)[–-](\d+).*?calibrated Pitot", readme_text, re.IGNORECASE
    )

    lap001_gps = next(
        (record for record in gps_records if record["lap_id"] == "001"), None
    )
    lap001_telemetry = next(
        (record for record in telemetry_records if record["lap_id"] == "001"), None
    )
    lap068_csv = next(
        (
            record
            for record in records
            if record["file_name"] == "Lap068.csv"
            and record["source_directory"] == "GPS"
        ),
        None,
    )

    gps_freqs = [
        row["gps_median_frequency_hz"]
        for row in flight_rows
        if row["gps_median_frequency_hz"] is not None
    ]
    telemetry_freqs = [
        row["telemetry_median_frequency_hz"]
        for row in flight_rows
        if row["telemetry_median_frequency_hz"] is not None
    ]
    gps_timestamp_min = min(
        (
            record["timestamp_stats"]["timestamp_min_us"]
            for record in gps_records
            if record["timestamp_stats"]["timestamp_min_us"] is not None
        ),
        default=None,
    )
    gps_timestamp_max = max(
        (
            record["timestamp_stats"]["timestamp_max_us"]
            for record in gps_records
            if record["timestamp_stats"]["timestamp_max_us"] is not None
        ),
        default=None,
    )
    telemetry_timestamp_min = min(
        (
            record["timestamp_stats"]["timestamp_min_us"]
            for record in telemetry_records
            if record["timestamp_stats"]["timestamp_min_us"] is not None
        ),
        default=None,
    )
    telemetry_timestamp_max = max(
        (
            record["timestamp_stats"]["timestamp_max_us"]
            for record in telemetry_records
            if record["timestamp_stats"]["timestamp_max_us"] is not None
        ),
        default=None,
    )
    overlap_rows = [
        row for row in flight_rows if row["overlap_duration_s"] is not None
    ]
    no_overlap_laps = [
        row["lap_id"]
        for row in flight_rows
        if row["overlap_duration_s"] is None
    ]
    empty_gps_laps = [
        row["lap_id"]
        for row in flight_rows
        if row["gps_file"] and row["gps_rows"] == 0
    ]
    exact_match_count = sum(
        row["exact_timestamp_matches"] for row in overlap_rows
    )
    overall_gps_missing = (
        sum(record["missing_value_percentage"] * record["row_count"] * record["column_count"] for record in gps_records)
        / sum(record["row_count"] * record["column_count"] for record in gps_records)
        if gps_records
        else 0.0
    )
    overall_telemetry_missing = (
        sum(record["missing_value_percentage"] * record["row_count"] * record["column_count"] for record in telemetry_records)
        / sum(record["row_count"] * record["column_count"] for record in telemetry_records)
        if telemetry_records
        else 0.0
    )
    missing_df = pd.DataFrame(missing_rows_data)
    nonzero_missing = missing_df.loc[missing_df["missing_count"] > 0]
    missing_concentration = (
        nonzero_missing.groupby(["column", "unit"], as_index=False)
        .agg(
            files=("file_name", "nunique"),
            missing_count=("missing_count", "sum"),
            max_file_percentage=("missing_percentage", "max"),
        )
        .sort_values(
            ["missing_count", "max_file_percentage"], ascending=False
        )
    )

    lines = [
        "# Dataset Inspection Summary",
        "",
        "## Scope and source",
        "",
        f"- Dataset root: `{dataset_root}`",
        f"- GPS source directory: `{gps_dir}`",
        f"- Telemetry source directory: `{telemetry_dir}`",
        f"- Report directory: `{report_dir}`",
        "- Source files were read-only; no original data was modified.",
        "- Flights were inspected independently; no flights were combined.",
        "",
        "## README documentation",
        "",
        f"- Circuit: {circuit_match.group(1) if circuit_match else 'not extracted'}",
        f"- Published flight count: {flight_match.group(1) if flight_match else 'not extracted'}",
        (
            f"- Pitot caveat: Flights {pitot_match.group(1)}-{pitot_match.group(2)} "
            "were performed without a calibrated Pitot tube."
            if pitot_match
            else "- Pitot caveat: not extracted"
        ),
        "- README describes grouped CSV files as one CSV per flight and notes that "
        "the files open as one sheet in Excel.",
        "",
        "## File counts and Lap matching",
        "",
        f"- Files found in GPS source directory: {gps_location_count}",
        f"- Files found in telemetry source directory: {telemetry_location_count}",
        f"- Schema-classified GPS recordings: {len(gps_records)}",
        f"- Schema-classified telemetry recordings: {len(telemetry_records)}",
        f"- Raw log files in `rawdata`: {raw_log_count}",
        f"- Matched Lap identifiers: {len(matched)}",
        f"- GPS-only Lap identifiers: {', '.join(gps_only) if gps_only else 'none'}",
        (
            f"- Telemetry-only Lap identifiers: "
            f"{', '.join(telemetry_only) if telemetry_only else 'none'}"
        ),
        "",
        "The schema classifier uses GPS and telemetry column markers. "
        "`Lap068.csv` was found in the GPS directory but its columns classify it "
        "as telemetry; it is therefore counted as telemetry and matched to "
        "`Lap068_gps.csv`.",
        "",
        "## Timestamp, sampling and overlap",
        "",
        (
            f"- GPS median sampling frequency across flights: "
            f"{pd.Series(gps_freqs).median():.6f} Hz"
            if gps_freqs
            else "- GPS median sampling frequency: unavailable"
        ),
        (
            f"- Telemetry median sampling frequency across flights: "
            f"{pd.Series(telemetry_freqs).median():.6f} Hz"
            if telemetry_freqs
            else "- Telemetry median sampling frequency: unavailable"
        ),
        (
            f"- GPS timestamp range: {gps_timestamp_min:.0f} to "
            f"{gps_timestamp_max:.0f} us"
            if gps_timestamp_min is not None and gps_timestamp_max is not None
            else "- GPS timestamp range: unavailable"
        ),
        (
            f"- Telemetry timestamp range: {telemetry_timestamp_min:.0f} to "
            f"{telemetry_timestamp_max:.0f} us"
            if telemetry_timestamp_min is not None
            and telemetry_timestamp_max is not None
            else "- Telemetry timestamp range: unavailable"
        ),
        f"- Matched recordings with a calculable time-range overlap: {len(overlap_rows)}",
        (
            f"- Exact timestamp matches across all matched recordings: "
            f"{exact_match_count}"
        ),
        (
            f"- Matched recordings without a calculable overlap: "
            f"{', '.join(no_overlap_laps) if no_overlap_laps else 'none'}"
        ),
        (
            f"- GPS files with zero data rows: "
            f"{', '.join(empty_gps_laps) if empty_gps_laps else 'none'}"
        ),
        "",
        "Sampling frequency is the reciprocal of the median positive timestamp "
        "difference. Timestamp values remain in microseconds in report columns;",
        "duration is derived in seconds for readability.",
        "",
        "## Missing values and duplicate records",
        "",
        (
            f"- GPS overall missing-value percentage: "
            f"{overall_gps_missing:.6f}%"
        ),
        (
            f"- Telemetry overall missing-value percentage: "
            f"{overall_telemetry_missing:.6f}%"
        ),
        (
            f"- GPS duplicate rows (excluding first occurrence): "
            f"{sum(record['duplicate_rows'] for record in gps_records)}"
        ),
        (
            f"- Telemetry duplicate rows (excluding first occurrence): "
            f"{sum(record['duplicate_rows'] for record in telemetry_records)}"
        ),
        "",
        "`missing_values.csv` contains every file-column missing count and percentage.",
        "`flight_summary.csv` contains per-Lap duplicate and missing-value summaries.",
        "",
    ]
    if not missing_concentration.empty:
        lines.extend(
            [
                "### Missing-value concentration",
                "",
            ]
        )
        for row in missing_concentration.head(5).itertuples(index=False):
            lines.append(
                f"- `{row.column}` ({row.unit}): {row.missing_count} missing "
                f"values across {row.files} file(s); largest file percentage "
                f"{row.max_file_percentage:.6f}%."
            )
        lines.append("")

    if lap001_gps:
        lines.extend(
            [
                "## Representative GPS columns (Lap001)",
                "",
                format_column_table(representative_columns(lap001_gps, 16)),
                "",
            ]
        )
    if lap001_telemetry:
        telemetry_columns = [
            "time (us)",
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
            "accVib",
            "attitude[0]",
            "attitude[1]",
            "attitude[2]",
            "navEPH",
            "navEPV",
            "navPos[0]",
            "navVel[0]",
            "energyCumulative (mAh)",
            "flightModeFlags (flags)",
            "stateFlags (flags)",
            "failsafePhase (flags)",
            "wind[0]",
            "IMUTemperature",
            "baroTemperature",
            "escRPM",
            "escTemperature",
            "activeWpNumber",
        ]
        lines.extend(
            [
                "## Representative telemetry columns (Lap001)",
                "",
                format_column_table(
                    selected_columns(lap001_telemetry, telemetry_columns)
                ),
                "",
            ]
        )

    lines.extend(
        [
            "## Potentially useful anomaly-detection parameters",
            "",
            "These candidates are based on observed column names and are not labels "
            "or model features:",
            "",
            "- GPS: `GPS_fixType`, `GPS_numSat`, `GPS_hdop`, `GPS_eph`, `GPS_epv`, "
            "`GPS_speed (m/s)`, `GPS_ground_course`, `GPS_altitude`, "
            "`GPS_coord[0]`, `GPS_coord[1]`, and `GPS_velned[0..2]`.",
            "- Navigation: `navEPH`, `navEPV`, `navPos[0..2]`, `navVel[0..2]`, "
            "`navTgtVel[0..2]`, `navTgtPos[0..2]`, and `navAcc[0..2]`.",
            "- Attitude/control: `attitude[0..2]`, `gyroADC[0..2]`, "
            "`gyroRaw[0..2]`, `accSmooth[0..2]`, `accVib`, `axisRate[0..2]`, "
            "`motor[0]`, and `servo[0..15]`.",
            "- Power/health: `vbat (V)`, `amperage (A)`, `sagCompensatedVBat`, "
            "`powerSupplyImpedance`, `energyCumulative (mAh)`, `hwHealthStatus`, "
            "`rxSignalReceived`, `rxFlightChannelsValid`, `escRPM`, and "
            "`escTemperature`.",
            "- Environment: `wind[0..2]`, `BaroAlt (cm)`, `IMUTemperature`, "
            "`baroTemperature`, and `rssi`.",
            "- State/fault indicators: `flightModeFlags (flags)`, "
            "`stateFlags (flags)`, `failsafePhase (flags)`, `navState`, "
            "`navFlags`, and `activeWpNumber`.",
            "",
            "## Important script sections",
            "",
            "- `read_table`: selects `pandas.read_csv` or `pandas.read_excel` by "
            "extension.",
            "- `detect_schema`: identifies GPS/telemetry using observed column markers.",
            "- `timestamp_statistics`: converts timestamps numerically, computes "
            "ranges, positive intervals and median sampling frequency.",
            "- `missing_rows`: creates one missing-value row per file-column.",
            "- `flight_row`: keeps each Lap separate and calculates timestamp-range "
            "overlap plus exact timestamp intersections.",
            "- `summary_markdown`: summarizes README facts and observed data without "
            "training a model or combining flights.",
            "",
            "## Generated files",
            "",
            "- `file_inventory.csv`: one row per discovered GPS/telemetry file.",
            "- `missing_values.csv`: one row per file-column.",
            "- `flight_summary.csv`: one row per Lap identifier.",
            "- `dataset_summary.md`: this report.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    gps_dir = resolve_input_dir(dataset_root, args.gps_dir, "processed/GPS").resolve()
    telemetry_dir = resolve_input_dir(
        dataset_root, args.telemetry_dir, "processed/telemetry"
    ).resolve()
    report_dir = args.report_dir.resolve()

    if not gps_dir.exists():
        raise FileNotFoundError(f"GPS directory not found: {gps_dir}")
    if not telemetry_dir.exists():
        raise FileNotFoundError(f"Telemetry directory not found: {telemetry_dir}")

    report_dir.mkdir(parents=True, exist_ok=True)
    source_paths = [
        (path, "GPS")
        for path in sorted(gps_dir.iterdir())
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    source_paths.extend(
        (path, "telemetry")
        for path in sorted(telemetry_dir.iterdir())
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    records = [analyze_file(path, source) for path, source in source_paths]
    gps_records = [record for record in records if record["detected_kind"] == "gps"]
    telemetry_records = [
        record for record in records if record["detected_kind"] == "telemetry"
    ]
    gps_by_lap = {
        record["lap_id"]: record for record in gps_records if record["lap_id"]
    }
    telemetry_by_lap = {
        record["lap_id"]: record
        for record in telemetry_records
        if record["lap_id"]
    }
    all_laps = sorted(set(gps_by_lap).union(telemetry_by_lap))
    flight_rows = [
        flight_row(lap, gps_by_lap.get(lap), telemetry_by_lap.get(lap))
        for lap in all_laps
    ]
    missing_rows_data = [
        row for record in records for row in missing_rows(record)
    ]

    pd.DataFrame([file_inventory_row(record) for record in records]).to_csv(
        report_dir / "file_inventory.csv", index=False
    )
    pd.DataFrame(missing_rows_data).to_csv(
        report_dir / "missing_values.csv", index=False
    )
    pd.DataFrame(flight_rows).to_csv(
        report_dir / "flight_summary.csv", index=False
    )

    readme_path = dataset_root / "Readme" / "Readme.md"
    if not readme_path.exists():
        readme_path = dataset_root / "Readme" / "Readme.txt"
    if not readme_path.exists():
        raise FileNotFoundError(f"README not found under {dataset_root / 'Readme'}")
    (report_dir / "dataset_summary.md").write_text(
        summary_markdown(
            dataset_root,
            gps_dir,
            telemetry_dir,
            report_dir,
            records,
            flight_rows,
            missing_rows_data,
            readme_path,
        ),
        encoding="utf-8",
    )

    print(f"Inspected {len(records)} files across {len(all_laps)} Lap identifiers.")
    print(f"Reports written to: {report_dir}")


if __name__ == "__main__":
    main()
