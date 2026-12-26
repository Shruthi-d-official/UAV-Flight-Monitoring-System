"""Run exploratory data analysis on processed UAV recordings.

The script reads per-Lap processed CSV files, performs flight-wise statistics,
and writes reports and plots without modifying source data.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "eda"

TELEMETRY_PARAMETERS = [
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
    "navVel[0]",
    "navVel[1]",
    "navVel[2]",
    "navAcc[0]",
    "navAcc[1]",
    "navAcc[2]",
    "wind[0]",
    "wind[1]",
    "wind[2]",
    "energyCumulative (mAh)",
    "escRPM",
    "escTemperature",
]

GPS_PARAMETERS = [
    "GPS_numSat",
    "GPS_coord[0]",
    "GPS_coord[1]",
    "GPS_altitude",
    "GPS_speed (m/s)",
    "GPS_ground_course",
    "GPS_hdop",
    "GPS_eph",
    "GPS_epv",
    "GPS_velned[0]",
    "GPS_velned[1]",
    "GPS_velned[2]",
]

ALIGNED_PARAMETERS = [
    "GPS_speed (m/s)",
    "GPS_altitude",
    "vbat (V)",
    "amperage (A)",
    "BaroAlt (cm)",
    "attitude[0]",
    "attitude[1]",
    "attitude[2]",
    "navVel[0]",
    "navVel[1]",
    "navVel[2]",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run flight-wise EDA on processed UAV recordings."
    )
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=DEFAULT_PROCESSED_ROOT,
        help="Processed root containing telemetry, gps, and aligned directories.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Directory for EDA reports and plots.",
    )
    parser.add_argument(
        "--representative-lap",
        default="001",
        help="Lap ID used for detailed representative plots.",
    )
    return parser.parse_args()


def read_recordings(processed_root: Path) -> tuple[
    dict[str, pd.DataFrame],
    dict[str, pd.DataFrame],
    dict[str, pd.DataFrame],
    list[dict[str, str]],
]:
    recordings: dict[str, dict[str, pd.DataFrame]] = {
        "telemetry": {},
        "gps": {},
        "aligned": {},
    }
    errors: list[dict[str, str]] = []

    for kind in ("telemetry", "gps", "aligned"):
        directory = processed_root / kind
        if not directory.exists():
            errors.append(
                {"file": str(directory), "error": "Processed directory not found."}
            )
            continue

        for path in sorted(directory.glob("*.csv")):
            lap_match = path.name.replace("Lap", "").replace("_gps", "")
            lap_match = lap_match.replace("_aligned", "").replace(".csv", "")
            if not lap_match.isdigit():
                errors.append(
                    {"file": str(path), "error": "Lap ID cannot be parsed."}
                )
                continue
            lap_id = lap_match.zfill(3)
            try:
                recordings[kind][lap_id] = pd.read_csv(path, low_memory=False)
            except (
                OSError,
                UnicodeError,
                pd.errors.ParserError,
                pd.errors.EmptyDataError,
                ValueError,
            ) as error:
                errors.append({"file": str(path), "error": str(error)})

    return (
        recordings["telemetry"],
        recordings["gps"],
        recordings["aligned"],
        errors,
    )


def timestamp_series(frame: pd.DataFrame) -> pd.Series:
    if "time (us)" in frame.columns:
        return pd.to_numeric(frame["time (us)"], errors="coerce")
    if "gps_time_us" in frame.columns:
        return pd.to_numeric(frame["gps_time_us"], errors="coerce")
    return pd.Series(dtype=float)


def duration_seconds(frame: pd.DataFrame) -> float:
    timestamp = timestamp_series(frame).dropna()
    if timestamp.empty:
        return float("nan")
    return float((timestamp.max() - timestamp.min()) / 1_000_000)


def flight_summary(
    lap_id: str,
    kind: str,
    frame: pd.DataFrame,
) -> dict[str, Any]:
    timestamp = timestamp_series(frame)
    missing_count = int(frame.isna().sum().sum())
    cell_count = int(frame.size)
    return {
        "lap_id": lap_id,
        "recording_type": kind,
        "rows": len(frame),
        "columns": len(frame.columns),
        "duration_seconds": duration_seconds(frame),
        "timestamp_min_us": float(timestamp.min()) if timestamp.notna().any() else None,
        "timestamp_max_us": float(timestamp.max()) if timestamp.notna().any() else None,
        "missing_value_count": missing_count,
        "missing_value_percentage": (
            missing_count / cell_count * 100 if cell_count else 0.0
        ),
        "duplicate_timestamp_count": int(
            timestamp.duplicated(keep="first").sum()
        ),
    }


def descriptive_statistics(
    lap_id: str,
    kind: str,
    frame: pd.DataFrame,
    parameters: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for column in parameters:
        if column not in frame.columns:
            continue
        numeric = pd.to_numeric(frame[column], errors="coerce")
        valid = numeric.dropna()
        rows.append(
            {
                "lap_id": lap_id,
                "recording_type": kind,
                "parameter": column,
                "count": int(valid.count()),
                "missing_count": int(numeric.isna().sum()),
                "mean": float(valid.mean()) if not valid.empty else np.nan,
                "median": float(valid.median()) if not valid.empty else np.nan,
                "std": float(valid.std()) if len(valid) > 1 else np.nan,
                "min": float(valid.min()) if not valid.empty else np.nan,
                "q1": float(valid.quantile(0.25)) if not valid.empty else np.nan,
                "q3": float(valid.quantile(0.75)) if not valid.empty else np.nan,
                "max": float(valid.max()) if not valid.empty else np.nan,
            }
        )
    return rows


def missing_value_report(
    lap_id: str,
    kind: str,
    frame: pd.DataFrame,
) -> list[dict[str, Any]]:
    rows = []
    missing = frame.isna().sum()
    for column in frame.columns:
        count = int(missing[column])
        rows.append(
            {
                "lap_id": lap_id,
                "recording_type": kind,
                "column": str(column),
                "missing_count": count,
                "row_count": len(frame),
                "missing_percentage": (
                    count / len(frame) * 100 if len(frame) else 0.0
                ),
            }
        )
    return rows


def outlier_report(
    lap_id: str,
    kind: str,
    frame: pd.DataFrame,
    parameters: list[str],
) -> list[dict[str, Any]]:
    rows = []
    for column in parameters:
        if column not in frame.columns:
            continue
        numeric = pd.to_numeric(frame[column], errors="coerce")
        valid = numeric.dropna()
        if valid.empty:
            continue
        q1 = float(valid.quantile(0.25))
        q3 = float(valid.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = int(((numeric < lower) | (numeric > upper)).sum())
        rows.append(
            {
                "lap_id": lap_id,
                "recording_type": kind,
                "parameter": column,
                "lower_bound": lower,
                "upper_bound": upper,
                "outlier_count": outlier_count,
                "outlier_percentage": (
                    outlier_count / len(valid) * 100 if len(valid) else 0.0
                ),
            }
        )
    return rows


def save_plot(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def create_plots(
    report_dir: Path,
    representative_lap: str,
    telemetry: dict[str, pd.DataFrame],
    gps: dict[str, pd.DataFrame],
    aligned: dict[str, pd.DataFrame],
    summaries: pd.DataFrame,
) -> None:
    plot_dir = report_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    telemetry_frame = telemetry.get(representative_lap)
    gps_frame = gps.get(representative_lap)
    aligned_frame = aligned.get(representative_lap)

    if telemetry_frame is not None:
        selected = [
            column
            for column in [
                "vbat (V)",
                "amperage (A)",
                "BaroAlt (cm)",
                "rssi",
                "accVib",
            ]
            if column in telemetry_frame.columns
        ]
        numeric = telemetry_frame[selected].apply(pd.to_numeric, errors="coerce")
        if selected:
            fig, axes = plt.subplots(
                len(selected), 1, figsize=(12, 3 * len(selected)), sharex=True
            )
            if len(selected) == 1:
                axes = [axes]
            for ax, column in zip(axes, selected):
                ax.plot(
                    telemetry_frame["timestamp_seconds"],
                    numeric[column],
                    linewidth=0.8,
                )
                ax.set_ylabel(column)
                ax.grid(alpha=0.3)
            axes[-1].set_xlabel("Timestamp (seconds)")
            fig.suptitle(f"Lap{representative_lap} telemetry time series")
            save_plot(fig, plot_dir / "telemetry_timeseries.png")

            fig, ax = plt.subplots(figsize=(12, 6))
            numeric.plot(kind="box", ax=ax)
            ax.set_title(f"Lap{representative_lap} telemetry boxplots")
            ax.set_ylabel("Original units")
            ax.tick_params(axis="x", rotation=45)
            save_plot(fig, plot_dir / "telemetry_boxplots.png")

            fig, axes = plt.subplots(
                2,
                3,
                figsize=(15, 9),
            )
            axes = axes.ravel()
            histogram_columns = selected[:6]
            for ax, column in zip(axes, histogram_columns):
                numeric[column].dropna().hist(ax=ax, bins=40)
                ax.set_title(column)
                ax.grid(alpha=0.2)
            for ax in axes[len(histogram_columns):]:
                ax.axis("off")
            fig.suptitle(f"Lap{representative_lap} telemetry histograms")
            save_plot(fig, plot_dir / "telemetry_histograms.png")

            correlation_columns = [
                column
                for column in TELEMETRY_PARAMETERS
                if column in telemetry_frame.columns
            ]
            correlation = telemetry_frame[correlation_columns].apply(
                pd.to_numeric, errors="coerce"
            ).corr()
            fig, ax = plt.subplots(figsize=(16, 13))
            sns.heatmap(correlation, cmap="coolwarm", center=0, ax=ax)
            ax.set_title(f"Lap{representative_lap} telemetry correlations")
            save_plot(fig, plot_dir / "telemetry_correlation_heatmap.png")

    if gps_frame is not None:
        selected = [
            column
            for column in ["GPS_speed (m/s)", "GPS_altitude"]
            if column in gps_frame.columns
        ]
        if selected:
            numeric = gps_frame[selected].apply(pd.to_numeric, errors="coerce")
            fig, axes = plt.subplots(
                len(selected), 1, figsize=(12, 3 * len(selected)), sharex=True
            )
            if len(selected) == 1:
                axes = [axes]
            for ax, column in zip(axes, selected):
                ax.plot(
                    gps_frame["timestamp_seconds"],
                    numeric[column],
                    linewidth=0.8,
                )
                ax.set_ylabel(column)
                ax.grid(alpha=0.3)
            axes[-1].set_xlabel("Timestamp (seconds)")
            fig.suptitle(f"Lap{representative_lap} GPS time series")
            save_plot(fig, plot_dir / "gps_timeseries.png")

    if aligned_frame is not None:
        if {"GPS_speed (m/s)", "navVel[0]"}.issubset(
            aligned_frame.columns
        ):
            gps_speed = pd.to_numeric(
                aligned_frame["GPS_speed (m/s)"], errors="coerce"
            )
            nav_velocity = pd.to_numeric(
                aligned_frame["navVel[0]"], errors="coerce"
            )
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.scatter(gps_speed, nav_velocity, s=8, alpha=0.35)
            ax.set_xlabel("GPS speed (m/s)")
            ax.set_ylabel("Telemetry navVel[0]")
            ax.set_title(f"Lap{representative_lap} aligned GPS/telemetry comparison")
            ax.grid(alpha=0.3)
            save_plot(fig, plot_dir / "aligned_comparison.png")

    if not summaries.empty:
        telemetry_summary = summaries[
            summaries["recording_type"] == "telemetry"
        ]
        if not telemetry_summary.empty:
            fig, ax = plt.subplots(figsize=(10, 6))
            telemetry_summary["duration_seconds"].dropna().hist(
                ax=ax, bins=30
            )
            ax.set_xlabel("Flight duration (seconds)")
            ax.set_ylabel("Number of flights")
            ax.set_title("Telemetry flight duration distribution")
            save_plot(fig, plot_dir / "flight_duration_histogram.png")

            fig, ax = plt.subplots(figsize=(10, 6))
            telemetry_summary["rows"].hist(ax=ax, bins=30)
            ax.set_xlabel("Telemetry rows")
            ax.set_ylabel("Number of flights")
            ax.set_title("Telemetry record count distribution")
            save_plot(fig, plot_dir / "record_count_histogram.png")


def markdown_report(
    processed_root: Path,
    report_dir: Path,
    summaries: pd.DataFrame,
    descriptive: pd.DataFrame,
    outliers: pd.DataFrame,
    errors: list[dict[str, str]],
) -> str:
    telemetry = summaries[summaries["recording_type"] == "telemetry"]
    gps = summaries[summaries["recording_type"] == "gps"]
    aligned = summaries[summaries["recording_type"] == "aligned"]

    duration_median = (
        float(telemetry["duration_seconds"].median())
        if not telemetry.empty
        else float("nan")
    )
    duration_min = (
        float(telemetry["duration_seconds"].min())
        if not telemetry.empty
        else float("nan")
    )
    duration_max = (
        float(telemetry["duration_seconds"].max())
        if not telemetry.empty
        else float("nan")
    )
    total_outliers = int(outliers["outlier_count"].sum())
    highest_outlier = (
        outliers.sort_values("outlier_count", ascending=False)
        .head(10)
        .to_dict("records")
        if not outliers.empty
        else []
    )

    lines = [
        "# Exploratory Data Analysis Report",
        "",
        "## Scope",
        "",
        f"- Processed data root: `{processed_root}`",
        f"- EDA report directory: `{report_dir}`",
        "- Each flight was analyzed independently.",
        "- No source files were modified.",
        "- No missing values were interpolated.",
        "- No anomaly labels or machine-learning models were created.",
        "",
        "## Dataset counts",
        "",
        f"- Telemetry recordings analyzed: {len(telemetry)}",
        f"- GPS recordings analyzed: {len(gps)}",
        f"- Aligned recordings analyzed: {len(aligned)}",
        f"- Descriptive statistic rows: {len(descriptive)}",
        f"- IQR outlier rows: {len(outliers)}",
        "",
        "## Flight duration and record counts",
        "",
        (
            f"- Telemetry duration range: {duration_min:.3f} to "
            f"{duration_max:.3f} seconds."
            if pd.notna(duration_min)
            else "- Telemetry duration range: unavailable."
        ),
        (
            f"- Median telemetry duration: {duration_median:.3f} seconds."
            if pd.notna(duration_median)
            else "- Median telemetry duration: unavailable."
        ),
        (
            f"- Telemetry row range: {int(telemetry['rows'].min())} to "
            f"{int(telemetry['rows'].max())}."
            if not telemetry.empty
            else "- Telemetry row range: unavailable."
        ),
        (
            f"- GPS row range: {int(gps['rows'].min())} to "
            f"{int(gps['rows'].max())}."
            if not gps.empty
            else "- GPS row range: unavailable."
        ),
        "",
        "## Missing values",
        "",
        f"- Telemetry missing values: "
        f"{int(telemetry['missing_value_count'].sum())}",
        f"- GPS missing values: {int(gps['missing_value_count'].sum())}",
        f"- Aligned missing values: "
        f"{int(aligned['missing_value_count'].sum())}",
        "",
        "The missing-value report contains one row per Lap and column.",
        "Missing `flightModeFlags (flags)` values remain unchanged.",
        "",
        "## Outlier identification",
        "",
        "Outliers are identified using the Tukey IQR rule "
        "(Q1 - 1.5*IQR and Q3 + 1.5*IQR).",
        "",
        f"- Total IQR outlier observations: {total_outliers}",
        "",
    ]

    if highest_outlier:
        lines.append("Highest outlier counts:")
        lines.append("")
        for row in highest_outlier:
            lines.append(
                f"- Lap{row['lap_id']} {row['recording_type']} "
                f"`{row['parameter']}`: {row['outlier_count']} "
                f"({row['outlier_percentage']:.3f}%)."
            )
        lines.append("")

    if errors:
        lines.append("## Source errors")
        lines.append("")
        for error in errors:
            lines.append(f"- `{error['file']}`: {error['error']}")
        lines.append("")

    lines.extend(
        [
            "## Generated outputs",
            "",
            "- `flight_summary.csv`: flight-wise duration, row counts, and "
            "missing-value summary.",
            "- `descriptive_statistics.csv`: mean, median, standard deviation, "
            "minimum, quartiles, and maximum per Lap and parameter.",
            "- `missing_values.csv`: missing count and percentage per Lap, "
            "recording type, and column.",
            "- `outliers.csv`: IQR outlier counts and bounds per Lap and "
            "parameter.",
            "- `correlation_matrix.csv`: representative Lap001 telemetry "
            "correlation matrix.",
            "- `plots/`: histograms, boxplots, time-series plots, correlation "
            "heatmap, and aligned GPS/telemetry comparison.",
            "",
            "## Interpretation limits",
            "",
            "- Correlations describe association, not causation.",
            "- IQR outliers are unusual observations, not confirmed faults.",
            "- The aligned comparison uses nearest timestamp matches and does "
            "not imply exact sensor synchronization.",
            "- Lap033–Lap040 are telemetry-only.",
            "- Lap068 GPS is not included in GPS/aligned EDA because it has "
            "only five rows.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    processed_root = args.processed_root.resolve()
    report_dir = args.report_dir.resolve()
    report_dir.mkdir(parents=True, exist_ok=True)

    telemetry, gps, aligned, errors = read_recordings(processed_root)
    representative_lap = args.representative_lap.zfill(3)

    summaries: list[dict[str, Any]] = []
    descriptive_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    outlier_rows: list[dict[str, Any]] = []

    for kind, recordings, parameters in (
        ("telemetry", telemetry, TELEMETRY_PARAMETERS),
        ("gps", gps, GPS_PARAMETERS),
        ("aligned", aligned, ALIGNED_PARAMETERS),
    ):
        for lap_id, frame in sorted(recordings.items()):
            summaries.append(flight_summary(lap_id, kind, frame))
            descriptive_rows.extend(
                descriptive_statistics(lap_id, kind, frame, parameters)
            )
            missing_rows.extend(missing_value_report(lap_id, kind, frame))
            outlier_rows.extend(
                outlier_report(lap_id, kind, frame, parameters)
            )

    summary_df = pd.DataFrame(summaries)
    descriptive_df = pd.DataFrame(descriptive_rows)
    missing_df = pd.DataFrame(missing_rows)
    outlier_df = pd.DataFrame(outlier_rows)

    summary_df.to_csv(report_dir / "flight_summary.csv", index=False)
    descriptive_df.to_csv(
        report_dir / "descriptive_statistics.csv", index=False
    )
    missing_df.to_csv(report_dir / "missing_values.csv", index=False)
    outlier_df.to_csv(report_dir / "outliers.csv", index=False)

    representative = telemetry.get(representative_lap)
    if representative is not None:
        correlation_columns = [
            column
            for column in TELEMETRY_PARAMETERS
            if column in representative.columns
        ]
        correlation = representative[correlation_columns].apply(
            pd.to_numeric, errors="coerce"
        ).corr()
        correlation.to_csv(report_dir / "correlation_matrix.csv")

    create_plots(
        report_dir,
        representative_lap,
        telemetry,
        gps,
        aligned,
        summary_df,
    )

    report = markdown_report(
        processed_root,
        report_dir,
        summary_df,
        descriptive_df,
        outlier_df,
        errors,
    )
    (report_dir / "eda_report.md").write_text(report, encoding="utf-8")

    print(
        f"EDA complete: {len(telemetry)} telemetry, {len(gps)} GPS, "
        f"{len(aligned)} aligned recordings."
    )
    print(f"EDA outputs written to: {report_dir}")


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
        print(f"EDA failed: {error}", file=sys.stderr)
        raise SystemExit(1)
