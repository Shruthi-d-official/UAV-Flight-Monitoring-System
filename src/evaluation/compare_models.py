"""Compare Isolation Forest and LSTM autoencoder predictions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREDICTION_ROOT = PROJECT_ROOT / "data" / "processed" / "predictions"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "model_comparison"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Isolation Forest and LSTM predictions."
    )
    parser.add_argument(
        "--prediction-root",
        type=Path,
        default=DEFAULT_PREDICTION_ROOT,
        help="Directory containing prediction Parquet files.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Directory for model-comparison reports.",
    )
    return parser.parse_args()


def markdown_report(
    comparison: pd.DataFrame,
    flight_comparison: pd.DataFrame,
    report_dir: Path,
) -> str:
    agreement = int(comparison["both_anomaly"].sum())
    both_normal = int(comparison["both_normal"].sum())
    if_only = int(comparison["isolation_only"].sum())
    lstm_only = int(comparison["lstm_only"].sum())
    total = len(comparison)
    highest = flight_comparison.sort_values(
        "agreement_percentage", ascending=False
    ).head(10)

    return "\n".join(
        [
            "# Model Comparison Report",
            "",
            "## Scope",
            "",
            f"- Report directory: `{report_dir}`",
            "- The comparison uses observations with both model predictions.",
            "- No verified anomaly labels are available.",
            "- Agreement does not prove either model is correct.",
            "",
            "## Overall comparison",
            "",
            f"- Shared observations: {total}",
            f"- Both models flag: {agreement}",
            f"- Both models normal: {both_normal}",
            f"- Isolation Forest only: {if_only}",
            f"- LSTM only: {lstm_only}",
            f"- Exact agreement percentage: "
            f"{(agreement + both_normal) / total * 100:.3f}%",
            "",
            "## Interpretation",
            "",
            "- Isolation Forest detects unusual static feature combinations.",
            "- LSTM autoencoder detects unusual temporal reconstruction patterns.",
            "- Agreement strengthens evidence of unusual behavior but does not "
            "confirm a fault.",
            "- Disagreement can reflect different model perspectives.",
            "",
            "## Highest flight-wise agreement",
            "",
            *[
                f"- Lap{row.lap_id}: "
                f"{row.agreement_percentage:.3f}% "
                f"({row.agreement_count}/{row.rows})"
                for row in highest.itertuples(index=False)
            ],
            "",
            "## Generated files",
            "",
            "- `model_comparison.csv`: one row per shared observation.",
            "- `flight_model_comparison.csv`: per-Lap agreement summary.",
            "- `model_comparison_report.md`: this report.",
            "",
        ]
    )


def main() -> None:
    args = parse_args()
    prediction_root = args.prediction_root.resolve()
    report_dir = args.report_dir.resolve()
    report_dir.mkdir(parents=True, exist_ok=True)

    isolation = pd.read_parquet(
        prediction_root / "isolation_forest_predictions.parquet"
    )
    lstm = pd.read_parquet(
        prediction_root / "lstm_autoencoder_predictions.parquet"
    )

    isolation = isolation.rename(
        columns={
            "anomaly_score": "isolation_anomaly_score",
            "anomaly_flag": "isolation_anomaly_flag",
        }
    )
    lstm = lstm.rename(
        columns={
            "reconstruction_error": "lstm_reconstruction_error",
            "anomaly_flag": "lstm_anomaly_flag",
        }
    )

    comparison = isolation.merge(
        lstm,
        on=["lap_id", "timestamp_us"],
        how="inner",
        validate="one_to_one",
    )
    comparison["both_anomaly"] = (
        (comparison["isolation_anomaly_flag"] == 1)
        & (comparison["lstm_anomaly_flag"] == 1)
    ).astype(int)
    comparison["both_normal"] = (
        (comparison["isolation_anomaly_flag"] == 0)
        & (comparison["lstm_anomaly_flag"] == 0)
    ).astype(int)
    comparison["isolation_only"] = (
        (comparison["isolation_anomaly_flag"] == 1)
        & (comparison["lstm_anomaly_flag"] == 0)
    ).astype(int)
    comparison["lstm_only"] = (
        (comparison["isolation_anomaly_flag"] == 0)
        & (comparison["lstm_anomaly_flag"] == 1)
    ).astype(int)

    flight_rows = []
    for lap_id, group in comparison.groupby("lap_id", sort=True):
        agreement_count = int(
            group["both_anomaly"].sum() + group["both_normal"].sum()
        )
        flight_rows.append(
            {
                "lap_id": lap_id,
                "rows": len(group),
                "agreement_count": agreement_count,
                "agreement_percentage": agreement_count / len(group) * 100,
                "both_anomaly": int(group["both_anomaly"].sum()),
                "both_normal": int(group["both_normal"].sum()),
                "isolation_only": int(group["isolation_only"].sum()),
                "lstm_only": int(group["lstm_only"].sum()),
            }
        )
    flight_comparison = pd.DataFrame(flight_rows)

    comparison.to_csv(
        report_dir / "model_comparison.csv", index=False
    )
    flight_comparison.to_csv(
        report_dir / "flight_model_comparison.csv", index=False
    )
    (report_dir / "model_comparison_report.md").write_text(
        markdown_report(comparison, flight_comparison, report_dir),
        encoding="utf-8",
    )

    print(
        f"Compared {len(comparison)} shared observations across "
        f"{len(flight_comparison)} flights."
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
        print(f"Model comparison failed: {error}", file=sys.stderr)
        raise SystemExit(1)
