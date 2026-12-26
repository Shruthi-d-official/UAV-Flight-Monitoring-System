"""Evaluate Isolation Forest predictions without verified anomaly labels.

The script reports score distributions, flight and split distributions, and
flagged-versus-unflagged feature differences. It does not claim accuracy.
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
DEFAULT_EXPERIMENT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "isolation_forest"
    / "isolation_forest_experiment.csv"
)
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "model_evaluation"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Isolation Forest predictions."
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
        help="Isolation Forest prediction Parquet file.",
    )
    parser.add_argument(
        "--experiment-file",
        type=Path,
        default=DEFAULT_EXPERIMENT_FILE,
        help="Contamination experiment CSV.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Directory for evaluation reports.",
    )
    return parser.parse_args()


def load_features(model_ready: Path) -> tuple[pd.DataFrame, list[str]]:
    frames = []
    for split in ("train", "validation", "test"):
        frame = pd.read_parquet(model_ready / f"{split}.parquet")
        frames.append(frame)
    feature_columns = json.loads(
        (model_ready / "feature_columns.json").read_text(encoding="utf-8")
    )
    return pd.concat(frames, ignore_index=True), feature_columns


def score_distribution(predictions: pd.DataFrame) -> pd.DataFrame:
    score = predictions["anomaly_score"]
    quantiles = [0.0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1.0]
    rows = []
    for quantile in quantiles:
        rows.append(
            {
                "quantile": quantile,
                "score": float(score.quantile(quantile)),
            }
        )
    rows.append(
        {
            "quantile": "mean",
            "score": float(score.mean()),
        }
    )
    rows.append(
        {
            "quantile": "std",
            "score": float(score.std()),
        }
    )
    return pd.DataFrame(rows)


def split_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split, group in predictions.groupby("split", sort=True):
        rows.append(
            {
                "split": split,
                "observations": len(group),
                "anomaly_count": int(group["anomaly_flag"].sum()),
                "anomaly_percentage": float(
                    group["anomaly_flag"].mean() * 100
                ),
                "mean_anomaly_score": float(group["anomaly_score"].mean()),
                "median_anomaly_score": float(
                    group["anomaly_score"].median()
                ),
            }
        )
    return pd.DataFrame(rows)


def flagged_vs_unflagged(
    features: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    rows = []
    for column in feature_columns:
        flagged = features.loc[
            features["anomaly_flag"] == 1, column
        ].dropna()
        unflagged = features.loc[
            features["anomaly_flag"] == 0, column
        ].dropna()
        if flagged.empty or unflagged.empty:
            continue
        flagged_mean = float(flagged.mean())
        unflagged_mean = float(unflagged.mean())
        pooled_std = float(
            np.sqrt(
                (
                    (len(flagged) - 1) * flagged.var(ddof=1)
                    + (len(unflagged) - 1) * unflagged.var(ddof=1)
                )
                / (len(flagged) + len(unflagged) - 2)
            )
        )
        rows.append(
            {
                "feature": column,
                "flagged_count": len(flagged),
                "unflagged_count": len(unflagged),
                "flagged_mean": flagged_mean,
                "unflagged_mean": unflagged_mean,
                "mean_difference": flagged_mean - unflagged_mean,
                "standardized_mean_difference": (
                    (flagged_mean - unflagged_mean) / pooled_std
                    if pooled_std > 0
                    else np.nan
                ),
                "flagged_median": float(flagged.median()),
                "unflagged_median": float(unflagged.median()),
            }
        )
    return pd.DataFrame(rows)


def markdown_report(
    report_dir: Path,
    predictions: pd.DataFrame,
    score_df: pd.DataFrame,
    split_df: pd.DataFrame,
    flagged_df: pd.DataFrame,
    experiment: pd.DataFrame,
) -> str:
    total = len(predictions)
    anomalies = int(predictions["anomaly_flag"].sum())
    percentage = anomalies / total * 100
    top_differences = flagged_df.sort_values(
        "standardized_mean_difference",
        key=lambda series: series.abs(),
        ascending=False,
    ).head(10)
    sensitivity = experiment.sort_values("contamination")

    lines = [
        "# Isolation Forest Evaluation Report",
        "",
        "## Scope",
        "",
        f"- Report directory: `{report_dir}`",
        "- Predictions are evaluated without verified anomaly labels.",
        "- Accuracy, precision, recall, and F1-score are not reported.",
        "- Potential anomalies are not described as confirmed hardware faults.",
        "",
        "## Overall evaluation",
        "",
        f"- Total observations: {total}",
        f"- Potential anomalies: {anomalies}",
        f"- Potential anomaly percentage: {percentage:.3f}%",
        "",
        "## Score distribution",
        "",
    ]
    for row in score_df.itertuples(index=False):
        lines.append(f"- {row.quantile}: {row.score:.6f}")

    lines.extend(
        [
            "",
            "## Split-wise distribution",
            "",
        ]
    )
    for row in split_df.itertuples(index=False):
        lines.append(
            f"- {row.split}: {row.anomaly_count}/{row.observations} "
            f"potential anomalies ({row.anomaly_percentage:.3f}%)."
        )

    lines.extend(
        [
            "",
            "## Flagged-versus-unflagged feature differences",
            "",
            "The standardized mean difference is a descriptive effect size. "
            "It does not establish causation.",
            "",
        ]
    )
    for row in top_differences.itertuples(index=False):
        lines.append(
            f"- `{row.feature}`: standardized mean difference "
            f"{row.standardized_mean_difference:.3f}; flagged mean "
            f"{row.flagged_mean:.3f}, unflagged mean "
            f"{row.unflagged_mean:.3f}."
        )

    lines.extend(
        [
            "",
            "## Contamination sensitivity",
            "",
        ]
    )
    for row in sensitivity.itertuples(index=False):
        lines.append(
            f"- Contamination {row.contamination:.2f}: "
            f"{row.anomaly_count} anomalies "
            f"({row.anomaly_percentage:.3f}%)."
        )

    lines.extend(
        [
            "",
            "## Evaluation limits",
            "",
            "- The dataset has no verified anomaly labels.",
            "- Feature differences describe the model's flagged population.",
            "- A high anomaly score may reflect unusual but non-faulty behavior.",
            "- Contamination controls the threshold and therefore changes the "
            "number of flags.",
            "",
            "## Generated files",
            "",
            "- `score_distribution.csv`",
            "- `split_summary.csv`",
            "- `flagged_vs_unflagged.csv`",
            "- `evaluation_report.md`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    model_ready = args.model_ready.resolve()
    prediction_file = args.prediction_file.resolve()
    experiment_file = args.experiment_file.resolve()
    report_dir = args.report_dir.resolve()
    report_dir.mkdir(parents=True, exist_ok=True)

    features, feature_columns = load_features(model_ready)
    predictions = pd.read_parquet(prediction_file)
    experiment = pd.read_csv(experiment_file)

    if len(features) != len(predictions):
        raise ValueError(
            "Feature row count does not match prediction row count."
        )
    features = features.reset_index(drop=True)
    predictions = predictions.reset_index(drop=True)
    features["anomaly_flag"] = predictions["anomaly_flag"].astype(int)

    score_df = score_distribution(predictions)
    split_df = split_summary(predictions)
    flagged_df = flagged_vs_unflagged(features, feature_columns)

    score_df.to_csv(report_dir / "score_distribution.csv", index=False)
    split_df.to_csv(report_dir / "split_summary.csv", index=False)
    flagged_df.to_csv(
        report_dir / "flagged_vs_unflagged.csv", index=False
    )

    report = markdown_report(
        report_dir,
        predictions,
        score_df,
        split_df,
        flagged_df,
        experiment,
    )
    (report_dir / "evaluation_report.md").write_text(
        report, encoding="utf-8"
    )

    print(
        f"Evaluation complete: {len(predictions)} observations, "
        f"{int(predictions['anomaly_flag'].sum())} potential anomalies."
    )
    print(f"Evaluation outputs written to: {report_dir}")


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
        print(f"Isolation Forest evaluation failed: {error}", file=sys.stderr)
        raise SystemExit(1)
