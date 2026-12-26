"""Train a small LSTM autoencoder on independent per-flight windows.

The model is trained on training flights only. Validation windows establish a
reconstruction-error threshold. No anomaly labels are created.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_READY = PROJECT_ROOT / "data" / "processed" / "model_ready"
DEFAULT_PREDICTION_ROOT = PROJECT_ROOT / "data" / "processed" / "predictions"
DEFAULT_MODEL_ROOT = PROJECT_ROOT / "models" / "lstm_autoencoder"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "lstm_autoencoder"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an LSTM autoencoder on per-flight windows."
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
        help="Directory for LSTM reports.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=50,
        help="Rows per sequence window.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=25,
        help="Rows between window starts.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Maximum training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Training batch size.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed.",
    )
    return parser.parse_args()


def configure_tensorflow(random_state: int) -> None:
    np.random.seed(random_state)
    tf.keras.utils.set_random_seed(random_state)


def load_model_ready(model_ready: Path) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    list[str],
]:
    train = pd.read_parquet(model_ready / "train.parquet")
    validation = pd.read_parquet(model_ready / "validation.parquet")
    test = pd.read_parquet(model_ready / "test.parquet")
    feature_columns = json.loads(
        (model_ready / "feature_columns.json").read_text(encoding="utf-8")
    )
    return train, validation, test, feature_columns


def create_windows(
    frame: pd.DataFrame,
    feature_columns: list[str],
    window_size: int,
    stride: int,
) -> tuple[np.ndarray, list[tuple[str, int, int]]]:
    windows: list[np.ndarray] = []
    metadata: list[tuple[str, int, int]] = []
    for lap_id, group in frame.groupby("lap_id", sort=True):
        values = group[feature_columns].to_numpy(dtype=np.float32)
        if len(values) < window_size:
            continue
        start = 0
        while start + window_size <= len(values):
            windows.append(values[start : start + window_size])
            metadata.append((str(lap_id), start, start + window_size))
            start += stride
    if not windows:
        raise ValueError("No sequence windows were created.")
    return np.stack(windows), metadata


def build_model(
    window_size: int,
    feature_count: int,
) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(window_size, feature_count))
    encoded = tf.keras.layers.LSTM(
        32,
        activation="tanh",
        return_sequences=False,
    )(inputs)
    repeated = tf.keras.layers.RepeatVector(window_size)(encoded)
    decoded = tf.keras.layers.LSTM(
        32,
        activation="tanh",
        return_sequences=True,
    )(repeated)
    outputs = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Dense(feature_count)
    )(decoded)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
    )
    return model


def window_reconstruction_errors(
    model: tf.keras.Model,
    windows: np.ndarray,
) -> np.ndarray:
    reconstructed = model.predict(windows, verbose=0)
    return np.mean(
        np.square(windows - reconstructed),
        axis=(1, 2),
    )


def row_reconstruction_errors(
    model: tf.keras.Model,
    frame: pd.DataFrame,
    feature_columns: list[str],
    window_size: int,
    stride: int,
) -> pd.DataFrame:
    rows = []
    for lap_id, group in frame.groupby("lap_id", sort=True):
        group = group.sort_values("timestamp_us")
        values = group[feature_columns].to_numpy(dtype=np.float32)
        if len(values) < window_size:
            continue
        windows = []
        starts = []
        start = 0
        while start + window_size <= len(values):
            windows.append(values[start : start + window_size])
            starts.append(start)
            start += stride
        window_array = np.stack(windows)
        reconstructed = model.predict(
            window_array,
            batch_size=1024,
            verbose=0,
        )
        window_errors = np.mean(
            np.square(window_array - reconstructed),
            axis=2,
        )

        error_sum = np.zeros(len(values), dtype=np.float64)
        error_count = np.zeros(len(values), dtype=np.int32)
        for start, row_errors in zip(starts, window_errors):
            error_sum[start : start + window_size] += row_errors
            error_count[start : start + window_size] += 1

        valid = error_count > 0
        output = group.loc[valid, ["lap_id", "timestamp_us"]].copy()
        output["reconstruction_error"] = (
            error_sum[valid] / error_count[valid]
        )
        rows.append(output)

    if not rows:
        raise ValueError("No row-level reconstruction errors were produced.")
    return pd.concat(rows, ignore_index=True)


def markdown_report(
    model_ready: Path,
    prediction_root: Path,
    model_root: Path,
    report_dir: Path,
    history: pd.DataFrame,
    threshold: float,
    predictions: pd.DataFrame,
    flight_summary_df: pd.DataFrame,
) -> str:
    anomaly_count = int(predictions["anomaly_flag"].sum())
    anomaly_percentage = anomaly_count / len(predictions) * 100
    highest = flight_summary_df.sort_values(
        "anomaly_percentage", ascending=False
    ).head(10)

    lines = [
        "# LSTM Autoencoder Report",
        "",
        "## Scope",
        "",
        f"- Model-ready data: `{model_ready}`",
        f"- Prediction output: `{prediction_root}`",
        f"- Model output: `{model_root}`",
        f"- Report directory: `{report_dir}`",
        "- Training used training flights only.",
        "- Windows are independent within each Lap.",
        "- No anomaly labels were created.",
        "",
        "## Model configuration",
        "",
        "- Architecture: 32-unit LSTM encoder and decoder",
        "- Window size: 50 rows",
        "- Stride: 25 rows",
        "- Maximum epochs: 3",
        "- Loss: mean squared reconstruction error",
        "",
        "## Training",
        "",
        f"- Training epochs completed: {len(history)}",
        f"- Final training loss: {history['loss'].iloc[-1]:.6f}",
        (
            f"- Final validation loss: "
            f"{history['val_loss'].iloc[-1]:.6f}"
        ),
        "",
        "## Threshold",
        "",
        f"- Validation threshold: {threshold:.6f}",
        "- The threshold is the 99th percentile of validation-window "
        "reconstruction errors.",
        "",
        "## Prediction results",
        "",
        f"- Observations scored: {len(predictions)}",
        f"- Potential anomalies: {anomaly_count}",
        f"- Potential anomaly percentage: {anomaly_percentage:.3f}%",
        "",
        "## Highest flight-wise anomaly percentages",
        "",
    ]
    for row in highest.itertuples(index=False):
        lines.append(
            f"- Lap{row.lap_id}: {row.anomaly_percentage:.3f}% "
            f"({row.anomaly_count}/{row.rows})"
        )

    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            "- Reconstruction error indicates deviation from learned temporal "
            "patterns.",
            "- The threshold is based on validation data, not verified faults.",
            "- A high reconstruction error does not independently confirm "
            "hardware failure.",
            "- The model is a small feasibility implementation.",
            "",
            "## Generated files",
            "",
            "- `lstm_autoencoder.keras`: trained model.",
            "- `training_history.csv`: epoch losses.",
            "- `threshold.json`: validation threshold.",
            "- `lstm_autoencoder_predictions.parquet`: row-level scores.",
            "- `lstm_flight_summary.csv`: per-Lap summary.",
            "- `lstm_autoencoder_report.md`: this report.",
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

    configure_tensorflow(args.random_state)
    train, validation, test, feature_columns = load_model_ready(model_ready)

    train_windows, _ = create_windows(
        train,
        feature_columns,
        args.window_size,
        args.stride,
    )
    validation_windows, _ = create_windows(
        validation,
        feature_columns,
        args.window_size,
        args.stride,
    )

    model = build_model(args.window_size, len(feature_columns))
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
    )
    history = model.fit(
        train_windows,
        train_windows,
        validation_data=(validation_windows, validation_windows),
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=True,
        callbacks=[early_stopping],
        verbose=0,
    )
    history_df = pd.DataFrame(history.history)
    history_df.to_csv(report_dir / "training_history.csv", index=False)

    validation_errors = window_reconstruction_errors(
        model, validation_windows
    )
    threshold = float(np.percentile(validation_errors, 99))
    (model_root / "threshold.json").write_text(
        json.dumps(
            {
                "threshold": threshold,
                "percentile": 99,
                "window_size": args.window_size,
                "stride": args.stride,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    model.save(model_root / "lstm_autoencoder.keras")

    all_data = pd.concat([train, validation, test], ignore_index=True)
    predictions = row_reconstruction_errors(
        model,
        all_data,
        feature_columns,
        args.window_size,
        args.stride,
    )
    predictions["anomaly_flag"] = (
        predictions["reconstruction_error"] > threshold
    ).astype(int)

    predictions.to_parquet(
        prediction_root / "lstm_autoencoder_predictions.parquet",
        index=False,
        engine="pyarrow",
    )

    flight_rows = []
    for lap_id, group in predictions.groupby("lap_id", sort=True):
        flight_rows.append(
            {
                "lap_id": lap_id,
                "rows": len(group),
                "anomaly_count": int(group["anomaly_flag"].sum()),
                "anomaly_percentage": float(
                    group["anomaly_flag"].mean() * 100
                ),
                "mean_reconstruction_error": float(
                    group["reconstruction_error"].mean()
                ),
                "median_reconstruction_error": float(
                    group["reconstruction_error"].median()
                ),
                "maximum_reconstruction_error": float(
                    group["reconstruction_error"].max()
                ),
            }
        )
    flight_summary_df = pd.DataFrame(flight_rows)
    flight_summary_df.to_csv(
        report_dir / "lstm_flight_summary.csv", index=False
    )

    report = markdown_report(
        model_ready,
        prediction_root,
        model_root,
        report_dir,
        history_df,
        threshold,
        predictions,
        flight_summary_df,
    )
    (report_dir / "lstm_autoencoder_report.md").write_text(
        report, encoding="utf-8"
    )

    print(
        f"LSTM autoencoder complete: {len(predictions)} observations scored."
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
        print(f"LSTM autoencoder training failed: {error}", file=sys.stderr)
        raise SystemExit(1)
