# LSTM Autoencoder Report

## Scope

- Model-ready data: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\data\processed\model_ready`
- Prediction output: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\data\processed\predictions`
- Model output: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\models\lstm_autoencoder`
- Report directory: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\reports\lstm_autoencoder`
- Training used training flights only.
- Windows are independent within each Lap.
- No anomaly labels were created.

## Model configuration

- Architecture: 32-unit LSTM encoder and decoder
- Window size: 50 rows
- Stride: 25 rows
- Maximum epochs: 5
- Loss: mean squared reconstruction error

## Training

- Training epochs completed: 3
- Final training loss: 0.561931
- Final validation loss: 0.586320

## Threshold

- Validation threshold: 4.820804
- The threshold is the 99th percentile of validation-window reconstruction errors.

## Prediction results

- Observations scored: 429550
- Potential anomalies: 3648
- Potential anomaly percentage: 0.849%

## Highest flight-wise anomaly percentages

- Lap010: 10.415% (276/2650)
- Lap054: 9.422% (106/1125)
- Lap032: 8.815% (238/2700)
- Lap055: 8.300% (83/1000)
- Lap031: 8.224% (220/2675)
- Lap007: 7.891% (217/2750)
- Lap057: 7.636% (84/1100)
- Lap008: 7.214% (202/2800)
- Lap056: 6.667% (80/1200)
- Lap009: 6.467% (173/2675)

## Interpretation limits

- Reconstruction error indicates deviation from learned temporal patterns.
- The threshold is based on validation data, not verified faults.
- A high reconstruction error does not independently confirm hardware failure.
- The model is a small feasibility implementation.

## Generated files

- `lstm_autoencoder.keras`: trained model.
- `training_history.csv`: epoch losses.
- `threshold.json`: validation threshold.
- `lstm_autoencoder_predictions.parquet`: row-level scores.
- `lstm_flight_summary.csv`: per-Lap summary.
- `lstm_autoencoder_report.md`: this report.
