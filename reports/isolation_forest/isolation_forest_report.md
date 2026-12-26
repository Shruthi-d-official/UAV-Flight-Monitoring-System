# Isolation Forest Report

## Scope

- Model-ready data: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\data\processed\model_ready`
- Prediction output: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\data\processed\predictions`
- Model output: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\models\isolation_forest`
- Report directory: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\reports\isolation_forest`
- The model is unsupervised.
- Training used training flights only.
- No verified anomaly labels are available.
- Anomalies are potential unusual observations, not confirmed faults.

## Model configuration

- Algorithm: Isolation Forest
- Trees: 150
- Maximum samples per tree: 256
- Random state: 42
- Primary contamination: 0.05

## Contamination experiment

| Contamination | Anomalies | Percentage | Median score |
|---|---:|---:|---:|
| 0.01 | 4911 | 1.140% | -0.159436 |
| 0.03 | 13939 | 3.234% | -0.117880 |
| 0.05 | 22537 | 5.229% | -0.097387 |
| 0.10 | 44436 | 10.311% | -0.069523 |

## Primary model results

- Total observations: 430965
- Potential anomalies: 22537
- Potential anomaly percentage: 5.229%
- Mean anomaly score: -0.085707
- Median anomaly score: -0.097387
- 95th percentile score: 0.001955
- 99th percentile score: 0.066755

Higher anomaly scores indicate observations farther from the training distribution.

## Highest flight-wise anomaly percentages

- Lap010: 33.082% (878/2654)
- Lap032: 32.377% (880/2718)
- Lap031: 26.647% (716/2687)
- Lap008: 24.734% (698/2822)
- Lap009: 24.254% (650/2680)
- Lap007: 19.412% (535/2756)
- Lap081: 17.376% (494/2843)
- Lap104: 17.359% (472/2719)
- Lap103: 17.347% (476/2744)
- Lap100: 16.404% (426/2597)

## Interpretation limits

- Isolation Forest identifies unusual patterns relative to the training flights.
- No verified fault labels are available.
- A high anomaly score does not independently confirm a hardware failure.
- Contamination changes the decision threshold but not the underlying anomaly score.

## Generated files

- `isolation_forest_model.joblib`: primary trained model.
- `isolation_forest_predictions.parquet`: per-observation scores.
- `isolation_forest_experiment.csv`: contamination comparison.
- `flight_anomaly_summary.csv`: per-Lap anomaly distribution.
- `isolation_forest_report.md`: this report.
