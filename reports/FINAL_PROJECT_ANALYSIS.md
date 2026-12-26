# Final Project Analysis

## 1. Introduction

This project develops an offline Intelligent UAV Flight Monitoring System
for recorded Speedybee/INAV flight telemetry. The system performs inspection,
validation, preprocessing, exploratory analysis, feature engineering,
unsupervised anomaly detection, explainability analysis, and dashboard
visualization.

## 2. Problem statement

The goal is to identify unusual flight behavior from recorded sensor and
control data without verified fault labels. The project therefore reports
potential anomalies rather than confirmed hardware failures.

## 3. Objectives

- Preserve original flight IDs and source units.
- Process flights independently.
- Use timestamp-based alignment rather than row-by-row merging.
- Generate interpretable flight features.
- Train unsupervised anomaly models.
- Compare static and temporal anomaly perspectives.
- Visualize results through Streamlit.

## 4. Dataset description

The processed dataset contains 111 matched Lap IDs. It includes 111 telemetry
recordings and 102 valid GPS recordings. Lap033–Lap040 are telemetry-only,
Lap068 GPS contains five rows, and Lap112–Lap120 are unavailable.

## 5. Dataset inspection

The README describes 120 published flights and a 3,981 m circuit. The
available processed directories contain Lap001–Lap111. The raw directory
contains 26 logs and does not provide Lap112–Lap120.

## 6. Dataset validation

The validation report confirms that Lap033–Lap040 GPS files are header-only.
Lap068.csv is telemetry placed in the GPS directory. Lap068_gps.csv is the
actual GPS file. Five telemetry files contain missing flight-mode values.

## 7. Preprocessing methodology

Preprocessing preserves `time (us)` and adds `timestamp_seconds`. It uses
nearest timestamp matching with a half-median-GPS-interval tolerance.
No interpolation or missing-value replacement is performed.

## 8. Exploratory Data Analysis

EDA analyzed 111 telemetry, 102 GPS, and 102 aligned recordings. It generated
descriptive statistics, missing-value reports, IQR outlier results,
correlations, histograms, boxplots, and time-series plots.

The telemetry duration median is 467.684 seconds. The IQR analysis identified
3,506,301 outlier observations across selected parameters.

## 9. Feature engineering

Feature engineering created 111 per-Lap Parquet feature files. It generated
trailing 5-row and 20-row rolling mean, standard deviation, minimum, maximum,
variance, and rate-of-change features. Windows do not cross Lap boundaries.

## 10. Dataset preparation

The model-ready dataset contains 108 selected numerical features. A flight-wise
split produced 77 training flights, 17 validation flights, and 17 test
flights. Median imputation and StandardScaler were fitted on training flights
only.

## 11. Isolation Forest

Isolation Forest used 150 trees and a maximum sample size of 256. The primary
contamination setting was 0.05. It scored 430965 observations and flagged
22537 potential anomalies, or 5.229%.

## 12. Model evaluation

The primary model produced:

- Train: 15322 anomalies, 5.000%.
- Validation: 3916 anomalies, 6.135%.
- Test: 3299 anomalies, 5.434%.

The experiment compared contamination settings 0.01, 0.03, 0.05, and 0.10.
No accuracy, precision, recall, or F1-score is reported because verified
anomaly labels are unavailable.

## 13. LSTM Autoencoder

A small 32-unit LSTM autoencoder was trained for 3 epochs on independent
per-flight windows. The validation 99th-percentile reconstruction error
established the threshold. It scored 429550 observations and flagged 3648
potential anomalies, or 0.849%.

## 14. Explainable AI

Feature effects are standardized differences between flagged and unflagged
observations. The largest effects involved motor, battery, current, and
accelerometer rolling variability. Sensor-level summaries and Lap010
unusual-versus-typical period comparisons were generated.

These effects are descriptive and do not establish causation.

## 15. Dashboard implementation

The Streamlit dashboard includes project overview, dataset overview, flight
selection, GPS and telemetry visualizations, anomaly scores, flight summaries,
and model comparison. The dashboard server was verified with HTTP 200.

## 16. Testing

The focused test suite contains 5 tests covering preprocessing counts,
feature/model-ready outputs, predictions, reports, and dashboard import.
All 5 tests passed.

## 17. Results and observations

- Isolation Forest and LSTM shared 429550 observations.
- Both models flagged 3437 observations.
- Both models considered 406903 observations normal.
- Isolation Forest only flagged 18999.
- LSTM only flagged 211.
- Exact agreement was 95.528%.

## 18. Limitations

- No verified anomaly labels are available.
- Lap033–Lap040 lack GPS records.
- Lap068 GPS is insufficient.
- Lap112–Lap120 are unavailable.
- Missing flight-mode values remain unchanged.
- LSTM training is a small feasibility implementation.
- SHAP was not used because generic KernelExplainer would be expensive and
  the existing feature-effect analysis is directly descriptive.

## 19. Future enhancements

- Longer LSTM training with GPU support.
- More robust flight-wise validation.
- Additional sensor-specific anomaly models.
- Optional SHAP analysis on a smaller representative sample.
- Dashboard deployment and user authentication.

## 20. Conclusion

The project provides a complete offline pipeline from raw-data inspection to
dashboard visualization. It preserves dataset limitations, avoids fabricated
labels, and reports potential anomalies with clear uncertainty.
