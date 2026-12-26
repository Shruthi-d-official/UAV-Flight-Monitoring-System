# Isolation Forest Evaluation Report

## Scope

- Report directory: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\reports\model_evaluation`
- Predictions are evaluated without verified anomaly labels.
- Accuracy, precision, recall, and F1-score are not reported.
- Potential anomalies are not described as confirmed hardware faults.

## Overall evaluation

- Total observations: 430965
- Potential anomalies: 22537
- Potential anomaly percentage: 5.229%

## Score distribution

- 0.0: -0.153731
- 0.01: -0.141606
- 0.05: -0.134526
- 0.25: -0.117415
- 0.5: -0.097387
- 0.75: -0.065536
- 0.95: 0.001955
- 0.99: 0.066755
- 1.0: 0.199413
- mean: -0.085707
- std: 0.044249

## Split-wise distribution

- test: 3299/60712 potential anomalies (5.434%).
- train: 15322/306423 potential anomalies (5.000%).
- validation: 3916/63830 potential anomalies (6.135%).

## Flagged-versus-unflagged feature differences

The standardized mean difference is a descriptive effect size. It does not establish causation.

- `motor[0]__rolling_std_20`: standardized mean difference 2.955; flagged mean 2.505, unflagged mean -0.110.
- `motor[0]__rolling_var_20`: standardized mean difference 2.916; flagged mean 2.675, unflagged mean -0.116.
- `vbat (V)__rolling_std_20`: standardized mean difference 2.860; flagged mean 2.392, unflagged mean -0.113.
- `motor[0]__rolling_std_5`: standardized mean difference 2.779; flagged mean 2.373, unflagged mean -0.111.
- `amperage (A)__rolling_std_5`: standardized mean difference 2.773; flagged mean 2.333, unflagged mean -0.118.
- `amperage (A)__rolling_std_20`: standardized mean difference 2.758; flagged mean 2.329, unflagged mean -0.114.
- `accSmooth[0]__rolling_var_20`: standardized mean difference 2.629; flagged mean 2.227, unflagged mean -0.119.
- `vbat (V)__rolling_std_5`: standardized mean difference 2.622; flagged mean 2.225, unflagged mean -0.106.
- `amperage (A)__rolling_var_20`: standardized mean difference 2.572; flagged mean 2.304, unflagged mean -0.109.
- `accSmooth[0]__rolling_std_20`: standardized mean difference 2.503; flagged mean 2.102, unflagged mean -0.117.

## Contamination sensitivity

- Contamination 0.01: 4911 anomalies (1.140%).
- Contamination 0.03: 13939 anomalies (3.234%).
- Contamination 0.05: 22537 anomalies (5.229%).
- Contamination 0.10: 44436 anomalies (10.311%).

## Evaluation limits

- The dataset has no verified anomaly labels.
- Feature differences describe the model's flagged population.
- A high anomaly score may reflect unusual but non-faulty behavior.
- Contamination controls the threshold and therefore changes the number of flags.

## Generated files

- `score_distribution.csv`
- `split_summary.csv`
- `flagged_vs_unflagged.csv`
- `evaluation_report.md`
