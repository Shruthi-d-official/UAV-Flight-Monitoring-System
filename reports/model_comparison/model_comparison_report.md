# Model Comparison Report

## Scope

- Report directory: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\reports\model_comparison`
- The comparison uses observations with both model predictions.
- No verified anomaly labels are available.
- Agreement does not prove either model is correct.

## Overall comparison

- Shared observations: 429550
- Both models flag: 3437
- Both models normal: 406903
- Isolation Forest only: 18999
- LSTM only: 211
- Exact agreement percentage: 95.528%

## Interpretation

- Isolation Forest detects unusual static feature combinations.
- LSTM autoencoder detects unusual temporal reconstruction patterns.
- Agreement strengthens evidence of unusual behavior but does not confirm a fault.
- Disagreement can reflect different model perspectives.

## Highest flight-wise agreement

- Lap072: 99.217% (2282/2300)
- Lap096: 99.067% (2229/2250)
- Lap077: 99.021% (2327/2350)
- Lap063: 98.921% (2201/2225)
- Lap041: 98.909% (2176/2200)
- Lap040: 98.841% (23376/23650)
- Lap048: 98.697% (2196/2225)
- Lap001: 98.435% (2264/2300)
- Lap061: 98.426% (2313/2350)
- Lap011: 98.424% (2436/2475)

## Generated files

- `model_comparison.csv`: one row per shared observation.
- `flight_model_comparison.csv`: per-Lap agreement summary.
- `model_comparison_report.md`: this report.
