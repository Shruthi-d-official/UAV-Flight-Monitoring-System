# Preprocessing Summary

## Scope

- Source dataset: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\data\raw\Speedybee DataSet`
- Processed output root: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\data\processed`
- Report directory: `C:\Users\moham\Desktop\INTELLIGENT-UAV-FLIGHT-MONITORING\reports\preprocessing_summary`
- Original source files were read-only.
- Flights were processed independently.
- No interpolation, artificial labels, or ML models were used.

## Processing counts

- Telemetry recordings successfully processed: 111
- GPS recordings successfully processed: 102
- Timestamp-aligned recordings successfully created: 102
- Telemetry-only flights retained: 8
- GPS recordings marked insufficient: 1
- Unavailable Lap IDs: 9

Lap033–Lap040 are retained as telemetry-only recordings because their GPS files contain only headers.

Lap068 GPS is marked insufficient because it contains only five rows.
Lap068 telemetry is processed.

Lap112–Lap120 are not included because no processed source files exist for those Lap IDs.

## Timestamp handling

- `time (us)` is retained in every processed source file.
- `timestamp_seconds` is added as `time (us) / 1,000,000`.
- Aligned files use `gps_time_us`, `gps_timestamp_seconds`, `telemetry_time_us`, and `telemetry_timestamp_seconds`.

Nearest timestamp matching is more appropriate than resampling here:

- GPS is approximately 5 Hz and telemetry is approximately 61.7 Hz.
- GPS timestamps are used as anchors, so each GPS row is matched to the nearest telemetry row.
- The tolerance is half the median positive GPS interval for that Lap.
- Exact timestamp equality is not required.
- A telemetry row is not created by interpolation.
- Unmatched GPS rows remain in the aligned file with empty telemetry fields and `timestamp_match_status = unmatched`.

Alignment evidence:

- Median GPS source interval: 200166.000 us (4.995853 Hz)
- Median telemetry source interval: 16209.000 us (61.694121 Hz)
- Matched GPS rows: 243657
- Unmatched GPS rows: 0
- Exact timestamp matches: 18486
- Median absolute timestamp difference across aligned rows: 4029.000 us

## Data quality

The quality report includes missing values, invalid numeric values, invalid timestamps, invalid GPS coordinates, duplicate timestamps, and missing `flightModeFlags (flags)` values.

- Missing source values: 26136
- Invalid numeric source values: 2
- Missing timestamps: 0
- Invalid timestamps: 0
- Duplicate timestamps: 0
- Invalid GPS coordinates: 0

Affected `flightModeFlags (flags)` recordings:

- Lap053: 6018 missing values (30.967941%).
- Lap054: 6361 missing values (31.505696%).
- Lap055: 6172 missing values (30.973052%).
- Lap056: 6342 missing values (30.938095%).
- Lap057: 1242 missing values (5.910064%).

Invalid numeric values:

- Lap105 telemetry: 2 invalid value(s) in servo[14] (2).

## Generated files

- `data/processed/telemetry/`: one CSV per processed telemetry Lap.
- `data/processed/gps/`: one CSV per valid GPS Lap.
- `data/processed/aligned/`: one nearest-matched CSV per valid GPS/telemetry pair.
- `preprocessing_inventory.csv`: per-Lap processing and alignment status.
- `data_quality_report.csv`: per-source quality evidence.
- `preprocessing_report.md`: this report.

## Important script sections

- `discover_sources`: identifies GPS and telemetry by schema, so `Lap068.csv` in the GPS directory is recognized as telemetry.
- `quality_metrics`: reports missing, invalid, and duplicate values without replacing them.
- `add_timestamp_seconds`: adds a seconds column while retaining `time (us)`.
- `align_flight`: uses `pandas.merge_asof` with nearest matching and a half-GPS-interval tolerance.
