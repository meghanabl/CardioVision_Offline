# CardioVision Offline - verification report

| Check | Result | Detail |
|---|---|---|
| No serial/hardware references in code | PASS |  |
| No live sync references in code | PASS |  |
| requirements.txt includes shap and has no pyserial/autorefresh/seaborn/fastapi | PASS |  |
| Random Forest loads | PASS | 18 features, classes=[np.int64(0), np.int64(1), np.int64(2)] |
| Bi-LSTM loads | PASS | 530,179 parameters |
| RF feature names are the 18 wavelet features | PASS |  |
| Loader: single column | PASS |  |
| Loader: single row | PASS |  |
| Loader: header row skipped | PASS |  |
| Loader: semicolon/tab | PASS |  |
| Loader: few missing/invalid values interpolated | PASS | 1 non-numeric value(s) were treated as missing.; Signal: 3 missing/invalid sample(s) filled by linear interpolation. |
| Loader rejects: too many missing values | PASS |  |
| Loader: leading/trailing gaps trimmed and reported | PASS |  |
| Loader rejects: too short | PASS |  |
| Loader rejects: flat signal | PASS |  |
| Loader rejects: text content | PASS |  |
| Loader rejects: empty file | PASS |  |
| Loader rejects: wrong extension | PASS |  |
| Loader rejects: ragged rows | PASS |  |
| Loader rejects: time/amplitude 2-column file | PASS |  |
| Loader: 301-col file -> 15 beats of 300 samples, label column removed | PASS |  |
| Parity with original dashboard logic on 16 inputs (RF + LSTM labels and probabilities) | PASS | mismatches: [] |
| Risk grading produces Normal, Low, and High on sample_beats_labelled_301cols.csv | PASS | observed=['High', 'Low', 'Normal'] |
| RF SHAP values shape & additivity match RF probabilities | PASS | shape=(15, 18, 3) |
| Predictions generated for recorded_esp32_strip_2500_samples.csv | PASS | 1 segment(s) |
| Predictions generated for sample_beats_labelled_301cols.csv | PASS | 15 segment(s) |
| Predictions generated for sample_beats_unlabelled_300cols.csv | PASS | 6 segment(s) |
| App: Home page renders without exceptions | PASS | [] |
| App: Analyse page renders without exceptions | PASS | [] |
| App: upload accepted and waveform shown | PASS | [] |
| App: only control is Analyse (no live-monitoring controls) | PASS | buttons: ['🔬 Analyse ECG'] |
| App: Analyse button produces prediction, Risk level, SHAP section, and summary | PASS | [] |
| App: invalid file shows an error instead of crashing | PASS |  |

## Notes
- `recorded_esp32_strip_2500_samples.csv`: 1 segment(s); first -> RF: Normal, LSTM: Transmural Ischemia
- `sample_beats_labelled_301cols.csv`: prediction matches the label in the file for 15/15 beats (these beats come from the original dataset and are probably part of the training data, so this is a plumbing check, not a performance estimate).
- `sample_beats_unlabelled_300cols.csv`: 6 segment(s); first -> RF: Transmural Ischemia, LSTM: Transmural Ischemia

XGBoost engines: XGBoost (disease): model file not provided, XGBoost (severity): model file not provided