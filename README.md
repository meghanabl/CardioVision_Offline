# CardioVision Offline

Offline ECG analysis: upload a previously recorded ECG (CSV/TXT), view the waveform, run the existing
trained models (Random Forest + Bi-LSTM; XGBoost if its files are supplied), view 3-tier risk grading
(Normal / Low / High), and inspect Random Forest SHAP feature explanations.
No live acquisition, no hardware.

> Research / educational prototype - **not a medical device**.

## Run
```bash
pip install -r requirements.txt
streamlit run dashboard/app.py        # run from this folder
python scripts/verify_offline.py      # optional: full verification, writes results/verification_report.md
```

## Layout
| Folder | Contents |
|---|---|
| `dashboard/` | `app.py` (Streamlit UI), `inference.py` (model loading + prediction) |
| `preprocessing/` | `pipeline.py` (original denoising / feature code), `ecg_loader.py` (file parsing + validation) |
| `models/` | `rf_model.pkl`, `label_encoder.pkl`, `lstm_model.pth`, `lstm_label_encoder.pkl` (unchanged copies) |
| `data/sample_ecg/` | 3 sample files to try the app |
| `results/` | `verification_report.md` |
| `scripts/` | `verify_offline.py` |

## Accepted files
* One column (or one row) of samples: a single recording. Header optional; `,` `;` tab or space separated.
* One beat per row (300 samples, optional trailing label column which is ignored): each row analysed separately.
* Up to 5 % missing/invalid samples are interpolated; flat, too-short (<100 samples), non-numeric, ragged
  or empty files are rejected with a message.
* The file has no sampling rate, so it is entered in the app (default 250 Hz, what the original pipeline assumes).

## What is unchanged from the original
Denoising (`sym8`, kneedle soft thresholding), the amplitude rule (max > 10 -> z-score x 0.39), choosing the
300-sample beat around the middle R-peak, the 18 wavelet features, the RF/LSTM models and label handling.
`preprocessing/pipeline.py` differs from the original only in imports (seaborn/pyplot made lazy so they are not
required; `import scipy.stats` added explicitly). `scripts/verify_offline.py` checks that outputs equal a verbatim
copy of the original dashboard's analysis code.

## Things to know
* **XGBoost / severity:** `xgb_model.json`, `xgb_disease_classifier.pkl`, `xgb_severity_classifier.pkl` were not in the
  project provided, so they could not be shipped or tested. If you add `xgb_disease_classifier.pkl`,
  `disease_feature_columns.pkl`, `xgb_severity_classifier.pkl`, `severity_feature_columns.pkl` to `models/` (and
  `pip install xgboost`) the app will pick them up using the original logic - **that path is untested**. Without
  them, Normal / Low / High risk grading is derived from the Random Forest prediction and probabilities, and
  SHAP explainability runs on the Random Forest model.
* **scikit-learn must be 1.8.0** (the version the pickles were created with).
* For files with one beat per row, the "final prediction" is the most frequent per-beat result (display only).
* Models were developed on single beats; the original LSTM is fed the *denoised* beat although it was trained on raw
  beats - kept as in the original.
* Accuracy figures from the original project were measured on a SMOTE-balanced dataset (~58 % synthetic rows,
  oversampled before the train/test split), so they overstate real performance.
