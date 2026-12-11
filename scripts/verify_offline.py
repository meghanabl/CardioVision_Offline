"""Verification suite for CardioVision Offline.

Run from the project root:   python scripts/verify_offline.py
Writes results/verification_report.md and exits non-zero if any check fails.

Checks
  1. Live-acquisition / hardware code has been removed (static scan of project source).
  2. All shipped models load.
  3. Loader validation behaves on good and bad files.
  4. Inference is identical to a verbatim transcription of the ORIGINAL dashboard logic.
  5. Risk grading (Normal / Low / High) and RF SHAP explanations are valid.
  6. Predictions are produced for every bundled sample file.
  7. The Streamlit app runs without exceptions, analyses uploaded files, and renders Risk + SHAP plots (headless AppTest).
"""
from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from dashboard.inference import (ECGLSTM, LSTM_DISPLAY, RF_DISPLAY, RISK_ORDER, analyze_signal,
                                 create_rf_explainer, explain_rf_batch, load_models)  # noqa: E402
from preprocessing.ecg_loader import ECGFileError, load_ecg_file  # noqa: E402
from preprocessing.pipeline import ClinicalECGPipeline  # noqa: E402

SAMPLES = ROOT / "data" / "sample_ecg"
rows: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = ""):
    rows.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f" - {detail}" if detail else ""))


# ---------------------------------------------------------------- 1. removal scan
FORBIDDEN = {
    "serial/hardware": r"\bpyserial\b|\bimport serial\b|read_usb_serial|\besp32\b|\bad8232\b|\bCOM\d\b|serial_pid",
    "live sync": r"st_autorefresh|streamlit_autorefresh|latest_signal|Live Hardware|is_recording|subprocess|taskkill",
}
this_file = Path(__file__).resolve()
code_files = [p for p in ROOT.rglob("*.py") if p.resolve() != this_file and "__pycache__" not in p.parts]
code_files += [ROOT / "requirements.txt", ROOT / ".streamlit" / "config.toml"]
for label, pattern in FORBIDDEN.items():
    hits = []
    for p in code_files:
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if re.search(pattern, line, re.IGNORECASE):
                hits.append(f"{p.relative_to(ROOT)}:{i}")
    check(f"No {label} references in code", not hits, ", ".join(hits[:5]))
reqs = (ROOT / "requirements.txt").read_text().lower()
check("requirements.txt includes shap and has no pyserial/autorefresh/seaborn/fastapi",
      "shap" in reqs and not any(k in reqs for k in ("pyserial", "autorefresh", "seaborn", "fastapi", "uvicorn")))

# ---------------------------------------------------------------- 2. models
models = None
try:
    models = load_models()
    check("Random Forest loads", True, f"{models.rf.n_features_in_} features, classes={list(models.rf.classes_)}")
    check("Bi-LSTM loads", models.lstm is not None,
          f"{sum(p.numel() for p in models.lstm.parameters()):,} parameters" if models.lstm else "")
    check("RF feature names are the 18 wavelet features",
          list(models.rf.feature_names_in_) == [f"{b}_{s}" for b in ["cA5", "cD5", "cD4", "cD3", "cD2", "cD1"]
                                                for s in ["mean", "std", "entropy"]])
    for name, (ok, msg) in models.status.items():
        if name.startswith("XGBoost"):
            print(f"INFO {name}: {msg}")
except Exception as exc:
    check("Models load", False, repr(exc))
    sys.exit(1)

# ---------------------------------------------------------------- 3. loader
def load(name, text_or_bytes, **kw):
    raw = text_or_bytes if isinstance(text_or_bytes, bytes) else text_or_bytes.encode()
    return load_ecg_file(name, raw, **kw)

def raises(name, data):
    try:
        load(name, data)
    except ECGFileError as exc:
        return str(exc)
    return None

t = np.linspace(0, 6 * np.pi, 600)
good = np.sin(t) + 0.2 * np.sin(5 * t)
col_txt = "\n".join(f"{v:.4f}" for v in good)
check("Loader: single column", load("a.csv", col_txt).layout == "single_signal")
check("Loader: single row", load("a.csv", ",".join(f"{v:.4f}" for v in good)).layout == "single_signal")
check("Loader: header row skipped", len(load("a.csv", "amp\n" + col_txt).segments[0]) == 600)
check("Loader: semicolon/tab", len(load("a.txt", ";".join(map(str, good))).segments[0]) == 600
      and len(load("a.txt", "\t".join(map(str, good))).segments[0]) == 600)
withnan = col_txt.split("\n"); withnan[100] = "inf"; withnan[200] = "abc"; withnan[300] = "nan"
r = load("a.csv", "\n".join(withnan))
check("Loader: few missing/invalid values interpolated", len(r.segments[0]) == 600 and np.isfinite(r.segments[0]).all(),
      "; ".join(r.notes))
check("Loader rejects: too many missing values", raises("a.csv", "\n".join(col_txt.split("\n")[:300] + ["nan"] * 300 + col_txt.split("\n")[:300])) is not None)
check("Loader: leading/trailing gaps trimmed and reported",
      "trimmed" in " ".join(load("a.csv", "\n".join(["nan"] * 20 + col_txt.split("\n"))).notes))
check("Loader rejects: too short", raises("a.csv", "1\n2\n3\n4") is not None)
check("Loader rejects: flat signal", raises("a.csv", "\n".join(["5"] * 500)) is not None)
check("Loader rejects: text content", raises("a.csv", "hello\nworld\nfoo\nbar") is not None)
check("Loader rejects: empty file", raises("a.csv", b"") is not None)
check("Loader rejects: wrong extension", raises("a.pdf", col_txt) is not None)
check("Loader rejects: ragged rows", raises("a.csv", "1,2,3\n4,5\n6,7,8,9,10\n") is not None)
check("Loader rejects: time/amplitude 2-column file",
      "time" in (raises("a.csv", "\n".join(f"{i/250},{v}" for i, v in enumerate(good))) or "").lower() or
      raises("a.csv", "\n".join(f"{i/250},{v}" for i, v in enumerate(good))) is not None)
lab = load("lab.csv", (SAMPLES / "sample_beats_labelled_301cols.csv").read_bytes())
check("Loader: 301-col file -> 15 beats of 300 samples, label column removed",
      len(lab.segments) == 15 and all(len(s) == 300 for s in lab.segments) and lab.labels is not None)

# ---------------------------------------------------------------- 4. parity with original logic
def original_reference(raw, mdl):
    """Verbatim transcription of the analysis block of the ORIGINAL dashboard.py (lines ~268-349)."""
    import neurokit2 as nk
    import torch
    ecg_pipeline = ClinicalECGPipeline(sampling_rate=250)
    analyzed_signal = np.array(raw).copy()
    if np.max(analyzed_signal) > 10.0:
        ana_std = np.std(analyzed_signal) if np.std(analyzed_signal) != 0 else 1.0
        analyzed_signal = ((analyzed_signal - np.mean(analyzed_signal)) / ana_std) * 0.39
    clean_sig = ecg_pipeline.adaptive_denoise(analyzed_signal)

    def get_ai_beat(sig):
        if len(sig) <= 300: return sig
        try:
            _, rpeaks = nk.ecg_peaks(sig, sampling_rate=250)
            r_idx = rpeaks.get('ECG_R_Peaks', [])
            if len(r_idx) > 0:
                center_r = r_idx[len(r_idx)//2]
                start = max(0, center_r - 100)
                end = start + 300
                if end > len(sig): end, start = len(sig), len(sig) - 300
                return sig[start:end]
        except: pass
        return sig[:300]

    ai_clean_sig = get_ai_beat(clean_sig)
    morphology = ecg_pipeline.extract_morphology(clean_sig)
    wavelets = ecg_pipeline.extract_wavelet_features(ai_clean_sig)
    features = {}; features.update(morphology); features.update(wavelets)
    df_features = pd.DataFrame([features]).fillna(0)
    expected_cols = getattr(mdl.rf, 'feature_names_in_', df_features.columns)
    df_features_rf = df_features.reindex(columns=expected_cols, fill_value=0)
    rf_probs = mdl.rf.predict_proba(df_features_rf)[0]
    rf_pred = mdl.rf.predict(df_features_rf)
    rf_diagnosis = mdl.rf_encoder.inverse_transform(rf_pred)[0]
    input_tensor = torch.FloatTensor(ai_clean_sig).unsqueeze(0).unsqueeze(-1)
    with torch.no_grad():
        lstm_out = mdl.lstm(input_tensor)
        lstm_probs_raw = torch.nn.functional.softmax(lstm_out, dim=1).cpu().numpy()[0]
    lstm_pred_idx = np.argmax(lstm_probs_raw)
    lstm_val = mdl.lstm_encoder.inverse_transform([lstm_pred_idx])[0]
    mapping = {0.0: "Transmural Ischemia", 1.0: "Subendocardial Ischemia", 2.0: "Normal"}
    return rf_diagnosis, rf_probs, mapping.get(float(lstm_val), str(lstm_val)), lstm_probs_raw, df_features_rf


parity_inputs = {}
for fname in ["sample_beats_labelled_301cols.csv", "recorded_esp32_strip_2500_samples.csv"]:
    d = load(fname, (SAMPLES / fname).read_bytes())
    for i, s in enumerate(d.segments[:15]):
        parity_inputs[f"{fname}#{i}"] = s
mismatch = []
for key, sig in parity_inputs.items():
    mine = analyze_signal(sig, models, 250)
    rf_dx, rf_p, lstm_dx, lstm_p, feats = original_reference(sig, models)
    same = (RF_DISPLAY[rf_dx] == mine.rf_label
            and np.allclose([mine.rf_probs[RF_DISPLAY[c]] for c in models.rf_encoder.inverse_transform(models.rf.classes_)], rf_p)
            and lstm_dx == mine.lstm_label
            and np.allclose([mine.lstm_probs[LSTM_DISPLAY[float(c)]] for c in models.lstm_encoder.classes_], lstm_p, atol=1e-6))
    if not same:
        mismatch.append(key)
check(f"Parity with original dashboard logic on {len(parity_inputs)} inputs (RF + LSTM labels and probabilities)",
      not mismatch, f"mismatches: {mismatch[:3]}")

# ---------------------------------------------------------------- 5. risk & RF SHAP
lab_preds = [analyze_signal(s, models, 250) for s in lab.segments]
seen_risks = {p.risk_level for p in lab_preds}
check("Risk grading produces Normal, Low, and High on sample_beats_labelled_301cols.csv",
      seen_risks == set(RISK_ORDER), f"observed={sorted(seen_risks)}")
explainer = create_rf_explainer(models.rf)
rf_shap = explain_rf_batch(explainer, models, [p.rf_features for p in lab_preds])
reconstructed = rf_shap.base_values + rf_shap.values.sum(axis=1)
rf_probs_matrix = np.array([[p.rf_probs[c] for c in rf_shap.class_names] for p in lab_preds])
check("RF SHAP values shape & additivity match RF probabilities",
      rf_shap.values.shape == (len(lab_preds), 18, 3) and np.allclose(reconstructed, rf_probs_matrix, atol=1e-5),
      f"shape={rf_shap.values.shape}")

# ---------------------------------------------------------------- 6. sample predictions
report_lines = []
for fname in sorted(p.name for p in SAMPLES.glob("*.csv")):
    d = load(fname, (SAMPLES / fname).read_bytes())
    preds = [analyze_signal(s, models, 250) for s in d.segments]
    ok = len(preds) == len(d.segments) and all(p.final_label for p in preds)
    check(f"Predictions generated for {fname}", ok, f"{len(preds)} segment(s)")
    if d.labels is not None:
        names = {0.0: "Transmural Ischemia", 1.0: "Subendocardial Ischemia", 2.0: "Normal"}
        agree = sum(names[float(l)] == p.final_label for l, p in zip(d.labels, preds))
        report_lines.append(f"- `{fname}`: prediction matches the label in the file for {agree}/{len(preds)} beats "
                            "(these beats come from the original dataset and are probably part of the training "
                            "data, so this is a plumbing check, not a performance estimate).")
    else:
        p = preds[0]
        report_lines.append(f"- `{fname}`: {len(preds)} segment(s); first -> RF: {p.rf_label}, LSTM: {p.lstm_label}")

# ---------------------------------------------------------------- 6. Streamlit headless
try:
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120).run()
    check("App: Home page renders without exceptions", not at.exception, str(list(at.exception)[:1]))
    at.sidebar.radio[0].set_value("Analyse ECG").run()
    check("App: Analyse page renders without exceptions", not at.exception, str(list(at.exception)[:1]))
    try:
        up = (SAMPLES / "sample_beats_labelled_301cols.csv").read_bytes()
        at.file_uploader[0].upload("sample_beats_labelled_301cols.csv", up, "text/csv").run()
        check("App: upload accepted and waveform shown", not at.exception and len(at.button) >= 1, str(list(at.exception)[:1]))
        labels = [b.label for b in at.button]
        check("App: only control is Analyse (no live-monitoring controls)",
              len(labels) == 1 and "Analyse" in labels[0] and not any(re.search("record|start|stop|live", l, re.I) for l in labels),
              f"buttons: {labels}")
        at.button[0].click().run()
        txt = " ".join(m.value for m in at.markdown)
        shown = any(k in txt for k in ("Transmural Ischemia", "Subendocardial Ischemia", "Normal"))
        risk_shown = any(k in txt for k in ("Normal Risk", "Low Risk", "High Risk"))
        shap_shown = "SHAP" in txt
        check("App: Analyse button produces prediction, Risk level, SHAP section, and summary",
              not at.exception and shown and risk_shown and shap_shown
              and any("Risk level" in str(df.value.to_string()) for df in at.dataframe),
              str(list(at.exception)[:1]))
        bad = SAMPLES.parent / "_bad.csv"
        at.file_uploader[0].upload("bad.csv", b"hello,world\nfoo,bar\n", "text/csv").run()
        check("App: invalid file shows an error instead of crashing", not at.exception and len(at.error) >= 1)
    except Exception as exc:
        check("App: upload flow (AppTest)", False, repr(exc))
except Exception as exc:
    check("App headless run", False, repr(exc))

# ---------------------------------------------------------------- report
out = ["# CardioVision Offline - verification report", "",
       "| Check | Result | Detail |", "|---|---|---|"]
for n, ok, det in rows:
    out.append(f"| {n} | {'PASS' if ok else '**FAIL**'} | {det.replace('|', '/')} |")
out += ["", "## Notes", *report_lines, "",
        f"XGBoost engines: {', '.join(f'{k}: {v[1]}' for k, v in models.status.items() if k.startswith('XGB'))}"]
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "verification_report.md").write_text("\n".join(out), encoding="utf-8")
failed = [r for r in rows if not r[1]]
print(f"\n{len(rows) - len(failed)}/{len(rows)} checks passed")
sys.exit(1 if failed else 0)
