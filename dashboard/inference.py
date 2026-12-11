"""Model loading, prediction, risk grading, and RF SHAP explainability for CardioVision Offline.

Every analysis step mirrors the original ``dashboard.py`` (denoise -> pick the beat around
the middle R-peak -> wavelet features -> RF / Bi-LSTM), with added
3-tier risk grading (Normal / Low / High) and Random Forest SHAP explainability.
"""
from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import neurokit2 as nk
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.pipeline import ClinicalECGPipeline  # noqa: E402

MODELS_DIR = ROOT / "models"
DEFAULT_FS = 250          # sampling rate assumed by the original pipeline
AI_BEAT_LEN = 300         # beat length the models were trained on

# Display names. RF encoder classes are alphabetical (Normal, Subendocardial, Transmural);
# the LSTM encoder classes are the raw dataset labels 0/1/2 = Transmural/Subendocardial/Normal.
RF_DISPLAY = {"Normal": "Normal", "Subendocardial": "Subendocardial Ischemia", "Transmural": "Transmural Ischemia"}
LSTM_DISPLAY = {0.0: "Transmural Ischemia", 1.0: "Subendocardial Ischemia", 2.0: "Normal"}
CLASS_ORDER = ["Normal", "Subendocardial Ischemia", "Transmural Ischemia"]
RISK_ORDER = ["Normal", "Low", "High"]


class ECGLSTM(nn.Module):
    """Identical to the architecture in train_lstm.py / the original dashboard."""

    def __init__(self, input_size=1, hidden_size=128, num_layers=2, num_classes=3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                            dropout=0.3, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        return self.fc(out[:, -1, :])


@dataclass
class ModelBundle:
    rf: object
    rf_encoder: object
    lstm: object = None
    lstm_encoder: object = None
    status: dict = field(default_factory=dict)   # engine name -> (ok: bool, message)


def load_models(models_dir: Path = MODELS_DIR) -> ModelBundle:
    """Load available models (Random Forest and Bi-LSTM). RF is mandatory; Bi-LSTM degrades gracefully."""
    models_dir = Path(models_dir)
    status = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # sklearn version warnings are shown in the README instead
        rf = joblib.load(models_dir / "rf_model.pkl")
        rf_le = joblib.load(models_dir / "label_encoder.pkl")
    status["Random Forest"] = (True, "loaded")

    lstm = lstm_le = None
    try:
        lstm_le = joblib.load(models_dir / "lstm_label_encoder.pkl")
        lstm = ECGLSTM(num_classes=len(lstm_le.classes_))
        lstm.load_state_dict(torch.load(models_dir / "lstm_model.pth", map_location="cpu", weights_only=True))
        lstm.eval()
        status["Bi-LSTM"] = (True, "loaded")
    except Exception as exc:
        lstm = lstm_le = None
        status["Bi-LSTM"] = (False, f"not available ({exc})")

    return ModelBundle(rf, rf_le, lstm, lstm_le, status)


def normalize_amplitude(sig: np.ndarray) -> np.ndarray:
    """Original rule: raw ADC-scale signals (max > 10) are z-scored and scaled by 0.39."""
    sig = np.asarray(sig, dtype=float).copy()
    if np.max(sig) > 10.0:
        sd = np.std(sig) if np.std(sig) != 0 else 1.0
        sig = ((sig - np.mean(sig)) / sd) * 0.39
    return sig


def get_ai_beat(sig: np.ndarray, fs: int = DEFAULT_FS):
    """Original ``get_ai_beat``: 300-sample window around the middle R-peak.

    Returns (beat, start_index)."""
    if len(sig) <= AI_BEAT_LEN:
        return sig, 0
    try:
        _, rpeaks = nk.ecg_peaks(sig, sampling_rate=fs)
        r_idx = rpeaks.get("ECG_R_Peaks", [])
        if len(r_idx) > 0:
            center_r = r_idx[len(r_idx) // 2]
            start = max(0, center_r - 100)
            end = start + AI_BEAT_LEN
            if end > len(sig):
                end, start = len(sig), len(sig) - AI_BEAT_LEN
            return sig[start:end], int(start)
    except Exception:
        pass
    return sig[:AI_BEAT_LEN], 0


@dataclass
class AnalysisResult:
    signal: np.ndarray            # amplitude-normalised raw signal
    clean_signal: np.ndarray      # sym8 adaptive-denoised signal
    beat: np.ndarray              # the beat window fed to the models
    beat_start: int
    clinical_features: dict
    rf_label: str
    rf_probs: dict                # display-name -> probability
    lstm_label: str | None
    lstm_probs: dict | None
    final_label: str
    final_source: str
    risk_level: str               # "Normal" | "Low" | "High"
    ischemic_risk_pct: float      # 0..100 probability of any ischemia (1 - P(Normal))
    risk_source: str
    rf_features: dict[str, float] = field(default_factory=dict)


def classify_risk(final_label: str, probs: dict[str, float]) -> tuple[str, float, str]:
    """Map classification and probabilities to a 3-tier Risk Level (Normal / Low / High)."""
    normal_p = float(probs.get("Normal", 0.0))
    ischemic_pct = float(np.clip((1.0 - normal_p) * 100.0, 0.0, 100.0))

    if final_label == "Normal":
        return "Normal", ischemic_pct, "Random Forest"
    if final_label == "Transmural Ischemia":
        return "High", ischemic_pct, "Random Forest"
    return "Low", ischemic_pct, "Random Forest"


@dataclass
class RfShapExplanation:
    """Container for Random Forest multi-class SHAP values."""
    values: np.ndarray          # (n_samples, n_features, n_classes)
    base_values: np.ndarray     # (n_samples, n_classes)
    data: np.ndarray            # (n_samples, n_features)
    feature_names: list[str]
    class_names: list[str]


def create_rf_explainer(rf_model) -> shap.TreeExplainer:
    """Build a TreeExplainer for the trained Random Forest model."""
    return shap.TreeExplainer(rf_model)


def explain_rf_batch(explainer: shap.TreeExplainer, models: ModelBundle,
                     feature_rows: list[dict[str, float]]) -> RfShapExplanation:
    """Compute SHAP values for one or more analysed beats using the Random Forest model."""
    expected = list(getattr(models.rf, "feature_names_in_", []))
    df_rf = pd.DataFrame(feature_rows)
    if expected:
        df_rf = df_rf.reindex(columns=expected, fill_value=0.0)
    df_rf = df_rf.fillna(0.0).astype(float)

    raw_sv = explainer.shap_values(df_rf)
    if isinstance(raw_sv, list):
        values = np.stack([np.asarray(arr, dtype=float) for arr in raw_sv], axis=-1)
    else:
        values = np.asarray(raw_sv, dtype=float)
        if values.ndim == 2:
            values = values[:, :, np.newaxis]

    ev = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    base_values = np.broadcast_to(ev, (len(df_rf), len(ev))).copy()
    class_names = [RF_DISPLAY.get(str(c), str(c))
                   for c in models.rf_encoder.inverse_transform(np.asarray(models.rf.classes_))]
    return RfShapExplanation(
        values=values,
        base_values=base_values,
        data=df_rf.to_numpy(dtype=float),
        feature_names=list(df_rf.columns),
        class_names=class_names,
    )


def analyze_signal(raw_signal: np.ndarray, models: ModelBundle, fs: int = DEFAULT_FS) -> AnalysisResult:
    with warnings.catch_warnings():
        # sym8 level-5 on a 300-sample beat always triggers this PyWavelets notice (also true in training)
        warnings.filterwarnings("ignore", message="Level value of 5 is too high")
        return _analyze_signal(raw_signal, models, fs)


def _analyze_signal(raw_signal: np.ndarray, models: ModelBundle, fs: int) -> AnalysisResult:
    pipeline = ClinicalECGPipeline(sampling_rate=fs)
    signal = normalize_amplitude(raw_signal)

    clean_sig = pipeline.adaptive_denoise(signal)
    ai_clean_sig, beat_start = get_ai_beat(clean_sig, fs)
    morphology = pipeline.extract_morphology(clean_sig)
    wavelets = pipeline.extract_wavelet_features(ai_clean_sig)

    features = {**morphology, **wavelets}
    df_features = pd.DataFrame([features]).fillna(0)

    # Random Forest (columns re-ordered exactly as the model was trained)
    expected = getattr(models.rf, "feature_names_in_", df_features.columns)
    df_rf = df_features.reindex(columns=expected, fill_value=0)
    rf_probs_raw = models.rf.predict_proba(df_rf)[0]
    rf_pred = models.rf.predict(df_rf)
    rf_raw_label = models.rf_encoder.inverse_transform(rf_pred)[0]
    rf_label = RF_DISPLAY.get(str(rf_raw_label), str(rf_raw_label))
    rf_class_names = [RF_DISPLAY.get(str(c), str(c))
                      for c in models.rf_encoder.inverse_transform(np.asarray(models.rf.classes_))]
    rf_probs = {n: float(p) for n, p in zip(rf_class_names, rf_probs_raw)}

    # Bi-LSTM on the same denoised beat window
    lstm_label, lstm_probs = None, None
    if models.lstm is not None:
        try:
            x = torch.FloatTensor(ai_clean_sig).unsqueeze(0).unsqueeze(-1)
            with torch.no_grad():
                p = torch.nn.functional.softmax(models.lstm(x), dim=1).cpu().numpy()[0]
            idx = int(np.argmax(p))
            val = float(models.lstm_encoder.inverse_transform([idx])[0])
            lstm_label = LSTM_DISPLAY.get(val, str(val))
            lstm_probs = {LSTM_DISPLAY.get(float(models.lstm_encoder.classes_[i]), str(i)): float(p[i])
                          for i in range(len(p))}
        except Exception:
            lstm_label, lstm_probs = None, None

    final_label, final_source = rf_label, "Random Forest"
    risk_level, ischemic_risk_pct, risk_source = classify_risk(final_label, rf_probs)

    def _fmt(v):
        return None if pd.isna(v) else float(v)

    clinical = {
        "QRS duration (s)": _fmt(morphology.get("QRS_duration", np.nan)),
        "Heart rate (bpm)": _fmt(morphology.get("heart_rate", np.nan)),
        "ST deviation": _fmt(morphology.get("ST_segment_deviation", np.nan)),
        "T-wave amplitude": _fmt(morphology.get("T_wave_amplitude", np.nan)),
    }
    rf_feature_dict = {str(col): float(df_rf.iloc[0][col]) for col in df_rf.columns}
    return AnalysisResult(signal, clean_sig, ai_clean_sig, beat_start, clinical, rf_label, rf_probs,
                          lstm_label, lstm_probs, final_label, final_source,
                          risk_level, ischemic_risk_pct, risk_source, rf_feature_dict)
