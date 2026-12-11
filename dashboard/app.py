"""CardioVision Offline - upload a recorded ECG and run the existing trained models.

Run from the project root:   streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from dashboard.inference import (CLASS_ORDER, DEFAULT_FS, RISK_ORDER, AnalysisResult,
                                 RfShapExplanation, analyze_signal, create_rf_explainer,
                                 explain_rf_batch, load_models, normalize_amplitude)
from preprocessing.ecg_loader import ALLOWED_EXTENSIONS, BEAT_LEN, ECGFileError, LoadedECG, load_ecg_file

st.set_page_config(page_title="CardioVision Offline", page_icon="🫀", layout="wide")

st.markdown("""
<style>
 .block-container {padding-top: 2rem; max-width: 1200px;}
 .cv-title {font-size: 2.4rem; font-weight: 700; margin-bottom: 0;}
 .cv-sub {color: #9aa4b2; font-size: 1.05rem; margin-bottom: 1rem;}
 .cv-banner {border-radius: 14px; padding: 22px 26px; color: white; text-align: center;
             box-shadow: 0 4px 14px rgba(0,0,0,.35);}
 .cv-banner h1 {margin: 6px 0 0 0; font-size: 2.2rem;}
 .cv-banner small {opacity: .85;}
 .cv-card {background: #161b26; border: 1px solid #262d3b; border-radius: 12px; padding: 14px 18px;}
</style>
""", unsafe_allow_html=True)

COLORS = {"Normal": "#1e8e5a", "Subendocardial Ischemia": "#d9822b", "Transmural Ischemia": "#c62f45"}
RISK_COLORS = {"Normal": "#1e8e5a", "Low": "#d9822b", "High": "#c62f45"}
RISK_INTERPRETATION = {
    "Normal": "Normal risk — no ischemic waveform pattern detected in the analysed beat.",
    "Low": "Low risk — subendocardial (partial-thickness) ischemia pattern detected.",
    "High": "High risk — transmural (full-thickness) ischemia pattern detected.",
}
INTERPRETATION = {
    "Normal": "The models found no ischemic pattern in the analysed beat.",
    "Subendocardial Ischemia": ("The models classified the beat as matching the subendocardial-ischemia class "
                                "(partial-thickness ischemia, e.g. NSTEMI-type patterns) in their training data."),
    "Transmural Ischemia": ("The models classified the beat as matching the transmural-ischemia class "
                            "(full-thickness ischemia, e.g. STEMI-type patterns) in their training data."),
}


@st.cache_resource(show_spinner="Loading trained models...")
def get_models():
    return load_models()


@st.cache_resource(show_spinner=False)
def get_rf_explainer(_rf_model):
    return create_rf_explainer(_rf_model)


def plot_waveform(signal, fs, title, clean=None, beat_span=None, max_points=40000):
    step = max(1, len(signal) // max_points)
    t = np.arange(len(signal)) / fs
    fig, ax = plt.subplots(figsize=(11, 3.4))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")
    ax.plot(t[::step], signal[::step], color="#8b949e", alpha=0.6 if clean is not None else 1.0, lw=1,
            label="Raw (amplitude-normalised)" if clean is not None else "ECG")
    if clean is not None:
        ax.plot(t[::step], clean[::step], color="#3fb6ff", lw=1.4, label="Denoised (sym8 adaptive)")
    if beat_span is not None:
        ax.axvspan(beat_span[0] / fs, beat_span[1] / fs, color="#ff4b5c", alpha=0.18,
                   label="Beat analysed by the models")
    ax.set_title(title, color="white")
    ax.set_xlabel("Time (s)", color="#c9d1d9")
    ax.set_ylabel("Amplitude", color="#c9d1d9")
    ax.tick_params(colors="#c9d1d9")
    for sp in ax.spines.values():
        sp.set_color("#30363d")
    ax.grid(alpha=0.12)
    if clean is not None or beat_span is not None:
        ax.legend(facecolor="#161b26", edgecolor="#30363d", labelcolor="white", loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def prob_chart(probs: dict, title: str):
    df = pd.DataFrame({"Class": CLASS_ORDER, "Probability": [probs.get(c, 0.0) for c in CLASS_ORDER]})
    st.caption(title)
    st.bar_chart(df.set_index("Class"), height=170, color="#3fb6ff")


def plot_shap_waterfall(shap_exp: RfShapExplanation, sample_idx: int, class_idx: int, max_display: int = 12):
    """Render a local SHAP waterfall plot for one beat and one RF class."""
    expl = shap.Explanation(
        values=shap_exp.values[sample_idx, :, class_idx],
        base_values=float(shap_exp.base_values[sample_idx, class_idx]),
        data=shap_exp.data[sample_idx],
        feature_names=shap_exp.feature_names,
    )
    plt.close("all")
    fig = plt.figure(figsize=(7.5, 4.8), facecolor="#f8fafc")
    shap.plots.waterfall(expl, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.patch.set_facecolor("#f8fafc")
    for ax in fig.axes:
        ax.set_facecolor("#f8fafc")
    cls_name = shap_exp.class_names[class_idx]
    fig.suptitle(f"SHAP Waterfall — {cls_name}", fontsize=11, fontweight="bold", color="#0f172a", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def plot_shap_local_bars(shap_exp: RfShapExplanation, sample_idx: int, class_idx: int, top_n: int = 12):
    """Render a dark-themed horizontal bar chart of signed SHAP values for one beat."""
    sv = shap_exp.values[sample_idx, :, class_idx]
    feats = shap_exp.feature_names
    vals = shap_exp.data[sample_idx]
    order = np.argsort(np.abs(sv))[-top_n:]
    labels = [f"{feats[i]} = {vals[i]:.3f}" for i in order]
    scores = sv[order]
    bar_colors = ["#ff4b5c" if v >= 0 else "#3fb6ff" for v in scores]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")
    ax.barh(range(len(order)), scores, color=bar_colors, edgecolor="none", height=0.68)
    ax.axvline(0.0, color="#8b949e", linewidth=1.0, linestyle="--")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(labels, color="#e8eaed", fontsize=9)
    ax.set_xlabel("SHAP value (impact on class probability)", color="#c9d1d9", fontsize=9)
    cls_name = shap_exp.class_names[class_idx]
    ax.set_title(f"Top Feature Contributions — {cls_name}", color="white", fontsize=11, fontweight="bold")
    ax.tick_params(colors="#c9d1d9")
    for sp in ax.spines.values():
        sp.set_color("#30363d")
    ax.grid(axis="x", alpha=0.14)
    fig.tight_layout()
    return fig


def plot_shap_class_importance(shap_exp: RfShapExplanation, top_n: int = 14):
    """Render stacked mean |SHAP| feature importance across Normal / Subendocardial / Transmural."""
    mean_abs = np.mean(np.abs(shap_exp.values), axis=0)  # (n_features, n_classes)
    totals = mean_abs.sum(axis=1)
    order = np.argsort(totals)[-top_n:]
    feats = [shap_exp.feature_names[i] for i in order]

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")
    left = np.zeros(len(order))
    for c_idx, cls_name in enumerate(shap_exp.class_names):
        vals = mean_abs[order, c_idx]
        ax.barh(range(len(order)), vals, left=left, label=cls_name,
                color=COLORS.get(cls_name, "#3fb6ff"), height=0.68)
        left += vals
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(feats, color="#e8eaed", fontsize=9)
    ax.set_xlabel("Mean |SHAP value| across analysed beats", color="#c9d1d9", fontsize=9)
    ax.set_title("Random Forest Feature Importance by Class (Mean |SHAP|)", color="white",
                 fontsize=11, fontweight="bold")
    ax.tick_params(colors="#c9d1d9")
    for sp in ax.spines.values():
        sp.set_color("#30363d")
    ax.grid(axis="x", alpha=0.14)
    ax.legend(facecolor="#161b26", edgecolor="#30363d", labelcolor="white", loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_shap_summary(shap_exp: RfShapExplanation, class_idx: int, max_display: int = 12):
    """Render a multi-beat SHAP beeswarm summary plot for the chosen class."""
    plt.close("all")
    df_data = pd.DataFrame(shap_exp.data, columns=shap_exp.feature_names)
    fig = plt.figure(figsize=(9.0, 4.8), facecolor="#f8fafc")
    shap.summary_plot(
        shap_exp.values[:, :, class_idx],
        df_data,
        max_display=max_display,
        show=False,
    )
    fig = plt.gcf()
    fig.patch.set_facecolor("#f8fafc")
    for ax in fig.axes:
        ax.set_facecolor("#f8fafc")
    cls_name = shap_exp.class_names[class_idx]
    fig.suptitle(f"Multi-Beat SHAP Summary (Beeswarm) — {cls_name}", fontsize=11, fontweight="bold",
                 color="#0f172a", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


# ------------------------------------------------------------------ sidebar
st.sidebar.markdown("## 🫀 CardioVision Offline")
page = st.sidebar.radio("Navigation", ["Home", "Analyse ECG"], label_visibility="collapsed")

models = None
try:
    models = get_models()
except Exception as exc:
    st.sidebar.error(f"Failed to load the required Random Forest model: {exc}")

if models is not None:
    st.sidebar.markdown("---")
    st.sidebar.subheader("Model status")
    for name, (ok, msg) in models.status.items():
        (st.sidebar.success if ok else st.sidebar.warning)(f"{name}: {msg}")

# ------------------------------------------------------------------ home
if page == "Home":
    st.markdown("<div class='cv-title'>🫀 CardioVision</div>", unsafe_allow_html=True)
    st.markdown("<div class='cv-sub'>Offline ECG analysis - upload a previously recorded ECG, run the "
                "trained Random Forest / Bi-LSTM models, view Normal / Low / High risk grading, and inspect "
                "Random Forest SHAP feature explanations.</div>",
                unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.markdown("<div class='cv-card'><b>1 · Upload</b><br>Open <i>Analyse ECG</i> and upload a CSV or TXT file "
                "containing your recorded ECG.</div>", unsafe_allow_html=True)
    c2.markdown("<div class='cv-card'><b>2 · Check</b><br>Review the file details and the waveform, and "
                "set the sampling frequency if it differs from 250 Hz.</div>", unsafe_allow_html=True)
    c3.markdown("<div class='cv-card'><b>3 · Analyse &amp; Explain</b><br>Press <i>Analyse ECG</i> to denoise "
                "the signal, grade risk (Normal / Low / High), and view RF SHAP plots.</div>", unsafe_allow_html=True)
    st.markdown("### Accepted files")
    st.markdown(
        "- **Single recording:** one column (or one row) of numeric samples, `.csv` or `.txt`, no header needed.\n"
        f"- **Beat table:** one beat per row ({BEAT_LEN} samples, optionally followed by a class-label column, "
        "which is ignored). Each row is analysed separately.\n"
        "- Missing values (up to 5 %) are interpolated; flat, too-short or non-numeric data is rejected "
        "with an explanation.")
    with st.expander("About the models and their limitations"):
        st.markdown(
            "- The system was built with a wavelet-denoising pipeline, a Random Forest on wavelet-band "
            "statistics, and a bidirectional LSTM on the denoised beat. Models see **one 300-sample beat**, "
            "chosen around the middle R-peak for longer recordings.\n"
            "- Models expect single-lead beats sampled at about **250 Hz**.\n"
            "- This is a **research / educational prototype, not a medical device**. Its outputs must not be "
            "used for diagnosis or treatment decisions.\n"
            "- Reported accuracy figures from training were obtained on a class-balanced dataset that is "
            "largely synthetic (SMOTE), so real-world performance is expected to be lower.")

# ------------------------------------------------------------------ analyse
else:
    st.markdown("<div class='cv-title'>Analyse ECG</div>", unsafe_allow_html=True)
    st.markdown("<div class='cv-sub'>Upload a recorded ECG file, check it, then run the analysis.</div>",
                unsafe_allow_html=True)
    if models is None:
        st.stop()

    st.markdown("### 1 · Upload ECG")
    left, right = st.columns([3, 1])
    with left:
        uploaded = st.file_uploader("ECG file", type=[e.lstrip(".") for e in ALLOWED_EXTENSIONS],
                                    label_visibility="collapsed")
    with right:
        fs = int(st.number_input("Sampling frequency (Hz)", min_value=50, max_value=2000, value=DEFAULT_FS, step=10,
                                 help="Not stored in CSV/TXT files. The original models assume 250 Hz."))
        max_seg = int(st.number_input("Max beats to analyse", min_value=1, max_value=2000, value=200, step=50,
                                      help="Only used for files with one beat per row."))

    if uploaded is None:
        st.info("Upload a `.csv` or `.txt` ECG file to begin.")
        st.session_state.pop("results", None)
        st.stop()

    raw_bytes = uploaded.getvalue()
    file_key = (uploaded.name, len(raw_bytes), fs, max_seg)
    if st.session_state.get("file_key") != file_key:      # new/changed file -> drop stale results
        st.session_state["file_key"] = file_key
        st.session_state.pop("results", None)

    try:
        ecg: LoadedECG = load_ecg_file(uploaded.name, raw_bytes, max_segments=max_seg)
    except ECGFileError as exc:
        st.error(f"**This file can't be analysed.** {exc}")
        st.stop()

    n_seg = len(ecg.segments)
    info = st.columns(4)
    info[0].metric("File", ecg.file_name)
    info[1].metric("Size", f"{len(raw_bytes)/1024:.1f} KB")
    info[2].metric("Table shape", f"{ecg.n_rows} × {ecg.n_cols}")
    info[3].metric("Layout", "Single recording" if ecg.layout == "single_signal" else f"{n_seg} beat(s)")
    for n in ecg.notes:
        st.warning(n)
    if ecg.skipped:
        with st.expander(f"{len(ecg.skipped)} skipped row(s)"):
            st.write(pd.DataFrame(ecg.skipped, columns=["Row", "Reason"]))

    if ecg.layout == "beat_table" and n_seg > 1:
        view_i = int(st.number_input("Preview beat #", min_value=1, max_value=n_seg, value=1)) - 1
    else:
        view_i = 0
    preview = normalize_amplitude(ecg.segments[view_i])
    if len(preview) < BEAT_LEN:
        st.warning(f"This segment has {len(preview)} samples, fewer than the {BEAT_LEN}-sample beats the "
                   "models were trained on. Results may be unreliable.")
    st.pyplot(plot_waveform(preview, fs, "Uploaded ECG" + (f" - beat {view_i + 1}" if n_seg > 1 else "")),
              clear_figure=True)

    if st.button("🔬 Analyse ECG", type="primary"):
        results: list[AnalysisResult] = []
        bar = st.progress(0.0, text="Analysing...")
        failed = []
        for i, seg in enumerate(ecg.segments):
            try:
                results.append(analyze_signal(seg, models, fs))
            except Exception as exc:
                results.append(None)
                failed.append((ecg.segment_rows[i], str(exc)))
            bar.progress((i + 1) / n_seg, text=f"Analysing {i + 1}/{n_seg}")
        ok_items = [r for r in results if r is not None]
        rf_shap = None
        if ok_items:
            bar.progress(1.0, text="Computing Random Forest SHAP explanations...")
            explainer = get_rf_explainer(models.rf)
            rf_shap = explain_rf_batch(explainer, models, [r.rf_features for r in ok_items])
        bar.empty()
        st.session_state["results"] = {"items": results, "failed": failed, "rf_shap": rf_shap}

    # ------------------------------------------------------------ results
    stored = st.session_state.get("results")
    if stored:
        items = stored["items"]
        ok_idx = [i for i, r in enumerate(items) if r is not None]
        if stored["failed"]:
            st.error(f"{len(stored['failed'])} segment(s) failed during analysis: "
                     + "; ".join(f"row {r}: {m}" for r, m in stored["failed"][:3]))
        if not ok_idx:
            st.stop()

        finals = Counter(items[i].final_label for i in ok_idx)
        overall, overall_n = finals.most_common(1)[0]
        risk_counts = Counter(items[i].risk_level for i in ok_idx)
        ok_pos_map = {orig_i: pos for pos, orig_i in enumerate(ok_idx)}

        st.markdown("### 2 · Analysis results & Risk Assessment")
        if len(ok_idx) > 1:
            sel = st.selectbox("Beat to inspect", ok_idx,
                               format_func=lambda i: (f"Beat {i + 1} (row {ecg.segment_rows[i]}) — "
                                                      f"{items[i].final_label} [{items[i].risk_level} Risk]"))
        else:
            sel = ok_idx[0]
        r: AnalysisResult = items[sel]
        sel_shap_pos = ok_pos_map[sel]

        rf_conf = max(r.rf_probs.values()) * 100.0 if r.rf_probs else 0.0
        sub = f"Source: {r.final_source} · confidence {rf_conf:.1f}%"
        risk_badge_bg = RISK_COLORS.get(r.risk_level, "#444")
        st.markdown(
            f"<div class='cv-banner' style='background:{COLORS.get(r.final_label, '#444')}'>"
            f"<small>Prediction for {'this beat' if len(ok_idx) > 1 else 'this recording'}</small>"
            f"<h1>{r.final_label}</h1>"
            f"<small>{sub}</small>"
            f"<div style='margin-top:10px;display:inline-block;padding:5px 14px;border-radius:999px;"
            f"background:rgba(14,17,23,0.45);border:1px solid rgba(255,255,255,0.35);font-size:0.95rem;'>"
            f"Risk Level: <b>{r.risk_level}</b> · Ischemic Risk Score: <b>{r.ischemic_risk_pct:.1f}%</b>"
            f"</div></div>",
            unsafe_allow_html=True,
        )
        st.write("")

        rk1, rk2, rk3 = st.columns(3)
        rk1.markdown(
            f"<div class='cv-card' style='border-left:4px solid {COLORS.get(r.final_label, '#3fb6ff')}'>"
            f"<small style='color:#9aa4b2'>Classification</small><br>"
            f"<b style='font-size:1.15rem'>{r.final_label}</b></div>",
            unsafe_allow_html=True,
        )
        rk2.markdown(
            f"<div class='cv-card' style='border-left:4px solid {risk_badge_bg}'>"
            f"<small style='color:#9aa4b2'>Risk Tier (Normal / Low / High)</small><br>"
            f"<b style='font-size:1.15rem;color:{risk_badge_bg}'>{r.risk_level} Risk</b></div>",
            unsafe_allow_html=True,
        )
        rk3.markdown(
            f"<div class='cv-card' style='border-left:4px solid #3fb6ff'>"
            f"<small style='color:#9aa4b2'>Ischemic Probability (1 − P(Normal))</small><br>"
            f"<b style='font-size:1.15rem'>{r.ischemic_risk_pct:.1f}%</b></div>",
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown(f"**Interpretation:** {INTERPRETATION.get(r.final_label, '')}")
        st.markdown(f"**Risk Grading:** {RISK_INTERPRETATION.get(r.risk_level, '')} "
                    f"*(source: {r.risk_source})*")

        c_rf, c_lstm = st.columns(2)
        with c_rf:
            st.markdown(f"**Random Forest** → {r.rf_label} *(Risk: {r.risk_level})*")
            prob_chart(r.rf_probs, "Class probabilities")
        with c_lstm:
            if r.lstm_label:
                st.markdown(f"**Bi-LSTM** → {r.lstm_label}")
                prob_chart(r.lstm_probs, "Class probabilities")
            else:
                st.markdown("**Bi-LSTM** → not available")
        if r.lstm_label:
            if r.lstm_label == r.rf_label:
                st.success("Random Forest and Bi-LSTM give the same classification for this input.")
            else:
                st.warning("Random Forest and Bi-LSTM give **different** classifications for this input - "
                           "treat the result as uncertain.")

        beat_span = (r.beat_start, r.beat_start + len(r.beat))
        st.pyplot(plot_waveform(r.signal, fs, "Processed ECG", clean=r.clean_signal, beat_span=beat_span),
                  clear_figure=True)
        feats = pd.DataFrame([(k, "N/A" if v is None else round(v, 3)) for k, v in r.clinical_features.items()],
                             columns=["Clinical feature (informational)", "Value"])
        st.dataframe(feats, hide_index=True)

        # -------------------------------------------------------- SHAP
        st.markdown("### 3 · Random Forest Explainability (SHAP)")
        rf_shap: RfShapExplanation | None = stored.get("rf_shap")
        if rf_shap is None:
            explainer = get_rf_explainer(models.rf)
            rf_shap = explain_rf_batch(explainer, models, [items[i].rf_features for i in ok_idx])
            stored["rf_shap"] = rf_shap

        default_cls_idx = rf_shap.class_names.index(r.rf_label) if r.rf_label in rf_shap.class_names else 0
        sel_cls_idx = st.selectbox(
            "Target class to explain with SHAP",
            options=list(range(len(rf_shap.class_names))),
            index=default_cls_idx,
            format_func=lambda idx: (
                f"{rf_shap.class_names[idx]}"
                + (" (predicted)" if rf_shap.class_names[idx] == r.rf_label else "")
            ),
        )
        st.caption(
            "SHAP shows how each wavelet-band feature pushes the Random Forest probability up (red) "
            "or down (blue) relative to the model's baseline expectation."
        )

        sh_left, sh_right = st.columns(2)
        with sh_left:
            st.pyplot(plot_shap_waterfall(rf_shap, sel_shap_pos, sel_cls_idx), clear_figure=True)
        with sh_right:
            st.pyplot(plot_shap_local_bars(rf_shap, sel_shap_pos, sel_cls_idx), clear_figure=True)

        st.pyplot(plot_shap_class_importance(rf_shap), clear_figure=True)
        if len(ok_idx) > 1:
            st.pyplot(plot_shap_summary(rf_shap, sel_cls_idx), clear_figure=True)

        with st.expander("Inspect SHAP feature values for the selected beat"):
            shap_table = pd.DataFrame({
                "Feature": rf_shap.feature_names,
                "Feature value": np.round(rf_shap.data[sel_shap_pos], 5),
                **{f"SHAP ({cls})": np.round(rf_shap.values[sel_shap_pos, :, c_i], 5)
                   for c_i, cls in enumerate(rf_shap.class_names)},
            })
            shap_table["|SHAP| (selected class)"] = np.abs(rf_shap.values[sel_shap_pos, :, sel_cls_idx])
            shap_table = shap_table.sort_values("|SHAP| (selected class)", ascending=False).drop(
                columns=["|SHAP| (selected class)"]
            )
            st.dataframe(shap_table, hide_index=True)

        # -------------------------------------------------------- summary
        st.markdown("### 4 · Analysis summary")
        n_samples = sum(len(ecg.segments[i]) for i in ok_idx)
        dominant_risk, dominant_risk_n = risk_counts.most_common(1)[0]
        peak_risk = "High" if risk_counts["High"] > 0 else ("Low" if risk_counts["Low"] > 0 else "Normal")
        if ecg.layout == "single_signal":
            dur = f"{len(ecg.segments[0]) / fs:.2f} s"
            final_txt = r.final_label
            risk_txt = r.risk_level
        else:
            dur = f"{len(ecg.segments[ok_idx[0]]) / fs:.2f} s per beat"
            final_txt = f"{overall} ({overall_n} of {len(ok_idx)} beats)"
            risk_txt = f"Dominant: {dominant_risk} ({dominant_risk_n}/{len(ok_idx)}) · Peak: {peak_risk}"
        summary = pd.DataFrame({
            "Item": ["Uploaded file", "Signal duration", "Sampling frequency", "Samples processed",
                     "Segments analysed", "Final prediction", "Risk level"],
            "Value": [ecg.file_name, dur, f"{fs} Hz (user-specified / default)", f"{n_samples:,}",
                      f"{len(ok_idx)}", final_txt, risk_txt]})
        st.dataframe(summary, hide_index=True)

        if len(ok_idx) > 1:
            rc1, rc2, rc3 = st.columns(3)
            rc1.metric("Normal Risk beats", risk_counts.get("Normal", 0))
            rc2.metric("Low Risk beats", risk_counts.get("Low", 0))
            rc3.metric("High Risk beats", risk_counts.get("High", 0))
            risk_df = pd.DataFrame({
                "Risk Level": RISK_ORDER,
                "Beats": [risk_counts.get(lvl, 0) for lvl in RISK_ORDER],
            })
            st.caption("Risk distribution across analysed beats (Normal / Low / High)")
            st.bar_chart(risk_df.set_index("Risk Level"), height=180, color="#3fb6ff")

            st.caption("For multi-beat files the final prediction is simply the most frequent per-beat "
                       "classification; the models themselves only ever see one beat at a time.")
            table = pd.DataFrame({
                "Beat": [i + 1 for i in ok_idx],
                "Row": [ecg.segment_rows[i] for i in ok_idx],
                "Final": [items[i].final_label for i in ok_idx],
                "Risk": [items[i].risk_level for i in ok_idx],
                "Ischemic Risk %": [round(items[i].ischemic_risk_pct, 1) for i in ok_idx],
                "Random Forest": [items[i].rf_label for i in ok_idx],
                "Bi-LSTM": [items[i].lstm_label or "n/a" for i in ok_idx],
            })
            if ecg.labels is not None:
                names = {0.0: "Transmural Ischemia", 1.0: "Subendocardial Ischemia", 2.0: "Normal"}
                table["Label in file"] = [names.get(float(ecg.labels[i]), "?") for i in ok_idx]
            st.dataframe(table, hide_index=True)
