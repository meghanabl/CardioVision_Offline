"""Loading and validation of previously recorded ECG files (CSV / TXT).

This module only turns a file into one or more clean 1-D float signals.
It deliberately contains NO signal-processing logic: denoising, feature
extraction and normalisation live in ``pipeline.py`` / ``dashboard/inference.py``.

Supported layouts (mirrors what the original CardioVision "Upload CSV" mode accepted):

* **Single signal** - one column of samples, or one row of samples
  (e.g. a recorded strip such as ``recorded_ecg_data.csv``).
* **Beat table** - one beat per row, as in the project's training data
  (``300 samples + label`` = 301 columns, or the 188-column MIT-BIH style
  ``187 samples + label``). A trailing label column is detected and removed;
  every row is then analysed as its own segment.
* Any other multi-row / multi-column numeric table is treated as one segment per row.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MAX_FILE_BYTES = 50 * 1024 * 1024
MIN_SAMPLES = 100          # below this a wavelet decomposition is meaningless
BEAT_LEN = 300             # length the models were trained on
MAX_NAN_FRACTION = 0.05    # tolerated fraction of missing samples (interpolated)
MAX_SAMPLES_SINGLE = 2_000_000
ALLOWED_EXTENSIONS = (".csv", ".txt")


class ECGFileError(ValueError):
    """Raised with a user-readable message when a file cannot be used."""


@dataclass
class LoadedECG:
    file_name: str
    layout: str                       # "single_signal" | "beat_table"
    segments: list                    # list[np.ndarray] (cleaned, float64)
    segment_rows: list                # original row index of each kept segment (0-based)
    n_rows: int
    n_cols: int
    labels: np.ndarray | None = None  # ground-truth labels found in file (aligned with segments)
    notes: list = field(default_factory=list)
    skipped: list = field(default_factory=list)  # (row_index, reason)


def _detect_separator(text_head: str) -> str:
    for line in text_head.splitlines():
        line = line.strip()
        if not line:
            continue
        if "," in line:
            return ","
        if ";" in line:
            return ";"
        if "\t" in line:
            return "\t"
        return r"\s+"
    raise ECGFileError("The file is empty.")


def clean_segment(values: np.ndarray, label: str = "signal"):
    """Validate one 1-D signal. Returns (clean_array, note_or_None). Raises ECGFileError."""
    x = np.asarray(values, dtype=float).copy()
    x[~np.isfinite(x)] = np.nan
    good = np.flatnonzero(~np.isnan(x))
    if good.size == 0:
        raise ECGFileError(f"{label}: contains no valid numeric samples.")
    trimmed = int(good[0] + (x.size - 1 - good[-1]))
    x = x[good[0]: good[-1] + 1]                 # trim leading/trailing gaps
    nan_mask = np.isnan(x)
    note = None
    if trimmed:
        note = f"{label}: {trimmed} missing/invalid sample(s) at the start/end were trimmed."
    if nan_mask.any():
        frac = nan_mask.mean()
        if frac > MAX_NAN_FRACTION:
            raise ECGFileError(
                f"{label}: {frac:.1%} of samples are missing/invalid "
                f"(limit {MAX_NAN_FRACTION:.0%}).")
        idx = np.arange(x.size)
        x[nan_mask] = np.interp(idx[nan_mask], idx[~nan_mask], x[~nan_mask])
        filled = f"{label}: {int(nan_mask.sum())} missing/invalid sample(s) filled by linear interpolation."
        note = f"{note} {filled}" if note else filled
    if x.size < MIN_SAMPLES:
        raise ECGFileError(f"{label}: only {x.size} samples (minimum {MIN_SAMPLES}).")
    if not np.std(x) > 1e-12:
        raise ECGFileError(f"{label}: the signal is flat (zero variance) - not a valid ECG.")
    return x, note


def load_ecg_file(file_name: str, raw: bytes, max_segments: int | None = None) -> LoadedECG:
    """Parse and validate an uploaded file. Raises ECGFileError on unusable input."""
    if not file_name.lower().endswith(ALLOWED_EXTENSIONS):
        raise ECGFileError(f"Unsupported file type. Please upload one of: {', '.join(ALLOWED_EXTENSIONS)}.")
    if len(raw) == 0:
        raise ECGFileError("The file is empty.")
    if len(raw) > MAX_FILE_BYTES:
        raise ECGFileError(f"File is too large ({len(raw)/1e6:.1f} MB; limit {MAX_FILE_BYTES/1e6:.0f} MB).")

    head = raw[:4096].decode("utf-8-sig", errors="replace")
    sep = _detect_separator(head)
    try:
        df = pd.read_csv(io.BytesIO(raw), header=None, sep=sep, dtype=str,
                         encoding="utf-8-sig", encoding_errors="replace",
                         skip_blank_lines=False)   # a blank line in a one-column file is a missing sample
    except pd.errors.EmptyDataError:
        raise ECGFileError("The file is empty.")
    except pd.errors.ParserError as exc:
        raise ECGFileError(f"Could not parse the file as a rectangular table ({exc}). "
                           "Every row must contain the same number of values.")
    except Exception as exc:  # pragma: no cover - defensive
        raise ECGFileError(f"Could not read the file: {exc}")

    notes: list = []
    num = df.apply(pd.to_numeric, errors="coerce")

    # header row?  (first row has text but not a single number)
    if len(df) > 1 and num.iloc[0].isna().all() and df.iloc[0].notna().any():
        df, num = df.iloc[1:].reset_index(drop=True), num.iloc[1:].reset_index(drop=True)
        notes.append("Non-numeric first row was treated as a header and skipped.")

    bad_tokens = int((num.isna() & df.notna()).to_numpy().sum())
    if bad_tokens:
        notes.append(f"{bad_tokens} non-numeric value(s) were treated as missing.")

    # drop empty columns (trailing delimiter) and empty rows
    keep_cols = num.columns[num.notna().any(axis=0)]
    num = num[keep_cols]
    if num.empty:
        raise ECGFileError("No numeric ECG data was found in the file.")
    if num.shape[1] > 1:   # trailing blank lines in a table are not data (in one-column files they are gaps)
        last_valid = np.flatnonzero(num.notna().any(axis=1).to_numpy())[-1]
        num = num.iloc[: last_valid + 1]

    original_row_ids = num.index.to_numpy()
    arr = num.to_numpy(dtype=float)
    n_rows, n_cols = arr.shape

    labels = None
    if n_cols == 301 and np.isin(arr[:, -1], (0.0, 1.0, 2.0)).all():
        labels = arr[:, -1].copy()
        arr = arr[:, :-1]
        notes.append("Detected a trailing class-label column (300 samples + label); label removed from the signal.")
    elif n_cols == 188:
        labels = arr[:, -1].copy()
        arr = arr[:, :-1]
        notes.append("188-column layout (187 samples + label) detected; label column removed. "
                     "Note: beats are 187 samples, shorter than the 300-sample beats the models were trained on.")

    n_rows_f, n_cols_f = arr.shape
    segments, rows, skipped = [], [], []

    if n_rows_f == 1 or n_cols_f == 1:
        layout = "single_signal"
        if n_rows_f > 1 and n_cols_f == 1:
            vec = arr[:, 0]
        else:
            vec = arr.reshape(-1)
        if vec.size > MAX_SAMPLES_SINGLE:
            raise ECGFileError(f"Signal has {vec.size:,} samples; limit is {MAX_SAMPLES_SINGLE:,}.")
        sig, note = clean_segment(vec, "Signal")
        if note:
            notes.append(note)
        segments, rows = [sig], [0]
        labels = labels[:1] if labels is not None else None
    else:
        layout = "beat_table"
        kept_labels = []
        limit = max_segments if max_segments else n_rows_f
        for i in range(n_rows_f):
            if len(segments) >= limit:
                notes.append(f"Only the first {limit} valid segments were loaded (limit).")
                break
            try:
                seg, _ = clean_segment(arr[i], f"Row {int(original_row_ids[i])}")
            except ECGFileError as exc:
                skipped.append((int(original_row_ids[i]), str(exc)))
                continue
            segments.append(seg)
            rows.append(int(original_row_ids[i]))
            if labels is not None:
                kept_labels.append(labels[i])
        labels = np.array(kept_labels) if labels is not None else None
        if not segments:
            reason = skipped[0][1] if skipped else "no usable rows"
            hint = (" A two-column 'time, amplitude' file is not supported - upload the amplitude column only."
                    if n_cols_f == 2 else "")
            raise ECGFileError(f"No valid ECG segments found. First problem: {reason}.{hint}")
        if skipped:
            notes.append(f"{len(skipped)} row(s) were skipped as invalid.")

    return LoadedECG(file_name=file_name, layout=layout, segments=segments, segment_rows=rows,
                     n_rows=n_rows, n_cols=n_cols, labels=labels, notes=notes, skipped=skipped)
