 # CardioVision Offline

**An offline ECG analysis application using Machine Learning and Deep Learning.**

CardioVision Offline allows users to upload previously recorded ECG signals in CSV or TXT format, visualise the waveform, and analyse the signal using pretrained Random Forest and Bidirectional LSTM models.

The application provides:
- ECG waveform visualisation.
- ECG signal preprocessing and denoising.
- Random Forest classification.
- Bidirectional LSTM classification.
- Prediction probabilities.
- Three-class classification: Normal, Subendocardial Ischemia, and Transmural Ischemia.
- Three-tier risk categorisation: Normal, Low, and High.
- Informational ECG measurements when sufficient signal data is available.

**This is a research and educational prototype, not a medical device. Its predictions must not be used for clinical diagnosis or treatment decisions.**

## 1. Features

### ECG Upload and Visualisation
- Upload previously recorded ECG signals.
- View the uploaded ECG waveform.
- Specify the ECG sampling frequency.
- Analyse uploaded signals without requiring live hardware acquisition.

### Signal Processing
- ECG preprocessing and adaptive wavelet denoising.
- Symlet 8 (sym8) wavelet-based denoising.
- R-peak detection and beat selection.
- Wavelet feature extraction.

### Machine Learning and Deep Learning
The application uses two existing pretrained models:

**Random Forest**
- Uses 18 wavelet-based statistical features.
- Produces predictions for Normal, Subendocardial, and Transmural classes.
- Its prediction determines the final displayed classification.

**Bidirectional LSTM**
- Analyses the selected 300-sample ECG beat.
- Produces an independent classification result.

Both model outputs are displayed separately.

### Risk Categorisation
The application provides three risk categories:
- Normal
- Low
- High

Risk categorisation is derived from the Random Forest prediction and its class probabilities. It is a research-oriented risk indicator, not a clinical risk assessment.

### Clinical Measurements
The dashboard can display informational ECG measurements, including:
- QRS duration
- Heart rate
- ST deviation
- T-wave amplitude

The current NeuroKit2 wave-delineation implementation requires at least 4 seconds of continuous ECG data. For shorter recordings, unavailable measurements are displayed as N/A with an explanatory warning.

The application does not fabricate missing measurements by padding or repeating ECG beats.

## 2. Project Structure

```text
CardioVision_Offline/
│
├── dashboard/
│   ├── app.py
│   └── inference.py
│
├── preprocessing/
│   ├── pipeline.py
│   └── ecg_loader.py
│
├── models/
│   ├── rf_model.pkl
│   ├── label_encoder.pkl
│   ├── lstm_model.pth
│   └── lstm_label_encoder.pkl
│
├── data/
│   └── sample_ecg/
│
├── scripts/
│   ├── verify_offline.py
│   └── diagnose_model.py
│
├── results/
│   └── verification_report.md
│
├── requirements.txt
└── README.md
```

## 3. Installation

Clone the repository:

```bash
git clone https://github.com/meghanabl/CardioVision_Offline.git
```

Navigate into the project:

```bash
cd CardioVision_Offline
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## 4. Running the Application

From the project root, execute:

```bash
python -m streamlit run dashboard/app.py
```

The application will open in your browser.

Upload an ECG CSV or TXT file, specify its sampling frequency, and run the analysis.

## 5. Model Information

The application uses pretrained model files stored in the `models/` directory.

| Model | File |
|---|---|
| Random Forest | `rf_model.pkl` |
| Random Forest label encoder | `label_encoder.pkl` |
| Bidirectional LSTM | `lstm_model.pth` |
| LSTM label encoder | `lstm_label_encoder.pkl` |

The Random Forest uses 18 wavelet features. The Bi-LSTM receives a 300-sample ECG beat.

The Random Forest determines the final displayed classification, while the Bi-LSTM prediction is presented separately.

The models are loaded from existing trained files. Running the application does not retrain them.

## 6. Verification

Run the verification script:

```bash
python scripts/verify_offline.py
```

The script checks the offline application and its expected behaviour. Its report is available at:

```text
results/verification_report.md
```

## 7. Important Limitations

- The application analyses uploaded ECG recordings; it does not acquire ECG signals directly from hardware.
- The models expect ECG input consistent with their original training and preprocessing requirements.
- The default sampling frequency is 250 Hz. The actual recording frequency must be entered correctly.
- A 300-sample beat is used for model inference.
- Short recordings may not provide enough information for all clinical measurements.
- Synthetic test signals are useful for software and sensitivity testing but do not establish clinical accuracy.
- Model predictions are dependent on the training data and may not generalise to unseen real-world ECG recordings.
- Research prototype results should not be interpreted as confirmed diagnoses.

## 8. Technologies Used

- Python
- Streamlit
- NumPy
- Pandas
- SciPy
- Scikit-learn
- PyTorch
- NeuroKit2
- PyWavelets
- Matplotlib

## 9. Repository

GitHub: https://github.com/meghanabl/CardioVision_Offline

**CardioVision Offline — ECG Analysis Using Machine Learning and Deep Learning.**
