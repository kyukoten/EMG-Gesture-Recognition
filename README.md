# 🦾 Smart EMG Gesture Recognition System

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Machine Learning](https://img.shields.io/badge/ML-Random%20Forest%20%7C%20SMOTE%20%7C%20DSP-green)
![CI](https://github.com/kyukoten/EMG-Gesture-Recognition/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

A machine learning and causal digital signal processing (DSP) pipeline for classifying 7 human hand gestures from 8-channel surface Electromyography (sEMG) signals—engineered with zero window-overlap data leakage, exact offline-to-streaming filter parity, and 18 automated unit tests.

---

## ✨ Features

### Core Engineering Highlights
- **Leakage-Free Pre-Window Splitting (`dsp_utils.py`, `train_model.py`):** Splits raw recordings *before* filtering and overlapping window generation using subject-wise `StratifiedGroupKFold` (with automatic recording-wise and segment-wise fallbacks) so adjacent 50%-overlap windows never leak across train and test sets.
- **Causal Streaming DSP Parity:** Replaces non-causal `filtfilt` with a stateful 4th-order Butterworth bandpass filter (`sosfilt`) initialized via steady-state `sosfilt_zi`, ensuring sample-for-sample parity (`atol=1e-13`) between offline batch training and live streaming (`StreamingBandpassFilter` / `StreamingEMGProcessor`).
- **48-Feature Temporal Extraction:** Computes 6 time-domain sEMG features (**MAV, RMS, WL, SSI, ZC, WAMP**) across all 8 channels over 0.2s sliding windows (40 samples, 20-sample step), never crossing unmarked (`class 0`) rest gaps or recording boundaries.
- **Class Imbalance Mitigation:** Applies **SMOTE** strictly on training folds after splitting to boost minority gesture representation (e.g., *Extended Palm*) without test-set leakage.
- **Offline Replay & Hardware-Ready Serial Inference:** Includes both a causal historical-file replay prototype (`predict_from_file.py`) and a `pyserial` streaming interface (`predict_live.py`, structured for microcontroller integration; not validated on physical sensor hardware).
- **Automated Verification (`tests/`):** 18 `unittest` test cases validating strict filter causality, DC-transient suppression, batch-vs-streaming equivalence, cross-split perturbation leakage resistance, malformed serial input resilience, and authoritative label consistency across scripts.

---

## 📊 Model & Signal Processing Visuals

### Model Diagnostics (Confusion Matrix & Top-15 Feature Importances)
*(Archived plots from evaluation runs on the Kaggle sEMG dataset; run `python train_model.py` with `EMG-data.csv` to reproduce metrics under the current subject-held-out split.)*

| Confusion Matrix (SMOTE-Balanced Training) | Top 15 Engineered sEMG Features |
| :---: | :---: |
| ![Confusion Matrix](assets/rf_confusion_matrix_smote.png) | ![Feature Importance](assets/feature_importance_plot.png) |

### DSP Signal Comparisons (Raw vs. Causal Bandpass Filtered vs. Effort Envelope)
| Hand at Rest (Class 1) | Hand Clenched / Fist (Class 2) |
| :---: | :---: |
| ![Hand at Rest](assets/dsp_comparison_2.0sec_1_Hand_at_Rest.png) | ![Hand Clenched](assets/dsp_comparison_2.0sec_2_Hand_Clenched_%28Fist%29.png) |

| Wrist Flexion (Class 3) | Wrist Extension (Class 4) |
| :---: | :---: |
| ![Wrist Flexion](assets/dsp_comparison_2.0sec_3_Wrist_Flexion.png) | ![Wrist Extension](assets/dsp_comparison_2.0sec_4_Wrist_Extension.png) |

| Radial Deviations (Class 5) | Ulnar Deviations (Class 6) |
| :---: | :---: |
| ![Radial Deviations](assets/dsp_comparison_2.0sec_5_Radial_Deviations.png) | ![Ulnar Deviations](assets/dsp_comparison_2.0sec_6_Ulnar_Deviations.png) |

![Extended Palm](assets/dsp_comparison_2.0sec_7_Extended_Palm.png)

---

## 🛠️ Technology Stack

- **Core & Data:** Python 3.11, Pandas, NumPy
- **Digital Signal Processing:** SciPy (`butter`, `sosfilt`, `sosfilt_zi`), scikit-image (`view_as_windows`)
- **Machine Learning:** scikit-learn (`RandomForestClassifier`, `StratifiedGroupKFold`), imbalanced-learn (`SMOTE`), joblib
- **Visualization & Telemetry:** Matplotlib, Seaborn, PySerial
- **Testing & CI:** Python `unittest`, GitHub Actions

---

## 📁 Project Structure

```text
EMG-Gesture-Recognition/
├── .github/
│   └── workflows/
│       └── ci.yml                 # Automated CI running all 18 unit tests
├── assets/                        # Confusion matrix, feature importances & 7 DSP plots
├── tests/
│   ├── test_data_leakage.py       # Subject/recording pre-window split & zero-leakage tests
│   ├── test_gesture_labels.py     # Authoritative label & AST consistency checks
│   └── test_streaming_filter.py   # Strict causality, batch-streaming parity & mock serial tests
├── dsp_utils.py                   # Causal SOS filter, streaming processor, windowing & group splits
├── train_model.py                 # End-to-end leakage-free training, SMOTE & evaluation pipeline
├── predict_from_file.py           # Causal historical-file replay prototype
├── predict_live.py                # Hardware-ready PySerial streaming inference prototype
├── generate_visualization.py      # Raw vs. filtered vs. effort-envelope plot generator
├── requirements.txt               # Pinned minimum dependencies
├── LICENSE                        # MIT License
└── README.md
```

---

## 🎯 System Architecture

### 1. Digital Signal Processing (DSP) Module (`dsp_utils.py`)
- **Input:** 8-channel raw sEMG voltage stream (`200 Hz` sampling rate)
- **Bandpass Filter:** Causal 4th-order Butterworth (`20 Hz – 95 Hz`) in second-order sections (`sosfilt`) with steady-state `sosfilt_zi` initialization
- **Windowing:** `0.2s` window (`40` samples) with `0.1s` step (`20` samples, 50% overlap), segmented strictly within contiguous labeled blocks
- **Features (48 total — 6 per channel):** Mean Absolute Value (`MAV`), Root Mean Square (`RMS`), Waveform Length (`WL`), Simple Square Integral (`SSI`), Zero Crossings (`ZC`), and Willison Amplitude (`WAMP`)

### 2. Machine Learning Engine (`train_model.py`)
- **Split Strategy:** Pre-window subject-wise `StratifiedGroupKFold` (`test_size=0.3`, `random_state=42`) with recording-wise and contiguous-segment fallbacks
- **Class Balancing:** `SMOTE` applied strictly on training windows
- **Classifier:** `RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)`
- **Metrics Evaluated:** Per-class Precision, Recall, F1-Score, Confusion Matrix, and overall Accuracy on the held-out split

---

## 🚀 Quick Start

### 1. Clone & Install Dependencies
```bash
git clone [https://github.com/kyukoten/EMG-Gesture-Recognition.git](https://github.com/kyukoten/EMG-Gesture-Recognition.git)
cd EMG-Gesture-Recognition
pip install -r requirements.txt
```

### 2. Run the Automated Test Suite (No Dataset Required)
```bash
python -m unittest discover -s tests -v
```

### 3. Dataset Setup & Pipeline Execution
Due to file size limits, the raw dataset is not committed to the repository.
1. Download the [EMG Signal for Gesture Recognition Dataset](https://www.kaggle.com/datasets/sojanprajapati/emg-signal-for-gesture-recognition) from Kaggle.
2. Place `EMG-data.csv` in the repository root.
3. Run the scripts:
```bash
python train_model.py
python generate_visualization.py
python predict_from_file.py
```

---

## ⚙️ Configuration

- **Serial Interface (`predict_live.py`):** Configure `SENSOR_PORT` (default `'COM3'`) and `BAUD_RATE` (default `9600`; increase to `115200+` for full 200 Hz 8-channel hardware streaming).
- **DSP Parameters (`dsp_utils.py`):** `SAMPLE_RATE_HZ = 200`, `LOW_CUT_HZ = 20`, `HIGH_CUT_HZ = 95`, `FILTER_ORDER = 4`, `WINDOW_SAMPLES = 40`, `STEP_SAMPLES = 20`.

---

## 📝 License

Licensed under the MIT License — see the [LICENSE](LICENSE) file for details.