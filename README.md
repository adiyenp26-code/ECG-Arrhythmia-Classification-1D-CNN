# ECG Arrhythmia Classification: 1D CNN on the MIT-BIH Dataset

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)

This repository implements an end-to-end deep learning pipeline for automated multi-class classification of cardiac arrhythmias from electrocardiogram (ECG) signals. Using a 1D Convolutional Neural Network (1D-CNN), the system processes raw ECG waveforms from the MIT-BIH Arrhythmia Dataset, extracts beat-centered segments, and classifies rhythms according to the standard AAMI five-class scheme. Emphasis is placed on handling class imbalance via weighted training, with evaluation focusing on clinically relevant metrics like sensitivity and specificity.

This project demonstrates the practicality of deep learning for ECG analysis, serving as an assistive tool for clinicians. **Note:** This is an engineering evaluation study and is **not intended for clinical use or deployment**.

## 🎯 Problem Formulation

The task is framed as a multi-class supervised classification problem for arrhythmia detection:

X → {N, S, V, F, Q}

Where:
- X  is a beat-centered ECG segment (1.2-second window at 360 Hz, normalized).
- Classes follow the AAMI scheme: N (Normal/Bundle Branch Block), S (Supraventricular Ectopic), V (Ventricular Ectopic), F (Fusion), Q (Unknown/Paced).
- Class imbalance is addressed through class weighting to prioritize minority rhythms.
- Evaluation uses threshold-dependent (confusion matrices) and threshold-independent (ROC curves) metrics, simulating real-world scenarios where missing high-risk arrhythmias (e.g., V) has severe consequences.

This approach supports rapid, consistent analysis of long-term ECG recordings, reducing observer variability.

## 🗂️ Dataset

Sourced from the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/), this benchmark contains annotated ECG recordings from 48 subjects at 360 Hz sampling. Each record includes raw waveforms (`.dat`), metadata (`.hea`), and beat annotations (`.atr`).

| Class | Description                  |
|-------|------------------------------|
| N     | Normal and bundle branch block beats |
| S     | Supraventricular ectopic beats |
| V     | Ventricular ectopic beats    |
| F     | Fusion beats                 |
| Q     | Unknown or paced beats       |

**Expected Structure in `data_raw/`**:
```
data_raw/
├── RECORDS
├── 100.dat, 100.hea, 100.atr
├── 101.dat, 101.hea, 101.atr
└── ... (up to 48 records)
```

**Important:** Download the dataset from PhysioNet and place files in `data_raw/`. Processed data (e.g., `X.npy`, `y.npy`) is generated in `data_processed/` and not included due to size and licensing.

### Preprocessing Pipeline
- Load waveforms and annotations via `wfdb`.
- Detect R-peaks and extract 1.2-second windows centered on each beat.
- Normalize using robust scaling (median/MAD, clipped to [-10, 10]).
- Map MIT-BIH symbols to AAMI classes; cap beats per record at 5000 for efficiency.
- Output: NumPy arrays for X (shape: [N, 432, 1]) and y ([N]), plus `meta.csv`.

This preserves physiological morphology while enabling direct learning of discriminative features.

## 🧠 Methodology

### Signal Preprocessing
Raw ECGs are segmented into heartbeat-centered time-series, normalized, and labeled per AAMI standards. See `src/preprocess.py` for details.

### Model Architecture: 1D-CNN
A lightweight 1D-CNN extracts hierarchical temporal features from raw segments:
- Input: (432, 1) — 1.2s at 360 Hz.
- Layers: Conv1D (32/64/128 filters) + BatchNorm + ReLU + MaxPooling + Dropout (0.3) + GlobalAvgPool + Dense (128) + Softmax.
- Optimization: Adam (lr=1e-3), Sparse Categorical Cross-Entropy with class weights, EarlyStopping, ReduceLROnPlateau.
- Rationale: Suited for time-series biomedical data; learns morphology without handcrafted features.

Trained on 80/20 train/validation split with stratification.

## 📊 Results and Evaluation

Results are auto-generated in `results/` post-training—no retraining needed. Focus is on clinical metrics: high sensitivity for V (ventricular ectopics, linked to sudden cardiac death) and ROC-AUC for separability.

### Key Outputs
- `ecg_aami_cnn.keras`: Trained model.
- `accuracy.png` & `loss.png`: Training/validation curves (smooth convergence, no overfitting).
- `confusion_matrix.png`: Strong N/V separation; S/N overlap reflects physiological similarity.
- `roc_curve.png`: One-vs-rest ROCs (high AUC for V ~0.95+).
- `classification_report.txt`: Precision/recall/F1 per class.
- `clinical_metrics.csv`: Sensitivity/specificity/TP/FP/FN/TN per class.
- `technical_summary.txt`: Overview with class weights.
- `class_weight_note.txt`: Imbalance mitigation details.

**Key Observations**:
- Excellent V detection (high sensitivity/specificity).
- S/N misclassifications common but clinically expected.
- Aligns with literature: CNNs outperform feature-based methods on MIT-BIH.

## 🧪 Simulation-Based Prediction

Run deployment-like inference on raw ECG records:
```
python src/predict.py --data_raw data_raw --model results/ecg_aami_cnn.keras --out results/predictions.csv
```

- Segments beats from `data_raw/RECORDS`.
- Outputs `predictions.csv`: Per-beat predictions, confidences, true labels, and class probabilities (e.g., `p_N`, `p_V`).
- Simulates clinical workflows for offline review; caps at 2000 beats/record.

Example output preview:
| record | sample | symbol | aami_true | pred_class | confidence | p_N | p_S | p_V | p_F | p_Q |
|--------|--------|--------|-----------|------------|------------|-----|-----|-----|-----|-----|
| 100    | 120    | N      | N         | N          | 0.92       | 0.92 | 0.03| 0.02| 0.01| 0.02|

For simulation only—not validated clinically.

## 🧭 Code Navigation Guide

- `src/preprocess.py`: Loads MIT-BIH, segments beats, saves processed data.
- `src/train.py`: Builds/trains 1D-CNN, generates metrics/plots/model.
- `src/predict.py`: Inference on raw records, exports CSV predictions.

Scripts are modular, argparse-enabled, and CPU-optimized (batch=256).

## 💻 System Requirements

- **Python**: ≥ 3.9
- **Key Libraries**: NumPy, Pandas, Matplotlib, scikit-learn, WFDB, TensorFlow, tqdm (full list in `requirements.txt`).
- **Hardware**: CPU-supported; GPU optional for faster training (TensorFlow detects automatically).
- **RAM**: ≥ 8 GB recommended.

Install:
```
pip install -r requirements.txt
```

## 🔁 Reproducibility

1. Clone the repo:
   ```
   git clone https://github.com/YOUR_USERNAME/ecg-arrhythmia-gpu.git
   cd ecg-arrhythmia-gpu
   ```
2. Download MIT-BIH to `data_raw/` (see PhysioNet).
3. Install dependencies (above).
4. Preprocess:
   ```
   python src/preprocess.py --data_raw data_raw --out data_processed
   ```
5. Train:
   ```
   python src/train.py --data data_processed --results results --epochs 20 --batch 256
   ```
6. Predict:
   ```
   python src/predict.py --data_raw data_raw --model results/ecg_aami_cnn.keras --out results/predictions.csv
   ```

Fixed seeds (42) ensure reproducibility; inspect `results/` for artifacts.

## 🔬 Key Findings

- 1D-CNN effectively learns ECG morphology from raw signals, outperforming traditional methods.
- High sensitivity for V beats supports early detection of high-risk arrhythmias.
- Class weighting mitigates imbalance, preserving robustness for minority classes.
- Results align with literature, confirming scalability for clinical assistance.

## 🚀 Future Directions

- Aggregate to patient-level via sequence models (e.g., LSTM).
- Add attention for explainability and multi-lead fusion.
- Validate on larger/diverse datasets for generalization.
- Explore cost-sensitive learning for imbalanced clinical scenarios.

## 📜 License

This project is licensed under the MIT License—see [LICENSE](LICENSE) for details.

---

Star the repo or open an issue for discussions.

---

If this isn't what you meant (e.g., if the PDF paste was for extracting something specific like embedding diagrams or updating metrics), just clarify—happy to iterate!
