# Anomaly Detection — WiFi/LTE & OTFS Signal Research

Unsupervised anomaly detection on raw IQ radio signals using deep autoencoder pipelines. Two parallel research lines: one targeting WiFi/LTE signals, one targeting OTFS (Orthogonal Time Frequency Space) waveforms.

---

## Repository Structure

```
anomaly-detection/
├── notebook.ipynb        # Active notebook (tracks history across branches)
├── wifi_band_boosted.cfile  # GNU Radio IQ capture — clean WiFi signal (source data)
├── .gitignore
└── README.md
```

### Branches

| Branch | Focus | Notebooks | Status |
|---|---|---|---|
| `main` | WiFi/LTE — initial 4-version arc | v1 scaffold → v4 final | Complete |
| `wifi-lte` | WiFi/LTE — LSTM+DAE pipeline iterations | A1 → A3 | Complete |
| `otfs` | OTFS 3-way autoencoder pipeline | B1 → B8 | Active |
| `otfs-clean` | OTFS — full Keras/TensorFlow rewrite | C1 | Experimental |

---

## Signal Data

**`wifi_band_boosted.cfile`** — GNU Radio complex float32 IQ capture of a clean WiFi signal recorded at **5 MHz sample rate**. Used as the normal-class training signal across all notebooks.

- Format: GNU Radio `.cfile` (interleaved `complex64`)
- Sample rate: 5 MHz
- Used in: all OTFS notebooks (`B6`–`B8`, `otfs-clean`) and WiFi/LTE pipeline (`main`, `wifi-lte`)
- Load with: `np.fromfile(path, dtype=np.complex64)`

Anomalies are **synthetically injected** into test windows at runtime — the `.cfile` itself contains only clean signal.

---

## Branch Histories

### `main` — Original WiFi/LTE arc

| Commit | Notebook | Key Change |
|---|---|---|
| v1 | `AnomalyDetection.ipynb` | Script stubs: DAE + LSTM + scoring scaffolded, no outputs |
| v2 | `AnomalyDetection_(1).ipynb` | First runnable version — loads `.npy` features, trains both models |
| v3 | `AnomalyDetection_(2).ipynb` | Expanded eval: confusion matrix, ROC/PR curves, score timeline |
| v4 | `Anomaly_Detection_Final.ipynb` | Full rewrite — raw `.cfile` input, CONFIG cell, band estimation, GPU |

### `wifi-lte` — LSTM+DAE pipeline refinements

| Commit | Notebook | Key Change |
|---|---|---|
| A1 | `Copy_of_Anomaly_Detection_Final.ipynb` | Baseline — `FREQ_SUBSAMPLE=4` (aggressive, lossy) |
| A2 | `Copy_of_Anomaly_Detection_Final_(1).ipynb` | Tuned to `FREQ_SUBSAMPLE=1` (full resolution), added alpha fusion optimization |
| A3 | `LSTM_DAE_Anomaly_Detection.ipynb` | Most complete — Drive mount, band estimation, confusion matrix, ROC plots |

### `otfs` — OTFS 3-Way pipeline

| Commit | Notebook | Key Change |
|---|---|---|
| B1 | `OTFS_Anomaly_Detection.ipynb` | Single-domain OTFS experiment — stealthy chirp anomaly, 19 cells |
| B2 | `OTFS_Anomaly_Detection 2:19.ipynb` | Added 3 analysis/visualization cells |
| B3 | `OTFS_3Way_Anomaly_Detection.ipynb` | Full rewrite: 3 simultaneous autoencoders (time/freq/OTFS), no outputs |
| B4 | `OTFS_3Way_Anomaly_Detection_(1).ipynb` | First run — inference cell hotfixed mid-execution |
| B5 | `OTFS_3Way_Anomaly_Detection_(2).ipynb` | Training cell rewritten, full clean re-run (exec 72–85) |
| B6 | `OTFS_3Way_Anomaly_Detection_3_DAE.ipynb` | Rewrote freq anomaly injection, 3-domain viz, updated P/R/F1 summary |
| B7 | `OTFS_3Way_AnomalyDB.ipynb` | Major expansion: 8-anomaly database architecture, scaffold |
| B8 | `OTFS_3Way_AnomalyDB_(1).ipynb` | EarlyStopping, Dropout, OTFS reference profile, diagnostics (exec 77–84) |

### `otfs-clean` — Keras/TensorFlow rewrite

| Commit | Notebook | Key Change |
|---|---|---|
| C1 | `OTFS_AnomalyDetection_Clean.ipynb` | Full rewrite: PyTorch → Keras/TensorFlow, same 3-way architecture |

---

## Pipelines

### WiFi/LTE Pipeline (`main`, `wifi-lte`)

Detects anomalous LTE-like bursts injected into a clean WiFi recording.

```
Raw .cfile → Windowing → Time features (re/im/mag/ang)
                       → Freq features (FFT magnitude)
                            ↓
                    Time DAE (dense AE, per-sample MSE)
                    Freq LSTM-AE (sequence reconstruction)
                    Band estimator (energy distribution)
                            ↓
                    Fusion score (weighted sum)
                            ↓
                    Threshold @ 99th percentile of val scores
                            ↓
                    Anomaly labels + P/R/F1/AUC
```

### OTFS 3-Way Pipeline (`otfs`)

Three autoencoders trained independently, each blind to different anomaly types — diversity creates robustness.

```
Raw .cfile → Windowing (T=8000 samples @ 5 MHz)
                       → Time features    → Time AE     (catches amplitude bursts)
                       → Freq features    → Freq AE     (catches narrowband tones)
                       → OTFS DD map      → OTFS AE     (catches moving chirps)
                            ↓
                    Per-detector MSE scores
                    L2-regularised fusion weight search
                            ↓
                    Per-family AUC table + ROC curves
```

**Anomaly types injected (AnomalyDB edition):**
- Amplitude burst
- Narrowband tone
- Moving chirp (Doppler)
- LTE-like burst
- Wideband noise
- Frequency hop
- Phase anomaly
- Pilot contamination

---

## Models

| Model | Domain | Architecture | Input Shape |
|---|---|---|---|
| Time DAE | Time | Dense autoencoder | `(N, 4)` — re/im/mag/ang per sample |
| Freq LSTM-AE | Frequency | LSTM sequence AE | `(N, K, 1)` — FFT magnitude bins |
| OTFS AE | Delay-Doppler | Dense/Conv AE | `(N, N_SC × N_SYM)` — DD map |

---

## Anomaly Injection Strategy

All anomalies are injected synthetically into test-set windows only. Training and validation windows are always clean, ensuring models learn the normal signal distribution.

Injection happens at runtime — the `.cfile` source data is never modified.

---

## Requirements

```
numpy
torch          # PyTorch pipeline (main / wifi-lte / otfs branches)
tensorflow     # Keras pipeline (otfs-clean branch only)
scikit-learn
matplotlib
scipy
pandas
```

---

## Notes

- All notebooks were developed in Google Colab with T4 GPU acceleration
- The `.cfile` format is GNU Radio standard: interleaved `float32` real/imaginary pairs
- Execution counts in committed notebooks reflect the actual run order — out-of-sequence counts indicate cells were re-run or hotfixed during development
