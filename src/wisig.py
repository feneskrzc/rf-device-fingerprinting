"""Shared ManyTx input, selection and per-record feature extraction."""
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "raw" / "ManyTx.pkl"
MODEL_PATH = ROOT / "models" / "rf_fingerprint_model.pkl"
RESULTS_DIR = ROOT / "results"
N_TX = 10
SEED = 42


FEATURE_NAMES = [
    "I_mean", "I_std",
    "Q_mean", "Q_std",
    "Magnitude_mean", "Magnitude_std",
    "Magnitude_max", "Magnitude_min",
    "RMS", "Energy",
    "Phase_mean", "Phase_var",
    "IQ_correlation",
    "FFT_mean", "FFT_std",
    "FFT_max", "Dominant_frequency_bin",
    "Spectral_centroid"
]


def extract_rf_features(iq_sample):
    iq_sample = np.asarray(iq_sample)
    if iq_sample.shape != (256, 2) or not np.isfinite(iq_sample).all():
        raise ValueError("Expected a finite ManyTx IQ array of shape (256, 2)")
    i = iq_sample[:, 0]
    q = iq_sample[:, 1]

    complex_iq = i + 1j * q

    magnitude = np.abs(complex_iq)
    phase = np.angle(complex_iq)

    fft_vals = np.abs(np.fft.fft(complex_iq))
    fft_half = fft_vals[:len(fft_vals) // 2]

    energy = np.sum(magnitude ** 2)
    rms = np.sqrt(np.mean(magnitude ** 2))

    iq_corr = np.corrcoef(i, q)[0, 1] if np.ptp(i) and np.ptp(q) else 0.0
    if np.isnan(iq_corr):
        iq_corr = 0

    spectral_centroid = np.sum(np.arange(len(fft_half)) * fft_half) / (np.sum(fft_half) + 1e-12)

    features = [
        np.mean(i),
        np.std(i),
        np.mean(q),
        np.std(q),

        np.mean(magnitude),
        np.std(magnitude),
        np.max(magnitude),
        np.min(magnitude),
        rms,
        energy,

        np.mean(phase),
        np.var(phase),
        iq_corr,

        np.mean(fft_half),
        np.std(fft_half),
        np.max(fft_half),
        np.argmax(fft_half),
        spectral_centroid
    ]

    return np.array(features)


def load_dataset():
    if not DATASET_PATH.is_file():
        raise FileNotFoundError("Download ManyTx.pkl to data/raw/ as described in README.md")
    with DATASET_PATH.open("rb") as f:
        obj = pickle.load(f, encoding="latin1")
    return obj


def find_best_combination(obj, min_signal):
    """Maximize coverage. Keep the first combination in dataset order on ties."""
    data = obj["data"]
    tx_list = obj["tx_list"]
    rx_list = obj["rx_list"]
    date_list = obj["capture_date_list"]
    eq_list = obj["equalized_list"]

    best = None

    for rx_i, rx_name in enumerate(rx_list):
        for day_i, day_name in enumerate(date_list):
            for eq_i, eq_value in enumerate(eq_list):
                valid_tx = []

                for tx_i in range(len(tx_list)):
                    arr = data[tx_i][rx_i][day_i][eq_i]
                    if arr.shape[0] >= min_signal:
                        valid_tx.append(tx_i)

                if best is None or len(valid_tx) > len(best["valid_tx"]):
                    best = {
                        "rx_i": rx_i,
                        "rx_name": rx_name,
                        "day_i": day_i,
                        "day_name": day_name,
                        "eq_i": eq_i,
                        "eq_value": eq_value,
                        "valid_tx": valid_tx
                    }

    if best is None or len(best["valid_tx"]) < N_TX:
        raise ValueError(f"Need {N_TX} transmitters with at least {min_signal} records each")
    return best


def check_disjoint(train, held_out):
    """Detect identical IQ records across partitions, including different labels."""
    train_keys = {sample.tobytes() for sample in train}
    if any(sample.tobytes() in train_keys for sample in held_out):
        raise ValueError("Duplicate IQ record across training and held-out sets")
