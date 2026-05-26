import numpy as np


def trim_silence(data, sample_rate, threshold_db=-40.0, pad_ms=20):
    """Trim leading/trailing silence using a peak-relative threshold."""
    if data.size == 0:
        return data

    peak = float(np.max(np.abs(data)))
    if peak == 0.0:
        return data

    threshold = peak * (10.0 ** (threshold_db / 20.0))
    idx = np.where(np.abs(data) >= threshold)[0]
    if idx.size == 0:
        return data[:0]

    pad = int(sample_rate * pad_ms / 1000.0)
    start = max(int(idx[0]) - pad, 0)
    end = min(int(idx[-1]) + pad + 1, data.size)
    return data[start:end]


def zero_mean(data):
    """Remove DC offset by subtracting the mean."""
    if data.size == 0:
        return data
    return data - np.mean(data)
