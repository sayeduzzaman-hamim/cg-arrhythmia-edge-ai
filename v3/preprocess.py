"""V3 beat extraction. Same rules as v2/v2_01, plus INCART resampling. Reads no files."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, resample_poly

FS = 360.0
INCART_FS = 257
HALF_WIN = 128
POST_RR_COL = 1  # RR columns: pre_rr, post_rr, local_rr, rr_ratio

# 0=N, 1=S, 2=V, 3=F, 4=Q. B is N (decision_log D0.7).
LABEL = {"N": 0, "L": 0, "R": 0, "e": 0, "j": 0, "B": 0,
         "A": 1, "a": 1, "J": 1, "S": 1,
         "V": 2, "E": 2,
         "F": 3,
         "/": 4, "f": 4, "Q": 4}
# Beats that shape the RR intervals but are never scored (proposal P10, not yet accepted).
RR_ONLY = {"n"}


def bandpass(sig):
    b, a = butter(4, [0.5, 40.0], btype="bandpass", fs=FS)
    return filtfilt(b, a, sig).astype(np.float32)


def scale_indices(samples, fs_in=INCART_FS):
    samples = np.asarray(samples, dtype=np.int64)
    return np.rint(samples * FS / fs_in).astype(np.int64)


def check_alignment(original, scaled, length, fs_in=INCART_FS):
    """Proposal P10: index conversion error <= half a sample, and inside the signal."""
    err = np.abs(np.asarray(scaled) / FS - np.asarray(original) / fs_in)
    if np.any(err > 0.5 / FS + 1e-12):
        raise RuntimeError("annotation index conversion error is above half a sample")
    if np.any(np.asarray(scaled) < 0) or np.any(np.asarray(scaled) >= length):
        raise RuntimeError("scaled annotation lies outside the signal")


def extract_beats(filtered, samples, symbols):
    """filtered: 360 Hz band-passed signal. Returns X (n,256), raw RR (n,4), y (n,)."""
    keep = [(int(s), LABEL.get(c, -1)) for s, c in zip(samples, symbols)
            if c in LABEL or c in RR_ONLY]
    pos = np.array([k[0] for k in keep], dtype=np.int64)
    lab = [k[1] for k in keep]
    if np.any(np.diff(pos) <= 0):
        raise RuntimeError("beat positions are not strictly increasing")
    X, RR, y = [], [], []
    for i in range(1, len(pos) - 1):
        r = pos[i]
        if lab[i] < 0 or r - HALF_WIN < 0 or r + HALF_WIN > len(filtered):
            continue
        pre = (pos[i] - pos[i - 1]) / FS
        post = (pos[i + 1] - pos[i]) / FS
        local = float(np.mean(np.diff(pos[max(0, i - 10):i + 1]) / FS))
        seg = filtered[r - HALF_WIN:r + HALF_WIN]
        X.append((seg - seg.mean()) / (seg.std() + 1e-8))
        RR.append([pre, post, local, pre / (local + 1e-6)])
        y.append(lab[i])
    return (np.array(X, dtype=np.float32).reshape(-1, 2 * HALF_WIN),
            np.array(RR, dtype=np.float32).reshape(-1, 4),
            np.array(y, dtype=np.int64))


def incart_record(lead_ii_257, samples, symbols):
    """Resample to 360 Hz, scale annotations, filter, extract."""
    sig = resample_poly(np.asarray(lead_ii_257, dtype=np.float64), 360, INCART_FS)
    scaled = scale_indices(samples)
    check_alignment(samples, scaled, len(sig))
    return extract_beats(bandpass(sig), scaled, symbols)


def apply_arm(rr_standardised, arm):
    """FULL keeps all four features. NoPostRR sets post_rr to 0 (the DS1-Train mean)."""
    out = np.array(rr_standardised, dtype=np.float32, copy=True)
    if arm == "NoPostRR":
        out[:, POST_RR_COL] = 0.0
    elif arm != "FULL":
        raise ValueError(f"unknown arm: {arm}")
    return out
