"""ECG to individual HRV and parent–child coupling (Sections 2.4.1–2.4.3)."""

__author__ = "Yanqi Wu"

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline
from scipy.linalg import solve
from scipy.signal import hilbert, welch


HRV = ("HR", "RMSSD", "SDNN", "HFnu", "logHF")
COUPLING = tuple(f"{measure}_{index}" for measure in ("PLV", "MI") for index in HRV)
ECG_WINDOW_MS = 30_000
RR_HZ = 4


def _screen_rr(working_data):
    """Return accepted interval lengths and their right endpoints, both in ms."""
    # At 1,000 Hz, a difference of one sample corresponds to one millisecond.
    endpoints = np.asarray(working_data["RR_indices"], dtype=float).reshape(-1, 2)
    rr = endpoints[:, 1] - endpoints[:, 0]
    flagged = np.isin(endpoints, working_data["removed_beats"]).any(axis=1)
    reference = ~flagged & (rr > 400) & (rr < 2_000)
    if reference.sum() < 5:
        return None

    sample = rr[reference]
    consistent = np.abs(rr - np.median(sample)) < 1.96 * sample.std()
    accepted = reference | consistent
    if rr[accepted].sum() <= 0.50 * ECG_WINDOW_MS:
        return None
    return rr[accepted], endpoints[accepted, 1]


def _hrv_indices(rr_ms, end_ms):
    """HR in beats/min, RMSSD and SDNN in ms, HFnu in %, and log10 HF."""
    hr = 60_000 / rr_ms.mean()
    rmssd = np.sqrt(np.mean(np.diff(rr_ms) ** 2))

    # Preserve the measured times of accepted beats when interpolating RR.
    beat_time = end_ms / 1_000
    grid = np.arange(beat_time[0], beat_time[-1], 1 / RR_HZ)
    rr = CubicSpline(beat_time, rr_ms / 1_000)(grid)
    identity = np.eye(len(rr))
    d2 = np.diff(identity, n=2, axis=0)
    trend = solve(identity + 300**2 * (d2.T @ d2), rr, assume_a="pos")
    residual = rr - trend
    sdnn = 1_000 * residual.std()

    f, spectrum = welch(residual, fs=RR_HZ, window="hann",
                        nperseg=len(residual), scaling="spectrum")

    def band_power(low, high):
        band = (f >= low) & (f < high)
        return trapezoid(spectrum[band], f[band])

    lf = band_power(0.04, 0.15)
    hf = band_power(0.15, 0.40)
    hfnu = 100 * hf / (lf + hf) if lf + hf > 0 else np.nan
    log_hf = np.log10(1e6 * hf) if hf > 0 else np.nan
    return hr, rmssd, sdnn, hfnu, log_hf


def hrv_series(time_ms, ecg_mv, seconds):
    """Compute HRV for one 130-Hz ECG recording on a shared 1-Hz grid.

    The timestamps and grid use the same origin. Row t summarizes [t−30, t)
    in seconds. Unavailable windows remain NaN. Columns follow HRV.
    """
    import heartpy as hp
    from heartpy.exceptions import BadSignalWarning

    time = np.asarray(time_ms, dtype=float)
    ecg = np.asarray(ecg_mv, dtype=float)
    ends = np.asarray(seconds, dtype=float) * 1_000
    if time.ndim != 1 or time.shape != ecg.shape or not np.isfinite(time).all():
        raise ValueError("Provide a finite timestamp for each ECG sample.")
    if np.any(np.diff(time) <= 0):
        raise ValueError("ECG timestamps must increase strictly.")
    if ends.ndim != 1 or not np.isfinite(ends).all() or np.any(np.diff(ends) != 1_000):
        raise ValueError("Use a consecutive 1-Hz time grid.")

    result = np.full((len(ends), len(HRV)), np.nan)
    starts = ends - ECG_WINDOW_MS
    for row, (lo, hi) in enumerate(zip(time.searchsorted(starts), time.searchsorted(ends))):
        if hi - lo < 50 or starts[row] < time[0] or ends[row] > time[-1] + np.ceil(1_000 / 130):
            continue
        x, y = time[lo:hi], ecg[lo:hi]
        if not np.isfinite(y).all():
            continue
        grid = np.linspace(x[0], x[-1], int(x[-1] - x[0]) + 1)
        waveform = np.clip(np.interp(grid, x, y), -0.8, 0.8)
        try:
            filtered = hp.filter_signal(waveform, [5, 25], 1_000, filtertype="bandpass")
            detection, _ = hp.process(filtered, 1_000, bpmmin=30, bpmmax=150)
        except (BadSignalWarning, ValueError, IndexError, ZeroDivisionError):
            continue
        intervals = _screen_rr(detection)
        if intervals is not None:
            result[row] = _hrv_indices(*intervals)
    return result


def _mutual_information(x, y):
    """Quartile histogram MI in nats. A boundary value enters the lower bin."""
    def bins(values):
        edges = np.quantile(values, [0.25, 0.50, 0.75])
        return np.searchsorted(edges, values, side="left")

    cells = 4 * bins(x) + bins(y)
    joint = np.bincount(cells, minlength=16).reshape(4, 4) / len(x)
    independent = np.outer(joint.sum(axis=1), joint.sum(axis=0))
    p = joint[joint > 0]
    return np.sum(p * np.log(p / independent[joint > 0]))


def coupling_series(child, parent):
    """Pair aligned HRV rows in trailing 10-s windows. Columns follow COUPLING."""
    child, parent = np.asarray(child, dtype=float), np.asarray(parent, dtype=float)
    if child.ndim != 2 or child.shape[1] != len(HRV) or child.shape != parent.shape:
        raise ValueError("Both HRV arrays must have shape (seconds, 5).")

    result = np.full((len(child), len(COUPLING)), np.nan)
    for t in range(len(child)):
        window = slice(max(0, t - 9), t + 1)
        for j in range(len(HRV)):
            x, y = child[window, j], parent[window, j]
            paired = np.isfinite(x) & np.isfinite(y)
            if paired.sum() < 8:
                continue
            x, y = x[paired], y[paired]
            result[t, j + len(HRV)] = _mutual_information(x, y)
            if min(x.std(), y.std()) >= 1e-12:
                phase_x = np.angle(hilbert(x - x.mean()))
                phase_y = np.angle(hilbert(y - y.mean()))
                result[t, j] = abs(np.mean(np.exp(1j * (phase_x - phase_y))))
    return result
