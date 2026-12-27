"""The analytic signal and envelopes: hilbert, envelope, and MATLAB's RMS and peak
envelopes"""

from typing import Final

import numpy as np
import scipy as sc

from dsp.cases import SIGNAL_LENGTH
from dsp.curves import curve, scipy_curve
from dsp.signals import synthetic_signals
from write import complex_json, write_vector

# lengths for hilbert: odd and even differ at the Nyquist bin
HILBERT_LENGTHS: Final = (1, 2, 3, 8, 9, 64, 255)

# RMS envelope window lengths: odd, even, and longer than the 200-sample signals
RMS_WINDOWS: Final = (1, 5, 10, 50, 250)

# distances between an envelope's peaks: any, and up to longer than the signals
PEAK_DISTANCES: Final = (1, 5, 10, 50, 250)


def generate_hilbert() -> None:
    """scipy.signal.hilbert, the analytic signal, at odd and even lengths"""
    for n in HILBERT_LENGTHS:
        x = np.random.default_rng(seed=n + 100).standard_normal(n)
        write_vector(
            "hilbert",
            f"n{n}",
            "scipy.signal.hilbert(x)",
            {"x": x.tolist()},
            {"analytic": complex_json(sc.signal.hilbert(x))},
        )


def generate_envelope() -> None:
    """upper and lower envelopes, analytic and RMS, on the synthetic signals"""
    for name, x in synthetic_signals(SIGNAL_LENGTH).items():
        # MATLAB's envelope(x): mean +- |hilbert(x - mean)|, which keeps the
        # Nyquist bin, unlike scipy.signal.envelope's default band
        mean = x.mean()
        env = np.abs(sc.signal.hilbert(x - mean))
        write_vector(
            "envelope",
            f"{name}_analytic",
            "mean +- abs(scipy.signal.hilbert(x - mean))",
            {"x": x.tolist(), "mode": "analytic", "n": None},
            {"upper": (mean + env).tolist(), "lower": (mean - env).tolist()},
        )
        for n in RMS_WINDOWS:
            upper, lower = rms_envelope(x, n)
            write_vector(
                "envelope",
                f"{name}_rms{n}",
                f"envelope(x, {n}, 'rms') from MATLAB's documentation",
                {"x": x.tolist(), "mode": "rms", "n": n},
                {"upper": upper.tolist(), "lower": lower.tolist()},
            )
    generate_peak_envelope()


def generate_peak_envelope() -> None:
    """upper and lower envelopes through the peaks and troughs, on the synthetic
    signals and on ones with few, equal or flat peaks"""
    t = np.arange(SIGNAL_LENGTH)
    cases = [
        (name, x, n)
        for name, x in synthetic_signals(SIGNAL_LENGTH).items()
        for n in PEAK_DISTANCES
    ]
    tone = np.sin(2 * np.pi * t / 13 + 0.4)
    heights = [1, 3, 2, 4, 1.5, 2.5]  # different, so the curve shows which are kept
    cases += [
        # the upper and lower envelopes aren't mirror images
        ("decaying", 5 + np.exp(-t / 60) * (tone + 0.4 * tone**2), 8),
        ("modulated", (1 + 0.5 * np.sin(2 * np.pi * t / 90)) * tone, 8),
        # flat peaks and troughs, where the first sample of each is used
        (
            "flat_peaks",
            np.concatenate([[0, h, h, h, 0, -h / 2, -h / 2, 0] for h in heights]),
            5,
        ),
        # equal peaks closer than n, and troughs, where the earlier is kept
        (
            "equal_peaks",
            np.concatenate([[0, h, 0, h, 0, -h, 0, -h, 0] for h in heights]),
            5,
        ),
        # one peak and no trough, so the ends are used too
        ("one_peak", np.array([0.0, 1, 3, 4, 3.5, 2, 1.5]), 2),
        ("two_peaks", np.array([0.0, 1, 3, 1, 0, 1, 2, 1.5]), 2),
        ("rising", np.arange(8.0) ** 2, 2),
        ("three_samples", np.array([1.0, 3, 2]), 2),
        ("two_samples", np.array([1.0, 3]), 1),
        ("one_sample", np.array([1.5]), 1),
    ]
    for name, x, n in cases:
        write_vector(
            "envelope",
            f"{name}_peak{n}",
            f"envelope(x, {n - 1}, 'peak') from MATLAB's documentation, exactly",
            {"x": x.tolist(), "mode": "peak", "n": n},
            {
                "upper": peak_envelope(x, n).tolist(),
                "lower": (0 - peak_envelope(-x, n)).tolist(),
            },
        )


def peak_envelope(x: np.ndarray, n: int) -> np.ndarray:
    """
    The upper envelope of MATLAB's envelope(x, n - 1, 'peak'), as SciPy has none:
    the cubic spline through the peaks at least n samples apart, with its end
    cubics continued to the ends of x. MATLAB keeps peaks more than its distance
    apart, so its distance is n - 1. With fewer than two peaks, the first and last
    samples are used too. testdata/matlab/envelope checks this definition
    """
    if len(x) < 2:
        return x
    peaks = separated_peaks(x, n)
    if len(peaks) < 2:
        peaks = [0, *peaks, len(x) - 1]
    at = np.array(peaks, dtype=float)
    every = np.arange(float(len(x)))
    exact = curve(at, x[peaks], every, "spline")
    got = scipy_curve(at, x[peaks], every, "spline")
    assert np.allclose(got, exact, rtol=0, atol=1e-12 * np.abs(exact).max())
    return exact


def separated_peaks(x: np.ndarray, n: int) -> list[int]:
    """the peaks of x at least n samples apart, by MATLAB's rules: a flat peak is at
    its first sample, and of two peaks too close the higher is kept, or the
    earlier of two that are equal"""
    _, found = sc.signal.find_peaks(x, plateau_size=1)
    kept: list[int] = []
    # highest first, and the earlier first of two that are equal
    for peak in sorted(found["left_edges"].tolist(), key=lambda i: (-x[i], i)):
        if all(abs(peak - other) >= n for other in kept):
            kept.append(peak)
    return sorted(kept)


def rms_envelope(x: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """
    MATLAB's envelope(x, n, 'rms'), as SciPy has none: the mean plus and minus
    the moving RMS of x less its mean, over a window of n samples. For even n,
    the extra sample is after the current one, so n = 10 covers k-4 to k+5,
    the opposite of movmean's convention. The window shrinks at the ends.
    testdata/matlab/envelope checks this definition
    """
    mean = x.mean()
    squared = (x - mean) ** 2
    before, after = (n - 1) // 2, n // 2
    rms = np.array(
        [
            np.sqrt(squared[max(0, k - before) : k + after + 1].mean())
            for k in range(len(x))
        ]
    )
    return mean + rms, mean - rms
