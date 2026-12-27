"""
Phase unwrapping: taking out the jumps of a whole turn from wrapped phase

Each step between neighbours is reduced by the whole number of turns that
brings it closest to 0, and a step of exactly half a turn is left as it is, as
numpy.unwrap and MATLAB's unwrap both do. The turns are counted, then added to
each sample in rational arithmetic and rounded once, where numpy adds up rounded
corrections, so its error grows with the length.

A NaN is left as it is, and the samples either side of it are compared with
each other, as MATLAB, where numpy gives NaN for every sample after it.
"""

import math
from fractions import Fraction
from typing import Final

import numpy as np
import scipy as sc

from write import write_vector

NAN: Final = float("nan")
TURN: Final = 2 * math.pi


def unwrap(phase: np.ndarray, period: float, threshold: float | None) -> list[float]:
    """phase unwrapped, exactly, rounded once"""
    turn = Fraction(period)
    smallest = Fraction(period / 2 if threshold is None else threshold)
    unwrapped = []
    previous = None
    turns = 0
    for value in phase.tolist():
        if math.isnan(value):
            unwrapped.append(value)
            continue
        sample = Fraction(value)
        step = Fraction(0) if previous is None else sample - previous
        if abs(step) >= smallest:
            # the nearest whole number of turns, and of two as near, the smaller
            count = math.ceil(abs(step) / turn - Fraction(1, 2))
            turns -= count if step > 0 else -count
        unwrapped.append(float(sample + turns * turn))
        previous = sample
    return unwrapped


def wrapped(phase: np.ndarray, period: float = TURN) -> np.ndarray:
    """phase brought to within half a period of 0"""
    return phase - period * np.round(phase / period)


def generate_unwrap() -> None:
    """numpy.unwrap, worked out exactly"""
    rng = np.random.default_rng(seed=17)
    n = np.arange(200)
    # steps of up to 2.5 either way, so under half a turn
    walk = np.cumsum(rng.uniform(-2.5, 2.5, len(n)))
    chirp = 0.012 * n**2 - 0.9 * n  # falls, then rises
    noisy = 0.7 * n + rng.normal(0, 0.3, len(n))

    sos = sc.signal.butter(8, [0.2, 0.5], "bandpass", output="sos")
    _, response = sc.signal.freqz_sos(sos, 256)

    gaps = wrapped(1.9 * n)
    gaps[[0, 1, 17, 60, 61, 62, 199]] = NAN

    cases = {
        # name: phase, period, threshold
        "rising": (wrapped(1.3 * n), TURN, None),
        "falling": (wrapped(-2.9 * n + 1), TURN, None),
        "chirp": (wrapped(chirp), TURN, None),
        "noisy": (wrapped(noisy), TURN, None),
        "walk": (wrapped(walk), TURN, None),
        # up to 50 turns added to each sample at random
        "several_turns": (
            wrapped(walk) + TURN * rng.integers(-50, 51, len(n)), TURN, None,
        ),
        "bandpass_response": (np.angle(response), TURN, None),
        "already_smooth": (1.3 * n, TURN, None),
        # numpy's error here is well above rounding
        "long": (wrapped(2.9 * np.arange(5000)), TURN, None),
        # steps of exactly half a turn stay, either way
        "half_turns": (np.array([0, math.pi, 0, -math.pi, 0]), TURN, None),
        # a step of the threshold itself is a wrap, and smaller ones aren't
        "threshold_5": (np.array([0.0, 4, 0, 5, 0, 6, 1.5, -4, 0]), TURN, 5.0),
        "threshold_10": (np.array([0.0, 6, 0, 10, 0, 15, 0, 40]), TURN, 10.0),
        # below half a turn it changes nothing
        "threshold_1": (wrapped(walk), TURN, 1.0),
        "gaps": (gaps, TURN, None),
        # the wrap is hidden by the gap
        "gap_at_wrap": (np.array([2.5, 3, NAN, -3, -2.5]), TURN, None),
        "all_missing": (np.array([NAN, NAN]), TURN, None),
        "one_sample": (np.array([9.0]), TURN, None),
        "empty": (np.array([]), TURN, None),
        "degrees": (wrapped(77.7 * n, 360), 360.0, None),
        "degrees_half_turns": (
            np.array([0.0, 180, 0, -180, 360, -180, 720, 0]), 360.0, None,
        ),
        "degrees_threshold_270": (
            np.array([0.0, 200, 0, 270, 0, 300]), 360.0, 270.0,
        ),
    }  # fmt: skip
    for name, (phase, period, threshold) in cases.items():
        expected = unwrap(phase, period, threshold)
        if not np.isnan(phase).any():
            numpy = np.unwrap(phase, discont=threshold, period=period)
            assert np.allclose(numpy, expected, rtol=1e-11, atol=1e-11), name
        write_vector(
            "unwrap",
            name,
            "numpy.unwrap(phase, discont=threshold, period=period), exactly",
            {"phase": phase.tolist(), "period": period, "threshold": threshold},
            {"unwrapped": expected},
        )
