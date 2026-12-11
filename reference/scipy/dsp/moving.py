"""
Moving-window reductions: the mean

Each output is computed over the n samples centred on it, or for an even n, one
more before the centre than after, as scipy.ndimage and MATLAB. Near the ends
the window keeps only the samples inside x, as MATLAB's movmean, where
scipy.ndimage extends x instead, so scipy is asserted to agree away from the ends.

A window holding a NaN gives NaN, or with omit_nan leaves it out, and gives NaN
only if it holds nothing else, as MATLAB's 'includenan' and 'omitnan'.

The mean is computed exactly, from sums of Fractions, and rounded once.
"""

from fractions import Fraction
from itertools import accumulate
from typing import Final

import numpy as np
import scipy as sc

from dsp.cases import SIGNAL_LENGTH
from dsp.signals import synthetic_signals
from write import write_vector

NAN: Final = float("nan")


def window(i: int, n: int, length: int) -> tuple[int, int]:
    """the start and end, exclusive, of the n samples centred on i that are in x"""
    return max(i - n // 2, 0), min(i + (n - 1) // 2 + 1, length)


def movmean(x: np.ndarray, n: int, omit_nan: bool) -> list[float]:
    """the moving mean of x, exact, rounded once"""
    missing = np.isnan(x)
    # sums[k] and counts[k] are the sum and number of the known samples before k
    known = [
        Fraction(0) if m else Fraction(float(v))
        for v, m in zip(x, missing, strict=True)
    ]
    sums = list(accumulate(known, initial=Fraction(0)))
    counts = list(accumulate((int(not m) for m in missing), initial=0))
    y = []
    for i in range(len(x)):
        start, end = window(i, n, len(x))
        count = counts[end] - counts[start]
        if count == 0 or (count < end - start and not omit_nan):
            y.append(NAN)
            continue
        y.append(float((sums[end] - sums[start]) / count))
    return y


def signals() -> list[tuple[str, np.ndarray, int]]:
    """the name, x and n of each case"""
    rng = np.random.default_rng(seed=40)
    cases = [
        (name, x, n)
        for name, x in synthetic_signals(SIGNAL_LENGTH).items()
        for n in (1, 2, 5, 50)
    ]
    # the use case: a window of a second or so over a slow signal far from 0
    t = np.arange(2000) / 250
    offset = 1e6 + np.sin(2 * np.pi * 0.3 * t) + 0.1 * rng.standard_normal(2000)
    cases += [("offset", offset, n) for n in (249, 250, 500)]
    # one sample far larger than the rest, whose rounding error a running sum keeps
    spike = rng.standard_normal(SIGNAL_LENGTH)
    spike[60] = 1e16
    cases += [("spike", spike, n) for n in (5, 50)]

    special = {
        "short7": ([5.0, 1.0, 4.0, 2.0, 8.0, 3.0, 9.0], (2, 3, 4)),
        # from x's own length to long enough that every window is the whole of x
        "longer_window": ([3.0, 1.0, 5.0], (3, 4, 5, 6, 9)),
        "one": ([2.5], (1, 2, 3)),
        "empty": ([], (3,)),
        "nan_middle": ([1.0, 2.0, 3.0, NAN, 5.0, 6.0, 7.0, 8.0, 9.0], (1, 3, 4)),
        "nan_ends": ([NAN, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, NAN], (3, 4)),
        # longer than the window, so some windows hold nothing else
        "nan_run": ([1.0, 2.0, NAN, NAN, NAN, NAN, 7.0, 8.0], (2, 3)),
        "nan_all": ([NAN, NAN, NAN], (3,)),
    }
    cases += [(name, np.array(x), n) for name, (x, ns) in special.items() for n in ns]
    return cases


def generate_movmean() -> None:
    """the moving mean, with NaN included and omitted"""
    for name, x, n in signals():
        has_nan = bool(np.isnan(x).any())
        for omit_nan in (False, True) if has_nan else (False,):
            y = movmean(x, n, omit_nan)
            inside = slice(n // 2, len(x) - (n - 1) // 2)
            if not has_nan and n <= len(x):
                scipy = sc.ndimage.uniform_filter1d(x, n)[inside]
                tolerance = 1e-12 * np.abs(x).max()
                assert np.allclose(scipy, y[inside], rtol=0, atol=tolerance), (name, n)
            write_vector(
                "movmean",
                f"{name}_n{n}" + ("_omit_nan" if omit_nan else ""),
                f"the exact moving mean, n = {n}"
                + (", leaving out NaN" if omit_nan else ""),
                {"x": x.tolist(), "n": n, "omit_nan": omit_nan},
                {"y": y},
            )
