"""
The bilinear transform of an analog (b, a) filter, exact in rational arithmetic

Substituting s = k·(z - 1)/(z + 1), for k = 2·fs, and multiplying through by
(z + 1)^N, for N the higher degree of the two, turns each coefficient c of s^p
into c·k^p·(z - 1)^p·(z + 1)^(N - p). Every float64 is a rational number, so
those sums are exact, and each output is rounded once, after dividing by a's
first.

scipy.signal.bilinear drops any leading b of 1e-14 or less after dividing,
which moves the rest to the wrong powers of z. Its answer is wrong for a low
cutoff at a high sample rate, so those cases aren't checked against it.
"""

import warnings
from fractions import Fraction
from typing import Final

import numpy as np
import scipy as sc

from write import write_vector

SCIPY_DROPS: Final = 1e-14  # leading values of b no larger than this


def substitute(c: list[float], fs: float, order: int) -> list[Fraction]:
    """(z + 1)^order·C(s) at s = 2·fs·(z - 1)/(z + 1), highest power first"""
    k = 2 * Fraction(fs)
    total = [Fraction(0)] * (order + 1)
    for i, coefficient in enumerate(c):
        p = len(c) - 1 - i
        if coefficient == 0:
            continue
        term = [Fraction(coefficient) * k**p]
        for root in [1] * p + [-1] * (order - p):  # times (z - root)
            shifted = [*term, Fraction(0)]
            for j, t in enumerate(term):
                shifted[j + 1] -= root * t
            term = shifted
        total = [x + y for x, y in zip(total, term, strict=True)]
    return total


def degree(c: list[float]) -> int:
    """the highest power with a coefficient that isn't 0"""
    return len(np.trim_zeros(c, "f")) - 1


def exact_bilinear(
    b: list[float], a: list[float], fs: float
) -> tuple[list[float], list[float]]:
    """the digital (b, a), each value exact rounded once, with a[0] = 1"""
    order = max(degree(b), degree(a))
    beta = substitute(b, fs, order)
    alpha = substitute(a, fs, order)
    return (
        [float(v / alpha[0]) for v in beta],
        [float(v / alpha[0]) for v in alpha],
    )


def cases() -> dict[str, tuple[list[float], list[float], float]]:
    """name: (b, a, fs)"""
    w = 2 * np.pi
    root2 = float(np.sqrt(2))

    def second_order(f: float, q: float) -> list[float]:
        """(s/w)² + s/(q·w) + 1 at f Hz"""
        return [1 / (w * f) ** 2, 1 / (q * w * f), 1.0]

    # the A-weighting of IEC 61672-1, 4 zeros at DC and 6 poles, as one (b, a)
    poles = [20.598997, 20.598997, 107.65265, 737.86223, 12194.217, 12194.217]
    a_weighting = np.poly([-w * f for f in poles]).tolist()
    a_gain = float((w * 12194.217) ** 2 * 10 ** (1.9997 / 20))

    # the Wk weighting of ISO 2631-1, section by section, sampled at 250 Hz
    step = (2.37 / 3.35) ** 2
    wk = {
        "wk_highpass": ([second_order(0.4, 1 / root2)[0], 0.0, 0.0],
                        second_order(0.4, 1 / root2)),
        "wk_lowpass": ([1.0], second_order(100, 1 / root2)),
        "wk_transition": ([1 / (w * 12.5), 1.0], second_order(12.5, 0.63)),
        "wk_step": ([step * c for c in second_order(2.37, 0.91)],
                    second_order(3.35, 0.91)),
    }  # fmt: skip

    low_b, low_a = sc.signal.butter(4, w * 2, analog=True)
    band_b, band_a = sc.signal.butter(4, [w * 7, w * 13], btype="bandpass", analog=True)
    return {
        "integers": ([1.0, 3.0], [1.0, 2.0, 5.0], 1.0),  # can be checked by hand
        "gain": ([3.0], [2.0], 10.0),  # no s at all
        "integrator": ([1.0], [1.0, 0.0], 100.0),  # the trapezium rule
        "differentiator": ([1.0, 0.0], [1.0], 100.0),  # b the longer
        "leading_zeros": ([0.0, 0.0, 4.0], [0.0, 1.0, 2.0, 4.0], 5.0),
        "unnormalised": ([5.0, 1.0], [4.0, -3.0, 2.0], 3.0),  # a[0] isn't 1
        "zero_at_2fs": ([1.0, -2.0], [1.0, 3.0, 2.0], 1.0),  # digital b[0] is 0
        **{name: (b, a, 250.0) for name, (b, a) in wk.items()},
        "a_weighting": ([a_gain, 0.0, 0.0, 0.0, 0.0], a_weighting, 48000.0),
        "butter4_bandpass": (band_b.tolist(), band_a.tolist(), 100.0),
        # b about 3e-16, every value of which SciPy would drop
        "butter4_2hz_at_48k": (low_b.tolist(), low_a.tolist(), 48000.0),
    }


def check_against_scipy(
    name: str, b: list[float], a: list[float], fs: float, exact: tuple
) -> None:
    """asserts scipy.signal.bilinear agrees, unless it dropped part of b"""
    beta, alpha = exact
    if abs(beta[0]) <= SCIPY_DROPS:
        return
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        theirs = sc.signal.bilinear(b, a, fs)
    for got, want in zip(theirs, (beta, alpha), strict=True):
        scale = np.max(np.abs(want))
        assert len(got) == len(want), name
        assert np.allclose(got, want, rtol=0, atol=1e-13 * scale), name


def generate_bilinear() -> None:
    """an analog (b, a) filter made digital, without prewarping"""
    for name, (b, a, fs) in cases().items():
        beta, alpha = exact_bilinear(b, a, fs)
        check_against_scipy(name, b, a, fs, (beta, alpha))
        write_vector(
            "bilinear",
            name,
            "exactly scipy.signal.bilinear(b, a, fs), keeping every value of b",
            {"b": b, "a": a, "fs": fs},
            {"b": beta, "a": alpha},
        )
