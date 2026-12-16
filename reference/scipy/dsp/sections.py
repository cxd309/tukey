"""
The zeros, poles and gain, and the (b, a), of a filter given as sections

Both are exact for the float64 coefficients given. A section's roots come from
roots.py, and the gain and (b, a) are products in rational arithmetic, each
value rounded once.

A first-order section has b2 = a2 = 0, which is a zero and a pole at 0. They
cancel, so they're dropped, and so are any others at 0, whichever sections
they're in. SciPy's sos2zpk and sos2tf keep them.
"""

from fractions import Fraction
from math import prod

import numpy as np
import scipy as sc

from dsp.bilinear import cases as bilinear_cases
from dsp.bilinear import exact_bilinear
from dsp.cases import SOS_FILTERS
from dsp.roots import Poly, exact_roots
from write import complex_json, write_vector

Sections = list[list[float]]


def exact_sos2zpk(sos: Sections) -> tuple[list[complex], list[complex], float]:
    """(zeros, poles, gain), where every b0 must be non-zero"""
    zeros = [r for row in sos for r in exact_roots(row[:3])]
    poles = [r for row in sos for r in exact_roots(row[3:])]
    for _ in range(min(zeros.count(0), poles.count(0))):
        zeros.remove(0)
        poles.remove(0)
    return zeros, poles, float(prod(Fraction(row[0]) for row in sos))


def multiply(x: Poly, y: Poly) -> Poly:
    product = [Fraction(0)] * (len(x) + len(y) - 1)
    for i, p in enumerate(x):
        for j, q in enumerate(y):
            product[i + j] += p * q
    return product


def exact_sos2tf(sos: Sections) -> tuple[list[float], list[float]]:
    """(b, a) of the same length, without zeros at the end of both"""
    b, a = [Fraction(1)], [Fraction(1)]
    for row in sos:
        b = multiply(b, [Fraction(v) for v in row[:3]])
        a = multiply(a, [Fraction(v) for v in row[3:]])
    while len(b) > 1 and b[-1] == a[-1] == 0:
        b, a = b[:-1], a[:-1]
    return [float(v) for v in b], [float(v) for v in a]


def wk_weighting() -> Sections:
    """the Wk weighting of ISO 2631-1 at 250 Hz, one section per stage"""
    stages = [c for name, c in bilinear_cases().items() if name.startswith("wk_")]
    return [[*b, *a] for b, a in (exact_bilinear(*stage) for stage in stages)]


def cases() -> dict[str, Sections]:
    signal = sc.signal
    return {
        # can be checked by hand: zeros 1, 2, -1 and -3, poles ±0.5 and ±0.5i
        "integers": [
            [2.0, -6.0, 4.0, 1.0, 0.0, -0.25],
            [0.5, 2.0, 1.5, 1.0, 0.0, 0.25],
        ],
        "gain": [[3.0, 0.0, 0.0, 1.0, 0.0, 0.0]],  # no zeros or poles
        "first_order": [[1.0, 1.0, 0.0, 1.0, -0.5, 0.0]],
        "all_pole": [[1.0, 0.0, 0.0, 1.0, -0.5, 0.25]],  # both zeros at 0
        "fir": [[1.0, -3.0, 2.0, 1.0, 0.0, 0.0]],  # both poles at 0
        # a zero at 0 in one section and a pole at 0 in the other, which cancel
        "cancels_across": [
            [1.0, 1.0, 0.0, 1.0, -0.5, 0.25],
            [1.0, -0.5, 0.5, 1.0, -0.25, 0.0],
        ],
        "repeated": [[1.0, 2.0, 1.0, 1.0, -1.0, 0.25]] * 3,  # 6 times each
        "wk": wk_weighting(),
        "ellip6_lp0.3": signal.ellip(6, 0.5, 60, 0.3, output="sos").tolist(),
        **{name: np.asarray(sos).tolist() for name, sos in SOS_FILTERS.items()},
    }


def check_against_scipy(name: str, sos: Sections) -> None:
    """asserts SciPy agrees, once its zeros at the end are allowed for"""
    b, a = exact_sos2tf(sos)
    for got, want in zip(sc.signal.sos2tf(np.array(sos)), (b, a), strict=True):
        want = np.pad(want, (0, len(got) - len(want)))
        assert np.allclose(got, want, rtol=0, atol=1e-13 * np.max(np.abs(want))), name


def generate_sos2zpk() -> None:
    """the zeros, poles and gain of a filter given as sections"""
    for name, sos in cases().items():
        zeros, poles, gain = exact_sos2zpk(sos)
        write_vector(
            "sos2zpk",
            name,
            "exactly scipy.signal.sos2zpk(sos), without zeros and poles at 0 that cancel",
            {"sos": sos},
            {"z": complex_json(zeros), "p": complex_json(poles), "k": gain},
        )


def generate_sos2tf() -> None:
    """the (b, a) of a filter given as sections"""
    # a first section with b0 = 0 is a delay, which a (b, a) can hold
    delay = [[0.0, 1.0, 0.5, 1.0, -0.5, 0.25], [1.0, 1.0, 0.0, 1.0, -0.25, 0.0]]
    for name, sos in {**cases(), "delay": delay}.items():
        if name != "delay":  # SciPy drops b's leading 0, and the delay with it
            check_against_scipy(name, sos)
        b, a = exact_sos2tf(sos)
        write_vector(
            "sos2tf",
            name,
            "exactly scipy.signal.sos2tf(sos), without zeros at the end of both b and a",
            {"sos": sos},
            {"b": b, "a": a},
        )
