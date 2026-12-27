"""
Curves through samples: PCHIP, cubic spline and makima interpolation

Each is a cubic between neighbouring samples, set by the value and the slope at
both, and they differ only in how they choose the slopes. Those and the curve
are worked out with mpmath at 60 significant digits, from the published
formulas, then rounded once, and checked against SciPy.

SciPy's makima replaces its formula by a plain average where the slopes around a
sample are less than about 1e-9 of the largest. The formula is kept here, as in
MATLAB, so the case with slopes that small isn't checked against SciPy.
"""

from collections.abc import Callable
from itertools import pairwise
from typing import Final

import mpmath as mp
import numpy as np
import scipy as sc

from dsp.cases import SIGNAL_LENGTH
from dsp.conditioning import exact_interp1
from dsp.signals import synthetic_signals
from write import write_vector

DPS: Final = 60
NAN: Final = float("nan")

type Numbers = list[mp.mpf]


def pchip_end(h0: mp.mpf, h1: mp.mpf, d0: mp.mpf, d1: mp.mpf) -> mp.mpf:
    """the slope at an end sample, from the two intervals nearest it, limited to
    keep the curve between the samples"""
    slope = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    if mp.sign(slope) != mp.sign(d0):
        return mp.mpf(0)
    if mp.sign(d0) != mp.sign(d1) and abs(slope) > 3 * abs(d0):
        return 3 * d0
    return slope


def pchip_slopes(h: Numbers, d: Numbers) -> Numbers:
    """Fritsch and Butland's weighted harmonic mean of the slopes either side, or
    0 where they differ in sign or either is 0"""
    if len(h) == 1:
        return [d[0], d[0]]
    slopes = [pchip_end(h[0], h[1], d[0], d[1])]
    for k in range(1, len(h)):
        if d[k - 1] * d[k] <= 0:
            slopes.append(mp.mpf(0))
            continue
        before = 2 * h[k] + h[k - 1]
        after = h[k] + 2 * h[k - 1]
        slopes.append((before + after) / (before / d[k - 1] + after / d[k]))
    slopes.append(pchip_end(h[-1], h[-2], d[-1], d[-2]))
    return slopes


def makima_slopes(h: Numbers, d: Numbers) -> Numbers:
    """the modified Akima average of the slopes either side, each weighted by how
    much the slopes on the other side change, or 0 where all of them are 0"""
    if len(h) == 1:
        return [d[0], d[0]]
    # two more slopes at each end, each continuing the last two in a line
    before = 2 * d[0] - d[1]
    after = 2 * d[-1] - d[-2]
    extended = [2 * before - d[0], before, *d, after, 2 * after - d[-1]]
    weights = [abs(b - a) + abs(b + a) / 2 for a, b in pairwise(extended)]
    slopes = []
    for k in range(len(h) + 1):
        left, right = weights[k + 2], weights[k]
        total = left + right
        slopes.append(
            (left * extended[k + 1] + right * extended[k + 2]) / total
            if total != 0
            else mp.mpf(0)
        )
    return slopes


def spline_slopes(h: Numbers, d: Numbers) -> Numbers:
    """the slopes that make the second derivative continuous, with the first two
    pieces one cubic and the last two one cubic (not-a-knot)"""
    if len(h) == 1:
        return [d[0], d[0]]
    if len(h) == 2:  # the parabola through all three samples
        curvature = (d[1] - d[0]) / (h[0] + h[1])
        return [
            d[0] - curvature * h[0],
            d[0] + curvature * h[0],
            d[1] + curvature * h[1],
        ]

    def end(h0: mp.mpf, h1: mp.mpf, d0: mp.mpf, d1: mp.mpf) -> tuple[mp.mpf, ...]:
        """the end sample's coefficient, its neighbour's, and the right hand side"""
        width = h0 + h1
        return h1, width, ((h0 + 2 * width) * h1 * d0 + h0**2 * d1) / width

    # rows of a tridiagonal system: before, itself, after, right hand side
    itself, after, value = end(h[0], h[1], d[0], d[1])
    rows = [(mp.mpf(0), itself, after, value)]
    for k in range(1, len(h)):
        value = 3 * (h[k] * d[k - 1] + h[k - 1] * d[k])
        rows.append((h[k], 2 * (h[k - 1] + h[k]), h[k - 1], value))
    itself, before, value = end(h[-1], h[-2], d[-1], d[-2])
    rows.append((before, itself, mp.mpf(0), value))

    # eliminate downwards, then substitute back up
    ratios, values = [], []
    ratio, value = mp.mpf(0), mp.mpf(0)
    for before, itself, after, right in rows:
        pivot = itself - before * ratio
        ratio, value = after / pivot, (right - before * value) / pivot
        ratios.append(ratio)
        values.append(value)
    slopes = [values[-1]]
    for ratio, value in zip(ratios[-2::-1], values[-2::-1], strict=True):
        slopes.append(value - ratio * slopes[-1])
    return slopes[::-1]


SLOPES: Final[dict[str, Callable[[Numbers, Numbers], Numbers]]] = {
    "pchip": pchip_slopes,
    "spline": spline_slopes,
    "makima": makima_slopes,
}

SCIPY: Final = {
    "pchip": "scipy.interpolate.PchipInterpolator(x, y)(xi)",
    "spline": "scipy.interpolate.CubicSpline(x, y)(xi)",
    "makima": "scipy.interpolate.Akima1DInterpolator(x, y, method='makima')(xi)",
}


def curve(x: np.ndarray, y: np.ndarray, xi: np.ndarray, method: str) -> np.ndarray:
    """the curve at each xi, with the end cubics continued outside x's range"""
    with mp.workdps(DPS):
        points = [mp.mpf(float(v)) for v in x]
        samples = [mp.mpf(float(v)) for v in y]
        h = [b - a for a, b in pairwise(points)]
        rises = [b - a for a, b in pairwise(samples)]
        d = [rise / width for rise, width in zip(rises, h, strict=True)]
        slopes = SLOPES[method](h, d)
        yi = []
        for q in xi:
            k = int(np.clip(np.searchsorted(x, q, side="right") - 1, 0, len(h) - 1))
            if q == x[k + 1]:  # only at the last sample, and not left to 60 digits
                yi.append(float(y[k + 1]))
                continue
            t = mp.mpf(float(q)) - points[k]
            c2 = (3 * d[k] - 2 * slopes[k] - slopes[k + 1]) / h[k]
            c3 = (slopes[k] + slopes[k + 1] - 2 * d[k]) / h[k] ** 2
            yi.append(float(samples[k] + t * (slopes[k] + t * (c2 + t * c3))))
    return np.array(yi)


def scipy_curve(
    x: np.ndarray, y: np.ndarray, xi: np.ndarray, method: str
) -> np.ndarray:
    """SciPy's version of curve"""
    interpolate = sc.interpolate
    if method == "pchip":
        return interpolate.PchipInterpolator(x, y)(xi)
    if method == "spline":
        return interpolate.CubicSpline(x, y)(xi)
    akima = interpolate.Akima1DInterpolator(x, y, method="makima", extrapolate=True)
    return akima(xi)


def generate_interp1_curves() -> None:
    """PCHIP, spline and makima interpolation, with the curve continued outside the
    data range, then with each of the other choices outside it"""
    rng = np.random.default_rng(seed=18)
    ten = np.arange(10.0)
    nonuniform = np.sort(rng.uniform(0, 10, 20))
    # intervals from 0.001 to 1
    clustered = np.cumsum(10 ** rng.uniform(-3, 0, 25))
    clock = 1.7e9 + np.arange(40) / 4
    cases = {
        "uniform": (ten, np.sin(ten), np.linspace(-1, 10, 45)),
        "nonuniform": (
            nonuniform,
            rng.standard_normal(20),
            np.sort(rng.uniform(nonuniform[0] - 0.2, nonuniform[-1] + 0.2, 60)),
        ),
        "on_knots": (ten, ten**2, ten),
        # each has its own rule at the ends, and these lengths are all ends
        "two_points": (np.array([1.0, 3]), np.array([2.0, -1]), np.linspace(0, 4, 17)),
        "three_points": (
            np.array([0.0, 1, 3]),
            np.array([1.0, 4, 2]),
            np.linspace(-0.5, 3.5, 17),
        ),
        "four_points": (
            np.array([0.0, 1, 3, 3.5]),
            np.array([1.0, 4, 2, 2.5]),
            np.linspace(-0.5, 4, 19),
        ),
        # a spline overshoots here and the others don't
        "step": (
            ten,
            np.array([0.0, 0, 0, 0, 1, 1, 1, 1, 1, 1]),
            np.linspace(0, 9, 73),
        ),
        "constant": (ten, np.full(10, 0.1), np.linspace(-0.5, 9.5, 21)),
        # always rising, by very different amounts
        "rising": (
            ten,
            np.array([0.0, 0.1, 0.1, 0.2, 5, 5.1, 5.2, 90, 90, 100]),
            np.linspace(0, 9, 73),
        ),
        # PCHIP limits the slope at the first sample to three times the line's,
        # and sets it to 0 at the last
        "limited_ends": (
            np.arange(6.0),
            np.array([0.0, 0.1, -9.9, -3, 7, 8]),
            np.linspace(-0.25, 5.25, 45),
        ),
        "clustered": (
            clustered,
            rng.standard_normal(25),
            np.sort(rng.uniform(clustered[0], clustered[-1], 100)),
        ),
        # one part is a billionth of the size of the rest
        "tiny_part": (
            np.arange(12.0),
            np.array([0, 1e-10, 3e-10, 2e-10, 5e-10, 6e-10, 4e-10, 0, 1, 0, 2, 1]),
            np.linspace(0, 11, 89),
        ),
        # a sensor logged at 4 Hz on a Unix clock in seconds, read at 50 Hz
        "sensor": (
            clock,
            rng.standard_normal(40).cumsum(),
            1.7e9 - 0.1 + np.arange(500) / 50,
        ),
        # resampling a series onto a finer grid
        "resample": (
            np.arange(float(SIGNAL_LENGTH)),
            synthetic_signals(SIGNAL_LENGTH)["chirp"],
            np.arange(0, SIGNAL_LENGTH - 1 + 1e-9, 0.25),
        ),
    }
    for method in SLOPES:
        for name, (x, y, xi) in cases.items():
            exact = curve(x, y, xi, method)
            if (method, name) != ("makima", "tiny_part"):
                got = scipy_curve(x, y, xi, method)
                scale = float(np.abs(exact).max())
                assert np.allclose(got, exact, rtol=0, atol=1e-12 * scale), (
                    method,
                    name,
                )
            write_curve(method, f"{method}_{name}", x, y, xi, "curve", None, exact)

        x, y, xi = cases["uniform"]
        inside = (x[0] <= xi) & (xi <= x[-1])
        for extrapolate in ("none", "linear", "nearest", "constant"):
            value = -2.5 if extrapolate == "constant" else None
            outside = (
                np.full(len(xi), NAN)
                if extrapolate == "none"
                else np.array(exact_interp1(x, y, xi, extrapolate, value))
            )
            yi = np.where(inside, curve(x, y, xi, method), outside)
            name = f"{method}_uniform_{extrapolate}"
            write_curve(method, name, x, y, xi, extrapolate, value, yi)


def write_curve(
    method: str,
    name: str,
    x: np.ndarray,
    y: np.ndarray,
    xi: np.ndarray,
    extrapolate: str,
    value: float | None,
    yi: np.ndarray,
) -> None:
    """write one vector to the interp1 category"""
    outside = {
        "curve": "with the end cubics continued",
        "none": "with NaN",
    }.get(extrapolate, extrapolate)
    write_vector(
        "interp1",
        name,
        f"{SCIPY[method]}, exactly, {outside} outside x's range",
        {
            "x": x.tolist(),
            "y": y.tolist(),
            "xi": xi.tolist(),
            "method": method,
            "extrapolate": extrapolate,
            "value": value,
        },
        {"yi": yi.tolist()},
    )
