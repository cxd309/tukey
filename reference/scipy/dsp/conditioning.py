"""Conditioning and reductions: detrending, interpolation, filling gaps, RMS"""

from fractions import Fraction
from typing import Final

import numpy as np
import scipy as sc

from dsp.cases import SIGNAL_LENGTH
from dsp.signals import synthetic_signals
from write import write_vector

NAN: Final = float("nan")


def generate_detrend() -> None:
    """scipy.signal.detrend, linear and constant, on signals with and without a trend"""
    signals = synthetic_signals(SIGNAL_LENGTH)
    rng = np.random.default_rng(seed=1)
    signals["ramp_noise"] = (
        0.02 * np.arange(SIGNAL_LENGTH) + 3 + rng.standard_normal(SIGNAL_LENGTH)
    )
    signals["short2"] = np.array(
        [1.0, 4.0]
    )  # two points: the line through them is exact
    for kind in ("linear", "constant"):
        for name, x in signals.items():
            write_vector(
                "detrend",
                f"{name}_{kind}",
                f"scipy.signal.detrend(x, type={kind!r})",
                {"x": x.tolist(), "type": kind},
                {"y": sc.signal.detrend(x, type=kind).tolist()},
            )


def exact_interp1(
    x: np.ndarray, y: np.ndarray, xi: np.ndarray, extrapolate: str, value: float | None
) -> list[float]:
    """linear interpolation in rational arithmetic, rounded once, and outside x's range
    the line through the nearest two points, the nearest value, or a constant value"""
    yi = []
    for q in xi:
        if extrapolate == "constant" and not x[0] <= q <= x[-1]:
            yi.append(value)
            continue
        if extrapolate == "nearest":
            q = min(max(q, x[0]), x[-1])
        # the segment q is in, or the end segment nearest to it
        k = min(max(int(np.searchsorted(x, q)) - 1, 0), len(x) - 2)
        x0, y0, x1, y1 = (Fraction(float(v)) for v in (x[k], y[k], x[k + 1], y[k + 1]))
        yi.append(float(y0 + (y1 - y0) * (Fraction(float(q)) - x0) / (x1 - x0)))
    return yi


def exact_step(
    x: np.ndarray, y: np.ndarray, xi: np.ndarray, method: str
) -> list[float]:
    """the y of the previous, next or nearest sample, the later one when halfway,
    found in rational arithmetic, and NaN outside x's range"""
    yi = []
    for q in xi:
        if not x[0] <= q <= x[-1]:
            yi.append(NAN)
            continue
        k = int(np.searchsorted(x, q, side="right")) - 1  # the last x[k] <= q
        if x[k] != q and (
            method == "next"
            or method == "nearest"
            and 2 * Fraction(float(q))
            >= Fraction(float(x[k])) + Fraction(float(x[k + 1]))
        ):
            k += 1
        yi.append(float(y[k]))
    return yi


def generate_interp1() -> None:
    """linear and step interpolation"""
    generate_interp1_linear()
    generate_interp1_steps()


def generate_interp1_steps() -> None:
    """the previous, next and nearest samples, as scipy.interpolate.interp1d gives
    with kind="previous", "next" and "nearest-up", NaN outside the data range, then
    with each choice outside it, which SciPy can't combine with them"""
    rng = np.random.default_rng(seed=3)
    nonuniform = np.sort(rng.uniform(0, 10, 20))
    two_points = (
        np.array([1.0, 3.0]),
        np.array([2.0, -1.0]),
        np.array([-4.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 9.0]),
    )
    cases = {
        "uniform": (np.arange(10.0), np.sin(np.arange(10.0)), np.linspace(-1, 10, 45)),
        "nonuniform": (
            nonuniform,
            rng.standard_normal(20),
            np.sort(rng.uniform(-1, 11, 50)),
        ),
        "on_knots": (np.arange(10.0), np.arange(10.0) ** 2, np.arange(10.0)),
        # exactly halfway, between samples of both signs and at both parities,
        # to tell rounding up from rounding to even or away from zero
        "halfway": (
            np.arange(-4.0, 5.0),
            np.arange(9.0) ** 2,
            np.arange(-3.5, 4.0),
        ),
        "two_points": two_points,
        # a flag logged at 4 Hz, read at 250 Hz on a Unix clock in seconds
        "flag": (
            1.7e9 + np.arange(40) / 4,
            rng.integers(0, 4, 40).astype(float),
            1.7e9 - 0.1 + np.arange(2500) / 250,
        ),
    }
    kinds = {"previous": "previous", "next": "next", "nearest": "nearest-up"}
    for method, kind in kinds.items():
        for name, (x, y, xi) in cases.items():
            got = sc.interpolate.interp1d(x, y, kind=kind, bounds_error=False)(xi)
            exact = exact_step(x, y, xi, method)
            assert np.array_equal(got, exact, equal_nan=True), (name, method)
            write_vector(
                "interp1",
                f"{method}_{name}",
                f"scipy.interpolate.interp1d(x, y, kind={kind!r}, bounds_error=False)(xi)",
                {
                    "x": x.tolist(),
                    "y": y.tolist(),
                    "xi": xi.tolist(),
                    "method": method,
                    "extrapolate": "none",
                    "value": None,
                },
                {"yi": exact},
            )
        x, y, xi = two_points
        for extrapolate in ("linear", "nearest", "constant"):
            value = -2.5 if extrapolate == "constant" else None
            inside = np.array(exact_step(x, y, xi, method))
            outside = np.array(exact_interp1(x, y, xi, extrapolate, value))
            write_vector(
                "interp1",
                f"{method}_two_points_{extrapolate}",
                f"exactly the {method} sample, {extrapolate} outside x's range",
                {
                    "x": x.tolist(),
                    "y": y.tolist(),
                    "xi": xi.tolist(),
                    "method": method,
                    "extrapolate": extrapolate,
                    "value": value,
                },
                {"yi": np.where(np.isnan(inside), outside, inside).tolist()},
            )


def generate_interp1_linear() -> None:
    """linear interpolation, with each choice outside the data range: NaN, as
    scipy.interpolate.interp1d with bounds_error=False and MATLAB's interp1 give,
    or exactly extrapolated from the end segments, held at the end values, or set
    to a constant value"""
    rng = np.random.default_rng(seed=2)
    nonuniform = np.sort(rng.uniform(0, 10, 20))
    cases = {
        # query points below, inside, on and above the knots
        "uniform": (np.arange(10.0), np.sin(np.arange(10.0)), np.linspace(-1, 10, 45)),
        "nonuniform": (
            nonuniform,
            rng.standard_normal(20),
            np.sort(rng.uniform(-1, 11, 50)),
        ),
        "on_knots": (np.arange(10.0), np.arange(10.0) ** 2, np.arange(10.0)),
        # resampling a series onto a finer grid, as the app does
        "resample": (
            np.arange(float(SIGNAL_LENGTH)),
            synthetic_signals(SIGNAL_LENGTH)["chirp"],
            np.arange(0, SIGNAL_LENGTH - 1 + 1e-9, 0.25),
        ),
    }
    for name, (x, y, xi) in cases.items():
        yi = sc.interpolate.interp1d(x, y, bounds_error=False)(xi)
        write_vector(
            "interp1",
            name,
            "scipy.interpolate.interp1d(x, y, bounds_error=False)(xi)",
            {
                "x": x.tolist(),
                "y": y.tolist(),
                "xi": xi.tolist(),
                "method": "linear",
                "extrapolate": "none",
                "value": None,
            },
            {"yi": yi.tolist()},
        )

    extrapolated = {
        name: cases[name] for name in ("uniform", "nonuniform", "on_knots")
    } | {
        # one segment, so it's extrapolated from at both ends
        "two_points": (
            np.array([1.0, 3.0]),
            np.array([2.0, -1.0]),
            np.array([-4.0, 0.5, 1.0, 2.5, 3.0, 3.5, 9.0]),
        ),
        # every query point on one side of the data
        "all_below": (
            np.arange(5.0),
            np.array([3.0, 1.0, 4.0, 1.0, 5.0]),
            np.arange(-5.0, 0),
        ),
        "all_above": (
            np.arange(5.0),
            np.array([3.0, 1.0, 4.0, 1.0, 5.0]),
            np.arange(5.0, 10),
        ),
        # far outside the data, where the end segment's slope dominates
        "far": (nonuniform, rng.standard_normal(20), np.array([-1e6, -1e3, 1e3, 1e6])),
        # two sensors on a Unix clock in seconds, one at 4 Hz and one at 250 Hz,
        # whose time ranges don't quite line up
        "sensors": (
            1.7e9 + np.arange(40) / 4,
            rng.standard_normal(40).cumsum(),
            1.7e9 - 0.1 + np.arange(2500) / 250,
        ),
    }
    for name, (x, y, xi) in extrapolated.items():
        constant = -2.5
        theirs = {
            "linear": sc.interpolate.interp1d(x, y, fill_value="extrapolate")(xi),
            "nearest": np.interp(xi, x, y),
            "constant": sc.interpolate.interp1d(
                x, y, bounds_error=False, fill_value=constant
            )(xi),
        }
        for extrapolate, got in theirs.items():
            value = constant if extrapolate == "constant" else None
            exact = exact_interp1(x, y, xi, extrapolate, value)
            scale = max(1.0, float(np.abs(exact).max()))
            assert np.allclose(got, exact, rtol=0, atol=1e-12 * scale), (
                name,
                extrapolate,
            )
            write_vector(
                "interp1",
                f"{name}_{extrapolate}",
                "exactly "
                + {
                    "linear": "scipy.interpolate.interp1d(x, y, fill_value='extrapolate')(xi)",
                    "nearest": "numpy.interp(xi, x, y)",
                    "constant": "scipy.interpolate.interp1d(x, y, bounds_error=False, "
                    "fill_value=value)(xi)",
                }[extrapolate],
                {
                    "x": x.tolist(),
                    "y": y.tolist(),
                    "xi": xi.tolist(),
                    "method": "linear",
                    "extrapolate": extrapolate,
                    "value": value,
                },
                {"yi": exact},
            )


def fill_linear(x: np.ndarray) -> np.ndarray:
    """MATLAB's fillmissing(x, 'linear'), from its documentation, as SciPy has none:
    gaps interpolated linearly and the ends extrapolated linearly from the known
    values, with fewer than two known values, x is returned unchanged.
    testdata/matlab/fillmissing checks this definition"""
    known = ~np.isnan(x)
    if known.sum() < 2:
        return x.copy()
    i = np.arange(len(x), dtype=float)
    return sc.interpolate.interp1d(i[known], x[known], fill_value="extrapolate")(i)


def generate_fillmissing() -> None:
    """MATLAB's fillmissing, linear and constant, from its documented definition"""
    cases = {
        "none_missing": [1.0, 2.0, 4.0, 8.0],
        "one_gap": [1.0, 2.0, NAN, 4.0, 5.0],
        "long_gap": [0.0, NAN, NAN, NAN, 4.0, 3.0],
        "several_gaps": [1.0, NAN, 3.0, NAN, NAN, 0.0, NAN, 2.0],
        "leading": [NAN, NAN, 2.0, 3.0, 5.0],
        "trailing": [1.0, 2.0, 4.0, NAN, NAN],
        "both_ends": [NAN, 1.0, NAN, 3.0, NAN],
        "one_known": [NAN, 2.0, NAN],
        "all_missing": [NAN, NAN, NAN],
        "empty": [],
    }
    for name, values in cases.items():
        x = np.array(values)
        write_vector(
            "fillmissing",
            f"{name}_linear",
            "fillmissing(x, 'linear') from MATLAB's documentation",
            {"x": x.tolist(), "method": "linear", "value": None},
            {"y": fill_linear(x).tolist()},
        )
        write_vector(
            "fillmissing",
            f"{name}_constant",
            "fillmissing(x, 'constant', 0) from MATLAB's documentation",
            {"x": x.tolist(), "method": "constant", "value": 0.0},
            {"y": np.where(np.isnan(x), 0.0, x).tolist()},
        )


def generate_rms() -> None:
    """root mean square, sqrt(mean(x^2)), on the synthetic signals; SciPy has none,
    so NumPy's definition, which MATLAB's rms is too"""
    for name, x in synthetic_signals(SIGNAL_LENGTH).items():
        write_vector(
            "rms",
            name,
            "numpy.sqrt(numpy.mean(x**2))",
            {"x": x.tolist()},
            {"rms": [float(np.sqrt(np.mean(x**2)))]},
        )
