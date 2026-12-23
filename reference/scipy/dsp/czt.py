"""
The chirp z-transform, and the transform at evenly spaced frequencies

SciPy raises w to powers of up to half the length squared, which multiplies its
rounding by as much, so these outputs are the defining sums instead, worked out
exactly, and SciPy's are only checked against them
"""

import cmath
import math
from fractions import Fraction
from typing import Final

import numpy as np
import scipy as sc

from write import complex_json, write_vector

FRACTION_BITS: Final = 300  # after the point, in exact_czt's fixed-point numbers

# a complex number in fixed point, real and imaginary
Fixed = tuple[int, int]


def fixed(z: complex | Fraction) -> Fixed:
    """z in fixed point, exactly, for a z that isn't tiny"""
    if isinstance(z, Fraction):
        return round(z * 2**FRACTION_BITS), 0
    return fixed(Fraction(z.real))[0], fixed(Fraction(z.imag))[0]


def times(p: Fixed, q: Fixed) -> Fixed:
    """p·q, in fixed point"""
    re = p[0] * q[0] - p[1] * q[1]
    im = p[0] * q[1] + p[1] * q[0]
    return re >> FRACTION_BITS, im >> FRACTION_BITS


def exact_czt(x: np.ndarray, m: int, w: complex, a: complex) -> np.ndarray:
    """
    sum x[n]·z^-n at z = a·w^-k, for k = 0 to m-1, taking w and a to be exactly
    the float64s they are, to about 80 digits before the last rounding
    """
    size = Fraction(a.real) ** 2 + Fraction(a.imag) ** 2
    step = fixed(w)
    # 1/z, which is w^k / a
    inverse = (
        fixed(Fraction(a.real) / size)[0],
        fixed(-Fraction(a.imag) / size)[0],
    )
    samples = [fixed(complex(v)) for v in x[::-1]]
    values = []
    for _ in range(m):
        total = (0, 0)
        for sample in samples:  # Horner's method, from the last sample
            re, im = times(total, inverse)
            total = re + sample[0], im + sample[1]
        one = 2**FRACTION_BITS
        values.append(complex(total[0] / one, total[1] / one))
        inverse = times(inverse, step)
    return np.array(values)


def exact_zoom(x: np.ndarray, fs: float, f1: float, f2: float, m: int) -> np.ndarray:
    """
    sum x[n]·e^(-2πi·f·n/fs) at f = f1 + k·(f2-f1)/m, for k = 0 to m-1, with each
    angle reduced to a fraction of a turn exactly, and summed exactly
    """
    first = Fraction(f1) / Fraction(fs)
    step = (Fraction(f2) - Fraction(f1)) / m / Fraction(fs)
    values = []
    for k in range(m):
        cycles = first + k * step  # per sample
        over = cycles.denominator
        turns = [n * cycles.numerator % over / over for n in range(len(x))]
        angle = 2 * np.pi * np.array(turns)
        re = math.fsum((x * np.cos(angle)).tolist())
        im = -math.fsum((x * np.sin(angle)).tolist())
        values.append(complex(re, im))
    return np.array(values)


def unit(cycles: float) -> complex:
    """the point on the unit circle at this many cycles"""
    return cmath.exp(2j * np.pi * cycles)


def generate_czt() -> None:
    """sum x[n]·a^-n·w^(nk), at points around a circle and along a spiral"""
    rng = np.random.default_rng(seed=17)

    def noise(n: int) -> np.ndarray:
        return rng.standard_normal(n) + 1j * rng.standard_normal(n)

    long = noise(1000)
    cases = {
        # name: x, m, w, a
        "dft": (noise(128), 128, unit(-1 / 128), 1 + 0j),
        "dft_prime": (noise(101), 101, unit(-1 / 101), 1 + 0j),
        "real": (noise(100).real, 100, unit(-1 / 100), 1 + 0j),
        # part of the circle, with fewer points than samples and with more
        "arc_fewer": (long, 60, unit(-1 / 5000), unit(0.1)),
        "arc_more": (long[:50], 300, unit(-1 / 5000), unit(-0.05)),
        "arc_long": (long, 500, unit(-1 / 5000), unit(0.1)),
        # the other way round the circle, so the frequencies decrease
        "backwards": (long[:200], 100, unit(1 / 700), unit(0.3)),
        # points that move out from the circle, as |w| < 1, and in to it
        "spiral_out": (long[:200], 150, 0.9995 * unit(-1 / 300), 1.001 * unit(0.02)),
        "spiral_in": (long[:200], 150, 1.0002 * unit(-1 / 300), 1.05 * unit(0.02)),
        # along the real axis, with no turning at all
        "radial": (long[:40], 30, 0.99 + 0j, 0.95 + 0j),
        "one_point": (long[:30], 1, unit(-1 / 7), 0.9 * unit(0.2)),
        "one_sample": (long[:1], 5, unit(-1 / 7), 0.9 * unit(0.2)),
    }
    for name, (x, m, w, a) in cases.items():
        exact = exact_czt(x, m, w, a)
        got = sc.signal.czt(x, m, w, a)
        assert np.allclose(got, exact, rtol=0, atol=1e-11 * abs(exact).max()), name
        write_vector(
            "czt",
            name,
            "sum x[n]·a^-n·w^(nk), exactly, which scipy.signal.czt is within 1e-11 of",
            {
                "x": complex_json(x),
                "m": m,
                "w": {"re": w.real, "im": w.imag},
                "a": {"re": a.real, "im": a.imag},
            },
            {"values": complex_json(exact)},
        )


def generate_zoom_fft() -> None:
    """the transform at m frequencies from f1 up to, but not including, f2"""
    fs = 1000.0
    rng = np.random.default_rng(seed=18)
    t = np.arange(1500) / fs
    # mains, with a tone 0.7 Hz above it
    mains = np.sin(2 * np.pi * 50 * t) + 0.3 * np.sin(2 * np.pi * 50.7 * t)
    mains += 0.05 * rng.standard_normal(len(t))
    cases = {
        # name: x, fs, f1, f2, m
        "mains": (mains, fs, 49.0, 51.0, 1000),
        "mains_fewer": (mains, fs, 45.0, 55.0, 25),
        "decimal_steps": (mains[:700], fs, 0.1, 0.4, 30),
        "whole_circle": (mains[:256], fs, 0.0, fs, 256),  # the FFT
        "to_nyquist": (mains[:255], fs, 0.0, fs / 2, 200),
        "around_zero": (mains[:300], fs, -20.0, 20.0, 80),
        "other_rate": (mains[:400], 44100.0, 997.0, 1003.5, 64),
        "one_frequency": (mains[:300], fs, 50.0, 51.0, 1),
    }
    for name, (x, rate, f1, f2, m) in cases.items():
        exact = exact_zoom(x, rate, f1, f2, m)
        got = sc.signal.zoom_fft(x, [f1, f2], m, fs=rate)
        assert np.allclose(got, exact, rtol=0, atol=1e-11 * abs(exact).max()), name
        if name == "whole_circle":
            same = np.fft.fft(x)
            assert np.allclose(exact, same, rtol=0, atol=1e-13 * abs(same).max()), name
        step = (Fraction(f2) - Fraction(f1)) / m
        frequencies = [float(Fraction(f1) + k * step) for k in range(m)]
        write_vector(
            "zoom_fft",
            name,
            "sum x[n]·exp(-j2πfn/fs), exactly, which scipy.signal.zoom_fft is "
            "within 1e-11 of",
            {"x": x.tolist(), "fs": rate, "f1": f1, "f2": f2, "m": m},
            {"frequencies": frequencies, "values": complex_json(exact)},
        )
