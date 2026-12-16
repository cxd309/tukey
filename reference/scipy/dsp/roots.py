"""
The exact zeros, poles and gain of a (b, a) filter

A polynomial's roots can be far more sensitive than its coefficients: an
m-times repeated root moves by about eps^(1/m) for a change of eps, so an
eigenvalue solver such as numpy.roots, whose rounding is like a change of eps,
gives a repeated root to 8 digits if double and 4 if four times. But the
float64 coefficients are exact rational numbers, so their roots are exact too.

Repeated roots are separated first, by greatest common divisors in rational
arithmetic (Yun's square-free factorisation), which leaves polynomials whose
roots are all simple. mpmath finds those at high precision, each is counted as
many times as it repeats, and each is rounded once. The product of the roots
is then multiplied out and checked against the coefficients.
"""

from fractions import Fraction
from typing import Final

import mpmath as mp
import scipy as sc

from dsp.bilinear import cases as bilinear_cases
from dsp.bilinear import exact_bilinear
from write import complex_json, write_vector

ROOT_DPS: Final = 400  # digits, as clustered roots lose many
CHECK: Final = mp.mpf("1e-100")  # how far the multiplied-out roots may miss

Poly = list[Fraction]  # highest power first


def trim(c: Poly) -> Poly:
    """c without leading zeros, at least one value"""
    while len(c) > 1 and c[0] == 0:
        c = c[1:]
    return c


def divide(n: Poly, d: Poly) -> tuple[Poly, Poly]:
    """(quotient, remainder) of n/d"""
    n, quotient = list(n), []
    while len(n) >= len(d):
        q = n[0] / d[0]
        quotient.append(q)
        for i, v in enumerate(d):
            n[i] -= q * v
        n = n[1:]
    return quotient or [Fraction(0)], trim(n or [Fraction(0)])


def gcd(x: Poly, y: Poly) -> Poly:
    """the greatest common divisor, scaled to lead with 1"""
    while y != [0]:
        x, y = y, divide(x, y)[1]
    return [v / x[0] for v in x]


def derivative(c: Poly) -> Poly:
    n = len(c) - 1
    return [v * (n - i) for i, v in enumerate(c[:-1])] or [Fraction(0)]


def subtract(x: Poly, y: Poly) -> Poly:
    n = max(len(x), len(y))
    x, y = [Fraction(0)] * (n - len(x)) + x, [Fraction(0)] * (n - len(y)) + y
    return trim([p - q for p, q in zip(x, y, strict=True)])


def square_free(c: Poly) -> list[tuple[Poly, int]]:
    """Yun's algorithm: (factor, times) for each multiplicity, all roots simple"""
    factors = []
    dc = derivative(c)
    common = gcd(c, dc)
    b = divide(c, common)[0]
    d = subtract(divide(dc, common)[0], derivative(b))
    times = 1
    while len(b) > 1:
        factor = gcd(b, d)
        if len(factor) > 1:
            factors.append((factor, times))
        b = divide(b, factor)[0]
        d = subtract(divide(d, factor)[0], derivative(b))
        times += 1
    return factors


def to_mpf(v: Fraction) -> mp.mpf:
    return mp.mpf(v.numerator) / v.denominator


def exact_roots(coefficients: list[float]) -> list[complex]:
    """every root, exact rounded once, sorted by real part then imaginary"""
    c = trim([Fraction(v) for v in coefficients])
    with mp.workdps(ROOT_DPS):
        roots = []
        for factor, times in square_free(c):
            found = mp.polyroots(
                [to_mpf(v) for v in factor], maxsteps=2000, extraprec=2 * ROOT_DPS
            )
            for r in found:
                # a real polynomial's lone roots are real
                if abs(mp.im(r)) < mp.mpf(10) ** (-ROOT_DPS // 2):
                    r = mp.mpf(mp.re(r))
                roots += [r] * times
        check(c, roots)
        return sorted((complex(r) for r in roots), key=lambda r: (r.real, r.imag))


def check(c: Poly, roots: list) -> None:
    """asserts c[0]·Π(z - root) has c's coefficients"""
    product = [mp.mpc(to_mpf(c[0]))]
    for r in roots:
        product = [x - r * y for x, y in zip([*product, 0], [0, *product], strict=True)]
    assert len(product) == len(c)
    scale = max(abs(to_mpf(v)) for v in c)
    for got, want in zip(product, c, strict=True):
        assert abs(got - to_mpf(want)) < CHECK * scale


def exact_tf2zpk(
    b: list[float], a: list[float]
) -> tuple[list[complex], list[complex], float]:
    """
    (zeros, poles, gain) of b over a in powers of z^-1, the form lfilter takes

    In powers of z, the shorter is padded at its end to the longer's length,
    and zeros at the end of both, a z that cancels, are dropped.
    """
    n = max(len(b), len(a))
    b, a = b + [0.0] * (n - len(b)), a + [0.0] * (n - len(a))
    while len(b) > 1 and b[-1] == a[-1] == 0:
        b, a = b[:-1], a[:-1]
    return exact_roots(b), exact_roots(a), float(Fraction(b[0]) / Fraction(a[0]))


def cases() -> dict[str, tuple[list[float], list[float]]]:
    """name: (b, a)"""
    signal = sc.signal
    designs = {
        "butter4": signal.butter(4, 0.3),  # all zeros at -1, b rounded
        "butter8": signal.butter(8, 0.3),
        "butter8_low": signal.butter(8, 0.01),  # poles crowded near 1
        "butter4_narrow": signal.butter(4, (0.30, 0.31), btype="bandpass"),
        "cheby2_highpass": signal.cheby2(5, 40, 0.4, "highpass"),  # odd order
        "ellip6": signal.ellip(6, 0.5, 60, 0.3),  # zeros on the unit circle
        "notch": signal.iirnotch(0.1, 30),
    }
    analog = bilinear_cases()
    return {
        "integers": ([2.0, -6.0, 4.0], [4.0, -1.0, -0.5]),  # checked by hand
        "gain": ([3.0], [2.0]),  # no zeros or poles
        "first_order": ([1.0, 1.0], [1.0, -0.5]),
        "all_pole": ([1.0], [1.0, -0.5, 0.25]),  # b padded: zeros at 0
        "long_b": ([1.0, -3.0, 2.0, 0.25], [2.0, -1.0]),  # a padded: poles at 0
        "fir": (signal.firwin(21, 0.25).tolist(), [1.0]),  # every pole at 0
        "trailing_zeros": ([1.0, 2.0, 0.0, 0.0], [1.0, -0.5, 0.06, 0.0]),
        # exactly repeated roots, -1 three times over 0.5 three times
        "repeated": ([1.0, 3.0, 3.0, 1.0], [1.0, -1.5, 0.75, -0.125]),
        # poles at 0.5 and 0.500001
        "close": ([1.0, 0.0], [1.0, -1.000001, 0.2500005]),
        **{name: (b.tolist(), a.tolist()) for name, (b, a) in designs.items()},
        # near-double poles close to 1, and four poles close to 1
        "a_weighting": exact_bilinear(*analog["a_weighting"]),
        "butter4_2hz_at_48k": exact_bilinear(*analog["butter4_2hz_at_48k"]),
    }


def generate_tf2zpk() -> None:
    """the zeros, poles and gain of a (b, a) filter"""
    for name, (b, a) in cases().items():
        zeros, poles, gain = exact_tf2zpk(b, a)
        write_vector(
            "tf2zpk",
            name,
            "exactly scipy.signal.tf2zpk(b, a), both padded to the same length",
            {"b": b, "a": a},
            {"z": complex_json(zeros), "p": complex_json(poles), "k": gain},
        )
