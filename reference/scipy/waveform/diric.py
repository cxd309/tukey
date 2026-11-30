"""
The exact Dirichlet function, at 50 significant digits with mpmath

scipy.special.diric(x, n) is sin(n·x/2)/(n·sin(x/2)), with x in radians,
and its limit, ±1, where sin(x/2) is 0.
Its period is 2·pi for an odd n and 4·pi for an even n.
scipy rounds n·x/2 before the sine, and where |sin(x/2)| < 1e-7 returns
exactly ±1, which is off by about (n² - 1)·(x - 2·pi·k)²/24 from the peak.
So it's up to 2.4e-9 from exact around the peaks here, 1.2e-7 on large_x
and 3.3e-8 on huge.

Each value is checked against the sum the function comes from,
(1/n)·sum of cos((2m - n + 1)·x/2) for m from 0 to n - 1, or for large n,
recomputed at twice the digits.
"""

from typing import Final

import mpmath as mp
import numpy as np

from write import write_vector

DPS: Final = 50  # working precision, in significant digits
# how far the check may differ, relative to the peak of 1
CHECK_TOLERANCE: Final = mp.mpf("1e-40")
SUM_LIMIT: Final = 64  # the largest n checked against the cosine sum

# the float64 x below which tukey's Diric reduces x/2 by pi in double-double,
# and above which it relies on math.Sin's own reduction
REDUCED_LIMIT: Final = 2.0**30


def near(c: float) -> list[float]:
    """points either side of c: the neighbouring float64s, then 1e-8 to 1e-3 away,
    either side of scipy's 2e-7, where its |sin(x/2)| reaches 1e-7"""
    points = [np.nextafter(c, -np.inf), c, np.nextafter(c, np.inf)]
    for d in (1e-8, 1.9e-7, 2.1e-7, 1e-6, 1e-3):
        points += [c - d, c + d]
    return sorted(points)


PEAKS: Final = np.concatenate([near(2 * k * np.pi) for k in range(-2, 3)])

# (name, the points, n)
# unit: -4·pi to 4·pi, two periods for an even n and four for an odd n
# peaks: around each peak, x = 2·pi·k for k from -2 to 2
# large_n: the main lobe and 3 side lobes either side, for a 1024-point DFT
# large_x: a thousand points from 10^6
# huge: either side of REDUCED_LIMIT, up to 10^300
# empty: no points
UNIT: Final = np.linspace(-4 * np.pi, 4 * np.pi, 801)
CASES: Final = [
    *((f"unit_n{n}", UNIT, n) for n in (1, 2, 3, 8)),
    *((f"peaks_n{n}", PEAKS, n) for n in (4, 7, 1000)),
    ("large_n1024", np.linspace(-np.pi / 64, np.pi / 64, 1001), 1024),
    ("large_x_n5", 1e6 + np.arange(1001) * 1e-3, 5),
    (
        "huge_n3",
        np.array(
            [
                np.nextafter(REDUCED_LIMIT, 0),
                REDUCED_LIMIT,
                -REDUCED_LIMIT,
                REDUCED_LIMIT + 0.5,
                1e10,
                1e15,
                2.0**60,
                1e300,
                -1e300,
            ]
        ),
        3,
    ),
    ("empty_n3", np.array([]), 3),
]


def exact_diric(x: mp.mpf, n: int) -> mp.mpf:
    """sin(n·x/2)/(n·sin(x/2)), and 1 at x = 0"""
    if x == 0:
        return mp.mpf(1)
    h = x / 2
    return mp.sin(n * h) / (n * mp.sin(h))


def check(x: mp.mpf, n: int, y: mp.mpf) -> None:
    """asserts y is the cosine sum, or the value at twice the digits"""
    if n <= SUM_LIMIT:
        want = mp.fsum(mp.cos((2 * m - n + 1) * x / 2) for m in range(n)) / n
    else:
        with mp.workdps(2 * DPS):
            want = exact_diric(x, n)
    assert abs(y - want) <= CHECK_TOLERANCE, (x, n, y, want)


def generate_diric() -> None:
    """the exact Dirichlet function on every grid"""
    with mp.workdps(DPS):
        for name, x, n in CASES:
            y = []
            for xi in x:
                xi = mp.mpf(float(xi))
                yi = exact_diric(xi, n)
                check(xi, n, yi)
                y.append(float(yi))
            write_vector(
                "waveform/diric",
                name,
                f"exact, mpmath at {DPS} digits",
                {"x": x.tolist(), "n": n},
                {"y": y},
            )
