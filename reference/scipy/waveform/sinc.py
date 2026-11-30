"""
The exact normalised sinc, at 50 significant digits with mpmath

numpy.sinc is sin(pi·x)/(pi·x), and 1 at x = 0.
It rounds pi·x before the sine, which loses digits as x grows:
numpy is 3.5e-10 from exact relative to the peak on the large grid here,
and gives up to 7.1e-17 at the integers, where sinc is exactly 0.

Each value is mpmath's sincpi, checked against sinpi(x)/(pi·x).
"""

from typing import Final

import mpmath as mp
import numpy as np

from write import write_vector

DPS: Final = 50  # working precision, in significant digits
# how far the two exact forms may differ, relative, both being exactly 0 at the integers
CHECK_TOLERANCE: Final = mp.mpf("1e-45")

# the smallest x where tukey's Sinc divides, below it a series is used
SERIES_LIMIT: Final = 2.0**-14

# grid -> the points
# unit: -10 to 10 in hundredths, through 0 and the first 10 zeros either side
# large: a thousand points from 10^6, where sinc is about 3·10^-7
# integers: zeros of sinc, from 1 up to 10^300, where every float64 is an integer
# tiny: from the smallest subnormal up to 10^-3, either side of SERIES_LIMIT
# empty: no points
GRIDS: Final = {
    "unit": np.arange(-1000, 1001) / 100,
    "large": 1e6 + np.arange(1001) * 1e-3,
    "integers": np.array(
        [
            1.0,
            -1,
            2,
            3,
            -7,
            100,
            12345,
            1e6,
            -1e6,
            2.0**52,
            2.0**53,
            1e17,
            1e300,
            -1e300,
        ]
    ),
    "tiny": np.array(
        [
            5e-324,
            -5e-324,
            2.2250738585072014e-308,
            1e-300,
            1e-100,
            1e-20,
            -1e-9,
            1e-8,
            1e-5,
            np.nextafter(SERIES_LIMIT, 0),
            SERIES_LIMIT,
            -SERIES_LIMIT,
            np.nextafter(SERIES_LIMIT, 1),
            1e-4,
            -1e-3,
        ]
    ),
    "empty": np.array([]),
}


def exact_sinc(x) -> list[float]:
    """sinc at every x, each value exact rounded once to float64"""
    y = []
    for xi in x:
        xi = mp.mpf(float(xi))
        s = mp.sincpi(xi)
        if xi != 0:
            check = mp.sinpi(xi) / (mp.pi * xi)
            assert abs(s - check) <= CHECK_TOLERANCE * abs(s), (xi, s, check)
        y.append(float(s))
    return y


def generate_sinc() -> None:
    """the exact sinc on every grid"""
    with mp.workdps(DPS):
        for grid, x in GRIDS.items():
            write_vector(
                "waveform/sinc",
                grid,
                f"exact, mpmath at {DPS} digits",
                {"x": x.tolist()},
                {"y": exact_sinc(x)},
            )
