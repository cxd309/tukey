"""
The exact triangular pulse, in rational arithmetic

scipy has none. MATLAB's tripuls(t, w, s) is a triangle of base w centred on
t = 0, rising from 0 at -w/2 to its peak of 1 at s·w/2, and falling to 0 at
w/2, with the skew s from -1 to 1.
Each value is the exact rational one for the float64 t, w and s, rounded once:
min(rise, fall) on -w/2 <= t <= w/2, with
rise = (t + w/2)/(w/2·(1 + s)) and fall = (w/2 - t)/(w/2·(1 - s)),
where a skew of -1 has no rise and 1 no fall.
The interval is closed at both ends, as MATLAB's is, which only matters at a
skew of -1 or 1, where the pulse jumps between 0 and its peak at -w/2 or w/2,
and keeps its peak of 1 there, so tripuls(-t, w, -s) is tripuls(t, w, s).

Each value is checked against the triangle's two sides, chosen by comparing t
with the exact peak.
"""

from fractions import Fraction
from typing import Final

import numpy as np

from waveform.rectpuls import near
from write import write_vector


def points(width: float, skew: float) -> np.ndarray:
    """each corner and its neighbours, and points well outside"""
    half = width / 2
    corners = [p for c in (-half, skew * half, half) for p in near(c)]
    return np.array(sorted({-2 * width, 0.0, 2 * width, *corners}))


UNIT: Final = np.arange(-100, 101) / 100

# (name, the times, the width, the skew)
# unit: -1 to 1 in hundredths, at MATLAB's default width, across the skews
# corners: each corner and its neighbours, for widths whose half is and isn't a round number
# empty: no samples
CASES: Final = [
    *((f"unit_w1_s{s:g}", UNIT, 1.0, s) for s in (0.0, 0.5, -0.25, 1.0, -1.0)),
    *(
        (f"corners_w{w:g}_s{s:g}", points(w, s), w, s)
        for w, s in ((1.0, 0.0), (0.3, 0.6), (0.3, -1.0), (0.3, 1.0), (1e-3, 0.1))
    ),
    ("empty_w1_s0", np.array([]), 1.0, 0.0),
]


def exact_tripuls(t: float, width: float, skew: float) -> Fraction:
    """min(rise, fall) on -width/2 <= t <= width/2, and 0 elsewhere"""
    t, half, skew = Fraction(t), Fraction(width) / 2, Fraction(skew)
    if not -half <= t <= half:
        return Fraction(0)
    sides = []
    if skew > -1:
        sides.append((t + half) / (half * (1 + skew)))
    if skew < 1:
        sides.append((half - t) / (half * (1 - skew)))
    return min(sides)


def check(t: float, width: float, skew: float, y: Fraction) -> None:
    """asserts y is the side the exact peak puts t on"""
    t, half, skew = Fraction(t), Fraction(width) / 2, Fraction(skew)
    if not -half <= t <= half:
        want = Fraction(0)
    elif t < skew * half or skew == 1:
        want = (t + half) / (half * (1 + skew))
    else:
        want = (half - t) / (half * (1 - skew))
    assert y == want, (t, width, skew, y, want)


def generate_tripuls() -> None:
    """the exact triangular pulse for every case"""
    for name, t, width, skew in CASES:
        x = []
        for ti in t:
            y = exact_tripuls(float(ti), width, skew)
            check(float(ti), width, skew, y)
            x.append(float(y))
        write_vector(
            "waveform/tripuls",
            name,
            "exact, rational arithmetic",
            {"t": t.tolist(), "width": width, "skew": skew},
            {"x": x},
        )
