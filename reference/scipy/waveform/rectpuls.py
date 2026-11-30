"""
The rectangular pulse, which is exact

scipy has none, and MATLAB's rectpuls(t, w) is 1 for -w/2 <= t < w/2 and 0
elsewhere: open on the right, so rectpuls(-0.5) is 1 and rectpuls(0.5) is 0.
w/2 is exact, so the comparison is too.
"""

from typing import Final

import numpy as np

from write import write_vector


def near(c: float) -> list[float]:
    """c and the float64s either side of it"""
    return [np.nextafter(c, -np.inf), c, np.nextafter(c, np.inf)]


def edges(width: float) -> np.ndarray:
    """each edge and its neighbours, the centre, and points well outside"""
    half = width / 2
    return np.array([-2 * width, *near(-half), 0.0, *near(half), 2 * width])


# (name, the times, the width)
# unit: -1 to 1 in hundredths, through both edges of MATLAB's default width
# narrow: a 1 ms pulse sampled every 0.1 ms
# edges: each edge and its neighbours, for widths whose half is and isn't a round number
# empty: no samples
CASES: Final = [
    ("unit_w1", np.arange(-100, 101) / 100, 1.0),
    ("narrow_w0.001", np.arange(-20, 21) * 1e-4, 1e-3),
    *((f"edges_w{w:g}", edges(w), w) for w in (1.0, 0.3, 1e-9, 1e6)),
    ("empty_w1", np.array([]), 1.0),
]


def exact_rectpuls(t, width: float) -> list[float]:
    """1 where -width/2 <= t < width/2, and 0 elsewhere"""
    half = width / 2
    return [1.0 if -half <= ti < half else 0.0 for ti in t]


def generate_rectpuls() -> None:
    """the rectangular pulse for every case"""
    for name, t, width in CASES:
        write_vector(
            "waveform/rectpuls",
            name,
            "exact, -w/2 <= t < w/2",
            {"t": t.tolist(), "width": width},
            {"x": exact_rectpuls(t, width)},
        )
