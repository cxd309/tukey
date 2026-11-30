"""
scipy.signal.unit_impulse, which is exact

unit_impulse(n, idx) is n zeros with a 1 at idx.
tukey takes the index as a count from the start, so scipy's idx='mid' is n // 2,
and its negative idx, counting from the end, isn't used.
"""

from typing import Final

import scipy as sc

from write import write_vector

# (n, index): the first, the last, scipy's 'mid' for an odd and even n, and a single sample
CASES: Final = [(1, 0), (8, 0), (8, 7), (9, 9 // 2), (1000, 1000 // 2), (16, 3)]


def generate_unit_impulse() -> None:
    """scipy.signal.unit_impulse for every case"""
    for n, index in CASES:
        x = sc.signal.unit_impulse(n, index)
        assert x.sum() == 1 and x[index] == 1, (n, index)
        write_vector(
            "waveform/unit_impulse",
            f"n{n}_index{index}",
            f"scipy.signal.unit_impulse({n}, {index})",
            {"n": n, "index": index},
            {"x": x.tolist()},
        )
