"""Reference vectors for tukey/waveform: scipy.signal's waveforms"""

from waveform.chirp import generate_chirp
from waveform.diric import generate_diric
from waveform.gausspulse import generate_gausspulse
from waveform.gmonopuls import generate_gmonopuls
from waveform.rectpuls import generate_rectpuls
from waveform.sawtooth import generate_sawtooth
from waveform.sinc import generate_sinc
from waveform.square import generate_square
from waveform.sweep_poly import generate_sweep_poly
from waveform.tone import generate_tone
from waveform.tripuls import generate_tripuls
from waveform.unit_impulse import generate_unit_impulse

# every waveform generator, each writes 1 or more categories
GENERATORS = [
    generate_chirp,
    generate_sweep_poly,
    generate_square,
    generate_sawtooth,
    generate_gausspulse,
    generate_tone,
    generate_sinc,
    generate_diric,
    generate_unit_impulse,
    generate_rectpuls,
    generate_tripuls,
    generate_gmonopuls,
]
