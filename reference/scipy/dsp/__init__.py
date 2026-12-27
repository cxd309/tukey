"""Reference vectors for tukey/dsp: filter design, filtering and frequency response"""

from dsp.alignment import generate_findsignal
from dsp.bilinear import generate_bilinear
from dsp.conditioning import (
    generate_detrend,
    generate_fillmissing,
    generate_interp1,
    generate_rms,
)
from dsp.convolution import generate_convolve, generate_correlate
from dsp.curves import generate_interp1_curves
from dsp.czt import generate_czt, generate_zoom_fft
from dsp.design import (
    generate_bessel,
    generate_butter,
    generate_buttord,
    generate_cheb1ord,
    generate_cheb2ord,
    generate_cheby1,
    generate_cheby2,
    generate_ellip,
    generate_ellipord,
    generate_firwin,
    generate_iirnotch,
    generate_iirpeak,
    generate_zpk2sos,
)
from dsp.envelope import generate_envelope, generate_hilbert
from dsp.filtering import (
    generate_filter,
    generate_filtfilt,
    generate_filtfilt_matlab,
    generate_lfilter_state,
    generate_lfilter_zi,
    generate_sos_filtering,
    generate_sosfiltfilt_by_section,
)
from dsp.freqz import generate_freqz, generate_group_delay
from dsp.moving import generate_movmax, generate_movmean, generate_movmin
from dsp.peaks import (
    generate_find_peaks,
    generate_peak_prominences,
    generate_peak_widths,
)
from dsp.phase import generate_unwrap
from dsp.reductions import (
    generate_cumsum,
    generate_cumulative_trapezoid,
    generate_diff,
    generate_gradient,
    generate_mean,
    generate_percentile,
    generate_sum,
    generate_trapezoid,
    generate_trim_mean,
)
from dsp.resampling import (
    generate_decimate,
    generate_resample,
    generate_resample_poly,
    generate_upfirdn,
)
from dsp.roots import generate_tf2zpk
from dsp.sections import generate_sos2tf, generate_sos2zpk
from dsp.smoothing import generate_medfilt, generate_savgol_filter
from dsp.spectral import (
    generate_coherence,
    generate_csd,
    generate_istft,
    generate_lombscargle,
    generate_periodogram,
    generate_spectrogram,
    generate_stft,
    generate_stft_frequencies,
    generate_welch,
)

# every dsp generator; each writes one or more categories
GENERATORS = [
    generate_butter,
    generate_cheby1,
    generate_cheby2,
    generate_ellip,
    generate_bessel,
    generate_buttord,
    generate_cheb1ord,
    generate_cheb2ord,
    generate_ellipord,
    generate_iirnotch,
    generate_iirpeak,
    generate_firwin,
    generate_zpk2sos,
    generate_bilinear,
    generate_tf2zpk,
    generate_sos2zpk,
    generate_sos2tf,
    generate_filter,
    generate_lfilter_zi,
    generate_lfilter_state,
    generate_filtfilt,
    generate_sos_filtering,
    generate_sosfiltfilt_by_section,
    generate_filtfilt_matlab,
    generate_freqz,
    generate_group_delay,
    generate_detrend,
    generate_interp1,
    generate_interp1_curves,
    generate_fillmissing,
    generate_rms,
    generate_find_peaks,
    generate_peak_prominences,
    generate_peak_widths,
    generate_hilbert,
    generate_unwrap,
    generate_envelope,
    generate_findsignal,
    generate_stft,
    generate_stft_frequencies,
    generate_istft,
    generate_spectrogram,
    generate_welch,
    generate_periodogram,
    generate_csd,
    generate_coherence,
    generate_lombscargle,
    generate_czt,
    generate_zoom_fft,
    generate_sum,
    generate_mean,
    generate_diff,
    generate_gradient,
    generate_cumsum,
    generate_trapezoid,
    generate_cumulative_trapezoid,
    generate_percentile,
    generate_trim_mean,
    generate_convolve,
    generate_correlate,
    generate_medfilt,
    generate_savgol_filter,
    generate_movmean,
    generate_movmax,
    generate_movmin,
    generate_upfirdn,
    generate_resample_poly,
    generate_decimate,
    generate_resample,
]
