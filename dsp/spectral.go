package dsp

import (
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/cxd309/tukey/fft"
	"github.com/cxd309/tukey/internal/floats"
)

// STFT returns the short-time Fourier transform of x, sampled at fs Hz:
// x cut into segments of len(window) samples, half a window apart unless Overlap says,
// each multiplied by window and transformed.
// Each segment's transform is plain, with its phase measured from the segment's start:
//
//	X(f) = Σ w[n]·x[n]·e^(-2πi·f·n/fs)
//
// Divide by the window's sum for amplitudes.
// A partial last segment is dropped.
//
//	w, err := window.Hann(256, window.Periodic())
//	tf, err := dsp.STFT(x, fs, w)
//
// Options:
//   - Overlap sets how many samples neighbouring segments share, half the window by default
//   - NFFT zero-pads each segment to a longer transform, for more finely spaced frequencies, the window's length by default
//   - AtFrequencies gives the transform at chosen frequencies instead, and can't be combined with NFFT or TwoSided
//   - TwoSided keeps the negative frequencies too
//   - SegmentDetrend removes each segment's mean or trend first, with no detrending by default
//
// Units:
//   - fs is in Hz
//   - window is dimensionless
//   - Frequencies are in Hz, Times in seconds, and Values in x's unit
//
// Returns:
//   - ErrInvalidLength for:
//     an empty window,
//     an NFFT shorter than the window, or
//     AtFrequencies with no frequencies.
//   - ErrSignalTooShort for a window longer than x.
//   - ErrInvalidParameter for:
//     an fs that isn't positive and finite,
//     a NaN or infinite window tap, or
//     an Overlap that's negative or at least the window's length.
//   - ErrInvalidOption for:
//     an option not in: Overlap, NFFT, AtFrequencies, TwoSided or SegmentDetrend, or,
//     AtFrequencies with NFFT or TwoSided.
//
// Equivalent to:
//   - scipy.signal.stft(x, fs, window, boundary=None, padded=False, detrend=False), multiplied by the window's sum
//   - MATLAB [S, F, T] = spectrogram(x, window, noverlap, nfft, fs), with S transposed
func STFT(x []float64, fs float64, window []float64, opts ...SpectralOption) (tf TimeFrequency[complex128], err error) {
	cfg, err := newSpectralConfig("STFT", x, fs, window, opts, optionOverlap, optionNFFT, optionAtFrequencies, optionTwoSided, optionSegmentDetrend)
	if err != nil {
		return
	}
	windowed, times := segments(x, fs, window, cfg)
	tf.Times = times
	if cfg.given[optionAtFrequencies] {
		tf.Frequencies = append([]float64(nil), cfg.frequencies...)
		tf.Values = transformAt(windowed, cfg.frequencies, fs)
		return
	}
	if tf.Frequencies, err = binFrequencies(cfg, fs); err != nil {
		return
	}
	tf.Values, err = transformBins(windowed, cfg.nfft, cfg.twoSided)
	return
}

// ISTFT returns the signal whose short-time Fourier transform is tf, sampled at fs Hz:
// each segment transformed back, multiplied by window again and added up where segments overlap,
// then divided by the sum of the squared windows at each sample.
// If tf was changed so that overlapping segments disagree, that's the least-squares fit to them all.
// fs, window and the overlap must be the same as those that created tf.
// The FFT's length, and whether tf is two-sided, are determined by tf.Frequencies.
//
//	w, err := window.Hann(256, window.Periodic())
//	tf, err := dsp.STFT(x, fs, w)
//	// change tf.Values
//	y, err := dsp.ISTFT(tf, fs, w)
//
// x ends with the last segment, so it's shorter than the original signal if STFT dropped a partial one.
// A sample at either end that window multiplies by about 0 is lost, and comes back as 0,
// such as the first with a periodic Hann window.
// Near the ends the window is small, so changes to tf are magnified there.
// To avoid both, pad the signal with len(window) zeros at each end before STFT, and trim them off afterwards.
//
// Options:
//   - Overlap sets how many samples neighbouring segments share, half the window by default
//
// Units:
//   - fs is in Hz
//   - window is dimensionless
//   - tf.Frequencies are in Hz, tf.Times in seconds, and x is in the unit of tf.Values
//
// Returns:
//   - ErrNotInvertible for a window and overlap that leave gaps between segments, where window is about 0.
//   - ErrSignalTooShort for a tf with no segments.
//   - ErrInvalidLength for:
//     an empty window,
//     a segment without one value for each of tf.Frequencies, or,
//     a tf made with fewer samples per transform than the window has.
//   - ErrInvalidParameter for:
//     an fs that isn't positive and finite,
//     a NaN or infinite window tap,
//     an Overlap that's negative or at least the window's length,
//     tf.Frequencies that aren't an FFT's at fs, as from AtFrequencies, or,
//     tf.Times whose spacing isn't the one that the window, overlap and fs give. They can be left out.
//   - ErrInvalidOption for an option not in Overlap.
//
// Equivalent to:
//   - scipy.signal.istft(Zxx, fs, window, boundary=False), for Zxx divided by the window's sum and transposed
//   - MATLAB x = istft(S, fs, Window=window, OverlapLength=noverlap, FFTLength=nfft, FrequencyRange="onesided"), with S transposed
func ISTFT(tf TimeFrequency[complex128], fs float64, window []float64, opts ...SpectralOption) (x []float64, err error) {
	// window stands in for the signal, as there isn't one to check
	cfg, err := newSpectralConfig("ISTFT", window, fs, window, opts, optionOverlap)
	if err != nil {
		return nil, err
	}
	step := len(window) - cfg.overlap
	if cfg.nfft, cfg.twoSided, err = binsOf(tf.Frequencies, fs); err != nil {
		return nil, err
	}
	if err = checkInvertible(tf, fs, window, step, cfg.nfft); err != nil {
		return nil, err
	}
	x = make([]float64, len(window)+(len(tf.Values)-1)*step)
	weights := make([]float64, len(x))
	for i, spectrum := range tf.Values {
		segment, err := inverseBins(spectrum, cfg.nfft, cfg.twoSided)
		if err != nil {
			return nil, err
		}
		for n, w := range window {
			x[i*step+n] += w * segment[n]
			weights[i*step+n] += w * w
		}
	}
	lost := lostWeight(window, step)
	for n, weight := range weights {
		if weight <= lost {
			x[n] = 0
			continue
		}
		x[n] /= weight
	}
	return
}

// Spectrogram returns the power spectrum of each segment of x, sampled at fs Hz:
// x cut into segments of len(window) samples, half a window apart unless Overlap says,
// each multiplied by window and transformed.
// Power is a density by default, and ScalingSpectrum gives power instead.
//
//	w, err := window.Hann(256, window.Periodic())
//	tf, err := dsp.Spectrogram(x, fs, w)
//
// Options:
//   - Overlap sets how many samples neighbouring segments share, half the window by default
//   - NFFT zero-pads each segment to a longer transform, for more finely spaced frequencies, the window's length by default
//   - TwoSided keeps the negative frequencies too
//   - SegmentDetrend removes each segment's mean or trend first, with no detrending by default
//   - ScalingDensity (default) gives power per Hz, and ScalingSpectrum gives power
//
// Units:
//   - fs is in Hz
//   - window is dimensionless
//   - Frequencies are in Hz, Times in seconds,
//     and Values in x's unit² per Hz, or x's unit² with ScalingSpectrum
//
// Returns:
//   - ErrInvalidLength for:
//     an empty window, or
//     an NFFT shorter than the window.
//   - ErrSignalTooShort for a window longer than x.
//   - ErrInvalidParameter for:
//     an fs that isn't positive and finite,
//     a NaN or infinite window tap, or
//     an Overlap that's negative or at least the window's length.
//   - ErrInvalidOption for an option not in Overlap, NFFT, TwoSided, SegmentDetrend, ScalingDensity or ScalingSpectrum.
//
// Equivalent to:
//   - scipy.signal.spectrogram(x, fs, window, detrend=False, mode='psd'), transposed
//   - MATLAB [~, F, T, P] = spectrogram(x, window, noverlap, nfft, fs), with P transposed, and 'power' for ScalingSpectrum
func Spectrogram(x []float64, fs float64, window []float64, opts ...SpectralOption) (tf TimeFrequency[float64], err error) {
	cfg, err := newSpectralConfig("Spectrogram", x, fs, window, opts, optionOverlap, optionNFFT, optionTwoSided, optionSegmentDetrend, optionScaling)
	if err != nil {
		return
	}
	power, times, err := segmentPowers(x, fs, window, cfg)
	if err != nil {
		return
	}
	frequencies, err := binFrequencies(cfg, fs)
	if err != nil {
		return
	}
	tf = TimeFrequency[float64]{Frequencies: frequencies, Times: times, Values: power}
	return
}

// Welch returns x's power spectrum, sampled at fs Hz, by Welch's method:
// the average of its segments' power spectra, which is much less noisy than one periodogram,
// at the cost of the coarser frequency spacing of a segment's length.
// Segments are len(window) samples, half a window apart unless Overlap says.
// Power is a density by default, and ScalingSpectrum gives power instead.
//
//	w, err := window.Hann(1024, window.Periodic())
//	psd, err := dsp.Welch(x, fs, w)
//
// Options:
//   - Overlap sets how many samples neighbouring segments share, half the window by default
//   - NFFT zero-pads each segment to a longer transform, for more finely spaced frequencies, the window's length by default
//   - TwoSided keeps the negative frequencies too
//   - SegmentDetrend removes each segment's mean or trend first, with no detrending by default
//   - ScalingDensity (default) gives power per Hz, and ScalingSpectrum gives power
//   - AverageMean (default) or AverageMedian says how segments are combined
//
// Units:
//   - fs is in Hz
//   - window is dimensionless
//   - Frequencies are in Hz, and Power in x's unit² per Hz, or x's unit² with ScalingSpectrum
//
// Returns:
//   - ErrInvalidLength for:
//     an empty window, or
//     an NFFT shorter than the window.
//   - ErrSignalTooShort for a window longer than x.
//   - ErrInvalidParameter for:
//     an fs that isn't positive and finite,
//     a NaN or infinite window tap, or
//     an Overlap that's negative or at least the window's length.
//   - ErrInvalidOption for an option not in Overlap, NFFT, TwoSided, SegmentDetrend, ScalingDensity, ScalingSpectrum, AverageMean or AverageMedian.
//
// Equivalent to:
//   - scipy.signal.welch(x, fs, window, detrend=False)
//   - MATLAB [pxx, f] = pwelch(x, window, noverlap, nfft, fs), with AverageMean, and 'power' for ScalingSpectrum
func Welch(x []float64, fs float64, window []float64, opts ...SpectralOption) (spectrum Spectrum, err error) {
	cfg, err := newSpectralConfig("Welch", x, fs, window, opts, optionOverlap, optionNFFT, optionTwoSided, optionSegmentDetrend, optionScaling, optionAverage)
	if err != nil {
		return
	}
	power, _, err := segmentPowers(x, fs, window, cfg)
	if err != nil {
		return
	}
	frequencies, err := binFrequencies(cfg, fs)
	if err != nil {
		return
	}
	spectrum = Spectrum{Frequencies: frequencies, Power: averaged(power, cfg.average)}
	return
}

// Periodogram returns x's power spectrum, sampled at fs Hz, from one transform of the whole signal,
// multiplied by window, which must be as long as x.
// window.Boxcar(len(x)) gives the plain periodogram.
// Power is a density by default, and ScalingSpectrum gives power instead.
//
//	w, err := window.Hann(len(x), window.Periodic())
//	psd, err := dsp.Periodogram(x, fs, w)
//
// Options:
//   - NFFT zero-pads the signal to a longer transform, for more finely spaced frequencies, the window's length by default
//   - TwoSided keeps the negative frequencies too
//   - SegmentDetrend removes the signal's mean or trend first, with no detrending by default
//   - ScalingDensity (default) gives power per Hz, and ScalingSpectrum gives power
//
// Units:
//   - fs is in Hz
//   - window is dimensionless
//   - Frequencies are in Hz, and Power in x's unit² per Hz, or x's unit² with ScalingSpectrum
//
// Returns:
//   - ErrInvalidLength for:
//     an empty window,
//     a window that isn't x's length, or
//     an NFFT shorter than the window.
//   - ErrInvalidParameter for:
//     an fs that isn't positive and finite, or
//     a NaN or infinite window tap.
//   - ErrInvalidOption for an option not in NFFT, TwoSided, SegmentDetrend, ScalingDensity or ScalingSpectrum.
//
// Equivalent to:
//   - scipy.signal.periodogram(x, fs, window, detrend=False)
//   - MATLAB [pxx, f] = periodogram(x, window, nfft, fs), and 'power' for ScalingSpectrum
func Periodogram(x []float64, fs float64, window []float64, opts ...SpectralOption) (spectrum Spectrum, err error) {
	if len(window) != len(x) {
		return spectrum, fmt.Errorf("%w: window of length %d for x of length %d, must be the same", ErrInvalidLength, len(window), len(x))
	}
	cfg, err := newSpectralConfig("Periodogram", x, fs, window, opts, optionNFFT, optionTwoSided, optionSegmentDetrend, optionScaling)
	if err != nil {
		return
	}
	power, _, err := segmentPowers(x, fs, window, cfg) // one segment, the whole signal
	if err != nil {
		return
	}
	frequencies, err := binFrequencies(cfg, fs)
	if err != nil {
		return
	}
	spectrum = Spectrum{Frequencies: frequencies, Power: power[0]}
	return
}

// CSD returns the cross power spectral density of x and y, both sampled at fs Hz:
// how much power they share at each frequency, and the phase between them.
// It's the average of conj(X)·Y over segments of len(window) samples, where X and Y are the segments' transforms.
// Segments are half a window apart unless Overlap says.
// Power is a density by default, and ScalingSpectrum gives power instead.
//
//	w, err := window.Hann(1024, window.Periodic())
//	frequencies, pxy, err := dsp.CSD(x, y, fs, w)
//	phase := cmplx.Phase(pxy[k]) // in radians, negative where y lags x
//
// Options:
//   - Overlap sets how many samples neighbouring segments share, half the window by default
//   - NFFT zero-pads each segment to a longer transform, for more finely spaced frequencies, the window's length by default
//   - TwoSided keeps the negative frequencies too
//   - SegmentDetrend removes each segment's mean or trend first, with no detrending by default
//   - ScalingDensity (default) gives power per Hz, and ScalingSpectrum gives power
//   - AverageMean (default) or AverageMedian says how segments are combined,
//     where the median is of the real parts and of the imaginary parts, each on its own
//
// Units:
//   - fs is in Hz
//   - window is dimensionless
//   - frequencies are in Hz, and pxy is x's unit times y's unit, per Hz unless ScalingSpectrum is given
//
// Returns:
//   - ErrInvalidLength for:
//     a y that isn't x's length,
//     an empty window, or
//     an NFFT shorter than the window.
//   - ErrSignalTooShort for a window longer than x.
//   - ErrInvalidParameter for:
//     an fs that isn't positive and finite,
//     a NaN or infinite window tap, or
//     an Overlap that's negative or at least the window's length.
//   - ErrInvalidOption for an option not in Overlap, NFFT, TwoSided, SegmentDetrend, ScalingDensity, ScalingSpectrum, AverageMean or AverageMedian.
//
// Equivalent to:
//   - scipy.signal.csd(x, y, fs, window, detrend=False)
//   - MATLAB [pxy, f] = cpsd(y, x, window, noverlap, nfft, fs), with x and y swapped, as it averages X·conj(Y)
func CSD(x, y []float64, fs float64, window []float64, opts ...SpectralOption) (frequencies []float64, pxy []complex128, err error) {
	cfg, err := newSpectralConfig("CSD", x, fs, window, opts, optionOverlap, optionNFFT, optionTwoSided, optionSegmentDetrend, optionScaling, optionAverage)
	if err != nil {
		return nil, nil, err
	}
	if len(y) != len(x) {
		return nil, nil, fmt.Errorf("%w: y of length %d for x of length %d, must be the same", ErrInvalidLength, len(y), len(x))
	}
	if frequencies, err = binFrequencies(cfg, fs); err != nil {
		return nil, nil, err
	}
	xValues, yValues, err := segmentPairs(x, y, fs, window, cfg)
	if err != nil {
		return nil, nil, err
	}
	reParts, imParts := crossPowers(xValues, yValues, powerWeights(fs, window, cfg))
	re, im := averaged(reParts, cfg.average), averaged(imParts, cfg.average)
	pxy = make([]complex128, len(re))
	for k := range pxy {
		pxy[k] = complex(re[k], im[k])
	}
	return
}

// Coherence returns the magnitude-squared coherence of x and y, both sampled at fs Hz:
// how much of y's power at each frequency is explained by x through a linear system,
// from 0 for unrelated signals to 1 for y being x filtered.
// It's |Pxy|²/(Pxx·Pyy), from their cross power spectrum and each one's own,
// averaged over segments of len(window) samples, half a window apart unless set by Overlap.
//
//	w, err := window.Hann(1024, window.Periodic())
//	frequencies, cxy, err := dsp.Coherence(x, y, fs, w)
//
// It needs a lot of segments to be meaningful.
// One segment always gives 1, and unrelated signals give about 1/n on average over n separate segments,
// so use a window much shorter than the signals.
// It's NaN at a frequency where x or y has no power at all.
//
// Options:
//   - Overlap sets how many samples neighbouring segments share, half the window by default
//   - NFFT zero-pads each segment to a longer transform, for more finely spaced frequencies, the window's length by default
//   - SegmentDetrend removes each segment's mean or trend first, with no detrending by default
//
// Units:
//   - fs is in Hz
//   - window is dimensionless
//   - frequencies are in Hz
//   - cxy is dimensionless
//
// Returns:
//   - ErrInvalidLength for:
//     a y that isn't x's length,
//     an empty window, or
//     an NFFT shorter than the window.
//   - ErrSignalTooShort for a window longer than x.
//   - ErrInvalidParameter for:
//     an fs that isn't positive and finite,
//     a NaN or infinite window tap, or
//     an Overlap that's negative or at least the window's length.
//   - ErrInvalidOption for an option not in Overlap, NFFT or SegmentDetrend.
//
// Equivalent to:
//   - scipy.signal.coherence(x, y, fs, window, detrend=False)
//   - MATLAB [cxy, f] = mscohere(x, y, window, noverlap, nfft, fs)
func Coherence(x, y []float64, fs float64, window []float64, opts ...SpectralOption) (frequencies, cxy []float64, err error) {
	cfg, err := newSpectralConfig("Coherence", x, fs, window, opts, optionOverlap, optionNFFT, optionSegmentDetrend)
	if err != nil {
		return nil, nil, err
	}
	if len(x) != len(y) {
		return nil, nil, fmt.Errorf("%w: y of length %d for x of length %d, must be the same", ErrInvalidLength, len(y), len(x))
	}
	if frequencies, err = binFrequencies(cfg, fs); err != nil {
		return nil, nil, err
	}
	xValues, yValues, err := segmentPairs(x, y, fs, window, cfg)
	if err != nil {
		return nil, nil, err
	}
	weights := powerWeights(fs, window, cfg)
	reParts, imParts := crossPowers(xValues, yValues, weights)
	re, im := averaged(reParts, averageMean), averaged(imParts, averageMean)
	pxx, pyy := averaged(powers(xValues, weights), averageMean), averaged(powers(yValues, weights), averageMean)
	cxy = make([]float64, len(re))
	for k := range cxy {
		// divided before multiplying, as pxx·pyy can underflow
		c := (re[k]/pxx[k])*(re[k]/pyy[k]) + (im[k]/pxx[k])*(im[k]/pyy[k])
		cxy[k] = min(c, 1) // rounding can take it just past
	}
	return
}

// TimeFrequency is a signal's spectrum over time, one spectrum per segment.
type TimeFrequency[T complex128 | float64] struct {
	Frequencies []float64 // in Hz, one for each value in a segment's spectrum
	Times       []float64 // in seconds, the centre of each segment
	Values      [][]T     // Values[segment][frequency], in the unit its function says
}

// SpectralOption configures STFT, ISTFT, Spectrogram, Welch, Periodogram, CSD, Coherence and LombScargle.
// A function given an option that doesn't apply to it returns ErrInvalidOption.
type SpectralOption func(*spectralConfig)

// Spectrum is a power spectrum, one value per frequency.
type Spectrum struct {
	Frequencies []float64 // in Hz
	Power       []float64 // in the signal's unit² per Hz, or its unit² with ScalingSpectrum, or a share with ScalingNormalized
}

// Overlap sets how many samples neighbouring segments share, which is half the window by default.
// It applies to STFT, ISTFT, Spectrogram, Welch, CSD and Coherence.
//
// Units: n is a number of samples
//
// Equivalent to:
//   - SciPy's noverlap=n
//   - MATLAB's noverlap
func Overlap(n int) SpectralOption {
	return func(c *spectralConfig) { c.overlap, c.given[optionOverlap] = n, true }
}

// NFFT zero-pads each segment to n samples before transforming it, for more finely spaced frequencies.
// It's the window's length by default.
//
// Units: n is a number of samples
//
// Equivalent to:
//   - SciPy's nfft=n
//   - MATLAB's nfft
func NFFT(n int) SpectralOption {
	return func(c *spectralConfig) { c.nfft, c.given[optionNFFT] = n, true }
}

// AtFrequencies evaluates each segment's transform at the frequencies f, rather than at the FFT's bins,
// to look closely at a band without a huge NFFT.
// It applies to STFT only, and can't be combined with NFFT or TwoSided.
//
// Units: f is in Hz
//
// Equivalent to:
//   - SciPy has none
//   - MATLAB spectrogram(x, window, noverlap, f, fs)
func AtFrequencies(f []float64) SpectralOption {
	f = append([]float64(nil), f...)
	return func(c *spectralConfig) { c.frequencies, c.given[optionAtFrequencies] = f, true }
}

// TwoSided keeps the negative frequencies too, in fft.Freq's order.
// Spectra are one-sided by default, as a real signal's negative frequencies mirror its positive ones.
//
// Equivalent to:
//   - SciPy's return_onesided=False
//   - MATLAB's 'twosided', which orders the bins from 0 to fs rather than as fft.Freq does
func TwoSided() SpectralOption {
	return func(c *spectralConfig) { c.twoSided, c.given[optionTwoSided] = true, true }
}

// SegmentDetrend detrends each segment before it's windowed, same as Detrend.
// There's no detrending by default, and to remove the whole signal's mean or trend, call Detrend first.
//
// Equivalent to:
//   - SciPy's detrend='linear' or 'constant', whose default is 'constant' for welch, periodogram and spectrogram
//   - MATLAB has none
func SegmentDetrend(mode DetrendMode) SpectralOption {
	return func(c *spectralConfig) { c.detrend, c.given[optionSegmentDetrend] = mode, true }
}

// ScalingDensity gives power spectral density, in x's unit² per Hz,
// comparable across sample rates and windows.
// It's the default, and doesn't apply to STFT or Coherence.
//
// Equivalent to:
//   - SciPy's scaling='density', its default
//   - MATLAB's 'psd', its default
func ScalingDensity() SpectralOption {
	return func(c *spectralConfig) { c.scaling, c.given[optionScaling] = scalingDensity, true }
}

// ScalingSpectrum gives power spectrum, in x's unit², so a sine's peak reads its power.
// It doesn't apply to STFT or Coherence.
//
// Equivalent to:
//   - SciPy's scaling='spectrum'
//   - MATLAB's 'power'
func ScalingSpectrum() SpectralOption {
	return func(c *spectralConfig) { c.scaling, c.given[optionScaling] = scalingSpectrum, true }
}

// ScalingNormalized gives each frequency's share of the signal's variance, from 0 to 1.
// A share near 1 is a sine that explains nearly all of the signal, whatever its size.
// It applies to LombScargle only, and gives NaN for a signal that doesn't vary.
//
// Equivalent to:
//   - scipy.signal.lombscargle's normalize=True
//   - MATLAB plomb's 'normalized', multiplied by 2/(n-1) for n samples
func ScalingNormalized() SpectralOption {
	return func(c *spectralConfig) { c.scaling, c.given[optionScalingNormalized] = scalingNormalized, true }
}

// FittedMean fits the signal's mean along with each frequency's sine, rather than subtracting it first.
// It gives the right peaks where the samples miss part of a cycle, as their mean isn't the signal's.
// It applies to LombScargle only.
//
// Equivalent to:
//   - scipy.signal.lombscargle's floating_mean=True
//   - MATLAB has none
func FittedMean() SpectralOption {
	return func(c *spectralConfig) { c.fittedMean, c.given[optionFittedMean] = true, true }
}

// AverageMean combines segments' spectra by their mean.
// It's the default, and applies to Welch and CSD only.
//
// Equivalent to:
//   - SciPy's average='mean', its default
//   - MATLAB pwelch and cpsd, which have no other
func AverageMean() SpectralOption {
	return func(c *spectralConfig) { c.average, c.given[optionAverage] = averageMean, true }
}

// AverageMedian combines segments' spectra by their median, corrected for its bias,
// which is robust to a few segments with transients in them.
// Any NaN segment, or one holding an infinite sample, makes the median NaN.
// It applies to Welch and CSD only.
//
// Equivalent to:
//   - SciPy's average='median'
//   - MATLAB has none
func AverageMedian() SpectralOption {
	return func(c *spectralConfig) { c.average, c.given[optionAverage] = averageMedian, true }
}

// spectralConfig is a spectral function's settings, built from SpectralOptions.
type spectralConfig struct {
	overlap     int
	nfft        int
	frequencies []float64
	twoSided    bool
	detrend     DetrendMode
	given       [spectralOptionCount]bool // which options were passed
	scaling     spectralScaling
	average     spectralAverage
	fittedMean  bool
}

// spectralScaling is the unit power is given in.
type spectralScaling int

const (
	scalingDensity spectralScaling = iota
	scalingSpectrum
	scalingNormalized
)

// spectralAverage is how segments' spectra are combined.
type spectralAverage int

const (
	averageMean spectralAverage = iota
	averageMedian
)

// spectralOptionKind identifies a SpectralOption, to check which apply to a function.
type spectralOptionKind int

const (
	optionOverlap spectralOptionKind = iota
	optionNFFT
	optionAtFrequencies
	optionTwoSided
	optionSegmentDetrend
	optionScaling
	optionAverage
	optionScalingNormalized
	optionFittedMean
	spectralOptionCount // the number of options, keep last
)

// spectralOptionNames names each option, for error messages.
var spectralOptionNames = [spectralOptionCount]string{
	optionOverlap:           "Overlap",
	optionNFFT:              "NFFT",
	optionAtFrequencies:     "AtFrequencies",
	optionTwoSided:          "TwoSided",
	optionSegmentDetrend:    "SegmentDetrend",
	optionScaling:           "ScalingDensity or ScalingSpectrum",
	optionAverage:           "AverageMean or AverageMedian",
	optionScalingNormalized: "ScalingNormalized",
	optionFittedMean:        "FittedMean",
}

// apply sets c from opts, and returns an error if any aren't in accepted, the options that apply to function.
func (c *spectralConfig) apply(function string, opts []SpectralOption, accepted ...spectralOptionKind) (err error) {
	for _, opt := range opts {
		opt(c)
	}
	var rejected []string
	for o := range spectralOptionCount {
		if c.given[o] && !slices.Contains(accepted, o) {
			rejected = append(rejected, spectralOptionNames[o])
		}
	}
	if len(rejected) > 0 {
		return fmt.Errorf("%w: %s doesn't apply to %s", ErrInvalidOption, strings.Join(rejected, ", "), function)
	}
	return
}

// newSpectralConfig builds a spectral function's settings from opts,
// with the defaults filled in, and checks them and its inputs.
// accepted are the options that apply to function.
func newSpectralConfig(function string, x []float64, fs float64, window []float64, opts []SpectralOption, accepted ...spectralOptionKind) (cfg spectralConfig, err error) {
	cfg = spectralConfig{overlap: len(window) / 2, nfft: len(window)}
	if err = cfg.apply(function, opts, accepted...); err != nil {
		return
	}
	switch {
	case !(fs > 0) || math.IsInf(fs, 1):
		err = fmt.Errorf("%w: fs %g, must be positive and finite", ErrInvalidParameter, fs)
	case len(window) == 0:
		err = fmt.Errorf("%w: an empty window", ErrInvalidLength)
	case !allFinite(window):
		err = fmt.Errorf("%w: the window has a NaN or infinite tap", ErrInvalidParameter)
	case len(window) > len(x):
		err = fmt.Errorf("%w: window of length %d for x of length %d", ErrSignalTooShort, len(window), len(x))
	case cfg.overlap < 0 || cfg.overlap >= len(window):
		err = fmt.Errorf("%w: Overlap %d, must be from 0 to %d", ErrInvalidParameter, cfg.overlap, len(window)-1)
	case cfg.nfft < len(window):
		err = fmt.Errorf("%w: NFFT %d, shorter than the window's %d", ErrInvalidLength, cfg.nfft, len(window))
	case cfg.given[optionAtFrequencies] && (cfg.given[optionNFFT] || cfg.given[optionTwoSided]):
		err = fmt.Errorf("%w: AtFrequencies can't be combined with NFFT or TwoSided", ErrInvalidOption)
	case cfg.given[optionAtFrequencies] && len(cfg.frequencies) == 0:
		err = fmt.Errorf("%w: AtFrequencies with no frequencies", ErrInvalidLength)
	}
	return
}

// segments cuts x into every whole segment of len(window) samples,
// cfg.overlap apart, detrends each if cfg says to, and applies the window.
// A partial last segment is dropped.
// times is each segment's centre, in seconds.
func segments(x []float64, fs float64, window []float64, cfg spectralConfig) (windowed [][]float64, times []float64) {
	length := len(window)
	for start := 0; start+length <= len(x); start += length - cfg.overlap {
		segment := x[start : start+length]
		if cfg.given[optionSegmentDetrend] {
			segment = Detrend(segment, cfg.detrend)
		}
		w := make([]float64, length)
		for i, v := range segment {
			w[i] = v * window[i]
		}
		windowed = append(windowed, w)
		times = append(times, (float64(start)+float64(length)/2)/fs)
	}
	return
}

// transformAt is each windowed segment's transform at frequencies, in Hz,
// Σ segment[n]·e^(-2πi·f·n/fs), each part summed with compensation.
func transformAt(windowed [][]float64, frequencies []float64, fs float64) (values [][]complex128) {
	length := len(windowed[0])
	cos := make([][]float64, len(frequencies))
	sin := make([][]float64, len(frequencies))
	for k, f := range frequencies { // the same for every segment
		cos[k], sin[k] = twiddles(f, fs, length)
	}
	values = make([][]complex128, len(windowed))
	for i, segment := range windowed {
		values[i] = make([]complex128, len(frequencies))
		for k := range frequencies {
			var re, im floats.Sum
			for n, v := range segment {
				re.Add(v * cos[k][n])
				im.Add(-v * sin[k][n])
			}
			values[i][k] = complex(re.Total(), im.Total())
		}
	}
	return
}

// twiddles is the cosine and sine of 2π·f·n/fs, for n from 0 to length-1.
// Each angle is reduced to a fraction of a turn before it's rounded:
// f·n is split into its rounded product and that product's rounding error, found exactly with FMA,
// and the product is reduced modulo fs, which only subtracts multiples of fs and so rounds nothing.
// Rounding 2π·f·n/fs directly, an angle of up to hundreds of radians, would cost about 1e-13.
func twiddles(f, fs float64, length int) (cos, sin []float64) {
	cos = make([]float64, length)
	sin = make([]float64, length)
	for n := range length {
		product := f * float64(n)
		lost := math.FMA(f, float64(n), -product) // exactly f·n - product
		turns := (math.Mod(product, fs) + lost) / fs
		sin[n], cos[n] = math.Sincos(2 * math.Pi * turns)
	}
	return
}

// binFrequencies is the frequency of each FFT bin, in Hz.
// fs is already checked, so it fails only for an fs so small that 1/fs overflows.
func binFrequencies(cfg spectralConfig, fs float64) (frequencies []float64, err error) {
	if cfg.twoSided {
		frequencies, err = fft.Freq(cfg.nfft, 1/fs)
		return
	}
	frequencies, err = fft.RealFreq(cfg.nfft, 1/fs)
	return
}

// transformBins is each windowed segment's FFT, zero-padded to nfft:
// the non-negative frequencies, or every frequency if twoSided.
func transformBins(windowed [][]float64, nfft int, twoSided bool) (values [][]complex128, err error) {
	values = make([][]complex128, len(windowed))
	for i, segment := range windowed {
		if twoSided {
			values[i], err = fft.Forward(complexified(segment), fft.N(nfft))
		} else {
			values[i], err = fft.ForwardReal(segment, fft.N(nfft))
		}
		if err != nil {
			return nil, err
		}
	}
	return
}

// binsOf is the FFT length whose bins at fs are frequencies, and whether they're two-sided.
func binsOf(frequencies []float64, fs float64) (nfft int, twoSided bool, err error) {
	bins := len(frequencies)
	for _, c := range []spectralConfig{{nfft: 2*bins - 2}, {nfft: 2*bins - 1}, {nfft: bins, twoSided: true}} {
		if c.nfft < 1 {
			continue
		}
		want, err := binFrequencies(c, fs)
		if err != nil {
			return 0, false, err
		}
		tolerance := 1e-3 * fs / float64(c.nfft) // a thousandth of a bin
		if slices.EqualFunc(frequencies, want, func(f, w float64) bool {
			return math.Abs(f-w) <= tolerance
		}) {
			return c.nfft, c.twoSided, nil
		}
	}
	return 0, false, fmt.Errorf("%w: the %d frequencies aren't an FFT's at fs %g", ErrInvalidParameter, bins, fs)
}

// checkInvertible returns an error if tf can't be turned back into a signal,
// for segments step samples apart, each transformed at length nfft.
func checkInvertible(tf TimeFrequency[complex128], fs float64, window []float64, step, nfft int) (err error) {
	if nfft < len(window) {
		return fmt.Errorf("%w: transforms of length %d, shorter than the window's %d", ErrInvalidLength, nfft, len(window))
	}
	if len(tf.Values) == 0 {
		return fmt.Errorf("%w: no segments", ErrSignalTooShort)
	}
	for i, spectrum := range tf.Values {
		if len(spectrum) != len(tf.Frequencies) {
			return fmt.Errorf("%w: segment %d has %d values for %d frequencies", ErrInvalidLength, i, len(spectrum), len(tf.Frequencies))
		}
	}
	if len(tf.Times) > 1 {
		if apart := (tf.Times[1] - tf.Times[0]) * fs; !(math.Abs(apart-float64(step)) < 0.5) {
			return fmt.Errorf("%w: segments %g samples apart, but the window and overlap give %d", ErrInvalidParameter, apart, step)
		}
	}
	if slices.Min(steadyWeights(window, step)) <= lostWeight(window, step) {
		return fmt.Errorf("%w: segments %d samples apart leave gaps where the window is about 0", ErrNotInvertible, step)
	}
	return
}

// steadyWeights is the sum of the squared windows at each of the step samples between two segments' starts,
// away from the signal's ends.
func steadyWeights(window []float64, step int) (weights []float64) {
	weights = make([]float64, step)
	for n, w := range window {
		weights[n%step] += w * w
	}
	return
}

// lostWeight is the sum of squared windows at or below which a sample can't be recovered.
// It's 2^-52 of the largest, where rounding is magnified about 7e7 times, to 1e-8 of the signal.
func lostWeight(window []float64, step int) (weight float64) {
	return 0x1p-52 * slices.Max(steadyWeights(window, step))
}

// inverseBins is the real segment whose FFT, of length nfft, is spectrum:
// the non-negative frequencies, or every frequency if twoSided.
func inverseBins(spectrum []complex128, nfft int, twoSided bool) (segment []float64, err error) {
	if !twoSided {
		return fft.InverseReal(spectrum, nfft)
	}
	values, err := fft.Inverse(spectrum)
	if err != nil {
		return nil, err
	}
	segment = make([]float64, len(values))
	for i, v := range values {
		segment[i] = real(v)
	}
	return
}

// complexified is x as complex values.
func complexified(x []float64) (z []complex128) {
	z = make([]complex128, len(x))
	for i, v := range x {
		z[i] = complex(v, 0)
	}
	return
}

// segmentPowers is each segment's power spectrum, scaled as cfg says.
func segmentPowers(x []float64, fs float64, window []float64, cfg spectralConfig) (power [][]float64, times []float64, err error) {
	windowed, times := segments(x, fs, window, cfg)
	values, err := transformBins(windowed, cfg.nfft, cfg.twoSided)
	if err != nil {
		return nil, nil, err
	}
	return powers(values, powerWeights(fs, window, cfg)), times, nil
}

// segmentPairs is each segment's transform, for x and for y.
func segmentPairs(x, y []float64, fs float64, window []float64, cfg spectralConfig) (xValues, yValues [][]complex128, err error) {
	xWindowed, _ := segments(x, fs, window, cfg)
	if xValues, err = transformBins(xWindowed, cfg.nfft, cfg.twoSided); err != nil {
		return nil, nil, err
	}
	yWindowed, _ := segments(y, fs, window, cfg)
	if yValues, err = transformBins(yWindowed, cfg.nfft, cfg.twoSided); err != nil {
		return nil, nil, err
	}
	return
}

// powerWeights is what each frequency's squared transform is multiplied by to give power, scaled according to cfg.
// One-sided, each frequency counts twice, for the negative frequency it mirrors,
// except DC, and Nyquist when nfft is even, which have no mirror.
func powerWeights(fs float64, window []float64, cfg spectralConfig) (weights []float64) {
	var sum, squares floats.Sum
	for _, w := range window {
		sum.Add(w)
		squares.Add(w * w)
	}
	scale := 1 / (fs * squares.Total())
	if cfg.scaling == scalingSpectrum {
		scale = 1 / (sum.Total() * sum.Total())
	}
	bins := cfg.nfft
	if !cfg.twoSided {
		bins = cfg.nfft/2 + 1
	}
	weights = make([]float64, bins)
	for k := range weights {
		weights[k] = scale
		if !cfg.twoSided && k > 0 && 2*k != cfg.nfft {
			weights[k] *= 2
		}
	}
	return
}

// powers is |v|² for each segment's transform v, multiplied by weights.
// float64() keeps arm64 from choosing which square to fuse into the sum, so the last bits stay the same between builds.
func powers(values [][]complex128, weights []float64) (power [][]float64) {
	power = make([][]float64, len(values))
	for i, spectrum := range values {
		power[i] = make([]float64, len(spectrum))
		for k, v := range spectrum {
			power[i][k] = (real(v)*real(v) + float64(imag(v)*imag(v))) * weights[k]
		}
	}
	return
}

// crossPowers is the real and imaginary parts of conj(x)·y for each segment's transforms x and y, multiplied by weights.
// float64() keeps arm64 from fusing a product into the sum, so swapping x and y gives the exact conjugate,
// and x with itself exactly its powers.
func crossPowers(xValues, yValues [][]complex128, weights []float64) (re, im [][]float64) {
	re, im = make([][]float64, len(xValues)), make([][]float64, len(xValues))
	for i := range xValues {
		re[i], im[i] = make([]float64, len(weights)), make([]float64, len(weights))
		for k, weight := range weights {
			x, y := xValues[i][k], yValues[i][k]
			re[i][k] = (real(x)*real(y) + float64(imag(x)*imag(y))) * weight
			im[i][k] = (float64(real(x)*imag(y)) - float64(imag(x)*real(y))) * weight
		}
	}
	return
}

// averaged is the mean or median of each frequency's power across segments.
// The median is divided by its bias for exponentially distributed powers.
func averaged(power [][]float64, average spectralAverage) (combined []float64) {
	combined = make([]float64, len(power[0]))
	column := make([]float64, len(power))
	for k := range combined {
		for i := range power {
			column[i] = power[i][k]
		}
		if average == averageMedian {
			combined[k] = median(column) / medianBias(len(column))
			continue
		}
		var sum floats.Sum
		for _, p := range column {
			sum.Add(p)
		}
		combined[k] = sum.Total() / float64(len(column))
	}
	return
}

// median is the middle value of x, or the mean of the middle two, and NaN if x holds a NaN.
// It sorts x.
func median(x []float64) (m float64) {
	if slices.ContainsFunc(x, math.IsNaN) {
		return math.NaN()
	}
	slices.Sort(x)
	n := len(x)
	if n%2 == 1 {
		return x[n/2]
	}
	return (x[n/2-1] + x[n/2]) / 2
}

// medianBias is how far below their mean the median of n exponentially distributed values falls:
// 1 - 1/2 + 1/3 - ... to the 1/n term for odd n, same as scipy.signal.welch's correction.
func medianBias(n int) (bias float64) {
	bias = 1
	for k := 1; k <= (n-1)/2; k++ {
		bias += 1/float64(2*k+1) - 1/float64(2*k)
	}
	return
}
