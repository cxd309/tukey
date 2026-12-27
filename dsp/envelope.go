package dsp

import (
	"fmt"
	"math"
	"math/cmplx"
	"slices"

	"github.com/cxd309/tukey/fft"
)

// Hilbert returns the analytic signal of x, x + i·H(x),
// where H(x), the Hilbert transform, is x with every frequency's phase shifted by -90°.
// Its magnitude is x's envelope, and its angle x's instantaneous phase.
// It works in the frequency domain, doubling the positive frequencies and zeroing the negative ones,
// so it treats x as one period of a periodic signal.
// An empty x gives an empty result, and nothing else can fail, so there's no error.
//
//	analytic := dsp.Hilbert(x)
//	phase := cmplx.Phase(analytic[k])
//
// Units: same as x
//
// Equivalent to:
//   - scipy.signal.hilbert(x)
//   - MATLAB hilbert(x)
func Hilbert(x []float64) (analytic []complex128) {
	n := len(x)
	if n == 0 {
		return []complex128{}
	}
	half, err := fft.ForwardReal(x) // bins 0 to n/2
	if err != nil {
		panic(err) // x has at least 1 sample and there are no options, so ForwardReal can't fail
	}
	spectrum := make([]complex128, n) // the negative frequencies stay 0
	spectrum[0] = half[0]
	for k := 1; k < (n+1)/2; k++ {
		spectrum[k] = 2 * half[k]
	}
	if n%2 == 0 {
		spectrum[n/2] = half[n/2]
	} // Nyquist is its own negative frequency, so it's kept, not doubled
	analytic, err = fft.Inverse(spectrum)
	if err != nil {
		panic(err) // spectrum has n ≥ 1 values and there are no options, so Inverse can't fail
	}
	return
}

// Envelope returns the upper and lower envelopes of x, measured by method.
// EnvelopeAnalytic and EnvelopeRMS give the mean of x plus and minus the size of x about it,
// and EnvelopePeak gives one curve through the peaks and another through the troughs.
// An empty x gives empty envelopes.
//
//	upper, lower, err := dsp.Envelope(x, dsp.EnvelopeAnalytic())
//
// Options: method is EnvelopeAnalytic, EnvelopeRMS or EnvelopePeak
//
// Units: same as x
//
// Returns:
//   - ErrInvalidParameter for:
//     an EnvelopeRMS window below 1,
//     an EnvelopePeak distance below 1, or,
//     a NaN or infinite sample with EnvelopePeak.
//
// Equivalent to:
//   - scipy.signal.envelope, which drops the Nyquist bin from the analytic envelope, and has no RMS or peak method
//   - MATLAB [upper, lower] = envelope(x), envelope(x, n, 'rms') or envelope(x, n-1, 'peak')
func Envelope(x []float64, method EnvelopeMethod) (upper, lower []float64, err error) {
	if method.measure == measurePeak {
		return peakEnvelopes(x, method.n)
	}
	if method.measure == measureRMS && method.n < 1 {
		return nil, nil, fmt.Errorf("%w: EnvelopeRMS window %d, must be at least 1", ErrInvalidParameter, method.n)
	}
	if len(x) == 0 {
		return []float64{}, []float64{}, nil
	}
	m := mean(x)
	centred := make([]float64, len(x))
	for i, v := range x {
		centred[i] = v - m
	}
	var env []float64
	if method.measure == measureRMS {
		env = movingRMS(centred, method.n)
	} else {
		env = analyticEnvelope(centred)
	}
	upper = make([]float64, len(x))
	lower = make([]float64, len(x))
	for i, e := range env {
		upper[i], lower[i] = m+e, m-e
	}
	return
}

// EnvelopeMethod is how Envelope measures a signal's envelope:
// EnvelopeAnalytic, the zero EnvelopeMethod, EnvelopeRMS or EnvelopePeak.
type EnvelopeMethod struct {
	measure envelopeMeasure
	n       int // samples in the RMS window, or between peaks
}

// EnvelopeAnalytic is the magnitude of the analytic signal, from Hilbert.
// It follows each oscillation's peaks closely, so suits a signal with one main frequency.
//
// Equivalent to:
//   - scipy.signal.envelope, except at Nyquist
//   - MATLAB envelope(x)
func EnvelopeAnalytic() (method EnvelopeMethod) {
	return
}

// EnvelopeRMS is the moving RMS over a window of n samples centred on each sample.
// For an even n the extra sample is after, so n = 10 covers k-4 to k+5.
// The window shrinks where it would pass either end of the signal.
//
// Units: n is a number of samples
//
// Equivalent to:
//   - SciPy has none
//   - MATLAB envelope(x, n, 'rms')
func EnvelopeRMS(n int) (method EnvelopeMethod) {
	method = EnvelopeMethod{measure: measureRMS, n: n}
	return
}

// EnvelopePeak draws a cubic spline through the peaks at least n samples apart, and another through the troughs.
// Where peaks are closer than that the higher is kept, so a larger n gives a smoother envelope.
// With fewer than two peaks, the first and last samples are used too.
//
// It suits a signal whose upper and lower sides differ, as each is found on its own.
// The signal can go slightly beyond its envelope between peaks,
// and before the first peak and after the last, the spline is a guess that can go far from the signal.
//
// Units: n is a number of samples
//
// Equivalent to:
//   - scipy has no equivalent
//   - MATLAB envelope(x, n-1, 'peak'), as MATLAB keeps peaks more than its distance apart,
//     except for an n of len(x) or more, where MATLAB ignores every peak
func EnvelopePeak(n int) (method EnvelopeMethod) {
	method = EnvelopeMethod{measure: measurePeak, n: n}
	return
}

// envelopeMeasure is what Envelope draws its envelope from
type envelopeMeasure int

const (
	measureAnalytic envelopeMeasure = iota
	measureRMS
	measurePeak
)

// analyticEnvelope is the magnitude of x's analytic signal.
func analyticEnvelope(x []float64) (env []float64) {
	analytic := Hilbert(x)
	env = make([]float64, len(x))
	for i, a := range analytic {
		env[i] = cmplx.Abs(a)
	}
	return
}

// movingRMS is the RMS of x over a window of n samples around each one,
// (n-1)/2 before and n/2 after, shrinking where it passes either end of x.
// It's the square root of the moving mean of x's squares
func movingRMS(x []float64, n int) (rms []float64) {
	squares := make([]float64, len(x))
	for i, v := range x {
		squares[i] = v * v
	}
	before, after := (n-1)/2, n/2
	window := slidingWindow[meanStat]{x: squares}
	rms = make([]float64, len(x))
	for k := range x {
		window.slide(max(0, k-before), min(len(x), k+after+1))
		rms[k] = math.Sqrt(window.value())
	}
	return
}

// peakEnvelopes is the curve through x's peaks, and the one through its troughs, at least n samples apart.
func peakEnvelopes(x []float64, n int) (upper, lower []float64, err error) {
	if n < 1 {
		return nil, nil, fmt.Errorf("%w: EnvelopePeak distance %d, must be at least 1", ErrInvalidParameter, n)
	}
	negated := make([]float64, len(x)) // whose peaks are x's troughs
	for i, v := range x {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, nil, fmt.Errorf("%w: EnvelopePeak needs finite samples, x[%d] = %g", ErrInvalidParameter, i, v)
		}
		negated[i] = -v
	}
	if upper, err = throughPeaks(x, n); err != nil {
		return nil, nil, err
	}
	if lower, err = throughPeaks(negated, n); err != nil {
		return nil, nil, err
	}
	for i, v := range lower {
		lower[i] = 0 - v // not -v, which makes a 0 into -0
	}
	return
}

// throughPeaks is the spline through x's peaks at least n samples apart, at each sample of x.
func throughPeaks(x []float64, n int) (curve []float64, err error) {
	if len(x) < 2 {
		return append([]float64{}, x...), nil
	}
	peaks, err := FindPeaks(x, MATLABPeaks(), MinPeakDistance(n))
	if err != nil {
		return nil, err
	}
	if len(peaks) < 2 {
		// an end is never a peak, so these are still in order
		last := len(x) - 1
		peaks = slices.Concat([]Peak{{Index: 0, Height: x[0]}}, peaks, []Peak{{Index: last, Height: x[last]}})
	}
	indices := make([]float64, len(peaks))
	heights := make([]float64, len(peaks))
	for i, p := range peaks {
		indices[i], heights[i] = float64(p.Index), p.Height
	}
	samples := make([]float64, len(x))
	for i := range samples {
		samples[i] = float64(i)
	}
	return Interp1(indices, heights, samples, InterpolateSpline(), ExtrapolateCurve())
}
