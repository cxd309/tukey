package dsp

import (
	"fmt"
	"math"
	"math/big"
	"math/cmplx"

	"github.com/cxd309/tukey/fft"
	"github.com/cxd309/tukey/internal/floats"
)

// CZT returns the chirp z-transform of x: its z-transform at m points,
// starting at a and each 1/w times the one before, so z = a·w^-k for k from 0 to m-1
//
//	X[k] = Σ x[n]·z^-n = Σ x[n]·(a^-n)·(w^(n·k))
//
// If w and a are on the unit circle, the points are frequencies.
// Otherwise they spiral towards the circle's centre or away from it.
//
//	// 1000 frequencies, 0.002Hz apart from 49Hz, for x sampled at fs
//	w := cmplx.Rect(1, -2*math.Pi*0.002/fs)
//	a := cmplx.Rect(1, 2*math.Pi*49/fs)
//	values, err := dsp.CZT(x, 1000, w, a)
//
// For frequencies, ZoomFFT is easier to use and more accurate,
// as w is rounded before CZT gets it, and that error is multiplied by up to len(x)·m
//
// It takes about as long as three FFTs for len(x)+m points.
// For a spiral that would lose accuracy, so all but slight ones are summed directly,
// which takes a time proportional to len(x)·m
//
// Units:
//   - w and a are dimensionless
//   - values are in x's unit
//
// Returns:
//   - ErrSignalTooShort for an empty x
//   - ErrInvalidLength for an m less than 1
//   - ErrInvalidParameter for a w or a that's 0, NaN or infinite
//
// Equivalent to:
//   - scipy.signal.czt(x, m, w, a)
//   - MATLAB czt(x, m, w, a)
func CZT(x []complex128, m int, w, a complex128) (values []complex128, err error) {
	switch {
	case len(x) == 0:
		return nil, fmt.Errorf("%w: an empty x", ErrSignalTooShort)
	case m < 1:
		return nil, fmt.Errorf("%w: m of %d, must be at least 1", ErrInvalidLength, m)
	case w == 0 || cmplx.IsNaN(w) || cmplx.IsInf(w):
		return nil, fmt.Errorf("%w: w of %g, must be finite and not 0", ErrInvalidParameter, w)
	case a == 0 || cmplx.IsNaN(a) || cmplx.IsInf(a):
		return nil, fmt.Errorf("%w: a of %g, must be finite and not 0", ErrInvalidParameter, a)
	}
	ratio, start := newPower(w), newPower(a)
	longest := float64(max(len(x), m))
	if math.Abs(ratio.logRadius)*longest*longest/2 > maxChirpGrowth {
		return directCZT(x, m, ratio, start), nil
	}
	return chirpTransform(x, m, ratio, start)
}

// ZoomFFT returns the Fourier transform of x, sampled at fs Hz, at m evenly spaced frequencies,
// from f1 up to but not including f2
//
//	X(f) = Σ x[n]·e^(-2πi·f·n/fs)
//
// It takes about as long as three FFTs of len(x)+m points, however close together the frequencies are.
//
//	// 1000 frequencies, 0.002 Hz apart
//	frequencies, values, err := dsp.ZoomFFT(x, fs, 49, 51, 1000)
//
// Closer Frequencies trace the same spectrum more finely, which places a peak more precisely.
// They don't seperate tones that are closer together than about fs/len(x), which only a longer signal does.
// Multiply x by a window first to keep strong tones outside the band from leaking into it.
//
// Units:
//   - fs, f1, f2 and frequencies are in Hz
//   - values are in the same unit as x
//
// Returns:
//   - ErrSignalTooShort for an empty x
//   - ErrInvalidLength for an m less than 1
//   - ErrInvalidParameter for:
//     an fs that isn't positive and finite,
//     an f1 or f2 that isn't finite, or,
//     an f1 not less than f2.
//
// Equivalent to:
//   - scipy.signal.zoom_fft(x, [f1, f2], m, fs=fs)
//   - MATLAB czt(x, m, exp(-2i*pi*(f2-f1)/(m*fs)), exp(2i*pi*f1/fs))
func ZoomFFT(x []float64, fs, f1, f2 float64, m int) (frequencies []float64, values []complex128, err error) {
	switch {
	case len(x) == 0:
		return nil, nil, fmt.Errorf("%w: an empty x", ErrSignalTooShort)
	case m < 1:
		return nil, nil, fmt.Errorf("%w: m of %d, must be at least 1", ErrInvalidLength, m)
	case !(fs > 0) || math.IsInf(fs, 1):
		return nil, nil, fmt.Errorf("%w: fs %g, must be positive and finite", ErrInvalidParameter, fs)
	case math.IsInf(f1, 0) || math.IsInf(f2, 0) || !(f1 < f2):
		return nil, nil, fmt.Errorf("%w: f1 %g and f2 %g, must be finite with f1 below f2", ErrInvalidParameter, f1, f2)
	}
	// the steps are worked out exactly, as rounding them would be multiplied by up to len(x)·m
	rate, first := new(big.Rat).SetFloat64(fs), new(big.Rat).SetFloat64(f1)
	step := new(big.Rat).SetFloat64(f2)
	step.Sub(step, first).Quo(step, new(big.Rat).SetInt64(int64(m)))

	spacing := newPreciseStep(step)
	frequencies = make([]float64, m)
	for k := range frequencies {
		frequencies[k] = f1 + math.FMA(float64(k), spacing.value, float64(k)*spacing.lost)
	}
	ratio := power{cycles: newPreciseStep(step.Quo(step, rate).Neg(step))}
	start := power{cycles: newPreciseStep(first.Quo(first, rate))}
	values, err = chirpTransform(complexified(x), m, ratio, start)
	return
}

// maxChirpGrowth is how far a spiral's chirp can grow, as a natural logarithm, before CZT sums directly.
// The chirp method's error grows as much as the chirp does here up to about 7 times.
const maxChirpGrowth = 2

// preciseStep is a number held as a float64 and what rounding to 1 lost
type preciseStep struct {
	value, lost float64
}

// newPreciseStep is r to about twice a float64's precision
func newPreciseStep(r *big.Rat) (step preciseStep) {
	step.value, _ = r.Float64()
	rest := new(big.Rat).SetFloat64(step.value)
	step.lost, _ = rest.Sub(r, rest).Float64()
	return
}

// power is a complex number in polar form, ready to be raised to large whole powers.
type power struct {
	logRadius float64     // the natural logarithm of its size
	cycles    preciseStep // its angle
}

// newPower is z as a power.
// Near the unit circle its size is found from how far |z|² is from 1, without rounding |z| first,
// as an error there would be multiplied by the powers it's raised to.
func newPower(z complex128) (p power) {
	p.cycles.value = cmplx.Phase(z) / (2 * math.Pi)
	var excess floats.Sum // |z|² - 1
	excess.Add(-1)
	excess.AddProduct(real(z), real(z))
	excess.AddProduct(imag(z), imag(z))
	if math.Abs(excess.Total()) < 0.5 {
		p.logRadius = math.Log1p(excess.Total()) / 2
		return
	}
	p.logRadius = math.Log(cmplx.Abs(z))
	return
}

// raised is p to the power n, a whole number.
// The angle is reduced to a fraction of a cycle before it's rounded, with the product's rounding error found by FMA.
func (p power) raised(n float64) (z complex128) {
	cycles := float64(n * p.cycles.value)
	lost := math.FMA(n, p.cycles.value, -cycles) + n*p.cycles.lost
	sin, cos := math.Sincos(2 * math.Pi * (cycles - math.Trunc(cycles) + lost))
	radius := math.Exp(n * p.logRadius)
	return complex(radius*cos, radius*sin)
}

// chirpTransform is Σ x[n]·(start^-n)·(ratio^(n·k)) for k from 0 to m-1, by Bluestein's method.
// With T(j) = j(j-1)/2, n·k is T(n+1) + T(k) - T(k-n), all whole numbers,
// so it's a convolution with the chirp ratio^-T(k-n),
// with x multiplied by one chirp before it and the result by another after.
func chirpTransform(x []complex128, m int, ratio, start power) (values []complex128, err error) {
	chirp := make([]complex128, max(len(x), m)+1)
	for j := range chirp {
		chirp[j] = ratio.raised(float64(j) * float64(j-1) / 2)
	}
	length := fft.FastLength(len(x) + m - 1)
	signal := make([]complex128, length)
	for n, v := range x {
		signal[n] = v * start.raised(-float64(n)) * chirp[n+1]
	}
	filter := make([]complex128, length)
	for k := range m {
		filter[k] = 1 / chirp[k]
	}
	for n := 1; n < len(x); n++ {
		filter[length-n] = 1 / chirp[n+1] // T(-n) is T(n+1)
	}

	spectrum, err := fft.Forward(signal)
	if err != nil {
		return nil, err
	}
	response, err := fft.Forward(filter)
	if err != nil {
		return nil, err
	}
	for i, r := range response {
		spectrum[i] *= r
	}
	convolved, err := fft.Inverse(spectrum)
	if err != nil {
		return nil, err
	}
	values = make([]complex128, m)
	for k := range values {
		values[k] = convolved[k] * chirp[k]
	}
	return
}

// directCZT is the same sum as chirpTransform, each value summed on its own by Horner's method
func directCZT(x []complex128, m int, ratio, start power) (values []complex128) {
	values = make([]complex128, m)
	for k := range values {
		inverse := start.raised(-1) * ratio.raised(float64(k)) // 1/z
		var sum complex128
		for n := len(x) - 1; n >= 0; n-- {
			sum = sum*inverse + x[n]
		}
		values[k] = sum
	}
	return
}
