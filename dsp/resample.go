package dsp

import (
	"fmt"
	"math"
	"slices"

	"github.com/cxd309/tukey/fft"
	"github.com/cxd309/tukey/internal/floats"
	"github.com/cxd309/tukey/window"
)

// UpFirDn upsamples x by up, filters it with the FIR filter h, then downsamples it by down, in a single pass:
// up - 1 zeros go between each pair of samples, the result is convolved with h, and every down-th output is kept, from the first.
// It computes only the outputs it keeps, each from the taps that meet a sample of x rather than an inserted zero,
// so it costs about len(x)·len(h)/down multiply-adds.
//
//	y, err := dsp.UpFirDn(h, x, 3, 2) // 3/2 the rate, with h as the anti-aliasing filter
//
// There are ceil(((len(x)-1)·up + len(h))/down) outputs, the whole convolution, so h's delay is kept.
// Each output is summed with compensation from exact products, the same as Convolve's direct sum.
// An empty x gives an empty slice.
//
// Units:
//   - y is in x's unit times h's
//   - up and down are counts of samples
//
// Returns:
//   - ErrSignalTooShort for an empty h
//   - ErrInvalidParameter for an up or down below 1
//
// Equivalent to:
//   - scipy.signal.upfirdn(h, x, up, down), except that an empty x gives ceil((len(h) - up) / down) zeros there
//   - matlab upfirdn(x, h, up, down), which takes x first, and errors for an empty x
func UpFirDn(h, x []float64, up, down int) (y []float64, err error) {
	if len(h) == 0 {
		return nil, fmt.Errorf("%w: UpFirDn's h is empty", ErrSignalTooShort)
	}
	if up < 1 || down < 1 {
		return nil, fmt.Errorf("%w: UpFirDn's up and down are %d and %d, must be at least 1", ErrInvalidParameter, up, down)
	}
	if len(x) == 0 {
		return []float64{}, nil
	}
	y = polyphaseFilter(h, x, up, down, 0, ((len(x)-1)*up+len(h)+down-1)/down)
	return
}

// ResamplePoly resamples x by up/down with a polyphase FIR filter, giving ceil(len(x)·up/down) samples.
// x is upsampled by up, low-pass filtered, then downsampled by down, computing only the outputs kept,
// and the filter's delay is removed, so y[k] lines up with x at k·down/up samples.
// up and down are first divided by their greatest common divisor, and a ratio of 1 returns a copy of x.
//
//	y, err := dsp.ResamplePoly(x, 160, 147) // 44.1kHz to 48kHz
//
// The filter is a Kaiser-window design of 2·10·max(up, down) + 1 taps with beta 5,
// cutting off at the lower of the two Nyquist frequencies.
// ResampleKaiser changes its length and beta, and ResampleFilter replaces it.
// It's scaled by up, to make up for the zeros that upsampling inserts.
// x is taken as 0 beyond its ends.
// So if x isn't near 0 at its ends, the first and last few outputs droop towards 0.
// ResamplePaddingOdd extends x by odd reflection instead, which keeps them.
// An empty x gives an empty slice.
//
// Options:
//   - ResampleKaiser sets the filter's length and shape, a half of 10 and a beta of 5 by default, or
//     ResampleFilter replaces the filter with your own
//   - ResamplePaddingOdd extends x past its ends, where by default it's taken as 0
//
// Units:
//   - y same unit as x
//   - up and down are counts of samples
//
// Returns:
//   - ErrInvalidParameter for an up or down below 1, or a ResampleKaiser half below 1 or beta that isn't finite
//   - ErrSignalTooShort for an empty ResampleFilter, or with ResamplePaddingOdd an x no longer than the padding
//
// Equivalent to:
//   - scipy.signal.resample_poly(x, up, down)
//   - matlab resample(x, up, down)
func ResamplePoly(x []float64, up, down int, opts ...ResampleOption) (y []float64, err error) {
	cfg := resampleConfig{half: 10, beta: 5}
	for _, opt := range opts {
		opt(&cfg)
	}
	if up < 1 || down < 1 {
		return nil, fmt.Errorf("%w: ResamplePoly's up and down are %d and %d, must be at least 1", ErrInvalidParameter, up, down)
	}
	if err = cfg.validate(); err != nil {
		return nil, err
	}
	if len(x) == 0 {
		return []float64{}, nil
	}
	g := gcd(up, down)
	up, down = up/g, down/g
	if up == 1 && down == 1 {
		return slices.Clone(x), nil
	}
	h, err := cfg.filter(up, down)
	if err != nil {
		return nil, err
	}
	h = floats.Scaled(h, float64(up))
	y, err = polyphaseResample(h, x, up, down, cfg.odd)
	return
}

// ResampleOption configures ResamplePoly: ResampleKaiser or ResampleFilter, and ResamplePaddingOdd.
// If both ResampleKaiser and ResampleFilter are given, the last is used.
type ResampleOption func(*resampleConfig)

// ResampleKaiser sets ResamplePoly's Kaiser-window design to 2·half·max(up, down) + 1 taps with shape beta.
// The default is a half of 10 and a beta of 5.
// A larger half gives a sharper cutoff, and a larger beta lower sidelobes, as window.Kaiser describes.
//
// Units: half and beta are dimensionless
//
// Equivalent to:
//   - scipy.signal.resample_poly's window=("kaiser", beta), whose half is always 10
//   - matlab resample(x, p, q, n, beta), with n as half
func ResampleKaiser(half int, beta float64) (option ResampleOption) {
	option = func(c *resampleConfig) {
		c.half, c.beta, c.custom = half, beta, nil
	}
	return
}

// ResampleFilter replaces ResamplePoly's filter with h,
// a low-pass FIR filter at the upsampled rate with a gain of 1 at DC, such as FIRWin designs.
// ResamplePoly scales it by up, and takes its delay as (len(h)-1)/2 rounded down, so h should be symmetric.
//
// Units: h is dimensionless
//
// Equivalent to:
//   - scipy.signal.resample_poly's window=h
//   - matlab resample(x, p, q, b) with b as up·h,
//     except that for an even len(h) matlab's delay is one upsampled sample longer
func ResampleFilter(h []float64) (option ResampleOption) {
	h = slices.Clone(h)
	option = func(c *resampleConfig) {
		c.custom = h
		if c.custom == nil {
			c.custom = []float64{} // given, but empty
		}
	}
	return
}

// ResamplePaddingOdd makes ResamplePoly extend x past each end by odd reflection, 2·x[0] - x[k] at the start,
// so the slope continues across each end and the first and last outputs don't droop, the same as FiltFilt's PaddingOdd.
// The extension reaches as far as the filter does, ceil((len(h) - 1)/(2·up)) samples with up and down already reduced,
// which is 10·max(up, down)/up rounded up for the default filter, and x must be longer than it.
//
// Equivalent to:
//   - scipy.signal.resample_poly's padtype="antireflect"
//   - matlab resample has none, but decimate(x, q, "fir") pads this way
func ResamplePaddingOdd() (option ResampleOption) {
	option = func(c *resampleConfig) {
		c.odd = true
	}
	return
}

// Resample resamples x to n samples with the Fourier method, taking x as one period of a periodic signal.
// It keeps x's spectrum up to the lower of the two Nyquist frequencies, and pads with zeros above it,
// so it's an ideal low-pass filter when downsampling, and ideal band-limited interpolation when upsampling.
// y[k] lines up with x at k·len(x)/n samples.
//
//	y, err := dsp.Resample(x, 3*len(x)) // 3 times the rate, for a periodic x
//
// When the shorter of len(x) and n is even, its Nuquist bin has no pair.
// It's halved when upsampling, as it splits into a pair at the new rate,
// and doubled when downsampling, as the pair at the new Nyquist frequency folds onto it.
// Any jump from x's last sample back to its first rings through the whole output,
// so for a signal that isn't periodic, ResamplePoly is usually the better choice.
// An n of len(x) returns a copy of x.
//
// Units:
//   - y is in x's unit
//   - n is a count of samples
//
// Returns:
//   - ErrInvalidLength for an n below 1
//   - ErrSignalTooShort for an empty x
//
// Equivalent to:
//   - scipy.signal.resample(x, n)
//   - matlab interpft(x, n) when upsampling, whose downsampling picks samples rather than filtering
func Resample(x []float64, n int) (y []float64, err error) {
	if n < 1 {
		return nil, fmt.Errorf("%w: Resample's n is %d, must be at least 1", ErrInvalidLength, n)
	}
	if len(x) == 0 {
		return nil, fmt.Errorf("%w: Resample's x is empty", ErrSignalTooShort)
	}
	if n == len(x) {
		return slices.Clone(x), nil
	}
	// NormForward on both transforms gives the definition's 1/len(x), with no num/len(x) factor to round
	spectrum, err := fft.ForwardReal(x, fft.NormForward())
	if err != nil {
		return nil, err
	}
	m := min(len(x), n)
	spectrum = spectrum[:m/2+1]
	if m%2 == 0 {
		if n < len(x) {
			spectrum[m/2] *= 2
		} else {
			spectrum[m/2] /= 2
		}
	}
	y, err = fft.InverseReal(spectrum, n, fft.NormForward())
	return
}

// resampleConfig is ResamplePoly's settings, built from ResampleOptions.
type resampleConfig struct {
	half   int
	beta   float64
	custom []float64 // ResampleFilter's h, or nil for the Kaiser design
	odd    bool      // extend x by odd reflection rather than zeros
}

// validate checks the Kaiser design's settings, and that a custom filter isn't empty
func (c resampleConfig) validate() (err error) {
	switch {
	case c.custom != nil && len(c.custom) == 0:
		err = fmt.Errorf("%w: ResampleFilter's h is empty", ErrSignalTooShort)
	case c.custom == nil && c.half < 1:
		err = fmt.Errorf("%w: ResampleKaiser's half is %d, must be at least 1", ErrInvalidParameter, c.half)
	case c.custom == nil && (math.IsNaN(c.beta) || math.IsInf(c.beta, 0)):
		err = fmt.Errorf("%w: ResampleKaiser's beta is %g, must be finite", ErrInvalidParameter, c.beta)
	}
	return
}

// filter is the anti-aliasing filter for up and down, already reduced: ResampleFilter's h, or the Kasier design
func (c resampleConfig) filter(up, down int) (h []float64, err error) {
	if c.custom != nil {
		return c.custom, nil
	}
	rate := max(up, down)
	w, err := window.Kaiser(2*c.half*rate+1, c.beta)
	if err != nil {
		return nil, err
	}
	h, err = FIRWin(w, Lowpass(1/float64(rate)))
	return
}

// polyphaseResample filters x upsampled by up with h, keeping every down-th output with h's delay removed,
// ceil(len(x)·up/down) of them, and extends x by odd reflection first if odd is set.
func polyphaseResample(h, x []float64, up, down int, odd bool) (y []float64, err error) {
	delay, n := (len(h)-1)/2, (len(x)*up+down-1)/down
	if !odd {
		y = polyphaseFilter(h, x, up, down, delay, n)
		return
	}
	// The first output reaches back len(h) - 1 - delay upsampled samples, and the last reaches forward delay, never more.
	reach := len(h) - 1 - delay
	e := (reach + up - 1) / up
	if len(x) <= e {
		return nil, fmt.Errorf("%w: len(x) = %d must be greater than the odd padding's %d samples", ErrSignalTooShort, len(x), e)
	}
	// x now starts e samples later, which is e·up upsampled samples.
	y = polyphaseFilter(h, paddingOdd.extend(x, e), up, down, delay+e*up, n)
	return
}

// polyphaseFilter is n outputs of x upsampled by up and filtered by h,
// at offset, offset + down, offset + 2·down, and so on, in the upsampled signal.
// An output past the end of the full convolution is 0.
func polyphaseFilter(h, x []float64, up, down, offset, n int) (y []float64) {
	phases := polyphase(h, up)
	y = make([]float64, n)
	for m := range y {
		j := offset + m*down
		i, phase := j/up, j%up // the latest sample of x at or before this output, and how far past it
		taps := phases[phase]
		first, last := max(0, i-len(x)+1), min(i, len(taps)-1) // the taps that meet a sample of x, counted back from i
		if first > last {
			continue
		}
		y[m] = floats.Dot(taps[len(taps)-1-last:len(taps)-first], x[i-last:i-first+1])
	}
	return
}

// polyphase splits h into up phases, phase p holding every up-th tap from h[p],
// reversed, so each of UpFirDn's outputs is a dot product of one phase with a contiguous run of x.
func polyphase(h []float64, up int) (phases [][]float64) {
	phases = make([][]float64, up)
	taps := make([]float64, 0, len(h)) // one backing array for every phase
	for p := range phases {
		start := len(taps)
		for k := p; k < len(h); k += up {
			taps = append(taps, h[k])
		}
		phases[p] = taps[start:len(taps):len(taps)]
		slices.Reverse(phases[p])
	}
	return
}

// gcd is the greatest common divisor of a and b, both positive
func gcd(a, b int) (d int) {
	for b != 0 {
		a, b = b, a%b
	}
	d = a
	return
}
