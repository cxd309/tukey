package dsp

import (
	"fmt"
	"slices"

	"github.com/cxd309/tukey/window"
)

// Decimate lowers x's sample rate by the whole factor q, low-pass filtering it first so nothing aliases,
// and keeps every q-th sample from the first, giving ceil(len(x)/q) samples.
// The filter runs with zero phase, so y[k] lines up with x[k·q].
//
//	y, err := dsp.Decimate(x, 4) // 48kHz to 12kHz
//
// By default the filter is an order 8 Chebyshev type I with 0.05dB of ripple, cutting off at 0.8/q of Nyquist,
// run forward and backward by SOSFiltFilt.
// DecimateFIR uses a Hamming-window FIR filter of 20·q + 1 taps instead, run by a polyphase filter,
// which is slower but has no ripple and no edge padding.
// DecimateOrder changes either filter's order.
// For a q above about 13 the IIR filter's poles crowd towards 1 and lose accuracy,
// so decimate in stages, such as 4 then 5 for 20.
// A q of 1 returns a copy of x, and an empty x gives an empty slice.
//
// Options:
//   - DecimateFIR filters with a Hamming-window FIR filter, where the default is a Chebyshev type I
//   - DecimateOrder sets the filter's order, 8 by default, or 20·q with DecimateFIR
//   - DecimatePaddingOdd extends x past its ends for DecimateFIR, which takes it as 0 there by default
//   - MATLABDecimate matches MATLAB's choice of samples, padding and FIR order
//
// Units:
//   - y is in x's unit
//   - q is a count of samples
//
// Returns:
//   - ErrInvalidParameter for a q below 1, or a DecimateOrder below 1
//   - ErrSignalTooShort for an x no longer than SOSFiltFilt's padding, 27 samples at the default IIR order,
//     or with DecimateFIR and odd padding no longer than half the filter, 15 samples at MATLAB's order 30
//
// Equivalent to:
//   - scipy.signal.decimate(x, q), except that a q of 1 filters there
//   - matlab decimate(x, q), with MATLABDecimate
func Decimate(x []float64, q int, opts ...DecimateOption) (y []float64, err error) {
	var cfg decimateConfig
	for _, opt := range opts {
		opt(&cfg)
	}
	if q < 1 {
		return nil, fmt.Errorf("%w: Decimate's q is %d, must be at least 1", ErrInvalidParameter, q)
	}
	if cfg.hasOrder && cfg.order < 1 {
		return nil, fmt.Errorf("%w: DecimateOrder's n is %d, must be at least 1", ErrInvalidParameter, cfg.order)
	}
	if len(x) == 0 {
		return []float64{}, nil
	}
	if q == 1 {
		return slices.Clone(x), nil
	}
	if cfg.fir {
		return cfg.decimateFIR(x, q)
	}
	return cfg.decimateIIR(x, q)
}

// DecimateOption configures Decimate: DecimateFIR, DecimateOrder, DecimatePaddingOdd and MATLABDecimate.
type DecimateOption func(*decimateConfig)

// DecimateFIR makes Decimate filter with a Hamming-window FIR filter, designed by FIRWin,
// of 20·q + 1 taps, cutting off at 1/q of Nyquist.
// x is taken as 0 beyond its ends.
// So if x isn't near 0 at its ends, the first and last few outputs droop towards 0, the same as ResamplePoly.
// DecimatePaddingOdd extends x by odd reflection instead, which keeps them.
//
// Equivalent to:
//   - scipy.signal.decimate's ftype="fir"
//   - matlab decimate(x, q, "fir"), with MATLABDecimate
func DecimateFIR() (option DecimateOption) {
	option = func(c *decimateConfig) {
		c.fir = true
	}
	return
}

// DecimateOrder sets the order of Decimate's filter to n,
// which for DecimateFIR is a filter of n + 1 taps.
//
// Units: n is dimensionless
//
// Equivalent to:
//   - scipy.signal.decimate's n
//   - matlab decimate(x, q, n) and decimate(x, q, n, "fir")
func DecimateOrder(n int) (option DecimateOption) {
	option = func(c *decimateConfig) {
		c.order, c.hasOrder = n, true
	}
	return
}

// DecimatePaddingOdd makes DecimateFIR extend x past each end by odd reflection, the same as ResamplePaddingOdd,
// so its first and last outputs don't droop.
// The IIR filter always pads this way, through SOSFiltFilt, so it's unchanged.
//
// Equivalent to:
//   - scipy.signal.decimate has none, as its FIR mode pads with zeros
//   - matlab decimate(x, q, "fir"), which always pads this way
func DecimatePaddingOdd() (option DecimateOption) {
	option = func(c *decimateConfig) {
		c.odd = true
	}
	return
}

// MATLABDecimate makes Decimate match MATLAB's decimate.
// The IIR filter is the same, but its padding is 3 times its order,
// and the samples kept are every q-th ending at the last one, so they start at (len(x) - 1) % q.
// They're SciPy's samples only when len(x) - 1 is a multiple of q.
// DecimateFIR's default order is 30, not 20·q, and x is extended past each end by odd reflection, as DecimatePaddingOdd,
// so its outputs don't droop at the ends.
// MATLAB filters by b and a, where Decimate stays on second-order sections,
// so at large q they differ by MATLAB's rounding, about 1e-8 at q = 13.
//
// Equivalent to:
//   - matlab decimate(x, q), checked against MATLAB R2025a
func MATLABDecimate() (option DecimateOption) {
	option = func(c *decimateConfig) {
		c.matlab = true
	}
	return
}

// decimateConfig is Decimate's settings, built from DecimateOptions
type decimateConfig struct {
	fir      bool
	order    int
	hasOrder bool // whether DecimateOrder set order, as its default depends on the filter
	odd      bool // DecimateFIR extends x by odd reflection rather than zeros
	matlab   bool
}

// decimateIIR filters x with the Chebyshev design forward and backward, then keeps every q-th sample.
func (c decimateConfig) decimateIIR(x []float64, q int) (y []float64, err error) {
	order := 8
	if c.hasOrder {
		order = c.order
	}
	f, err := Cheby1(order, 0.05, Lowpass(0.8/float64(q)))
	if err != nil {
		return nil, err
	}
	sos, err := f.SOS()
	if err != nil {
		return nil, err
	}
	var filtOpts []FiltOption
	start := 0
	if c.matlab {
		// MATLAB filters by b and a, whose order is order, where a section's can count higher
		filtOpts = append(filtOpts, PadLen(3*order))
		start = (len(x) - 1) % q
	}
	filtered, err := SOSFiltFilt(sos, x, filtOpts...)
	if err != nil {
		return nil, err
	}
	y = make([]float64, 0, (len(x)+q-1)/q)
	for i := start; i < len(filtered); i += q {
		y = append(y, filtered[i])
	}
	return
}

// decimateFIR filters x with the Hamming design, computing only every q-th output, with the filter's delay removed
func (c decimateConfig) decimateFIR(x []float64, q int) (y []float64, err error) {
	order := 20 * q
	switch {
	case c.hasOrder:
		order = c.order
	case c.matlab:
		order = 30
	}
	w, err := window.Hamming(order + 1)
	if err != nil {
		return nil, err
	}
	h, err := FIRWin(w, Lowpass(1/float64(q)))
	if err != nil {
		return nil, err
	}
	y, err = polyphaseResample(h, x, 1, q, c.odd || c.matlab)
	return
}
