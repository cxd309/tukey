package waveform

import (
	"fmt"
	"math"

	"github.com/cxd309/tukey/internal/special"
)

// TriPuls returns a triangular pulse centred on t = 0 at each sample time in t,
// with base Width w, 1 second by default:
// it rises from 0 at -w/2 to 1 at its peak, s·w/2, and falls to 0 at w/2, with Skew s, 0 by default.
// It's closed at both ends, so at a Skew of -1 or 1 it keeps its peak of 1 where it jumps, at -w/2 or w/2.
//
//	x, err := waveform.TriPuls(t, waveform.Width(2e-3), waveform.Skew(0.5))
//
// Each side, (t + w/2)/(w/2·(1 + s)) rising and (w/2 - t)/(w/2·(1 - s)) falling,
// is computed in double-double, and the pulse is the lower of the two,
// so each sample is within an ULP of exact.
// A NaN time gives NaN at that sample.
//
// Units:
//   - t is in seconds
//   - x is dimensionless, from 0 to 1
//
// Returns:
//   - ErrInvalidParameter for:
//     a Width that isn't above 0 and finite, or,
//     a Skew that isn't between -1 and 1.
//   - ErrInvalidOption for an option not in Width or Skew.
//
// Equivalent to:
//   - MATLAB tripuls(t, w, s)
//   - scipy has no equiv.
func TriPuls(t []float64, opts ...Option) (x []float64, err error) {
	cfg, err := newConfig("TriPuls", opts, optionSet{optionWidth: true, optionSkew: true})
	if err != nil {
		return nil, err
	}
	half, err := pulseHalfWidth("TriPuls", cfg)
	if err != nil {
		return nil, err
	}
	skew := 0.0
	if cfg.given[optionSkew] {
		skew = cfg.skew
	}
	if !(skew >= -1 && skew <= 1) {
		return nil, fmt.Errorf("%w: TriPuls's Skew is %g, must be between -1 and 1", ErrInvalidParameter, skew)
	}
	// each side's run, w/2·(1 + s) rising and w/2·(1 - s) falling, 0 where a Skew of ±1 removes that side
	rise := special.Exact(half).Mul(special.SumOf(1, skew))
	fall := special.Exact(half).Mul(special.SumOf(1, -skew))
	x = make([]float64, len(t))
	for i, ti := range t {
		x[i] = triangleAt(ti, half, rise, fall)
	}
	return
}

// triangleAt is the triangle at t:
// 0 outside -half ≤ t < half, and inside, the lower of its two sides, skipping a side whose run is 0
func triangleAt(t, half float64, rise, fall special.DoubleDouble) (x float64) {
	switch {
	case math.IsNaN(t):
		return math.NaN()
	case !(-half <= t && t <= half):
		return 0
	}
	x = math.Inf(1)
	if rise.Hi != 0 {
		x = special.SumOf(t, half).Div(rise).Float64()
	}
	if fall.Hi != 0 {
		x = min(x, special.SumOf(half, -t).Div(fall).Float64())
	}
	return
}
