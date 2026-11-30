package waveform

import (
	"fmt"
	"math"
)

// RectPuls returns a rectangular pulse centred on t = 0 at each sample time in t:
// 1 for -w/2 ≤ t < w/2, and 0 elsewhere, with Width w, 1 second by default.
// It's open on the right, so at the default width t = -0.5 gives 1 and t = 0.5 gives 0.
//
//	x, err := waveform.RectPuls(t, waveform.Width(1e-3)) // a 1ms pulse
//
// w/2 is exact for any normal Width, so every sample is too.
// A NaN time gives NaN at that sample.
//
// Units:
//   - t seconds
//   - x dimensionless, 0 or 1
//
// Returns:
//   - ErrInvlaidParameter for a Width that isn't above 0 and finite.
//   - ErrInvalidOption for an option other than Width.
//
// Equivalent to:
//   - matlab rectpuls(t, w)
//   - scipy no equiv.
func RectPuls(t []float64, opts ...Option) (x []float64, err error) {
	cfg, err := newConfig("RectPuls", opts, optionSet{optionWidth: true})
	if err != nil {
		return nil, err
	}
	half, err := pulseHalfWidth("RectPuls", cfg)
	if err != nil {
		return nil, err
	}
	x = make([]float64, len(t))
	for i, ti := range t {
		switch {
		case math.IsNaN(ti):
			x[i] = math.NaN()
		case -half <= ti && ti < half:
			x[i] = 1
		}
	}
	return
}

// pulseHalfWidth is half a pulse's Width, 1 second by default, after checking it's above 0 and finite
func pulseHalfWidth(name string, cfg config) (half float64, err error) {
	width := 1.0
	if cfg.given[optionWidth] {
		width = cfg.width
	}
	if !(width > 0 && width <= math.MaxFloat64) {
		return 0, fmt.Errorf("%w: %s's Width is %g, must be above 0 and finite", ErrInvalidParameter, name, width)
	}
	half = width / 2
	return
}
