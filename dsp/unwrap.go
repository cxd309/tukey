package dsp

import (
	"fmt"
	"math"
)

// Unwrap returns phase with its jump of whole turns removed, so that it's continuous.
// Phase is only known to within a whole turn, so a steadily rising on falls back each time it passes π.
// Each step between neighouring samples has the number of turns removed that brings it closest to 0,
// and a step of exactly half a turn is left as it is.
//
//	phase := make([]float64, len(response))
//	for i, h := range repsonse {
//	  phase [i] = cmplx.Phase(h)
//	}
//	unwrapped, err := dsp.Unwrap(phase)
//
// The true phase has to change by less than half a turn between samples,
// as a faster change looks the same as a slower one, or one in the other direction.
// The first sample is unchanged.
// A NaN or infinite sample is also unchanged, and the samples either side of it are compared with each other,
// so a turn made during a long gap is lost.
//
// Options:
//   - UnwrapPeriod sets the size of a turn, 2π by default
//   - UnwrapThreshold sets the smallest step that has turns removed, half a turn by default
//
// Units: phase and unwrapped are in radians, or in the unit of UnwrapPeriod
//
// Returns: ErrInvalidParameter for an UnwrapPeriod or UnwrapThreshold that isn't positive and finite
//
// Equivalent to:
//   - numpy.unwrap(phase), except after a NaN, where it gives only NaN
//   - MATLAB unwrap(phase)
func Unwrap(phase []float64, opts ...UnwrapOption) (unwrapped []float64, err error) {
	cfg := unwrapConfig{period: 2 * math.Pi}
	for _, opt := range opts {
		opt(&cfg)
	}
	if !(cfg.period > 0) || math.IsInf(cfg.period, 1) {
		return nil, fmt.Errorf("%w: a period of %g, must be positive and finite", ErrInvalidParameter, cfg.period)
	}
	threshold := cfg.period / 2
	if cfg.threshold != nil {
		threshold = *cfg.threshold
	}
	if !(threshold > 0) || math.IsInf(threshold, 1) {
		return nil, fmt.Errorf("%w: a threshold of %g, must be positives and finite", ErrInvalidParameter, threshold)
	}

	unwrapped = make([]float64, len(phase))
	turns := 0.0           // to add to each sample, a whole number
	previous := math.NaN() // the last finite sample, or NaN before the first, whole step is then never a jump
	for i, sample := range phase {
		if math.IsNaN(sample) || math.IsInf(sample, 0) {
			unwrapped[i] = sample
			continue
		}
		step := sample - previous
		if size := math.Abs(step); size >= threshold {
			// the nearest whole number, or the smaller of two that are as near
			turns -= math.Copysign(math.Ceil(size/cfg.period-0.5), step)
		}
		// the turns are counted, not added up as angles, so that rounding doesn't build up
		unwrapped[i] = math.FMA(turns, cfg.period, sample)
		previous = sample
	}
	return
}

// UnwrapOption configures Unwrap: UnwrapPeriod, UnwrapThreshold
type UnwrapOption func(*unwrapConfig)

// UnwrapPeriod sets the size of a whole turn, such as 360 for degrees. The default is 2π
//
// Units: same as phase
//
// Equivalent to:
//   - numpy.unwrap(phase, period=period)
//   - MATLAB has no equivalent, its period is always 2π
func UnwrapPeriod(period float64) UnwrapOption {
	return func(c *unwrapConfig) { c.period = period }
}

// UnwrapThreshold sets the smallest step between samples that has turns removed.
// The default is half a turn.
// Raise it to keep real jumps of more than half a turn.
// A threshold below half a turn is the same as the default, as a step that small is already closest to 0.
//
// Units: the same a phase
//
// Equivalent to:
//   - numpy.unwrap(phase, discont=threshold)
//   - MATLAB unwrap(phase, threshold)
func UnwrapThreshold(threshold float64) UnwrapOption {
	return func(c *unwrapConfig) { c.threshold = &threshold }
}

// unwrapConfig is Unwrap's settings, built from UnwrapOptions
type unwrapConfig struct {
	period    float64
	threshold *float64 // or nil for half the period
}
