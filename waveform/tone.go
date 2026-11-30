package waveform

import (
	"fmt"
	"math"

	"github.com/cxd309/tukey/internal/special"
)

// Tone returns a cosine of frequency f at each sample time in t, cos(2π·f·t), starting at Phase degrees.
//
//	x, err := waveform.Tone(t, 440, waveform.Phase(-90)) // a 440 Hz sine wave
//
// The phase f·t is computed in double-double and reduced to its fraction of a cycle before the cosine,
// so each sample is within an ULP of exact, independent of how large f·t grows.
// math.Cos(2*math.Pi*f*t) rounds 2π·f·t first, and loses digits as it grows:
// it's 2.9e-7 from exact for 440 Hz at t = 10^6 seconds.
// It's Chirp with f0 = f1 = f.
// A NaN or infinite time gives NaN at that sample.
//
// Units:
//   - t is in seconds
//   - f is in hertz
//   - x is dimensionless, from -1 to 1
//
// Returns:
//   - ErrInvalidParameter for:
//     an f that isn't finite, or
//     a Phase that isn't finite.
//   - ErrInvalidOption for an option other than Phase.
//
// Equivalent to:
//   - scipy and matlab have no direct equivalent
//   - cos(2*pi*f*t + phi) with phi in radians is used as a vector comparison
func Tone(t []float64, f float64, opts ...Option) (x []float64, err error) {
	cfg, err := newConfig("Tone", opts, optionSet{optionPhase: true})
	if err != nil {
		return nil, err
	}
	switch {
	case math.IsNaN(f) || math.IsInf(f, 0):
		return nil, fmt.Errorf("%w: Tone's f is %g, must be finite", ErrInvalidParameter, f)
	case math.IsNaN(cfg.phase) || math.IsInf(cfg.phase, 0):
		return nil, fmt.Errorf("%w: Tone's Phase is %g, must be finite", ErrInvalidParameter, cfg.phase)
	}
	x = cosines(t, cfg.phase, func(t float64) special.DoubleDouble { return special.ProductOf(f, t) })
	return
}
