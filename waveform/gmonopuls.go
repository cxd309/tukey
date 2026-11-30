package waveform

import (
	"fmt"
	"math"

	"github.com/cxd309/tukey/internal/special"
)

// GMonoPuls returns a Gaussian monopulse at each sample time in t, with centre frequency fc:
// the first derivative of a Gaussian, scaled to peak at 1
//
//	y = 2√e·π·fc·t·exp(-2·(π·fc·t)²)
//
// It's -1 at t = -1/(2π·fc), 0 at t = 0, and 1 at t = 1/(2π·fc), and its spectrum peaks at fc.
//
//	x, err := waveform.GMonoPuls(t, 2e9) // a 2GHz ultra-wideband pulse
//
// With u = π·fc·t in double-double, it's 2u·exp(1/2 - 2u²), so √e joins the exponent,
// and each sample is within an ULP of exact, except where it's subnormal.
// A NaN time gives NaN at that sample, and an infinite time gives 0, the limit of the pulse.
//
// Units:
//   - t seconds
//   - fc hertz
//   - x dimensionless, from -1 to 1
//
// Returns:
//   - ErrInvalidParameter for an fc that isn't above 0 and finite
//
// Equivalent to:
//   - matlab gmonopuls(t, fc)
//   - scipy has no equivalent
func GMonoPuls(t []float64, fc float64) (x []float64, err error) {
	if !(fc > 0 && fc <= math.MaxFloat64) {
		return nil, fmt.Errorf("%w: GMonoPuls's fc is %g, must be above 0 and finite", ErrInvalidParameter, fc)
	}
	x = make([]float64, len(t))
	for i, ti := range t {
		x[i] = gMonoPulsAt(ti, fc)
	}
	return
}

// gMonoPulsAt is the monopulse at t, 2u·exp(1/2 - 2u²) with u = π·fc·t
func gMonoPulsAt(t, fc float64) (x float64) {
	switch {
	case math.IsNaN(t):
		return math.NaN()
	case math.IsInf(t, 0):
		return 0
	}
	u := ddPi.Mul(special.ProductOf(fc, t))
	e := special.Exp(special.Exact(0.5).Sub(u.Mul(u).Mul(special.Exact(2))))
	x = e.Mul(u).Mul(special.Exact(2)).Float64()
	return
}
