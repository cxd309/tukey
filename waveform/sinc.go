package waveform

import (
	"math"

	"github.com/cxd309/tukey/internal/special"
)

// Sinc returns the normalised sinc at each point in x, sin(π·x)/(π·x), and 1 at x= 0.
//
//	y:= waveform.Sinc(x)
//
// The sine is taken with x's whole half-cycles removed first, which is exact,
// and divided by π·x in double-double, so all values retain accurancy when x grows large.
// numpy.sinc rounds π·x before the sine, and loses digits as x grows:
// it's 3.5e-10 from exact, relative, near x= 10^6.
// Every float64 from 2^52 up is an integer, a zero of sinc, so Sinc is 0 there,
// and at ±∞ , its limit.
// A NaN gives NaN.
//
// Units:
//   - x dimensionless
//   - y dimensionless, from about -0.217 to 1
//
// Equivalent to:
//   - numpy.sinc(x)
//   - matlab sinc(x)
//   - the exception to both is at ±∞ where both matlab and numpy gives NaN
func Sinc(x []float64) (y []float64) {
	y = make([]float64, len(x))
	for i, xi := range x {
		y[i] = sinc(xi)
	}
	return
}

const (
	// sincSeries is the |x| below which sinc is 1 - (π·x)²/6,
	// as the series' next term, (π·x)^4/120, is then under 2^-56, a quarter of half an ULP of 1,
	// and dividing would lose digits once π·x is subnormal.
	sincSeries = 0x1p-14
	// sincIntegers is the |x| from which every float64 is an integer, a zero of sinc,
	// and where SinCosPi's quadrant would overflow an int64 further up
	sincIntegers = 0x1p52
)

// sinc is sin(π·x)/(π·x) at one point
func sinc(x float64) (y float64) {
	switch abs := math.Abs(x); {
	case abs < sincSeries:
		px := math.Pi * x
		return 1 - px*px/6
	case abs >= sincIntegers:
		return 0
	}
	sin, _ := special.SinCosPi(x)
	return special.Exact(sin).Div(ddPi.Mul(special.Exact(x))).Float64()
}
