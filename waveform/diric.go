package waveform

import (
	"fmt"
	"math"

	"github.com/cxd309/tukey/internal/special"
)

// Diric returns the Dirichlet function of order n at each point in x, sin(n·x/2)/(n·sin(x/2)),
// and its limit, ±1, where sin(x/2) is 0.
// It's the periodic sinc, the DTFT of an n-point boxcar divided by n, less its linear phase.
// Its period is 2π for an odd n and 4π for an even n.
//
//	y, err := waveform.Diric(x, 8)
//
// x/2 is reduced by π in double-double, to x/2 = k·π + d, which is exact to about 10^-23,
// and the function is (-1)^(k·(n-1))·sin(n·d)/(n·sin(d)),
// so each value is within 2 ULP of exact, including at the peaks, x = 2π·k.
// scipy.special.diric rounds n·x/2 before the sine, and returns exactly ±1 where |sin(x/2)| < 1e-7:
// it's 2.4e-9 from exact near its peaks, and 1.2e-7 near x = 10^6.
// From |x| = 2^30, the sines are taken directly, with math.Sin's own exact reduction.
// A NaN or infinite x gives NaN at that point.
//
// Units:
//   - x radians
//   - n is a count, the number of points in the boxcar
//   - y dimensionless, from -1 to 1
//
// Returns:
//   - ErrInvalidParameter for an n below 1
//
// Equivalent to:
//   - scipy.special.diric(x, n)
//   - matlab diric(x, n)
func Diric(x []float64, n int) (y []float64, err error) {
	if n < 1 {
		return nil, fmt.Errorf("%w: Diric's n is %d, must be at least 1", ErrInvalidParameter, n)
	}
	y = make([]float64, len(x))
	for i, xi := range x {
		y[i] = diric(xi, n)
	}
	return
}

// diricReduced is the |x| below which x/2 is reduced by π in double-double,
// where k·π error is under 10^-23.
// From here math.Sin reduces its argument exactly itself, by Payne and Hanek's method.
const diricReduced = 0x1p30

// diric is the Dirichlet function of order n at one point
func diric(x float64, n int) (y float64) {
	order := float64(n)
	half := x / 2
	if math.Abs(x) >= diricReduced {
		return sinOf(special.ProductOf(order, half)) / (order * math.Sin(half))
	}
	k := math.Round(half / math.Pi)
	d := special.Exact(half).Sub(ddPi.Mul(special.Exact(k)))
	sign := 1.0
	if n%2 == 0 && math.Mod(k, 2) != 0 {
		sign = -1
	}
	nd := d.Mul(special.Exact(order))
	// the series' next term, (n² - 1)(3n² - 7)·d^4/360, is under (n·d)^4/120, the same bound as sinc's
	if math.Abs(nd.Hi) < sincSeries {
		return sign * (1 - float64(n*n-1)*d.Hi*d.Hi/6)
	}
	return sign * sinOf(nd) / (order * sinOf(d))
}

// sinOf is sin(d.Hi + d.Lo), with d.Lo added to first order
func sinOf(d special.DoubleDouble) (sin float64) {
	s, c := math.Sincos(d.Hi)
	sin = s + d.Lo*c
	return
}
