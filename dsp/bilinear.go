package dsp

import (
	"fmt"
	"math"
)

// Bilinear converts an analog filter, b over a in powers of s, to a digital one by the bilinear transform,
// which substitutes:
//
//	s = 2·fs·(z - 1)/(z + 1)
//
// bz and az are the same length, with az[0] = 1.
// A stable analog filter gives a stable digital one.
//
//	bz, az, err := dsp.Bilinear([]float64{1}, []float64{0.1, 1}, 100) // a 0.1 s lag at 100Hz
//
// The transform squeezes all analog frequencies below Nyquist, and this doesn't prewarp to correct for it.
// A feature of the analog filter f Hz moves down to fs/π·atan(π·f/fs), which is 3% lower at fs/10,
// so keep fs well above the filter's frequencies.
//
// Convert a filter defined as a product of sections one section at a time, and filter with SOSFilter,
// as multiplying them into one b and a loses digits:
//
//	sos := make(dsp.SOS, len(sections))
//	for i, section := range sections { // each of first or second order
//		bz, az, err := dsp.Bilinear(section.b, section.a, fs)
//		copy(sos[i][:3], bz)
//		copy(sos[i][3:], az)
//	}
//
// Units:
//   - b and a are coefficients of s in rad/s, highest power first
//   - fs is in Hz
//   - bz and az are dimensionless
//
// Returns:
//   - ErrInvalidParameter for an fs that isn't positive and finite.
//   - ErrInvalidCoefficients for:
//     an empty b or a,
//     an a that's all 0,
//     a NaN or infinite coefficient,
//     an analog filter with a pole at s = 2·fs, which has no az[0] = 1 form, or,
//     an order and fs so high that the result overflows.
//
// Equivalent to:
//   - scipy.signal.bilinear(b, a, fs), which drops leading values of bz of 1e-14 or less, Bilinear keeps them
//   - matlab bilinear(b, a, fs), which needs b's degree to be no higher than a's
func Bilinear(b, a []float64, fs float64) (bz, az []float64, err error) {
	if !(fs > 0) || math.IsInf(fs, 1) {
		return nil, nil, fmt.Errorf("%w: fs must be positive and finite, got %g", ErrInvalidParameter, fs)
	}
	b, a = trimLeadingZeros(b), trimLeadingZeros(a)
	if err = validateCoefficients(b, a); err != nil {
		return nil, nil, err
	}
	order := max(len(b), len(a)) - 1
	bz = substituteBilinear(b, 2*fs, order)
	az = substituteBilinear(a, 2*fs, order)
	if az[0] == 0 {
		return nil, nil, fmt.Errorf("%w: the analog filter has a pole at s = 2·fs = %g", ErrInvalidCoefficients, 2*fs)
	}
	scale := az[0]
	for i := range bz {
		bz[i] /= scale
		az[i] /= scale
	}
	if !allFinite(bz) || !allFinite(az) {
		return nil, nil, fmt.Errorf("%w: order %d at fs = %g overflows", ErrInvalidCoefficients, order, fs)
	}
	return
}

// substituteBilinear returns (z + 1)^order·C(s) at s = k·(z - 1)/(z + 1), highest power of z first,
// where C is the polynomial with coefficients c, highest power first.
// The term c·s^p becomes c·k^p·(z - 1)^p·(z + 1)^(order - p).
// Those polynomials have integer coefficients, which are exact up to order 56,
// so each term is rounded only once it's multiplied by c·k^p, and a coefficient that should cancel to 0 does.
func substituteBilinear(c []float64, k float64, order int) (total []float64) {
	total = make([]float64, order+1)
	scale := 1.0 // k^p
	for p := range c {
		v := c[len(c)-1-p]
		if v != 0 {
			for i, t := range bilinearBasis(p, order-p) {
				total[i] += v * scale * t
			}
		}
		scale *= k
	}
	return
}

// bilinearBasis returns the coefficients of (z - 1)^minus·(z + 1)^plus, highest power first.
func bilinearBasis(minus, plus int) (c []float64) {
	c = make([]float64, minus+plus+1)
	c[0] = 1
	for n := range minus + plus {
		sign := 1.0
		if n < minus {
			sign = -1
		}
		for i := n + 1; i > 0; i-- { // * (z + sign), in place
			c[i] += sign * c[i-1]
		}
	}
	return
}

// trimLeadingZeros returns c without its leading zeros, which don't count towards its degree,
// leaving at least one value if c has any
func trimLeadingZeros(c []float64) (trimmed []float64) {
	trimmed = c
	for len(trimmed) > 1 && trimmed[0] == 0 {
		trimmed = trimmed[1:]
	}
	return
}
