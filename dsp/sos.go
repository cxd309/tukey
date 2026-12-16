package dsp

import (
	"fmt"
	"slices"

	"github.com/cxd309/tukey/internal/poly"
)

// SOS is a filter as a cascade of second-order sections, applied in order.
// Each row is one section's coefficients, b0, b1, b2, a0, a1, a2, the same layout as SciPy's sos arrays,
// with a0 = 1.
// Its coefficients are dimensionless.
// ZPK's SOS method builds one from a design.
type SOS [][6]float64

// ZPK returns the filter's zeros, poles and gain, e.g. to check that sections from elsewhere are stable,
// as they are if every pole is inside the unit circle.
//
//	f, err := sos.ZPK()
//
// Each zero and pole is the exact root of its section, rounded once, however crowded or repeated.
// A first-order section has a zero and a pole at 0, which cancel, so they're left out.
//
// Units: sos's coefficients are dimensionless
//
// Returns: ErrInvalidSOS for no sections, a section with an a0 that isn't 1, a b0 of 0 or a NaN or infinite coefficient,
// or a zero, pole or gain too large for a float64.
// A b0 of 0 is a delay, which a ZPK can't hold, but BA can.
//
// Equivalent to:
//   - scipy.signal.sos2zpk(sos), which keeps zeros and poles at 0 that cancel,
//     and moves zeros to 0 in a section whose b0 is 1e-14 or less.
//   - matlab sos2zp(sos), which keeps them if there's more than one section
func (s SOS) ZPK() (f ZPK, err error) {
	if err = s.validate(); err != nil {
		return f, err
	}
	gains := make([][]float64, len(s))
	for i, section := range s {
		if section[0] == 0 {
			return ZPK{}, fmt.Errorf("%w: section %d has b0 = 0, a delay, which a ZPK can't hold", ErrInvalidSOS, i)
		}
		f.Zeros = append(f.Zeros, poly.Roots(section[:3])...)
		f.Poles = append(f.Poles, poly.Roots(section[3:])...)
		gains[i] = section[:1]
	}
	f.Gain = poly.Product(gains)[0]

	for slices.Contains(f.Zeros, 0) && slices.Contains(f.Poles, 0) { // a zeros and a pole at 0, which cancel
		zero, pole := slices.Index(f.Zeros, 0), slices.Index(f.Poles, 0)
		f.Zeros = slices.Delete(f.Zeros, zero, zero+1)
		f.Poles = slices.Delete(f.Poles, pole, pole+1)
	}

	if err = f.validate(); err != nil {
		return ZPK{}, fmt.Errorf("%w: %v", ErrInvalidSOS, err)
	}
	return
}

// BA returns the filter's transfer-function coefficients, b over a, with a[0] = 1.
// They're the products of the sections' coefficients, each rounded once from its exact value.
// As the order rises or the band narrows, even that rounding changes the filter,
// so keep the sections to filter with, and use b and a only where they're needed.
//
//	b, a, err := sos.BA()
//
// b and a are the same length, without the zeros that a first-order section would leave at the end of both.
//
// Units: b and a are dimensionless
//
// Returns: ErrInvalidSOS for no sections, a section with an a0 that isn't 1 or a NaN or infinite coefficnet,
// or a b or a too large for a float64.
//
// Equivalent to:
//   - scipy.signal.sos2tf(sos), which keeps the zeros at the end, and drops any at the start of b, which are a delay
//   - matlab sos2tf(sos), which keeps the zeros at the end if there's only one section
func (s SOS) BA() (b, a []float64, err error) {
	if err = s.validate(); err != nil {
		return nil, nil, err
	}
	numerators, denominators := make([][]float64, len(s)), make([][]float64, len(s))
	for i, section := range s {
		numerators[i], denominators[i] = section[:3], section[3:]
	}
	b, a = poly.Product(numerators), poly.Product(denominators)
	if !allFinite(b) || !allFinite(a) {
		return nil, nil, fmt.Errorf("%w: b or a is too large for a float64", ErrInvalidSOS)
	}

	n := len(b)
	for b[n-1] == 0 && a[n-1] == 0 { // a first-order section's b2 and a2
		n--
	}
	return b[:n], a[:n], nil
}

// validate returns ErrInvalidSOS unless there's at least one section,
// and every section has a0 = 1 and is finite.
// SciPy's sosfilt checks the first two.
func (s SOS) validate() (err error) {
	if len(s) == 0 {
		return fmt.Errorf("%w: no sections", ErrInvalidSOS)
	}
	for i, section := range s {
		if section[3] != 1 {
			return fmt.Errorf("%w: section %d has a0 = %v, and every section's a0 must be 1", ErrInvalidSOS, i, section[3])
		}
		if !allFinite(section[:]) {
			return fmt.Errorf("%w: section %d must be finite", ErrInvalidSOS, i)
		}
	}
	return
}

// toCascade validates the sections and returns them as a cascade.
func (s SOS) toCascade() (c cascade, err error) {
	if err = s.validate(); err != nil {
		return nil, err
	}
	c = make(cascade, len(s))
	for i, section := range s {
		if c[i], err = newDigitalFilter(section[:3], section[3:]); err != nil {
			return nil, err
		}
	}
	return
}

// ntaps is SciPy's tap count for sosfiltfilt's default padding:
// 2·sections + 1, less 1 for each first-order section, whose b2 and a2 are both 0.
func (s SOS) ntaps() (n int) {
	zeroB2, zeroA2 := 0, 0
	for _, section := range s {
		if section[2] == 0 {
			zeroB2++
		}
		if section[5] == 0 {
			zeroA2++
		}
	}
	n = 2*len(s) + 1 - min(zeroB2, zeroA2)
	return
}

// size is the filter's size for its padding length:
// SciPy's ntaps, and MATLAB's order summed over the sections.
func (s SOS) size() (size filterSize) {
	size.ntaps = s.ntaps()
	for _, section := range s {
		size.order += effectiveOrder(section[:3], section[3:])
	}
	return
}
