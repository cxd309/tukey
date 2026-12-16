package poly

import (
	"cmp"
	"fmt"
	"math"
	"math/big"
	"math/cmplx"
	"slices"
)

// Roots returns every root of the polynomial with coefficients c, highest power first,
// each rounded once from its exact value, sorted by real part then imaginary part.
// A root that repeats is given that many times, and complex roots come in exact conjugate pairs.
// c must be finite, and its first coefficient not 0.
//
// Crowded roots are far more sensitive than the coefficients,
// so a float64 method, like the eigenvalues numpy.roots uses, can lose half their digits or more.
// Here every float64 coefficient is taken as the exact rational number it is:
// repeated roots are separated in rational arithmetic,
// and the rest found in big.Float, at increasing precision until they round the same twice.
func Roots(c []float64) (roots []complex128) {
	n := len(c)
	for n > 1 && c[n-1] == 0 { // each 0 at the end is a root at 0
		roots = append(roots, 0)
		n--
	}
	exact := make(ratPoly, n)
	for i := range exact {
		exact[i] = new(big.Rat).SetFloat64(c[i])
	}
	for i, factor := range exact.squareFree() {
		for _, r := range factor.simpleRoots() {
			roots = append(roots, slices.Repeat([]complex128{r}, i+1)...)
		}
	}
	slices.SortFunc(roots, func(x, y complex128) int {
		return cmp.Or(cmp.Compare(real(x), real(y)), cmp.Compare(imag(x), imag(y)))
	})
	return
}

const (
	rootsFirstPrec  = 128     // bits, doubled each round
	rootsLastPrec   = 1 << 16 // past this the roots have failed to settle, which is a bug
	rootsIterations = 100     // each round's limit, where a round that meets it only passes on better estimates
)

// simpleRoots returns p's roots, which must all be simple and not 0, each rounded once.
// Each round starts from the last one's roots, with twice the precision.
// The first may not be enough to tell crowded roots apart,
// so the answer is the first that two rounds agree on.
func (p ratPoly) simpleRoots() (roots []complex128) {
	if len(p) == 1 {
		return nil
	}
	estimates := p.startingEstimates()
	for prec := uint(rootsFirstPrec); prec <= rootsLastPrec; prec *= 2 {
		z := make([]*bigComplex, len(estimates))
		for k := range z {
			z[k] = newBigComplex(0, prec).set(estimates[k])
		}
		converged := aberth(z, p.evaluator(prec), prec, rootsIterations)
		rounded := make([]complex128, len(z))
		for k := range z {
			rounded[k] = z[k].round(prec)
		}
		if converged && slices.Equal(rounded, roots) {
			return
		}
		roots, estimates = rounded, z
	}
	panic(fmt.Sprintf("poly: roots of order %d didn't settle", len(p)-1))
}

// startingEstimates is an estimate for each of p's roots, about the right size.
// Where roots differ greatly in size, two coefficients i < j dominate p between them,
// and j - i of the roots have a size near |p_j/p_i|^(1/(j-i)).
// Those coefficients are the corners of the upper convex hull of log|p| against position, Bini's method.
// Each group of roots starts spread round a circle of its size,
// turned off the real axis, as estimates symmetric about it would stay so.
func (p ratPoly) startingEstimates() (z []*bigComplex) {
	sizes := make([]float64, len(p)) // log2|p|, as the values can be beyond a float64's range
	for i, v := range p {
		mantissa := new(big.Float)
		exponent := new(big.Float).SetRat(v).MantExp(mantissa)
		m, _ := mantissa.Float64()
		sizes[i] = float64(exponent) + math.Log2(math.Abs(m)) // -Inf for a 0
	}
	for i := 0; i < len(p)-1; {
		corner, slope := i, math.Inf(-1)
		for j := i + 1; j < len(p); j++ {
			if s := (sizes[j] - sizes[i]) / float64(j-i); s >= slope {
				corner, slope = j, s
			}
		}
		whole, fraction := math.Modf(slope)
		for k := range corner - i {
			angle := 2*math.Pi*float64(k)/float64(corner-i) + 0.4 + float64(i)
			estimate := newBigComplex(cmplx.Rect(math.Exp2(fraction), angle), rootsFirstPrec)
			z = append(z, estimate.shift(estimate, int(whole)))
		}
		i = corner
	}
	return
}

// evaluator returns a function giving p and p′ at a point, by Horner's method at a precision of prec bits.
func (p ratPoly) evaluator(prec uint) (evaluate func(z *bigComplex) (value, slope *bigComplex)) {
	c := make([]*big.Float, len(p))
	for i, v := range p {
		c[i] = new(big.Float).SetPrec(prec).SetRat(v)
	}
	return func(z *bigComplex) (value, slope *bigComplex) {
		value, slope = newBigComplex(0, prec), newBigComplex(0, prec)
		for _, v := range c {
			slope.add(slope.mul(slope, z), value)
			value.mul(value, z)
			value.re.Add(&value.re, v)
		}
		return
	}
}

// round is z as a complex128,
// with a real or imaginary part that's only rounding error at a precision of prec bits made exactly 0.
func (z *bigComplex) round(prec uint) (rounded complex128) {
	re, im := z.re, z.im
	noise := -int(prec) / 2 // relative, in powers of 2
	switch {
	case im.Sign() == 0 || re.Sign() == 0:
	case im.MantExp(nil)-re.MantExp(nil) < noise:
		im.SetInt64(0)
	case re.MantExp(nil)-im.MantExp(nil) < noise:
		re.SetInt64(0)
	}
	return (&bigComplex{re: re, im: im}).complex128()
}
