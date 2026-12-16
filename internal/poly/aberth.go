package poly

import (
	"math"
	"math/big"
)

// aberth moves z, estimates of every root of a polynomial, onto the roots, at a precision of prec bits,
// by Aberth's method, which finds them all at once.
// Each step is Newton's, corrected for the other estimates so that no two land on the same root:
//
//	step = p/(p′ - p·Σ_(j≠k) 1/(z_k - z_j))
//
// evaluate returns the polynomial and its derivative at a point.
// The roots must be simple, as repeated ones converge slowly.
// It reports whether every estimate reached its own root within the given number of iterations:
// whether Newton's step p/p′, about the distance to the root, became negligible.
// The corrected step can't tell, as it's also small where two estimates are close together but far from a root.
func aberth(z []*bigComplex, evaluate func(*bigComplex) (p, dp *bigComplex), prec uint, iterations int) (converged bool) {
	one := newBigComplex(1, prec)
	sum, t, step := newBigComplex(0, prec), newBigComplex(0, prec), newBigComplex(0, prec)
	for range iterations {
		converged = true
		for k := range z {
			sum.sub(sum, sum)
			for j := range z {
				if j == k {
					continue
				}
				if t.sub(z[k], z[j]); t.isZero() { // two on the same point, so move one off it
					z[k].add(z[k], t.shift(z[k], nudge))
					t.sub(z[k], z[j])
					converged = false
				}
				sum.add(sum, t.quo(one, t))
			}
			p, dp := evaluate(z[k])
			if p.isZero() { // on the root, as closely as this precision can tell
				continue
			}
			if dp.isZero() || t.quo(p, dp).exponent()-z[k].exponent() > negligibleStep {
				converged = false
			}
			step.quo(p, t.sub(dp, t.mul(p, sum)))
			z[k].sub(z[k], step)
		}
		if converged {
			return
		}
	}
	return
}

const (
	// negligibleStep is how small the last steps must be, relative to their root, as a power of 2:
	// far below float64's precision, so the result rounds the same as the exact root.
	negligibleStep = -80
	// nudge is how far to move an estimate off another, relative to its size, as a power of 2.
	nudge = -40
)

// bigComplex is a complex number of big.Floats.
// Each method sets z to its result and returns it, and z may be an argument, same as for big.Float.
type bigComplex struct {
	re, im big.Float
}

func (z *bigComplex) set(x *bigComplex) *bigComplex {
	z.re.Set(&x.re)
	z.im.Set(&x.im)
	return z
}

func (z *bigComplex) add(x, y *bigComplex) *bigComplex {
	z.re.Add(&x.re, &y.re)
	z.im.Add(&x.im, &y.im)
	return z
}

func (z *bigComplex) sub(x, y *bigComplex) *bigComplex {
	z.re.Sub(&x.re, &y.re)
	z.im.Sub(&x.im, &y.im)
	return z
}

func (z *bigComplex) mul(x, y *bigComplex) *bigComplex {
	prec := max(z.re.Prec(), x.re.Prec())
	var rr, ii, ri, ir big.Float
	rr.SetPrec(prec).Mul(&x.re, &y.re)
	ii.SetPrec(prec).Mul(&x.im, &y.im)
	ri.SetPrec(prec).Mul(&x.re, &y.im)
	ir.SetPrec(prec).Mul(&x.im, &y.re)
	z.re.Sub(&rr, &ii)
	z.im.Add(&ri, &ir)
	return z
}

func (z *bigComplex) mulReal(x *bigComplex, y *big.Float) *bigComplex {
	z.re.Mul(&x.re, y)
	z.im.Mul(&x.im, y)
	return z
}

func (z *bigComplex) quo(x, y *bigComplex) *bigComplex {
	prec := max(z.re.Prec(), x.re.Prec())
	var denominator, t big.Float
	denominator.SetPrec(prec).Mul(&y.re, &y.re)
	denominator.Add(&denominator, t.SetPrec(prec).Mul(&y.im, &y.im))
	conj := bigComplex{}
	conj.re.SetPrec(prec).Set(&y.re)
	conj.im.SetPrec(prec).Neg(&y.im)
	z.mul(x, &conj)
	z.re.Quo(&z.re, &denominator)
	z.im.Quo(&z.im, &denominator)
	return z
}

func (z *bigComplex) complex128() complex128 {
	re, _ := z.re.Float64()
	im, _ := z.im.Float64()
	return complex(re, im)
}

// newBigComplex is c at a precision of prec bits
func newBigComplex(c complex128, prec uint) (z *bigComplex) {
	z = &bigComplex{}
	z.re.SetPrec(prec).SetFloat64(real(c))
	z.im.SetPrec(prec).SetFloat64(imag(c))
	return
}

// shift sets z to x·2^n
func (z *bigComplex) shift(x *bigComplex, n int) *bigComplex {
	z.re.SetMantExp(&x.re, n)
	z.im.SetMantExp(&x.im, n)
	return z
}

func (z *bigComplex) isZero() bool {
	return z.re.Sign() == 0 && z.im.Sign() == 0
}

// exponent is the size of z's larger part, as a power of 2, which can be beyond a float64's range
// It's far below any other number's for a z of 0
func (z *bigComplex) exponent() (e int) {
	e = math.MinInt32
	for _, part := range []*big.Float{&z.re, &z.im} {
		if part.Sign() != 0 {
			e = max(e, part.MantExp(nil))
		}
	}
	return
}
