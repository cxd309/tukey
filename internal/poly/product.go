package poly

import "math/big"

// Product multiplies polynomials together, each given by its coefficients, highest power first.
// Each coefficient of the product is rounded once from its exact value, and is infinite if it's too large for a float64.
// Every factor must have at least one coefficient, and they must all be finite.
func Product(factors [][]float64) (product []float64) {
	exact := newRatPoly([]float64{1})
	for _, factor := range factors {
		exact = exact.times(newRatPoly(factor))
	}
	product = make([]float64, len(exact))
	for i, c := range exact {
		product[i], _ = c.Float64()
	}
	return
}

// newRatPoly is the polynomial with coefficients c, each taken as the exact rational number it is.
func newRatPoly(c []float64) (p ratPoly) {
	p = make(ratPoly, len(c))
	for i, v := range c {
		p[i] = new(big.Rat).SetFloat64(v)
	}
	return
}

// times is p·q, neither of which can be empty.
func (p ratPoly) times(q ratPoly) (product ratPoly) {
	product = make(ratPoly, len(p)+len(q)-1)
	for i := range product {
		product[i] = new(big.Rat)
	}
	for i := range p {
		for j := range q {
			product[i+j].Add(product[i+j], new(big.Rat).Mul(p[i], q[j]))
		}
	}
	return
}
