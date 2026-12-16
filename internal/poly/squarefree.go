package poly

import "math/big"

// ratPoly is a polynomial with exact rational coefficients, highest power first.
// Its first coefficient isn't 0, except for the zero polynomial, which is empty.
type ratPoly []*big.Rat

// squareFree splits c into factors whose roots are all simple,
// where factors[i] holds each root that c repeats i + 1 times, by Yun's algorithm.
// c′ has each of c's roots one time fewer, so the greatest common divisor of the two
// holds the repeats, and dividing by it leaves each root once.
// Every step is exact.
func (c ratPoly) squareFree() (factors []ratPoly) {
	dc := c.derivative()
	repeats := gcd(c, dc)
	if len(repeats) == 1 { // none
		return []ratPoly{c}
	}
	remaining, _ := c.quoRem(repeats)
	d, _ := dc.quoRem(repeats)
	d = d.sub(remaining.derivative())
	for len(remaining) > 1 {
		factor := gcd(remaining, d)
		factors = append(factors, factor)
		remaining, _ = remaining.quoRem(factor)
		d, _ = d.quoRem(factor)
		d = d.sub(remaining.derivative())
	}
	return
}

// gcd is the greatest common divisor of p and q, by Euclid's algorithm, scaled to start with 1.
func gcd(p, q ratPoly) (divisor ratPoly) {
	for len(q) > 0 {
		_, r := p.quoRem(q)
		p, q = q, r.monic()
	}
	return p.monic()
}

// monic is p divided by its first coefficient.
func (p ratPoly) monic() (scaled ratPoly) {
	scaled = make(ratPoly, len(p))
	for i, v := range p {
		scaled[i] = new(big.Rat).Quo(v, p[0])
	}
	return
}

// derivative is p′.
func (p ratPoly) derivative() (dp ratPoly) {
	for i := 0; i < len(p)-1; i++ {
		power := new(big.Rat).SetInt64(int64(len(p) - 1 - i))
		dp = append(dp, power.Mul(power, p[i]))
	}
	return
}

// sub is p - q.
func (p ratPoly) sub(q ratPoly) (difference ratPoly) {
	n := max(len(p), len(q))
	difference = make(ratPoly, n)
	for i := range difference {
		difference[i] = new(big.Rat)
		if j := i - (n - len(p)); j >= 0 {
			difference[i].Add(difference[i], p[j])
		}
		if j := i - (n - len(q)); j >= 0 {
			difference[i].Sub(difference[i], q[j])
		}
	}
	return difference.trim()
}

// quoRem is p divided by q, as a quotient and a remainder.
func (p ratPoly) quoRem(q ratPoly) (quotient, remainder ratPoly) {
	remainder = make(ratPoly, len(p))
	for i, v := range p {
		remainder[i] = new(big.Rat).Set(v)
	}
	t := new(big.Rat)
	for len(remainder) >= len(q) {
		ratio := new(big.Rat).Quo(remainder[0], q[0])
		quotient = append(quotient, ratio)
		for i, v := range q {
			remainder[i].Sub(remainder[i], t.Mul(ratio, v))
		}
		remainder = remainder[1:]
	}
	return quotient, remainder.trim()
}

// trim is p without leading zeros.
func (p ratPoly) trim() (trimmed ratPoly) {
	trimmed = p
	for len(trimmed) > 0 && trimmed[0].Sign() == 0 {
		trimmed = trimmed[1:]
	}
	return
}
