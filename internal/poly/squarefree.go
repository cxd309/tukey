package poly

import (
	"math/big"
	"math/bits"
	"slices"
)

// ratPoly is a polynomial with exact rational coefficients, highest power first.
// Its first coefficient isn't 0, except for the zero polynomial, which is empty.
type ratPoly []*big.Rat

// squareFree splits c into factors whose roots are all simple,
// where factors[i] holds each root that c repeats i + 1 times, by Yun's algorithm.
// c′ has each of c's roots one time fewer, so the greatest common divisor of the two
// holds the repeats, and dividing by it leaves each root once.
// Every step is exact.
func (c ratPoly) squareFree() (factors []ratPoly) {
	if !c.mayRepeat() {
		return []ratPoly{c}
	}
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

// prime is the modulus mayRepeat works in, the largest Mersenne prime that fits a uint64
const prime = 1<<61 - 1

// mayRepeat reports whether c may have a repeated root, where false is certain.
// It runs Euclid's algorithm on c and c′ in whole numbers modulo a prime,
// which stay the size of a uint64, where the exact fractions grow, so if none is found there's none.
// Very rarely, one appears only modulo the prime, and then squareFree's exact gcd settles it.
func (c ratPoly) mayRepeat() (may bool) {
	p, ok := c.modPrime()
	q, okDerivative := c.derivative().modPrime()
	if !ok || !okDerivative {
		return true
	}
	for len(q) > 0 {
		p, q = q, remainderModPrime(p, q)
	}
	return len(p) > 1
}

// modPrime is p's coefficients modulo prime, where a fraction is its numerator times the inverse of its denominator.
// It isn't ok if a denominator has no inverse or the first coefficient becomes 0, which would lower the degree.
func (p ratPoly) modPrime() (reduced []uint64, ok bool) {
	modulus := new(big.Int).SetUint64(prime)
	reduced = make([]uint64, len(p))
	for i, v := range p {
		inverse := new(big.Int).ModInverse(v.Denom(), modulus)
		if inverse == nil {
			return nil, false
		}
		numerator := new(big.Int).Mod(v.Num(), modulus)
		reduced[i] = mulModPrime(numerator.Uint64(), inverse.Uint64())
	}
	return reduced, len(reduced) == 0 || reduced[0] != 0
}

// remainderModPrime is the remainder of p divided by q, modulo prime, without leading zeros
func remainderModPrime(p, q []uint64) (remainder []uint64) {
	remainder = slices.Clone(p)
	modulus := new(big.Int).SetUint64(prime)
	inverse := new(big.Int).ModInverse(new(big.Int).SetUint64(q[0]), modulus).Uint64()
	for len(remainder) >= len(q) {
		ratio := mulModPrime(remainder[0], inverse)
		for i, v := range q {
			remainder[i] = (remainder[i] + prime - mulModPrime(ratio, v)) % prime
		}
		remainder = remainder[1:]
	}
	for len(remainder) > 0 && remainder[0] == 0 {
		remainder = remainder[1:]
	}
	return
}

// mulModPrime is x·y modulo prime for x and y below it
func mulModPrime(x, y uint64) (product uint64) {
	high, low := bits.Mul64(x, y)
	return bits.Rem64(high, low, prime)
}
