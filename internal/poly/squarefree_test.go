package poly

import (
	"math/big"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// rationals is the polynomial with integer coefficients c, highest power first.
func rationals(c ...int64) (p ratPoly) {
	for _, v := range c {
		p = append(p, new(big.Rat).SetInt64(v))
	}
	return
}

// times is p·q.
func (p ratPoly) times(q ratPoly) (product ratPoly) {
	if len(p) == 0 || len(q) == 0 {
		return nil
	}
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

func assertSamePoly(t *testing.T, want, got ratPoly, name string) {
	t.Helper()
	require.Len(t, got, len(want), name)
	for i := range want {
		assert.Zero(t, want[i].Cmp(got[i]), "%s[%d]: got %v, want %v", name, i, got[i], want[i])
	}
}

// (z + 1)³·(z - 2)²·(z - 5) splits into its roots by how often they repeat.
func TestSquareFreeSplitsByRepeats(t *testing.T) {
	once, twice, thrice := rationals(1, -5), rationals(1, -2), rationals(1, 1)
	p := once.times(twice).times(twice).times(thrice).times(thrice).times(thrice)
	factors := p.squareFree()
	require.Len(t, factors, 3)
	assertSamePoly(t, once, factors[0], "once")
	assertSamePoly(t, twice, factors[1], "twice")
	assertSamePoly(t, thrice, factors[2], "three times")
}

// A count that no root has gives a factor of 1, so the index still says how often.
func TestSquareFreeSkipsACount(t *testing.T) {
	thrice := rationals(1, 1)
	factors := thrice.times(thrice).times(thrice).squareFree()
	require.Len(t, factors, 3)
	assertSamePoly(t, rationals(1), factors[0], "once")
	assertSamePoly(t, rationals(1), factors[1], "twice")
	assertSamePoly(t, thrice, factors[2], "three times")
}

func TestSquareFreeWithoutRepeats(t *testing.T) {
	for _, p := range []ratPoly{rationals(3, -9, 6), rationals(4, 1), rationals(7)} {
		factors := p.squareFree()
		require.Len(t, factors, 1)
		assertSamePoly(t, p, factors[0], "p")
	}
}

func TestGCD(t *testing.T) {
	shared := rationals(1, 2, 5)
	p, q := rationals(3, 1).times(shared), rationals(2, -7).times(shared)
	assertSamePoly(t, shared, gcd(p, q), "gcd")
	assertSamePoly(t, rationals(1), gcd(rationals(1, 1), rationals(1, 2)), "nothing shared")
}

func TestDerivative(t *testing.T) {
	assertSamePoly(t, rationals(6, -2, 5), rationals(2, -1, 5, 9).derivative(), "derivative")
	assert.Empty(t, rationals(3).derivative())
}

func TestRatPolySub(t *testing.T) {
	assertSamePoly(t, rationals(1, 1, 0), rationals(1, 2, 3).sub(rationals(1, 3)), "shorter q")
	assertSamePoly(t, rationals(-1, -1, 0), rationals(1, 3).sub(rationals(1, 2, 3)), "shorter p")
	assertSamePoly(t, rationals(2), rationals(1, 2, 3).sub(rationals(1, 2, 1)), "leading powers cancel")
	assert.Empty(t, rationals(1, 2).sub(rationals(1, 2)))
}

// p = q·quotient + remainder, with a remainder of lower degree than q.
func TestQuoRem(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	random := func() (p ratPoly) {
		p = rationals(1 + rng.Int63n(9))
		for range rng.Intn(6) {
			p = append(p, big.NewRat(rng.Int63n(19)-9, 1+rng.Int63n(5)))
		}
		return
	}
	for range 200 {
		p, q := random(), random()
		quotient, remainder := p.quoRem(q)
		assert.Less(t, len(remainder), len(q))
		// p - q·quotient - remainder is 0
		assert.Empty(t, p.sub(q.times(quotient)).sub(remainder))
	}
}
