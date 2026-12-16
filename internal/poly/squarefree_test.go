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

// Modulo a prime, c and c′ share a factor exactly when their greatest common divisor says so.
func TestMayRepeatAgreesWithGCD(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	repeats := 0
	for i := range 2000 {
		p := rationals(1 + rng.Int63n(3))
		for range 1 + rng.Intn(6) {
			p = append(p, big.NewRat(rng.Int63n(7)-3, 1<<rng.Intn(3)))
		}
		if i%2 == 0 { // give it a repeated root
			twice := rationals(1+rng.Int63n(3), rng.Int63n(7)-3)
			p = p.times(twice).times(twice)
		}
		want := len(gcd(p, p.derivative())) > 1
		require.Equal(t, want, p.mayRepeat(), "%v", p)
		if want {
			repeats++
		}
	}
	assert.Greater(t, repeats, 900) // enough of each
	assert.Less(t, repeats, 1100)
}

// Where the prime itself gets in the way, the answer is that c may repeat, and squareFree still gets it right.
func TestMayRepeatIsTrueWhenUnsure(t *testing.T) {
	for _, c := range []struct {
		name string
		p    ratPoly
	}{
		{"a first coefficient that becomes 0", rationals(prime, 1, 1)},
		{"a denominator with no inverse", ratPoly{big.NewRat(1, 1), big.NewRat(1, prime), big.NewRat(1, 1)}},
		{"roots that are only equal modulo the prime", rationals(1, prime, 0)}, // 0 and -prime
	} {
		assert.True(t, c.p.mayRepeat(), c.name)
		factors := c.p.squareFree()
		require.Len(t, factors, 1, c.name)
		assertSamePoly(t, c.p, factors[0], c.name)
	}
}

func TestMulModPrime(t *testing.T) {
	assert.Equal(t, uint64(1), mulModPrime(prime-1, prime-1)) // (-1)²
	rng := rand.New(rand.NewSource(3))
	for range 100 {
		x, y := rng.Int63n(prime), rng.Int63n(prime)
		want := new(big.Int).Mul(big.NewInt(x), big.NewInt(y))
		want.Mod(want, big.NewInt(prime))
		assert.Equal(t, want.Uint64(), mulModPrime(uint64(x), uint64(y)))
	}
}
