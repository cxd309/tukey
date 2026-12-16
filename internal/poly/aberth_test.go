package poly

import (
	"math/big"
	"math/cmplx"
	"testing"

	"github.com/stretchr/testify/assert"
)

// estimatesOf is each of c at 128 bits.
func estimatesOf(c ...complex128) (z []*bigComplex) {
	for _, v := range c {
		z = append(z, newBigComplex(v, 128))
	}
	return
}

// z³ - 6z² + 11z - 6 is (z - 1)(z - 2)(z - 3), and each root is found once.
func TestAberthFindsEveryRoot(t *testing.T) {
	z := estimatesOf(0.5+1i, -1+0.3i, 4-2i)
	assert.True(t, aberth(z, rationals(1, -6, 11, -6).evaluator(128), 128, 50))
	found := map[complex128]bool{}
	for _, v := range z {
		found[v.round(128)] = true
	}
	assert.Equal(t, map[complex128]bool{1: true, 2: true, 3: true}, found)
}

// Two estimates that start the same are pushed apart.
func TestAberthSeparatesSharedEstimates(t *testing.T) {
	z := estimatesOf(0.3+0.2i, 0.3+0.2i)
	assert.True(t, aberth(z, rationals(1, 0, -1).evaluator(128), 128, 200))
	assert.InDelta(t, 2, cmplx.Abs(z[0].complex128()-z[1].complex128()), 1e-15)
}

// Two estimates very close together take tiny steps, but that isn't reaching a root.
func TestAberthIsntFooledByCloseEstimates(t *testing.T) {
	z := estimatesOf(0.3+0.2i, 0.3+0.2i)
	z[1].add(z[1], newBigComplex(0x1p-100, 128))
	assert.False(t, aberth(z, rationals(1, 0, -1).evaluator(128), 128, 1))
}

// Two estimates both on one root are moved until they have one each.
func TestAberthSeparatesEstimatesOnARoot(t *testing.T) {
	z := estimatesOf(1, 1)
	assert.True(t, aberth(z, rationals(1, 0, -1).evaluator(128), 128, 200))
	assert.InDelta(t, 2, cmplx.Abs(z[0].complex128()-z[1].complex128()), 1e-15)
}

func TestAberthReportsNotConverging(t *testing.T) {
	assert.False(t, aberth(estimatesOf(100+1i, -100+1i), rationals(1, 0, -1).evaluator(128), 128, 2))
}

func TestBigComplexShiftAndExponent(t *testing.T) {
	z := newBigComplex(3-0.5i, 128)
	assert.Equal(t, 2, z.exponent()) // 3 = 0.75·2²
	assert.Equal(t, 12-2i, newBigComplex(0, 128).shift(z, 2).complex128())
	assert.Equal(t, 5002, newBigComplex(0, 128).shift(z, 5000).exponent()) // beyond a float64

	zero := newBigComplex(0, 128)
	assert.True(t, zero.isZero())
	assert.False(t, newBigComplex(1i, 128).isZero())
	assert.Less(t, zero.exponent(), newBigComplex(0, 128).shift(z, -5000).exponent())
}

// A part that's only rounding error becomes 0, and a small part that's real stays.
func TestBigComplexRound(t *testing.T) {
	tiny := newBigComplex(1, 128)
	tiny.im = *new(big.Float).SetMantExp(big.NewFloat(1), -100)
	assert.Equal(t, 1+0i, tiny.round(128))
	assert.Equal(t, complex(1, 0x1p-100), tiny.round(256))

	tiny.re, tiny.im = tiny.im, tiny.re
	assert.Equal(t, 1i, tiny.round(128))
	assert.Equal(t, complex(0x1p-100, 1), tiny.round(256))
}
