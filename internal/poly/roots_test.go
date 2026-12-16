package poly

import (
	"cmp"
	"fmt"
	"math"
	"math/big"
	"math/cmplx"
	"math/rand"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestRootsByHand(t *testing.T) {
	root3 := math.Sqrt(3)
	for _, c := range []struct {
		name string
		c    []float64
		want []complex128
	}{
		{"a constant", []float64{5}, nil},
		{"one root", []float64{2, -3}, []complex128{1.5}},
		{"two real", []float64{2, -6, 4}, []complex128{1, 2}},
		{"a pair", []float64{1, -2, 5}, []complex128{1 - 2i, 1 + 2i}},
		{"a pair with no real part", []float64{1, 0, 1}, []complex128{-1i, 1i}},
		{"a repeated pair", []float64{1, 0, 2, 0, 1}, []complex128{-1i, -1i, 1i, 1i}},
		{"three times over", []float64{1, 3, 3, 1}, []complex128{-1, -1, -1}},
		{"roots at 0", []float64{2, -2, 0, 0}, []complex128{0, 0, 1}},
		{"only roots at 0", []float64{3, 0, 0}, []complex128{0, 0}},
		{"cube roots of 8", []float64{1, 0, 0, -8}, []complex128{complex(-1, -root3), complex(-1, root3), 2}},
		// the smaller is 1e-10, where (-b - √(b² - 4ac))/2a gives 0 to float64
		{"far apart", []float64{1, -1e10, 1}, []complex128{1e-10, 1e10}},
		// one coefficient's last bit moves a double root by half the digits: 1 ± j·2^-26
		{"a last bit from double", []float64{1, -2, 1 + 0x1p-52}, []complex128{complex(1, -0x1p-26), complex(1, 0x1p-26)}},
	} {
		assert.Equal(t, c.want, Roots(c.c), c.name)
	}
}

// Roots that are small multiples of 1/4 have exact coefficients, so they come back exactly, however often they repeat.
func TestRootsFindsExactRepeats(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for range 500 {
		var want []complex128
		for range 1 + rng.Intn(4) {
			root := complex(float64(rng.Intn(17)-8)/4, float64(rng.Intn(5))/4)
			for range 1 + rng.Intn(3) {
				want = append(want, root)
				if imag(root) != 0 {
					want = append(want, cmplx.Conj(root))
				}
			}
		}
		if len(want) > 10 { // past this the coefficients may not be exact
			continue
		}
		slices.SortFunc(want, func(x, y complex128) int {
			return cmp.Or(cmp.Compare(real(x), real(y)), cmp.Compare(imag(x), imag(y)))
		})
		c, err := RealCoeffs(FromRoots(want))
		require.NoError(t, err)
		require.Equal(t, want, Roots(c))
	}
}

// Multiplied out at high precision, the roots give back every coefficient to a float64's rounding,
// relative to the sizes multiplied, and complex roots are in exact pairs.
func TestRootsMultiplyOutToTheCoefficients(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	for i := range 600 {
		c := make([]float64, 2+rng.Intn(8))
		for k := range c {
			switch i % 3 {
			case 0: // small integers, which often repeat a root
				c[k] = float64(rng.Intn(5) - 2)
			case 1: // very different sizes
				c[k] = rng.NormFloat64() * math.Exp(10*rng.NormFloat64())
			case 2: // nearly all equal
				c[k] = 1 + 1e-12*rng.NormFloat64()
			}
		}
		if c[0] == 0 {
			c[0] = 1
		}
		roots := Roots(c)
		require.Len(t, roots, len(c)-1)
		assertPaired(t, roots)
		product, sizes := multiplyOut(roots)
		for k := range c {
			want := new(big.Float).SetPrec(400).Quo(big.NewFloat(c[k]), big.NewFloat(c[0]))
			diff, _ := want.Sub(want, &product[k].re).Float64()
			size, _ := sizes[k].re.Float64()
			require.LessOrEqual(t, math.Abs(diff), 2e-15*size, "%v [%d]", c, k)
		}
	}
}

// assertPaired checks that every complex root's conjugate is there as many times.
func assertPaired(t *testing.T, roots []complex128) {
	t.Helper()
	count := map[complex128]int{}
	for _, r := range roots {
		count[r]++
	}
	for r, n := range count {
		assert.Equal(t, n, count[cmplx.Conj(r)], "%v in %v", r, roots)
	}
}

// multiplyOut is Π(z - r) at 400 bits, and Π(z + |r|), the size of what each coefficient sums.
func multiplyOut(roots []complex128) (product, sizes []*bigComplex) {
	expand := func(root func(r complex128) complex128) (c []*bigComplex) {
		c = []*bigComplex{newBigComplex(1, 400)}
		for _, r := range roots {
			c = append(c, newBigComplex(0, 400))
			for k := len(c) - 1; k > 0; k-- {
				term := newBigComplex(0, 400)
				c[k].sub(c[k], term.mul(c[k-1], newBigComplex(root(r), 400)))
			}
		}
		return
	}
	product = expand(func(r complex128) complex128 { return r })
	sizes = expand(func(r complex128) complex128 { return complex(-cmplx.Abs(r), 0) })
	return
}

// Coefficients over a float64's whole range have roots beyond it, which round to infinity or 0.
func TestRootsOfExtremeCoefficients(t *testing.T) {
	assert.Equal(t, []complex128{complex(math.Inf(-1), 0)}, Roots([]float64{1e-300, 1e300}))

	rng := rand.New(rand.NewSource(3))
	for range 60 {
		c := make([]float64, 2+rng.Intn(6))
		for k := range c {
			c[k] = math.Ldexp(1+rng.Float64(), rng.Intn(2000)-1000)
		}
		assert.Len(t, Roots(c), len(c)-1, "%v", c)
	}
}

func TestRootsLeavesCoefficientsUnmodified(t *testing.T) {
	c := []float64{2, -6, 4, 0}
	Roots(c)
	assert.Equal(t, []float64{2, -6, 4, 0}, c)
}

func BenchmarkRoots(b *testing.B) {
	rng := rand.New(rand.NewSource(4))
	for _, order := range []int{4, 8, 16, 32, 64} {
		c := make([]float64, order+1)
		for i := range c {
			c[i] = rng.NormFloat64()
		}
		b.Run(fmt.Sprintf("order=%d", order), func(b *testing.B) {
			for range b.N {
				Roots(c)
			}
		})
	}
}
