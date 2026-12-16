package dsp

import (
	"math"
	"math/big"
	"math/cmplx"
	"math/rand"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// evalPoly is the polynomial with coefficients c, highest power first, at x.
func evalPoly(c []float64, x complex128) (y complex128) {
	for _, v := range c {
		y = y*x + complex(v, 0)
	}
	return
}

// The transform's definition: the digital filter's response at z
// is the analog filter's at s = 2·fs·(z - 1)/(z + 1), for any z.
// On the unit circle that's s = j·2·fs·tan(ω/2), the warped frequency.
func TestBilinearIsTheAnalogFilterAtS(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	coefficients := func(n int) (c []float64) {
		c = make([]float64, n)
		for i := range c {
			c[i] = rng.NormFloat64()
		}
		return
	}
	for range 500 {
		b, a := coefficients(1+rng.Intn(5)), coefficients(1+rng.Intn(5)) // either may be the longer
		fs := math.Exp(rng.NormFloat64())
		bz, az, err := Bilinear(b, a, fs)
		require.NoError(t, err)
		require.Len(t, bz, max(len(b), len(a)))
		require.Len(t, az, len(bz))
		require.Equal(t, 1.0, az[0])

		for _, z := range []complex128{1, cmplx.Rect(1, 0.3), cmplx.Rect(1, 2), cmplx.Rect(0.5, 1), 3} {
			s := complex(2*fs, 0) * (z - 1) / (z + 1)
			// cross-multiplied, so a pole near z is no harder than anywhere else
			left := evalPoly(bz, z) * evalPoly(a, s)
			right := evalPoly(az, z) * evalPoly(b, s)
			scale := sumAbs(bz)*evalAbs(a, s) + sumAbs(az)*evalAbs(b, s)
			scale *= math.Pow(max(1, cmplx.Abs(z)), float64(len(bz)-1))
			assert.LessOrEqual(t, cmplx.Abs(left-right), 1e-13*scale, "b %v a %v fs %g z %v", b, a, fs, z)
		}
	}
}

// evalAbs is the most the polynomial c can be at any point as far from 0 as x.
func evalAbs(c []float64, x complex128) (y float64) {
	for _, v := range c {
		y = y*cmplx.Abs(x) + math.Abs(v)
	}
	return
}

// By hand, at fs = 1, so s = 2(z - 1)/(z + 1):
// s + 3 becomes (z + 1)(5z + 1), and s² + 2s + 5 becomes 13z² + 2z + 5.
func TestBilinearByHand(t *testing.T) {
	bz, az, err := Bilinear([]float64{1, 3}, []float64{1, 2, 5}, 1)
	require.NoError(t, err)
	assert.InDeltaSlice(t, []float64{5.0 / 13, 6.0 / 13, 1.0 / 13}, bz, 1e-16)
	assert.InDeltaSlice(t, []float64{1, 2.0 / 13, 5.0 / 13}, az, 1e-16)
}

// 1/s is the trapezium rule, y[n] = y[n-1] + (x[n] + x[n-1])/(2·fs),
// and s, whose b is the longer, its inverse.
func TestBilinearIntegratesAndDifferentiates(t *testing.T) {
	bz, az, err := Bilinear([]float64{1}, []float64{1, 0}, 100)
	require.NoError(t, err)
	assert.Equal(t, []float64{0.005, 0.005}, bz)
	assert.Equal(t, []float64{1, -1}, az)

	bz, az, err = Bilinear([]float64{1, 0}, []float64{1}, 100)
	require.NoError(t, err)
	assert.Equal(t, []float64{200, -200}, bz)
	assert.Equal(t, []float64{1, 1}, az)
}

// Scaling b and a together changes nothing, and nor do leading zeros, which add no powers of s.
func TestBilinearIgnoresLeadingZeros(t *testing.T) {
	bz, az, err := Bilinear([]float64{4}, []float64{1, 2, 4}, 5)
	require.NoError(t, err)
	gotB, gotA, err := Bilinear([]float64{0, 0, 0, 0, 8}, []float64{0, 2, 4, 8}, 5)
	require.NoError(t, err)
	assert.Equal(t, bz, gotB)
	assert.Equal(t, az, gotA)

	// a b of 0 is a filter that gives 0
	bz, _, err = Bilinear([]float64{0, 0}, []float64{1, 2, 4}, 5)
	require.NoError(t, err)
	assert.Equal(t, []float64{0, 0, 0}, bz)
}

// A low cutoff at a high fs gives a tiny b, which still sets the gain at DC:
// four lags of τ, 1/(τs + 1)^4, have a gain of 1 there.
func TestBilinearKeepsTinyCoefficients(t *testing.T) {
	tau := 0.1
	a := []float64{tau * tau * tau * tau, 4 * tau * tau * tau, 6 * tau * tau, 4 * tau, 1}
	bz, _, err := Bilinear([]float64{1}, a, 48000)
	require.NoError(t, err)
	require.Len(t, bz, 5)
	assert.Less(t, bz[0], 1e-14)
	for i, binomial := range []float64{1, 4, 6, 4, 1} {
		assert.InEpsilon(t, binomial*bz[0], bz[i], 1e-15, "bz[%d]", i)
	}
}

func TestBilinearLeavesInputsUnmodified(t *testing.T) {
	b, a := []float64{0, 1, 3}, []float64{0, 2, 2, 5}
	wantB, wantA := slices.Clone(b), slices.Clone(a)
	bz, az, err := Bilinear(b, a, 10)
	require.NoError(t, err)
	assert.Equal(t, wantB, b)
	assert.Equal(t, wantA, a)

	bz[0], az[0] = 99, 99
	assert.Equal(t, wantB, b)
	assert.Equal(t, wantA, a)
}

func TestBilinearInvalid(t *testing.T) {
	one, lag := []float64{1}, []float64{0.1, 1}
	nan, inf := math.NaN(), math.Inf(1)
	for _, c := range []struct {
		name string
		b, a []float64
		fs   float64
		want error
	}{
		{"zero fs", one, lag, 0, ErrInvalidParameter},
		{"negative fs", one, lag, -1, ErrInvalidParameter},
		{"NaN fs", one, lag, nan, ErrInvalidParameter},
		{"infinite fs", one, lag, inf, ErrInvalidParameter},
		{"empty b", nil, lag, 1, ErrInvalidCoefficients},
		{"empty a", one, nil, 1, ErrInvalidCoefficients},
		{"a all 0", one, []float64{0, 0}, 1, ErrInvalidCoefficients},
		{"NaN in b", []float64{nan}, lag, 1, ErrInvalidCoefficients},
		{"infinity in a", one, []float64{1, inf}, 1, ErrInvalidCoefficients},
		{"pole at 2·fs", one, []float64{1, -2}, 1, ErrInvalidCoefficients},
		{"overflow", one, append([]float64{1}, make([]float64, 60)...), 1e8, ErrInvalidCoefficients},
	} {
		bz, az, err := Bilinear(c.b, c.a, c.fs)
		assert.ErrorIs(t, err, c.want, c.name)
		assert.Nil(t, bz, c.name)
		assert.Nil(t, az, c.name)
	}
}

// (z + 1)^n has the binomial coefficients, (z - 1)^n the same with alternating signs,
// and (z - 1)^n·(z + 1)^n is (z² - 1)^n, all exact up to order 56.
func TestBilinearBasis(t *testing.T) {
	binomial := func(n, k int) (v float64) {
		v, _ = new(big.Float).SetInt(new(big.Int).Binomial(int64(n), int64(k))).Float64()
		return
	}
	for _, n := range []int{0, 1, 2, 7, 28, 56} {
		plus, minus := bilinearBasis(0, n), bilinearBasis(n, 0)
		require.Len(t, plus, n+1)
		require.Len(t, minus, n+1)
		sign := 1.0
		for k := range plus {
			assert.Equal(t, binomial(n, k), plus[k], "(z + 1)^%d [%d]", n, k)
			assert.Equal(t, sign*binomial(n, k), minus[k], "(z - 1)^%d [%d]", n, k)
			sign = -sign
		}
	}
	for _, n := range []int{1, 2, 7, 28} {
		both := bilinearBasis(n, n)
		sign := 1.0
		for k := 0; k <= n; k++ {
			assert.Equal(t, sign*binomial(n, k), both[2*k], "(z² - 1)^%d [%d]", n, 2*k)
			if k < n {
				assert.Zero(t, both[2*k+1], "(z² - 1)^%d [%d]", n, 2*k+1)
			}
			sign = -sign
		}
	}
}

// Without its own check, a pole at 2·fs would be reported as an overflow.
func TestBilinearNamesThePole(t *testing.T) {
	_, _, err := Bilinear([]float64{1}, []float64{1, -20}, 10)
	assert.ErrorContains(t, err, "pole at s = 2·fs = 20")
}

func TestTrimLeadingZeros(t *testing.T) {
	assert.Equal(t, []float64{1, 0, 2}, trimLeadingZeros([]float64{0, 0, 1, 0, 2}))
	assert.Equal(t, []float64{0}, trimLeadingZeros([]float64{0, 0}))
	assert.Empty(t, trimLeadingZeros(nil))
}
