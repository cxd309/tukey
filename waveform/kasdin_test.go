package waveform

import (
	"math"
	"math/big"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// exactPrecision is the bits of mantissa the references carry, far beyond float64's 53,
// so their own rounding is negligible and they stand in for the exact values.
const exactPrecision = 256

// At these alphas the coefficients have closed forms that float64 holds exactly.
// alpha = 2 gives a random walk, alpha = -2 a first difference, and alpha = 0 passes the noise through.
// alpha = 1 and -1 give the binomial series of (1 - z^-1)^(-1/2) and (1 - z^-1)^(1/2).
func TestKasdinCoefficientsClosedForms(t *testing.T) {
	ones := make([]float64, 1000)
	for k := range ones {
		ones[k] = 1
	}
	difference := make([]float64, 1000)
	difference[0], difference[1] = 1, -1
	identity := make([]float64, 1000)
	identity[0] = 1
	tests := []struct {
		alpha float64
		want  []float64
	}{
		{2, ones},
		{-2, difference},
		{0, identity},
		{1, []float64{1, 1. / 2, 3. / 8, 5. / 16, 35. / 128, 63. / 256, 231. / 1024, 429. / 2048}},
		{-1, []float64{1, -1. / 2, -1. / 8, -1. / 16, -5. / 128, -7. / 256, -21. / 1024, -33. / 2048}},
	}
	for _, test := range tests {
		assert.Equal(t, test.want, kasdinCoefficients(test.alpha, len(test.want)), "alpha %g", test.alpha)
	}
}

// Every one of 2^20 coefficients is within 1 ULP of exact, as the doc says.
// Measured: every one is the exact value rounded to nearest, at each alpha here.
func TestKasdinCoefficientsExact(t *testing.T) {
	const m = 1 << 20
	for _, alpha := range []float64{-1.5, -0.5, 0.1, 0.5, 1.5, 1.9} {
		h := kasdinCoefficients(alpha, m)
		want := exactCoefficients(alpha, m)
		worst := 0.0
		for k := range h {
			exact, _ := want[k].Float64()
			worst = max(worst, math.Abs(h[k]-exact)/ulp(exact))
		}
		assert.LessOrEqual(t, worst, 1.0, "alpha %g", alpha)
	}
}

func TestKasdinCoefficientsShort(t *testing.T) {
	assert.Empty(t, kasdinCoefficients(1, 0))
	assert.Equal(t, []float64{1}, kasdinCoefficients(1, 1))
}

// At alpha = 0, and for no samples, the noise is returned as it is.
func TestKasdinPassThrough(t *testing.T) {
	w, err := WhiteNoise(100, Seed(1))
	require.NoError(t, err)
	assert.Equal(t, w, kasdin(w, 0))
	assert.Empty(t, kasdin([]float64{}, 1))
}

// The filtered noise matches the exact convolution of the noise with the exact coefficients.
// 8 samples are summed directly and 1024 by FFT.
// The FFT's rounding is relative to the largest output, so the error is measured against that.
// Measured: exact for 8 samples, and worst 7.1e-16 of the peak for 1024, at alpha = 2.
func TestKasdinExact(t *testing.T) {
	for _, n := range []int{8, 1024} {
		w, err := WhiteNoise(n, Seed(1))
		require.NoError(t, err)
		for _, alpha := range []float64{-2, -1, -0.5, 0.5, 1, 1.5, 2} {
			x := kasdin(w, alpha)
			require.Len(t, x, n)
			want := exactKasdin(w, alpha)
			peak := 0.0
			for _, v := range want {
				peak = max(peak, math.Abs(v))
			}
			for k := range x {
				assert.InDelta(t, want[k], x[k], 2e-15*peak, "n %d, alpha %g, sample %d", n, alpha, k)
			}
		}
	}
}

// exactCoefficients is the first m terms of (1 - z^-1)^(-alpha/2) by the same recurrence,
// carried at exactPrecision bits.
func exactCoefficients(alpha float64, m int) (h []*big.Float) {
	h = make([]*big.Float, m)
	half := new(big.Float).SetPrec(exactPrecision).SetFloat64(alpha / 2)
	h[0] = new(big.Float).SetPrec(exactPrecision).SetInt64(1)
	for k := 1; k < m; k++ {
		factor := new(big.Float).SetPrec(exactPrecision).SetInt64(int64(k - 1))
		factor.Add(factor, half)
		factor.Quo(factor, new(big.Float).SetPrec(exactPrecision).SetInt64(int64(k)))
		h[k] = factor.Mul(factor, h[k-1])
	}
	return
}

// exactKasdin is w convolved with the exact coefficients, kept to w's length, summed at exactPrecision bits.
func exactKasdin(w []float64, alpha float64) (x []float64) {
	h := exactCoefficients(alpha, len(w))
	x = make([]float64, len(w))
	term := new(big.Float).SetPrec(exactPrecision)
	for k := range x {
		sum := new(big.Float).SetPrec(exactPrecision)
		for i := 0; i <= k; i++ {
			term.SetFloat64(w[i])
			sum.Add(sum, term.Mul(term, h[k-i]))
		}
		x[k], _ = sum.Float64()
	}
	return
}

// ulp is the gap between |x| and the next float64 above it.
func ulp(x float64) (gap float64) {
	x = math.Abs(x)
	gap = math.Nextafter(x, math.Inf(1)) - x
	return
}
