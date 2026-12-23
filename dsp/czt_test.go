package dsp

import (
	"math"
	"math/big"
	"math/cmplx"
	"slices"
	"strconv"
	"testing"

	"github.com/cxd309/tukey/fft"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// complexNoise is n complex samples of noise.
func complexNoise(n int, seed uint64) (x []complex128) {
	x = make([]complex128, n)
	re, im := noise(n, seed), noise(n, seed+1000)
	for i := range x {
		x[i] = complex(re[i], im[i])
	}
	return
}

// largest is the size of the largest of values.
func largest(values []complex128) (size float64) {
	for _, v := range values {
		size = max(size, cmplx.Abs(v))
	}
	return
}

// Points all the way round the unit circle are the FFT's, at a length that's a power of two and one that's prime.
func TestCZTWholeCircleIsFFT(t *testing.T) {
	for _, n := range []int{1, 2, 128, 101} {
		x := complexNoise(n, 40)
		want, err := fft.Forward(x)
		require.NoError(t, err)
		got, err := CZT(x, n, cmplx.Rect(1, -2*math.Pi/float64(n)), 1)
		require.NoError(t, err)
		assertComplexNear(t, want, got, 1e-12*largest(want))
	}
}

// ZoomFFT's step is held to more than a float64's precision, so its error doesn't grow with the length.
// Rounding the step would leave an error of about 1e-11 at the longest of these.
func TestZoomFFTWholeCircleIsFFT(t *testing.T) {
	const fs = 1000.0
	for _, n := range []int{1, 2, 1000, 100_003} {
		x := noise(n, 41)
		want, err := fft.Forward(complexified(x))
		require.NoError(t, err)
		_, got, err := ZoomFFT(x, fs, 0, fs, n)
		require.NoError(t, err)
		assertComplexNear(t, want, got, 1e-14*largest(want))
	}
}

// CZT gives ZoomFFT's values for the same frequencies.
func TestCZTMatchesZoomFFT(t *testing.T) {
	const fs, f1, f2, m = 1000.0, 49.0, 51.0, 300
	x := noise(700, 42)
	_, want, err := ZoomFFT(x, fs, f1, f2, m)
	require.NoError(t, err)
	got, err := CZT(complexified(x), m, cmplx.Rect(1, -2*math.Pi*(f2-f1)/(m*fs)), cmplx.Rect(1, 2*math.Pi*f1/fs))
	require.NoError(t, err)
	assertComplexNear(t, want, got, 1e-11*largest(want))
}

// The transform repeats every fs, and a real signal's is conjugated at negative frequencies.
func TestZoomFFTOutsideNyquist(t *testing.T) {
	const fs, m = 1000.0, 64
	x := noise(200, 43)
	_, want, err := ZoomFFT(x, fs, 100, 164, m)
	require.NoError(t, err)
	for _, turns := range []float64{-3, 1, 50} {
		_, got, err := ZoomFFT(x, fs, 100+turns*fs, 164+turns*fs, m)
		require.NoError(t, err)
		assertComplexNear(t, want, got, 1e-13*largest(want))
	}
	frequencies, mirrored, err := ZoomFFT(x, fs, -163, -99, m) // -163 Hz up to -100 Hz
	require.NoError(t, err)
	assert.Equal(t, -100.0, frequencies[m-1])
	slices.Reverse(mirrored)
	for k, v := range mirrored {
		mirrored[k] = cmplx.Conj(v)
	}
	assertComplexNear(t, want, mirrored, 1e-13*largest(want))
}

// Each frequency is f1 + k·(f2-f1)/m, to within an ULP of whichever of f1 and f2 is larger, and f2 is left out.
func TestZoomFFTFrequencies(t *testing.T) {
	cases := []struct {
		f1, f2 float64
		m      int
	}{{49, 51, 1000}, {0.1, 0.4, 30}, {-20, 20, 77}, {1e6, 1e6 + 1, 1001}, {5, 6, 1}}
	for _, c := range cases {
		frequencies, _, err := ZoomFFT([]float64{1, 2, 3}, 1000, c.f1, c.f2, c.m)
		require.NoError(t, err)
		require.Len(t, frequencies, c.m)
		first := new(big.Rat).SetFloat64(c.f1)
		width := new(big.Rat).SetFloat64(c.f2)
		width.Sub(width, first)
		for k, got := range frequencies {
			exact := new(big.Rat).Mul(width, big.NewRat(int64(k), int64(c.m)))
			want, _ := exact.Add(exact, first).Float64()
			assert.InDelta(t, want, got, ulp(max(math.Abs(c.f1), math.Abs(c.f2))), "%g to %g Hz, frequency %d", c.f1, c.f2, k)
		}
	}
}

// precise is a complex number to 200 bits, as a float64's 53 aren't enough to check a power of a million.
type precise struct {
	re, im *big.Float
}

func newPrecise(z complex128) (p precise) {
	p.re = new(big.Float).SetPrec(200).SetFloat64(real(z))
	p.im = new(big.Float).SetPrec(200).SetFloat64(imag(z))
	return
}

func (p precise) times(q precise) (product precise) {
	multiply := func(a, b *big.Float) *big.Float { return new(big.Float).Mul(a, b) }
	product.re = multiply(p.re, q.re)
	product.re.Sub(product.re, multiply(p.im, q.im))
	product.im = multiply(p.re, q.im)
	product.im.Add(product.im, multiply(p.im, q.re))
	return
}

func (p precise) pow(n int) (power precise) {
	power = newPrecise(1)
	for range n {
		power = power.times(p)
	}
	return
}

func (p precise) rounded() (z complex128) {
	re, _ := p.re.Float64()
	im, _ := p.im.Float64()
	return complex(re, im)
}

// Ones have a geometric series for a z-transform, so a spiral's values are known: (1-z^-n)/(1-1/z).
// The chirp method alone is wrong by many powers of ten for all but the slightest of these spirals.
func TestCZTSpiral(t *testing.T) {
	const n = 1000
	x := slices.Repeat([]complex128{1}, n)
	a := cmplx.Rect(1, 0.3)
	for _, m := range []int{10, 1000} {
		for _, change := range []float64{0.5, 0.9, 0.999, 1.001, 1.1, 2} { // of radius, over the m points
			t.Run(strconv.Itoa(m)+"/"+strconv.FormatFloat(change, 'g', -1, 64), func(t *testing.T) {
				w := cmplx.Rect(math.Pow(change, -1/float64(m)), -2/float64(m))
				got, err := CZT(x, m, w, a)
				require.NoError(t, err)
				step, stepN, startN := newPrecise(w), newPrecise(w).pow(n), newPrecise(a).pow(n).rounded()
				inverse, inverseN := newPrecise(1), newPrecise(1) // w^k and w^(n·k)
				for k, v := range got {
					want := (1 - inverseN.rounded()/startN) / (1 - inverse.rounded()/a)
					assert.InDelta(t, 0, cmplx.Abs(v-want)/cmplx.Abs(want), 1e-11, "point %d", k)
					inverse, inverseN = inverse.times(step), inverseN.times(stepN)
				}
			})
		}
	}
}

// Whichever of len(x) and m is longer decides when a spiral is summed directly,
// and the two methods agree where one takes over from the other.
func TestCZTMethodsAgree(t *testing.T) {
	const longest = 200
	for _, size := range [][2]int{{longest, 50}, {50, longest}} {
		x, m := complexNoise(size[0], 44), size[1]
		for _, direction := range []float64{-1, 1} {
			for _, growth := range []float64{0.99 * maxChirpGrowth, 1.01 * maxChirpGrowth} {
				w := cmplx.Rect(math.Exp(direction*growth*2/(longest*longest)), -0.01)
				a := cmplx.Rect(1, 0.5)
				chirped, err := chirpTransform(x, m, newPower(w), newPower(a))
				require.NoError(t, err)
				summed := directCZT(x, m, newPower(w), newPower(a))
				assertComplexNear(t, summed, chirped, 1e-12*largest(summed))

				want := chirped
				if growth > maxChirpGrowth {
					want = summed
				}
				got, err := CZT(x, m, w, a)
				require.NoError(t, err)
				assert.Equal(t, want, got, "x of %d, m of %d, growth of %g", size[0], m, direction*growth)
			}
		}
	}
}

// A size near 1 is raised to large powers, so its logarithm has to be as precise as the size's distance from 1.
func TestNewPowerNearUnitCircle(t *testing.T) {
	for _, z := range []complex128{complex(0.6, 0.8), cmplx.Rect(1, 1), cmplx.Rect(1+1e-12, 2), cmplx.Rect(1-1e-9, -3)} {
		re, im := new(big.Rat).SetFloat64(real(z)), new(big.Rat).SetFloat64(imag(z))
		excess := new(big.Rat).Add(re.Mul(re, re), im.Mul(im, im))
		excess.Sub(excess, big.NewRat(1, 1))
		exact, _ := excess.Float64()
		want := math.Log1p(exact) / 2
		assert.InDelta(t, want, newPower(z).logRadius, 1e-14*math.Abs(want), "%v", z)
	}
	assert.InDelta(t, math.Log(3), newPower(-3i).logRadius, 1e-15)
	assert.InDelta(t, math.Log(0.01), newPower(0.01).logRadius, 1e-15)
}

func TestCZTDoesNotChangeInputs(t *testing.T) {
	x, real := complexNoise(50, 45), noise(50, 46)
	for _, w := range []complex128{cmplx.Rect(1, -0.1), cmplx.Rect(0.9, -0.1)} {
		_, err := CZT(x, 20, w, 1)
		require.NoError(t, err)
		assert.Equal(t, complexNoise(50, 45), x)
	}
	_, _, err := ZoomFFT(real, 100, 10, 20, 20)
	require.NoError(t, err)
	assert.Equal(t, noise(50, 46), real)
}

func TestCZTInvalid(t *testing.T) {
	x := []complex128{1, 2, 3}
	nan, inf := complex(math.NaN(), 0), complex(0, math.Inf(-1))
	cases := []struct {
		name string
		x    []complex128
		m    int
		w, a complex128
		want error
	}{
		{"no samples", nil, 4, 1i, 1, ErrSignalTooShort},
		{"no points", x, 0, 1i, 1, ErrInvalidLength},
		{"negative m", x, -1, 1i, 1, ErrInvalidLength},
		{"zero w", x, 4, 0, 1, ErrInvalidParameter},
		{"NaN w", x, 4, nan, 1, ErrInvalidParameter},
		{"infinite w", x, 4, inf, 1, ErrInvalidParameter},
		{"zero a", x, 4, 1i, 0, ErrInvalidParameter},
		{"NaN a", x, 4, 1i, nan, ErrInvalidParameter},
		{"infinite a", x, 4, 1i, inf, ErrInvalidParameter},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			values, err := CZT(c.x, c.m, c.w, c.a)
			assert.ErrorIs(t, err, c.want)
			assert.Nil(t, values)
		})
	}
}

func TestZoomFFTInvalid(t *testing.T) {
	x := []float64{1, 2, 3}
	nan, inf := math.NaN(), math.Inf(1)
	cases := []struct {
		name       string
		x          []float64
		fs, f1, f2 float64
		m          int
		want       error
	}{
		{"no samples", nil, 100, 10, 20, 4, ErrSignalTooShort},
		{"no frequencies", x, 100, 10, 20, 0, ErrInvalidLength},
		{"negative m", x, 100, 10, 20, -1, ErrInvalidLength},
		{"zero fs", x, 0, 10, 20, 4, ErrInvalidParameter},
		{"negative fs", x, -100, 10, 20, 4, ErrInvalidParameter},
		{"NaN fs", x, nan, 10, 20, 4, ErrInvalidParameter},
		{"infinite fs", x, inf, 10, 20, 4, ErrInvalidParameter},
		{"f1 equal to f2", x, 100, 10, 10, 4, ErrInvalidParameter},
		{"f1 above f2", x, 100, 20, 10, 4, ErrInvalidParameter},
		{"NaN f1", x, 100, nan, 20, 4, ErrInvalidParameter},
		{"NaN f2", x, 100, 10, nan, 4, ErrInvalidParameter},
		{"infinite f1", x, 100, -inf, 20, 4, ErrInvalidParameter},
		{"infinite f2", x, 100, 10, inf, 4, ErrInvalidParameter},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			frequencies, values, err := ZoomFFT(c.x, c.fs, c.f1, c.f2, c.m)
			assert.ErrorIs(t, err, c.want)
			assert.Nil(t, frequencies)
			assert.Nil(t, values)
		})
	}
}

func BenchmarkZoomFFT(b *testing.B) {
	x := noise(100_000, 47)
	b.ReportAllocs()
	for range b.N {
		if _, _, err := ZoomFFT(x, 1000, 49, 51, 1000); err != nil {
			b.Fatal(err)
		}
	}
}

// Points on the unit circle use the chirp method, and a spiral sums directly.
func BenchmarkCZT(b *testing.B) {
	x := complexNoise(1000, 48)
	for name, w := range map[string]complex128{"circle": cmplx.Rect(1, -0.001), "spiral": cmplx.Rect(0.999, -0.001)} {
		b.Run(name, func(b *testing.B) {
			b.ReportAllocs()
			for range b.N {
				if _, err := CZT(x, 1000, w, 1); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
