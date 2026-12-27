package dsp

import (
	"math"
	"math/cmplx"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// A tone around an offset has the offset plus and minus its amplitude as its analytic envelopes.
func TestEnvelopeAnalyticTone(t *testing.T) {
	x := make([]float64, 16)
	for i := range x {
		x[i] = 5 + 2*math.Cos(2*math.Pi*3*float64(i)/16)
	}
	upper, lower, err := Envelope(x, EnvelopeAnalytic())
	require.NoError(t, err)
	for i := range x {
		assert.InDelta(t, 7, upper[i], 1e-14, "upper[%d]", i)
		assert.InDelta(t, 3, lower[i], 1e-14, "lower[%d]", i)
	}
}

// The zero EnvelopeMethod is EnvelopeAnalytic.
func TestEnvelopeZeroIsAnalytic(t *testing.T) {
	x := []float64{3, 1, -4, 1, 5, -9, 2, 6}
	wantUpper, wantLower, err := Envelope(x, EnvelopeAnalytic())
	require.NoError(t, err)
	upper, lower, err := Envelope(x, EnvelopeMethod{})
	require.NoError(t, err)
	assert.Equal(t, wantUpper, upper)
	assert.Equal(t, wantLower, lower)
}

func TestEnvelopeRMS(t *testing.T) {
	s := math.Sqrt(4.5)
	cases := []struct {
		name   string
		x      []float64
		window int
		want   []float64 // the upper envelope, and the lower negated, as each x has a mean of 0
	}{
		// a window of 1 is |x - mean|
		{"window 1", []float64{-2, 0, 2}, 1, []float64{2, 0, 2}},
		// an even window has its extra sample after, so k covers k and k+1
		{"even window", []float64{0, 0, 3, -3, 0, 0}, 2, []float64{0, s, 3, s, 0, 0}},
		// the window shrinks at the start rather than counting samples before x
		{"shrinks at the ends", []float64{3, -3, 0, 0, 0, 0}, 3, []float64{3, math.Sqrt(6), math.Sqrt(3), 0, 0, 0}},
		{"longer than x", []float64{1, -1, 1, -1}, 100, []float64{1, 1, 1, 1}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			upper, lower, err := Envelope(c.x, EnvelopeRMS(c.window))
			require.NoError(t, err)
			assert.Equal(t, c.want, upper)
			for i := range c.want {
				assert.Equal(t, -c.want[i], lower[i], "lower[%d]", i)
			}
		})
	}
}

// The envelopes are centred on x's mean, not on 0.
func TestEnvelopeRMSAroundMean(t *testing.T) {
	upper, lower, err := Envelope([]float64{8, 12, 8, 12}, EnvelopeRMS(100))
	require.NoError(t, err)
	assert.Equal(t, []float64{12, 12, 12, 12}, upper)
	assert.Equal(t, []float64{8, 8, 8, 8}, lower)
}

func TestEnvelopeInvalid(t *testing.T) {
	for _, window := range []int{0, -1} {
		_, _, err := Envelope([]float64{1, 2, 3}, EnvelopeRMS(window))
		assert.ErrorIs(t, err, ErrInvalidParameter)
		_, _, err = Envelope(nil, EnvelopeRMS(window))
		assert.ErrorIs(t, err, ErrInvalidParameter, "checked before an empty x")
	}
}

// Peak envelopes worked out by hand, from the line through two points or the parabola through three.
func TestEnvelopePeak(t *testing.T) {
	cases := []struct {
		name         string
		x            []float64
		n            int
		upper, lower []float64
	}{
		{
			"two peaks, continued in a line to the ends",
			[]float64{0, 1, 3, 1, 0, 1, 2, 1}, 1,
			[]float64{3.5, 3.25, 3, 2.75, 2.5, 2.25, 2, 1.75},
			[]float64{0, -1.0 / 7, -4.0 / 21, -1.0 / 7, 0, 5.0 / 21, 4.0 / 7, 1},
		},
		{
			"one peak, so the ends are used",
			[]float64{0, 1, 0, 3, 0, 1, 0}, 3,
			[]float64{0, 5.0 / 3, 8.0 / 3, 3, 8.0 / 3, 5.0 / 3, 0},
			[]float64{0, 0, 0, 0, 0, 0, 0},
		},
		{
			"no peaks, so a line between the ends",
			[]float64{0, 1, 4, 9, 16}, 1,
			[]float64{0, 4, 8, 12, 16},
			[]float64{0, 4, 8, 12, 16},
		},
		{
			"peaks exactly n apart are both kept",
			[]float64{0, 5, 0, 4, 0, 5, 0}, 4,
			[]float64{5, 5, 5, 5, 5, 5, 5},
			[]float64{0, 0, 0, 0, 0, 0, 0},
		},
		{
			"the highest is kept first, then the next highest at least n away",
			[]float64{0, 1, 0, 5, 0, 3, 0, 6, 0}, 3,
			[]float64{4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6, 6.25},
			[]float64{0, 0, 0, 0, 0, 0, 0, 0, 0},
		},
		{
			"a flat peak is at its first sample",
			[]float64{0, 2, 2, 2, 0, 0, 1, 0}, 1,
			[]float64{2.2, 2, 1.8, 1.6, 1.4, 1.2, 1, 0.8},
			[]float64{0, 0, 0, 0, 0, 0, 0, 0},
		},
		{
			"the earlier of two equal peaks closer than n",
			[]float64{0, 2, 0, 1, 0, 0, 2, 0, 0}, 6,
			[]float64{0, 2, 24.0 / 7, 30.0 / 7, 32.0 / 7, 30.0 / 7, 24.0 / 7, 2, 0},
			[]float64{0, 0, 0, 0, 0, 0, 0, 0, 0},
		},
		{
			"n longer than x keeps the highest peak",
			[]float64{0, 1, 0, 3, 0, 1, 0}, 100,
			[]float64{0, 5.0 / 3, 8.0 / 3, 3, 8.0 / 3, 5.0 / 3, 0},
			[]float64{0, 0, 0, 0, 0, 0, 0},
		},
		{"constant", []float64{3, 3, 3}, 1, []float64{3, 3, 3}, []float64{3, 3, 3}},
		{"two samples", []float64{1, 3}, 5, []float64{1, 3}, []float64{1, 3}},
		{"one sample", []float64{-7}, 5, []float64{-7}, []float64{-7}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			given := slices.Clone(c.x)
			upper, lower, err := Envelope(c.x, EnvelopePeak(c.n))
			require.NoError(t, err)
			require.Len(t, upper, len(c.x))
			require.Len(t, lower, len(c.x))
			assert.InDeltaSlice(t, c.upper, upper, 1e-14)
			assert.InDeltaSlice(t, c.lower, lower, 1e-14)
			assert.Equal(t, given, c.x, "x is unchanged")
			for i, v := range lower {
				assert.False(t, v == 0 && math.Signbit(v), "lower[%d] is -0", i)
			}
		})
	}
}

// The envelopes go through every peak and trough exactly, and swap when x is negated.
func TestEnvelopePeakThroughPeaks(t *testing.T) {
	x := noise(500, 70)
	negated := make([]float64, len(x))
	for i, v := range x {
		negated[i] = -v
	}
	for _, n := range []int{1, 7, 40} {
		upper, lower, err := Envelope(x, EnvelopePeak(n))
		require.NoError(t, err)
		for _, side := range []struct{ signal, envelope []float64 }{{x, upper}, {negated, lower}} {
			peaks, err := FindPeaks(side.signal, MATLABPeaks(), MinPeakDistance(n))
			require.NoError(t, err)
			require.Greater(t, len(peaks), 2)
			for _, p := range peaks {
				assert.Equal(t, x[p.Index], side.envelope[p.Index], "n = %d, sample %d", n, p.Index)
			}
		}
		negatedUpper, negatedLower, err := Envelope(negated, EnvelopePeak(n))
		require.NoError(t, err)
		for i := range x {
			assert.Equal(t, -lower[i], negatedUpper[i])
			assert.Equal(t, -upper[i], negatedLower[i])
		}
	}
}

// Away from the ends, a modulated tone's envelope is its modulation.
func TestEnvelopePeakModulatedTone(t *testing.T) {
	x := make([]float64, 1000)
	size := make([]float64, len(x))
	for i := range x {
		size[i] = 1 + 0.5*math.Sin(2*math.Pi*float64(i)/300)
		x[i] = 5 + size[i]*math.Sin(2*math.Pi*float64(i)/23)
	}
	upper, lower, err := Envelope(x, EnvelopePeak(10))
	require.NoError(t, err)
	for i := 100; i < 900; i++ {
		assert.InDelta(t, 5+size[i], upper[i], 0.02)
		assert.InDelta(t, 5-size[i], lower[i], 0.02)
	}
}

func TestEnvelopePeakInvalid(t *testing.T) {
	for _, n := range []int{0, -1} {
		for _, x := range [][]float64{{1, 2, 3}, nil} {
			_, _, err := Envelope(x, EnvelopePeak(n))
			assert.ErrorIs(t, err, ErrInvalidParameter)
		}
	}
	for _, bad := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		for _, x := range [][]float64{{bad}, {bad, 1, 2, 1}, {1, bad, 1, 2}, {1, 2, 1, bad}} {
			upper, lower, err := Envelope(x, EnvelopePeak(1))
			require.ErrorIs(t, err, ErrInvalidParameter)
			assert.ErrorContains(t, err, "EnvelopePeak needs finite samples")
			assert.Nil(t, upper)
			assert.Nil(t, lower)
		}
	}
}

func BenchmarkEnvelopePeak(b *testing.B) {
	x := noise(100_000, 71)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, _, err := Envelope(x, EnvelopePeak(30)); err != nil {
			b.Fatal(err)
		}
	}
}

// An empty x gives empty, non-nil envelopes, with every method.
func TestEnvelopeEmpty(t *testing.T) {
	for _, method := range []EnvelopeMethod{EnvelopeAnalytic(), EnvelopeRMS(3), EnvelopePeak(3)} {
		for _, x := range [][]float64{nil, {}} {
			upper, lower, err := Envelope(x, method)
			require.NoError(t, err)
			assert.NotNil(t, upper)
			assert.NotNil(t, lower)
			assert.Empty(t, upper)
			assert.Empty(t, lower)
		}
	}
}

// analyticEnvelope is the magnitude of Hilbert's output.
func TestAnalyticEnvelopeIsMagnitude(t *testing.T) {
	x := []float64{3, 1, -4, 1, 5, -9, 2, 6}
	analytic := Hilbert(x)
	env := analyticEnvelope(x)
	for i, a := range analytic {
		assert.Equal(t, cmplx.Abs(a), env[i], "env[%d]", i)
	}
}

// The analytic signal's real part is x itself.
func TestHilbertRealPartIsX(t *testing.T) {
	for _, x := range [][]float64{
		{0.5},
		{1, -2},
		{3, 1, -4, 1, 5, -9, 2, 6},
		{3, 1, -4, 1, 5, -9, 2, 6, -5},
	} {
		analytic := Hilbert(x)
		require.Len(t, analytic, len(x))
		for i, a := range analytic {
			assert.InDelta(t, x[i], real(a), 1e-14, "real(analytic[%d]), n=%d", i, len(x))
		}
	}
}

// A cosine's Hilbert transform is the sine at the same frequency,
// so its analytic signal is a complex exponential, at odd and even lengths.
func TestHilbertCosineToSine(t *testing.T) {
	for _, n := range []int{15, 16} {
		x := make([]float64, n)
		for i := range x {
			x[i] = math.Cos(2 * math.Pi * 3 * float64(i) / float64(n))
		}
		analytic := Hilbert(x)
		for i, a := range analytic {
			want := math.Sin(2 * math.Pi * 3 * float64(i) / float64(n))
			assert.InDelta(t, want, imag(a), 1e-14, "imag(analytic[%d]), n=%d", i, n)
		}
	}
}

// DC and Nyquist are their own negative frequencies, so they're kept as they are, not doubled,
// and have no Hilbert transform.
func TestHilbertDCAndNyquist(t *testing.T) {
	cases := []struct {
		name string
		x    []float64
	}{
		{"DC", []float64{2, 2, 2, 2}},
		{"Nyquist", []float64{1, -1, 1, -1}},
		{"both, length 2", []float64{3, 1}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			analytic := Hilbert(c.x)
			for i, a := range analytic {
				assert.InDelta(t, c.x[i], real(a), 1e-15, "real(analytic[%d])", i)
				assert.InDelta(t, 0, imag(a), 1e-15, "imag(analytic[%d])", i)
			}
		})
	}
}

// An empty x gives an empty, non-nil result.
func TestHilbertEmpty(t *testing.T) {
	for _, x := range [][]float64{nil, {}} {
		analytic := Hilbert(x)
		assert.NotNil(t, analytic)
		assert.Empty(t, analytic)
	}
}
