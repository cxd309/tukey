package dsp

import (
	"math"
	"math/rand/v2"
	"slices"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// curveOptions is every kind of curve, by name.
var curveOptions = map[string]Interp1Option{
	"pchip":  InterpolatePCHIP(),
	"spline": InterpolateSpline(),
	"makima": InterpolateMakima(),
}

// between is n points evenly spaced from the first of x to its last.
func between(x []float64, n int) (xi []float64) {
	first, last := x[0], x[len(x)-1]
	xi = make([]float64, n)
	for i := range xi {
		xi[i] = min(first+(last-first)*float64(i)/float64(n-1), last)
	}
	return
}

// unevenSamples is n samples of noise, at gaps from 0.01 to 1.
func unevenSamples(n int, seed uint64) (x, y []float64) {
	rng := rand.New(rand.NewPCG(seed, seed))
	x = make([]float64, n)
	for i := 1; i < n; i++ {
		x[i] = x[i-1] + math.Pow(10, -2*rng.Float64())
	}
	return x, noise(n, seed)
}

// A curve goes through every sample with no rounding error.
func TestInterp1CurvesThroughSamples(t *testing.T) {
	for name, opt := range curveOptions {
		for _, n := range []int{2, 3, 4, 5, 50} {
			x, y := unevenSamples(n, 60)
			got, err := Interp1(x, y, x, opt)
			require.NoError(t, err)
			assert.Equal(t, y, got, "%s, %d samples", name, n)
		}
	}
}

// Samples on a straight line give that line, and up to one interval beyond it.
func TestInterp1CurvesStraightLine(t *testing.T) {
	line := func(x float64) float64 { return 3 - 2*x }
	for name, opt := range curveOptions {
		for _, n := range []int{2, 3, 4, 20} {
			x, y := unevenSamples(n, 61)
			for i, v := range x {
				y[i] = line(v)
			}
			xi := append(between(x, 101), 2*x[0]-x[1], 2*x[n-1]-x[n-2])
			got, err := Interp1(x, y, xi, opt, ExtrapolateCurve())
			require.NoError(t, err)
			for i, q := range xi {
				assert.InDelta(t, line(q), got[i], 1e-13*(1+x[n-1]), "%s, %d samples, at %g", name, n, q)
			}
		}
	}
}

// Four or more samples of a cubic fix it, so the spline is that cubic, and so is its continuation.
// Three samples fix a parabola.
func TestInterp1SplineOfCubicIsCubic(t *testing.T) {
	for _, n := range []int{3, 4, 5, 20} {
		cubed := 0.5
		if n == 3 {
			cubed = 0
		}
		cubic := func(x float64) float64 { return 1 + x*(-2+x*(0.75+x*cubed)) }
		x, y := unevenSamples(n, 62)
		for i, v := range x {
			y[i] = cubic(v)
		}
		xi := append(between(x, 101), x[0]-0.5, x[n-1]+0.5)
		got, err := Interp1(x, y, xi, InterpolateSpline(), ExtrapolateCurve())
		require.NoError(t, err)
		scale := math.Abs(cubic(xi[len(xi)-1]))
		for i, q := range xi {
			assert.InDelta(t, cubic(q), got[i], 1e-11*(1+scale), "%d samples, at %g", n, q)
		}
	}
}

// The spline's curvature is the same either side of each sample,
// and its third derivative too at the second sample and the last but one.
func TestInterp1SplineIsSmooth(t *testing.T) {
	x, y := unevenSamples(40, 63)
	curve := &curveInterp{chooseSlopes: splineSlopes}
	require.NoError(t, curve.fit(x, y))
	// the second derivative at both ends of interval i, and the third
	derivatives := func(i int) (start, end, third float64) {
		width := x[i+1] - x[i]
		gradient := (y[i+1] - y[i]) / width
		before, after := curve.slopes[i], curve.slopes[i+1]
		start = (6*gradient - 4*before - 2*after) / width
		end = (2*before + 4*after - 6*gradient) / width
		return start, end, (end - start) / width
	}
	for i := 1; i < len(x)-1; i++ {
		_, before, thirdBefore := derivatives(i - 1)
		after, _, thirdAfter := derivatives(i)
		assert.InEpsilon(t, before, after, 1e-9, "curvature at sample %d", i)
		if i == 1 || i == len(x)-2 {
			assert.InEpsilon(t, thirdBefore, thirdAfter, 1e-8, "third derivative at sample %d", i)
		}
	}
}

// Halving the gaps between a smooth signal's samples divides a spline's error by about 16.
func TestInterp1SplineAccuracy(t *testing.T) {
	worst := func(perCycle int) (e float64) {
		x := make([]float64, 10*perCycle+1)
		y := make([]float64, len(x))
		for i := range x {
			x[i] = float64(i) / float64(perCycle)
			y[i] = math.Sin(2 * math.Pi * x[i])
		}
		xi := between([]float64{2, 8}, 5000) // away from the ends
		got, err := Interp1(x, y, xi, InterpolateSpline())
		require.NoError(t, err)
		for i, q := range xi {
			e = max(e, math.Abs(got[i]-math.Sin(2*math.Pi*q)))
		}
		return
	}
	coarse, fine := worst(16), worst(32)
	assert.Less(t, coarse, 7e-5)
	assert.InDelta(t, 16, coarse/fine, 1)
}

// PCHIP never goes beyond the samples either side, even by a rounding error.
func TestInterp1PCHIPNeverOvershoots(t *testing.T) {
	rng := rand.New(rand.NewPCG(64, 64))
	for range 500 {
		n := 2 + rng.IntN(8)
		x, y := unevenSamples(n, rng.Uint64())
		for i := 1; i < n; i++ {
			y[i] = y[i-1] + y[i]*math.Pow(10, -6*rng.Float64())
			if rng.IntN(5) == 0 {
				y[i] = y[i-1] // flat
			}
		}
		for i := range n - 1 {
			xi := append(between(x[i:i+2], 41), math.Nextafter(x[i], x[i+1]), math.Nextafter(x[i+1], x[i]))
			got, err := Interp1(x, y, xi, InterpolatePCHIP())
			require.NoError(t, err)
			require.GreaterOrEqual(t, slices.Min(got), min(y[i], y[i+1]))
			require.LessOrEqual(t, slices.Max(got), max(y[i], y[i+1]))
		}
	}
}

// PCHIP's slopes, worked out by hand.
func TestPCHIPSlopes(t *testing.T) {
	cases := []struct {
		name                    string
		widths, gradients, want []float64
	}{
		{"harmonic mean", []float64{1, 1}, []float64{1, 2}, []float64{0.5, 4.0 / 3, 2.5}},
		{"falling", []float64{1, 1}, []float64{-1, -2}, []float64{-0.5, -4.0 / 3, -2.5}},
		{"uneven", []float64{1, 3}, []float64{3, 6}, []float64{2.25, 12 / (7.0/3 + 5.0/6), 8.25}},
		{"peak", []float64{1, 1}, []float64{1, -1}, []float64{2, 0, -2}},
		{"flat after", []float64{1, 1}, []float64{1, 0}, []float64{1.5, 0, 0}},
		{"end slopes limited to 3 times the line's", []float64{1, 1}, []float64{1, -10}, []float64{3, 0, -15.5}},
		{"end slope of the wrong sign", []float64{1, 1}, []float64{1, 10}, []float64{0, 20.0 / 11, 14.5}},
	}
	for _, c := range cases {
		assert.InDeltaSlice(t, c.want, pchipSlopes(c.widths, c.gradients), 1e-14, c.name)
	}
}

// Makima's slopes, worked out by hand.
func TestMakimaSlopes(t *testing.T) {
	even := []float64{1, 1, 1, 1}
	// the gradients continue to 0 and -1 before, and 0 and 0 after
	got := makimaSlopes(even, []float64{1, 2, 0, 0})
	// at the second sample the roughness is |1-0|+|1+0|/2 = 1.5 before and |0-2|+|0+2|/2 = 3 after,
	// so the slope is (3·1 + 1.5·2)/4.5, and at the third it's 2.5 before and 0 after, so it's the flat side's
	assert.InDeltaSlice(t, []float64{0.375, 4.0 / 3, 0, 0, 0}, got, 1e-14)
	assert.Equal(t, []float64{0, 0, 0, 0, 0}, makimaSlopes(even, []float64{0, 0, 0, 0}))
}

// A flat run of samples stays flat with PCHIP and Makima, and a spline goes beyond it.
func TestInterp1CurvesAtStep(t *testing.T) {
	x := []float64{0, 1, 2, 3, 4, 5, 6, 7}
	y := []float64{0, 0, 0, 0, 1, 1, 1, 1}
	for name, opt := range curveOptions {
		got, err := Interp1(x, y, between(x, 281), opt)
		require.NoError(t, err)
		lowest, highest := slices.Min(got), slices.Max(got)
		if name == "spline" {
			assert.InDelta(t, -0.12, lowest, 0.02)
			assert.InDelta(t, 1.12, highest, 0.02)
			continue
		}
		assert.Equal(t, 0.0, lowest, name)
		assert.Equal(t, 1.0, highest, name)
	}
}

// Reversing the samples reverses the curve, and negating them negates it.
func TestInterp1CurvesSymmetry(t *testing.T) {
	for name, opt := range curveOptions {
		for _, n := range []int{2, 3, 4, 30} {
			x, y := unevenSamples(n, 65)
			xi := append(between(x, 101), x[0]-0.1, x[n-1]+0.1)
			want, err := Interp1(x, y, xi, opt, ExtrapolateCurve())
			require.NoError(t, err)
			negated := func(v []float64) (r []float64) {
				r = make([]float64, len(v))
				for i := range v {
					r[i] = -v[i]
				}
				return
			}
			got, err := Interp1(reversed(negated(x)), reversed(negated(y)), negated(xi), opt, ExtrapolateCurve())
			require.NoError(t, err)
			assert.InDeltaSlice(t, want, negated(got), 1e-12, "%s, %d samples", name, n)
		}
	}
}

// A sample affects only the two intervals either side of it with PCHIP, three with Makima, and all with a spline.
func TestInterp1CurvesReach(t *testing.T) {
	const changed = 10
	x, y := unevenSamples(20, 66)
	for i := range y {
		y[i] = float64(i * i) // always rising, as PCHIP's slope at a peak is 0 whatever the samples are
	}
	moved := slices.Clone(y)
	moved[changed] += 0.5
	for name, reach := range map[string]int{"pchip": 2, "makima": 3, "spline": 10} {
		for i := range len(x) - 1 {
			middle := []float64{(x[i] + x[i+1]) / 2}
			before, err := Interp1(x, y, middle, curveOptions[name])
			require.NoError(t, err)
			after, err := Interp1(x, moved, middle, curveOptions[name])
			require.NoError(t, err)
			within := i >= changed-reach && i < changed+reach
			assert.Equal(t, within, before[0] != after[0], "%s, interval %d", name, i)
		}
	}
}

// Each choice outside x's range works with a curve, and the last one given is used.
func TestInterp1CurvesExtrapolation(t *testing.T) {
	x, y := []float64{0, 1, 2}, []float64{1, 4, 2} // on the parabola 1 + 5.5x - 2.5x²
	xi := []float64{-1, 0.5, math.NaN(), 3}
	nan := math.NaN()
	cases := []struct {
		name string
		opts []Interp1Option
		want []float64
	}{
		{"none", nil, []float64{nan, 3.125, nan, nan}},
		{"curve", []Interp1Option{ExtrapolateCurve()}, []float64{-7, 3.125, nan, -5}},
		{"linear", []Interp1Option{ExtrapolateLinear()}, []float64{-2, 3.125, nan, 0}},
		{"nearest", []Interp1Option{ExtrapolateNearest()}, []float64{1, 3.125, nan, 2}},
		{"constant", []Interp1Option{ExtrapolateConstant(9)}, []float64{9, 3.125, nan, 9}},
		{"linear last", []Interp1Option{ExtrapolateCurve(), ExtrapolateLinear()}, []float64{-2, 3.125, nan, 0}},
		{"curve last", []Interp1Option{ExtrapolateLinear(), ExtrapolateCurve()}, []float64{-7, 3.125, nan, -5}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			// before and after the curve's own option
			for _, at := range []int{0, len(c.opts)} {
				got, err := Interp1(x, y, xi, slices.Insert(slices.Clone(c.opts), at, InterpolateSpline())...)
				require.NoError(t, err)
				assertEqualNaN(t, c.want, got)
			}
		})
	}
}

// An option can be kept and used by several goroutines at once, each with its own samples.
func TestInterp1CurveOptionShared(t *testing.T) {
	opt := InterpolateSpline()
	var group sync.WaitGroup
	for seed := range uint64(8) {
		group.Add(1)
		go func() {
			defer group.Done()
			x, y := unevenSamples(200, seed)
			got, err := Interp1(x, y, x, opt)
			assert.NoError(t, err)
			assert.Equal(t, y, got)
			xi := between(x, 1000)
			got, err = Interp1(x, y, xi, opt)
			assert.NoError(t, err)
			want, err := Interp1(x, y, xi, InterpolateSpline())
			assert.NoError(t, err)
			assert.Equal(t, want, got)
		}()
	}
	group.Wait()
}

func TestInterp1CurvesErrors(t *testing.T) {
	nan, inf := math.NaN(), math.Inf(1)
	good := []float64{0, 1, 2}
	for name, opt := range curveOptions {
		cases := []struct {
			what string
			x, y []float64
			want error
		}{
			{"NaN y", good, []float64{0, nan, 1}, ErrInvalidParameter},
			{"infinite last y", good, []float64{0, 1, inf}, ErrInvalidParameter},
			{"infinite first y", good, []float64{-inf, 1, 0}, ErrInvalidParameter},
			{"infinite last x", []float64{0, 1, inf}, good, ErrInvalidSamplePoints},
			{"infinite first x", []float64{-inf, 1, 2}, good, ErrInvalidSamplePoints},
			{"NaN x", []float64{0, nan, 2}, good, ErrInvalidSamplePoints},
			{"repeated x", []float64{0, 1, 1}, good, ErrInvalidSamplePoints},
			{"one sample", good[:1], good[:1], ErrInvalidLength},
			{"different lengths", good, good[:2], ErrInvalidLength},
		}
		for _, c := range cases {
			got, err := Interp1(c.x, c.y, []float64{0.5}, opt)
			require.ErrorIs(t, err, c.want, "%s, %s", name, c.what)
			assert.Nil(t, got)
		}
	}
	for _, opts := range [][]Interp1Option{
		{ExtrapolateCurve()},
		{ExtrapolateCurve(), InterpolateLinear()},
		{InterpolateNearest(), ExtrapolateCurve()},
		{InterpolateSpline(), ExtrapolateCurve(), InterpolatePrevious()},
	} {
		got, err := Interp1(good, good, []float64{0.5}, opts...)
		require.ErrorIs(t, err, ErrInvalidOption)
		assert.Nil(t, got)
	}
}

func BenchmarkInterp1Curves(b *testing.B) {
	const n = 100_000
	x := between([]float64{0, n - 1}, n)
	y := noise(n, 67)
	xi := between(x, n+1)
	for _, name := range []string{"pchip", "spline", "makima"} {
		b.Run(name, func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				if _, err := Interp1(x, y, xi, curveOptions[name]); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
