package dsp

import (
	"math"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// On a sample point Interp1 returns y itself, exactly, including at both ends.
func TestInterp1OnSamplePointsIsExact(t *testing.T) {
	x := []float64{0, 0.1, 0.35, 1, 2.7}
	y := []float64{1.1, -3.3, 0.7, 9.9, 0.01}
	yi, err := Interp1(x, y, x)
	require.NoError(t, err)
	assert.Equal(t, y, yi)
}

func TestInterp1Between(t *testing.T) {
	yi, err := Interp1([]float64{0, 2, 4}, []float64{0, 4, 2}, []float64{1, 3, 0.5})
	require.NoError(t, err)
	assert.Equal(t, []float64{2, 3, 1}, yi)
}

// Outside [x[0], x[len(x)-1]], and for NaN, the result is NaN,
// as MATLAB's interp1 and SciPy's interp1d with bounds_error=False.
func TestInterp1OutsideIsNaN(t *testing.T) {
	yi, err := Interp1([]float64{0, 1, 2}, []float64{5, 6, 7}, []float64{-0.001, 2.001, math.NaN(), math.Inf(1)})
	require.NoError(t, err)
	for i, v := range yi {
		assert.True(t, math.IsNaN(v), "yi[%d] = %g", i, v)
	}
}

// Each step method takes a sample's value as it is, and on a sample point that sample's own.
func TestInterp1Steps(t *testing.T) {
	x, y := []float64{0, 2, 6}, []float64{10, 20, 30}
	xi := []float64{0, 0.5, 1, 1.5, 2, 3.9, 4, 4.1, 6} // 1 and 4 are halfway
	cases := []struct {
		name   string
		method Interp1Option
		want   []float64
	}{
		{"previous", InterpolatePrevious(), []float64{10, 10, 10, 10, 20, 20, 20, 20, 30}},
		{"next", InterpolateNext(), []float64{10, 20, 20, 20, 20, 30, 30, 30, 30}},
		{"nearest", InterpolateNearest(), []float64{10, 10, 20, 20, 20, 20, 30, 30, 30}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			yi, err := Interp1(x, y, xi, c.method)
			require.NoError(t, err)
			assert.Equal(t, c.want, yi)

			// the method doesn't apply outside x's range
			outside, err := Interp1(x, y, []float64{-1, 7}, c.method)
			require.NoError(t, err)
			assertEqualNaN(t, []float64{nan, nan}, outside)
		})
	}
}

// A NaN or infinite sample reaches only the points that take its value.
func TestInterp1StepsNextToNaNAndInfinity(t *testing.T) {
	yi, err := Interp1([]float64{0, 1, 2}, []float64{nan, 1, math.Inf(1)}, []float64{0.4, 0.6, 1.4, 1.6},
		InterpolateNearest())
	require.NoError(t, err)
	assertEqualNaN(t, []float64{nan, 1, 1, math.Inf(1)}, yi)
}

// Each kind of extrapolation changes only the points outside x's range, and a NaN point stays NaN.
func TestInterp1Extrapolate(t *testing.T) {
	inf := math.Inf(1)
	x, y := []float64{0, 1, 3}, []float64{0, 10, 6}
	xi := []float64{-inf, -1, 0, 0.5, 3, 4, inf, nan}
	cases := []struct {
		name string
		opts []Interp1Option
		want []float64
	}{
		{"default", nil, []float64{nan, nan, 0, 5, 6, nan, nan, nan}},
		{"linear", []Interp1Option{ExtrapolateLinear()}, []float64{-inf, -10, 0, 5, 6, 4, -inf, nan}},
		{"nearest", []Interp1Option{ExtrapolateNearest()}, []float64{0, 0, 0, 5, 6, 6, 6, nan}},
		{"constant", []Interp1Option{ExtrapolateConstant(-2)}, []float64{-2, -2, 0, 5, 6, -2, -2, nan}},
		{"last option wins", []Interp1Option{ExtrapolateLinear(), ExtrapolateConstant(-2)},
			[]float64{-2, -2, 0, 5, 6, -2, -2, nan}},
		{"with a step method", []Interp1Option{InterpolatePrevious(), ExtrapolateLinear()},
			[]float64{-inf, -10, 0, 0, 6, 4, -inf, nan}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			yi, err := Interp1(x, y, xi, c.opts...)
			require.NoError(t, err)
			assertEqualNaN(t, c.want, yi)
		})
	}
}

func TestInterp1NoQueryPoints(t *testing.T) {
	yi, err := Interp1([]float64{0, 1}, []float64{0, 1}, nil)
	require.NoError(t, err)
	assert.Empty(t, yi)
}

func TestInterp1RejectsInvalidInput(t *testing.T) {
	cases := []struct {
		name    string
		x, y    []float64
		wantErr error
	}{
		{"different lengths", []float64{0, 1, 2}, []float64{0, 1}, ErrInvalidLength},
		{"one sample", []float64{0}, []float64{0}, ErrInvalidLength},
		{"repeated x", []float64{0, 1, 1}, []float64{0, 1, 2}, ErrInvalidSamplePoints},
		{"decreasing x", []float64{2, 1, 0}, []float64{0, 1, 2}, ErrInvalidSamplePoints},
		{"NaN in x", []float64{0, math.NaN(), 2}, []float64{0, 1, 2}, ErrInvalidSamplePoints},
		{"NaN first", []float64{math.NaN(), 1, 2}, []float64{0, 1, 2}, ErrInvalidSamplePoints},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, err := Interp1(c.x, c.y, []float64{0.5})
			assert.ErrorIs(t, err, c.wantErr)
		})
	}
}

func TestInterp1DoesNotModifyInputs(t *testing.T) {
	x, y, xi := []float64{0, 1, 2}, []float64{3, 1, 4}, []float64{1.5, 0.5}
	xBefore, yBefore, xiBefore := slices.Clone(x), slices.Clone(y), slices.Clone(xi)

	_, err := Interp1(x, y, xi)
	require.NoError(t, err)

	assert.Equal(t, xBefore, x)
	assert.Equal(t, yBefore, y)
	assert.Equal(t, xiBefore, xi)
}

var nan = math.NaN()

func TestFillLinear(t *testing.T) {
	cases := []struct {
		name string
		x    []float64
		want []float64
	}{
		{"nothing missing", []float64{1, 2, 4}, []float64{1, 2, 4}},
		{"gap", []float64{1, nan, 3}, []float64{1, 2, 3}},
		{"long gap", []float64{0, nan, nan, nan, 4}, []float64{0, 1, 2, 3, 4}},
		{"leading, extrapolated", []float64{nan, nan, 2, 3}, []float64{0, 1, 2, 3}},
		{"trailing, extrapolated", []float64{1, 2, nan, nan}, []float64{1, 2, 3, 4}},
		{"one known, unchanged", []float64{nan, 5, nan}, []float64{nan, 5, nan}},
		{"none known, unchanged", []float64{nan, nan}, []float64{nan, nan}},
		{"empty", []float64{}, []float64{}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assertEqualNaN(t, c.want, FillMissing(c.x, FillLinear()))
		})
	}
}

func TestFillConstant(t *testing.T) {
	assertEqualNaN(t, []float64{0, 1, 0, 2}, FillMissing([]float64{nan, 1, nan, 2}, FillConstant(0)))
	assertEqualNaN(t, []float64{7, 7}, FillMissing([]float64{nan, nan}, FillConstant(7)))
}

// The zero Fill is FillLinear.
func TestFillZeroIsLinear(t *testing.T) {
	x := []float64{nan, 1, nan, 3, nan}
	assertEqualNaN(t, FillMissing(x, FillLinear()), FillMissing(x, Fill{}))
}

// FillMissing returns a new slice:
// changing it, even when nothing was missing, doesn't change the input.
func TestFillMissingDoesNotModifyInput(t *testing.T) {
	for _, fill := range []Fill{FillLinear(), FillConstant(0)} {
		x := []float64{nan, 1, nan, 3}
		before := slices.Clone(x)
		y := FillMissing(x, fill)
		y[1] = 100
		assertEqualNaN(t, before, x)
	}
}

// An empty or nil x gives an empty, non-nil result, with either fill.
func TestFillMissingEmptyIsNotNil(t *testing.T) {
	for _, fill := range []Fill{FillLinear(), FillConstant(0)} {
		for _, x := range [][]float64{nil, {}} {
			y := FillMissing(x, fill)
			assert.NotNil(t, y)
			assert.Empty(t, y)
		}
	}
}

// assertEqualNaN asserts got equals want element by element, with NaN equal to NaN,
// which assert.Equal treats as different.
func assertEqualNaN(t *testing.T, want, got []float64) {
	t.Helper()
	if !assert.Len(t, got, len(want)) {
		return
	}
	for i := range want {
		if math.IsNaN(want[i]) {
			assert.True(t, math.IsNaN(got[i]), "got[%d] = %g, want NaN", i, got[i])
			continue
		}
		assert.Equal(t, want[i], got[i], "got[%d]", i)
	}
}

// Between a finite and an infinite sample the line is that infinity, and beyond the finite sample,
// the opposite one.
func TestInterp1AndFillMissingNextToInfinity(t *testing.T) {
	inf := math.Inf(1)
	yi, err := Interp1([]float64{0, 1, 2}, []float64{1, inf, 3}, []float64{0.5, 1, 1.5})
	require.NoError(t, err)
	assert.Equal(t, []float64{inf, inf, inf}, yi)

	assert.Equal(t, []float64{-inf, -inf, 2, 4, 6}, FillMissing([]float64{nan, -inf, 2, nan, 6}, FillLinear()))
	assert.Equal(t, []float64{inf, inf, 1, -inf}, FillMissing([]float64{inf, nan, 1, nan}, FillLinear()))
}
