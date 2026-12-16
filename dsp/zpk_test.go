package dsp

import (
	"math"
	"slices"
	"testing"

	"github.com/cxd309/tukey/internal/poly"
	"github.com/cxd309/tukey/internal/reference"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// A caller-built ZPK with a conjugate pair expands to real coefficients:
// zeros +-j and poles 0.5+-0.5j give b= [1, 0, 1], a= [1, -1, 0.5].
func TestZPKBAConjugatePairs(t *testing.T) {
	f := ZPK{
		Zeros: []complex128{1i, -1i},
		Poles: []complex128{complex(0.5, 0.5), complex(0.5, -0.5)},
		Gain:  1,
	}
	b, a, err := f.BA()
	require.NoError(t, err)
	assert.Equal(t, []float64{1, 0, 1}, b)
	assert.Equal(t, []float64{1, -1, 0.5}, a)
}

func TestZPKBARejectsUnpairedComplexRoots(t *testing.T) {
	cases := []struct {
		name string
		f    ZPK
	}{
		{"unpaired zero", ZPK{Zeros: []complex128{1i}, Gain: 1}},
		{"unpaired pole", ZPK{Poles: []complex128{complex(0.5, 0.5)}, Gain: 1}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, _, err := c.f.BA()
			assert.ErrorIs(t, err, ErrInvalidZPK)
		})
	}
}

// Cascading the sections must give back the same filter as BA:
// multiplying each section's b (and a) polynomials together should reproduce b (and a).
func TestSOSCascadesToBA(t *testing.T) {
	for _, band := range []Band{Lowpass(0.3), Highpass(0.2), Bandpass(0.2, 0.5), Bandstop(0.2, 0.5)} {
		t.Run(band.String(), func(t *testing.T) {
			f, err := Butter(3, band) // odd order: exercises the first-order section
			require.NoError(t, err)
			b, a, err := f.BA()
			require.NoError(t, err)
			sos, err := f.SOS()
			require.NoError(t, err)

			cascadeB, cascadeA := []float64{1}, []float64{1}
			for _, s := range sos {
				cascadeB = poly.Mul(cascadeB, s[:3])
				cascadeA = poly.Mul(cascadeA, s[3:])
			}
			// padding sections carry a pole and zero at the origin, which appear as trailing zeros,
			// so trim to BA's length before comparing
			tol := reference.Tolerance{Rel: 1e-13, Scaled: 1e-13}
			reference.AssertClose(t, "b", cascadeB[:len(b)], b, tol)
			reference.AssertClose(t, "a", cascadeA[:len(a)], a, tol)
		})
	}
}

func TestSOSRejectsUnpairedComplexRoots(t *testing.T) {
	_, err := ZPK{Poles: []complex128{complex(0.5, 0.5)}, Gain: 1}.SOS()
	assert.ErrorIs(t, err, ErrInvalidZPK)
}

func TestSOSDoesNotModifyZPK(t *testing.T) {
	f, err := Butter(4, Bandpass(0.2, 0.5))
	require.NoError(t, err)
	zeros, poles := slices.Clone(f.Zeros), slices.Clone(f.Poles)

	_, err = f.SOS()
	require.NoError(t, err)
	assert.Equal(t, zeros, f.Zeros)
	assert.Equal(t, poles, f.Poles)
}

func TestZPKRejectsNonFinite(t *testing.T) {
	nan, inf := math.NaN(), math.Inf(1)
	cases := map[string]ZPK{
		"NaN gain":      {Gain: nan},
		"infinite gain": {Gain: -inf},
		"NaN zero":      {Zeros: []complex128{complex(nan, 0)}, Gain: 1},
		"infinite pole": {Poles: []complex128{complex(0.5, inf), complex(0.5, -inf)}, Gain: 1},
	}
	for name, f := range cases {
		_, _, err := f.BA()
		assert.ErrorIs(t, err, ErrInvalidZPK, "BA, %s", name)
		_, err = f.SOS()
		assert.ErrorIs(t, err, ErrInvalidZPK, "SOS, %s", name)
	}
}

// b and a are the form Filter takes, so the sections filter the same,
// whichever of b and a is the longer.
func TestZPKFromBAFiltersTheSame(t *testing.T) {
	x := make([]float64, 50)
	for i := range x {
		x[i] = math.Sin(float64(i*i) / 10)
	}
	for _, c := range []struct {
		name string
		b, a []float64
	}{
		{"same length", []float64{2, 1, -1}, []float64{4, -1, -0.5}},
		{"b shorter", []float64{1}, []float64{1, -0.5, 0.25}},
		{"a shorter", []float64{1, -3, 2, 0.25}, []float64{2, -1}},
		{"FIR", []float64{0.25, 0.5, 0.25}, []float64{1}},
		{"gain", []float64{3}, []float64{2}},
		{"zeros at the end of both", []float64{1, 2, 0, 0}, []float64{1, -0.5, 0.06, 0}},
	} {
		f, err := ZPKFromBA(c.b, c.a)
		require.NoError(t, err, c.name)
		assert.Len(t, f.Zeros, len(f.Poles), c.name)
		sos, err := f.SOS()
		require.NoError(t, err, c.name)
		got, err := SOSFilter(sos, x)
		require.NoError(t, err, c.name)
		want, err := Filter(c.b, c.a, x)
		require.NoError(t, err, c.name)
		assert.InDeltaSlice(t, want, got, 1e-14, c.name)
	}
}

// A design's (b, a) converts to the zeros, poles and gain of those coefficients, so BA gives them back,
// even where the poles are crowded.
func TestZPKFromBAGivesBackBA(t *testing.T) {
	for _, c := range []struct {
		order int
		band  Band
	}{
		{1, Highpass(0.3)},
		{4, Lowpass(0.3)},
		{8, Lowpass(0.01)},
		{4, Bandpass(0.30, 0.31)},
		{3, Bandstop(0.2, 0.5)},
	} {
		design, err := Butter(c.order, c.band)
		require.NoError(t, err)
		b, a, err := design.BA()
		require.NoError(t, err)
		f, err := ZPKFromBA(b, a)
		require.NoError(t, err)
		gotB, gotA, err := f.BA()
		require.NoError(t, err)
		tol := reference.Tolerance{Scaled: 1e-14}
		reference.AssertClose(t, "b", gotB, b, tol)
		reference.AssertClose(t, "a", gotA, a, tol)
	}
}

func TestZPKFromBALeavesInputsUnmodified(t *testing.T) {
	b, a := []float64{1, 2, 0}, []float64{2, -1}
	_, err := ZPKFromBA(b, a)
	require.NoError(t, err)
	assert.Equal(t, []float64{1, 2, 0}, b)
	assert.Equal(t, []float64{2, -1}, a)
}

func TestZPKFromBAInvalid(t *testing.T) {
	one := []float64{1}
	for _, c := range []struct {
		name string
		b, a []float64
	}{
		{"empty b", nil, one},
		{"empty a", one, nil},
		{"a[0] of 0", one, []float64{0, 1}},
		{"b[0] of 0, a delay", []float64{0, 1}, one},
		{"b all 0", []float64{0, 0}, one},
		{"NaN in b", []float64{1, math.NaN()}, one},
		{"infinity in a", one, []float64{1, math.Inf(1)}},
		{"a pole too large", one, []float64{1e-300, 1e300}},
		{"a gain too large", []float64{1e300}, []float64{1e-300}},
	} {
		f, err := ZPKFromBA(c.b, c.a)
		assert.ErrorIs(t, err, ErrInvalidCoefficients, c.name)
		assert.Equal(t, ZPK{}, f, c.name)
	}
}
