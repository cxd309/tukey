package dsp

import (
	"math"
	"slices"
	"testing"

	"github.com/cxd309/tukey/internal/reference"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSOSNtaps(t *testing.T) {
	cases := []struct {
		name  string
		order int
		want  int
	}{
		{"even order: 2 sections", 4, 5},
		{"odd order: 2 sections, one first-order", 3, 4},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, testSOS(t, c.order, Lowpass(0.3)).ntaps())
		})
	}
}

// SciPy's tap count and MATLAB's order differ for an odd-order Butterworth,
// whose real pole shares a section with two zeros:
// first-order to SciPy, order 2 to MATLAB.
// They agree for an even order.
func TestSOSSize(t *testing.T) {
	cases := []struct {
		name string
		sos  SOS
		want filterSize
	}{
		{"butter 3", testSOS(t, 3, Lowpass(0.3)), filterSize{ntaps: 4, order: 4}},
		{"butter 4", testSOS(t, 4, Lowpass(0.3)), filterSize{ntaps: 5, order: 4}},
		{"butter 2 bandstop", testSOS(t, 2, Bandstop(0.2, 0.5)), filterSize{ntaps: 5, order: 4}},
		// b2 = 0 in one section and a2 = 0 in the other: SciPy counts one
		// first-order section, MATLAB none
		{"mixed zeros", SOS{{0.2, 0.3, 0, 1, -0.5, 0.2}, {0.4, 0.1, 0.05, 1, -0.3, 0}}, filterSize{ntaps: 4, order: 4}},
		{"gain section", SOS{{2, 0, 0, 1, 0, 0}, {1, 1, 0, 1, -0.8, 0.4}}, filterSize{ntaps: 4, order: 2}},
		{"gain only", SOS{{2, 0, 0, 1, 0, 0}}, filterSize{ntaps: 2, order: 0}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, c.sos.size())
		})
	}
}

// Zeros 1 and 2 over poles ±0.5, then -1 and -3 over ±0.5j.
func TestSOSZPKAndBAByHand(t *testing.T) {
	sos := SOS{{2, -6, 4, 1, 0, -0.25}, {0.5, 2, 1.5, 1, 0, 0.25}}
	f, err := sos.ZPK()
	require.NoError(t, err)
	assert.Equal(t, ZPK{Zeros: []complex128{1, 2, -3, -1}, Poles: []complex128{-0.5, 0.5, -0.5i, 0.5i}, Gain: 1}, f)

	b, a, err := sos.BA()
	require.NoError(t, err)
	assert.Equal(t, []float64{1, 1, -7, -1, 6}, b)
	assert.Equal(t, []float64{1, 0, 0, 0, -0.0625}, a)
}

// Whichever form a filter goes through, it's the same filter,
// with as many zeros, poles and coefficients as the design had.
func TestSOSConvertsBackToTheDesign(t *testing.T) {
	for _, c := range []struct {
		order int
		band  Band
	}{
		{1, Highpass(0.3)},
		{3, Lowpass(0.3)}, // a first-order section
		{8, Lowpass(0.01)},
		{3, Bandstop(0.2, 0.5)},
	} {
		design, err := Butter(c.order, c.band)
		require.NoError(t, err)
		sos, err := design.SOS()
		require.NoError(t, err)
		f, err := sos.ZPK()
		require.NoError(t, err)
		assert.Len(t, f.Zeros, len(design.Zeros), c.band)
		assert.Len(t, f.Poles, len(design.Poles), c.band)
		assert.InEpsilon(t, design.Gain, f.Gain, 1e-14, c.band)

		wantB, wantA, err := design.BA()
		require.NoError(t, err)
		tol := reference.Tolerance{Scaled: 1e-14}
		b, a, err := sos.BA()
		require.NoError(t, err)
		reference.AssertClose(t, "SOS.BA's b", b, wantB, tol)
		reference.AssertClose(t, "SOS.BA's a", a, wantA, tol)
		b, a, err = f.BA()
		require.NoError(t, err)
		reference.AssertClose(t, "SOS.ZPK's b", b, wantB, tol)
		reference.AssertClose(t, "SOS.ZPK's a", a, wantA, tol)
	}
}

// A zero and a pole at 0 cancel, whichever sections they're in, but not if there's only one or the other.
func TestSOSZPKCancelsAtZero(t *testing.T) {
	for _, c := range []struct {
		name         string
		sos          SOS
		zeros, poles int // how many
	}{
		{"gain", SOS{{2, 0, 0, 1, 0, 0}}, 0, 0},
		{"first order", SOS{{1, 1, 0, 1, -0.5, 0}}, 1, 1},
		{"in different sections", SOS{{1, 1, 0, 1, -0.5, 0.25}, {1, -0.5, 0.5, 1, -0.25, 0}}, 3, 3},
		{"zeros only", SOS{{1, 0, 0, 1, -0.5, 0.25}}, 2, 2},
		{"poles only", SOS{{1, -3, 2, 1, 0, 0}}, 2, 2},
	} {
		f, err := c.sos.ZPK()
		require.NoError(t, err, c.name)
		assert.Len(t, f.Zeros, c.zeros, c.name)
		assert.Len(t, f.Poles, c.poles, c.name)
		b, a, err := c.sos.BA()
		require.NoError(t, err, c.name)
		assert.Len(t, b, c.zeros+1, c.name)
		assert.Len(t, a, c.poles+1, c.name)
	}
}

// Filter on b and a gives the sections' output, with a delay too, which a ZPK can't hold.
func TestSOSBAFiltersTheSame(t *testing.T) {
	x := testSignal(50)
	for name, sos := range map[string]SOS{
		"two sections": {{1, 1, 0, 1, -0.5, 0.25}, {1, -0.5, 0.5, 1, -0.25, 0}},
		"a delay":      {{0, 1, 0.5, 1, -0.5, 0.25}, {1, 1, 0, 1, -0.25, 0}},
		"all 0":        {{0, 0, 0, 1, -0.5, 0}},
	} {
		b, a, err := sos.BA()
		require.NoError(t, err, name)
		got, err := Filter(b, a, x)
		require.NoError(t, err, name)
		want, err := SOSFilter(sos, x)
		require.NoError(t, err, name)
		assert.InDeltaSlice(t, want, got, 1e-13, name)
	}
}

// The gain's partial products pass a float64's range, but the gain itself doesn't.
func TestSOSGainDoesNotOverflowOnTheWay(t *testing.T) {
	sos := SOS{{0x1p1000, 0, 0, 1, 0, 0}, {0x1p1000, 0, 0, 1, 0, 0}, {0x1p-1000, 0, 0, 1, 0, 0}}
	f, err := sos.ZPK()
	require.NoError(t, err)
	assert.Equal(t, 0x1p1000, f.Gain)
	b, _, err := sos.BA()
	require.NoError(t, err)
	assert.Equal(t, []float64{0x1p1000}, b)
}

func TestSOSConversionsLeaveInputUnmodified(t *testing.T) {
	sos := testSOS(t, 3, Lowpass(0.3))
	before := slices.Clone(sos)
	_, err := sos.ZPK()
	require.NoError(t, err)
	_, _, err = sos.BA()
	require.NoError(t, err)
	assert.Equal(t, before, sos)
}

func TestSOSConversionsInvalid(t *testing.T) {
	for _, c := range []struct {
		name    string
		sos     SOS
		zpkOnly bool // BA can hold it
	}{
		{"no sections", nil, false},
		{"a0 isn't 1", SOS{{1, 0, 0, 2, 0, 0}}, false},
		{"NaN", SOS{{1, math.NaN(), 0, 1, 0, 0}}, false},
		{"gain too large", SOS{{1e300, 0, 0, 1, 0, 0}, {1e300, 0, 0, 1, 0, 0}}, false},
		{"a too large", SOS{{1, 0, 0, 1, 0, 1e300}, {1, 0, 0, 1, 0, 1e300}}, false},
		{"a delay", SOS{{1, 0, 0, 1, 0, 0}, {0, 1, 0, 1, 0, 0}}, true},
		{"a zero too large", SOS{{1e-300, 1e300, 0, 1, 0, 0}}, true},
	} {
		b, a, err := c.sos.BA()
		if c.zpkOnly {
			assert.NoError(t, err, c.name)
		} else {
			assert.ErrorIs(t, err, ErrInvalidSOS, c.name)
			assert.Nil(t, b, c.name)
			assert.Nil(t, a, c.name)
		}
		if c.name == "a too large" {
			continue // its poles are only 1e150
		}
		f, err := c.sos.ZPK()
		assert.ErrorIs(t, err, ErrInvalidSOS, c.name)
		assert.Equal(t, ZPK{}, f, c.name)
	}
}
