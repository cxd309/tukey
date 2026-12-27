package dsp

import (
	"fmt"
	"math"
	"sort"

	"github.com/cxd309/tukey/internal/floats"
)

// Interp1 returns y, sampled at the strictly increasing points x, interpolated at each point of xi.
// By default it follows straight lines between the samples, and a point of xi outside [x[0], x[len(x)-1]] gives NaN.
// A NaN point of xi always gives NaN.
// Next to an infinite y a straight line is that infinity, its limit, and a curve is an error.
//
//	yi, err := dsp.Interp1([]float64{0, 1, 2}, []float64{0, 10, 0}, []float64{0.5, 1.5}) // [5 5]
//
// Options:
//   - within x's range:
//     InterpolateLinear (the default),
//     InterpolatePrevious,
//     InterpolateNext,
//     InterpolateNearest,
//     InterpolatePCHIP,
//     InterpolateSpline, or,
//     InterpolateMakima
//   - outside x's range:
//     ExtrapolateLinear,
//     ExtrapolateNearest,
//     ExtrapolateConstant, or,
//     ExtrapolateCurve
//
// Units:
//   - x and xi share a unit
//   - yi is in y's unit
//
// Returns:
//   - ErrInvalidLength for an x and y of different lengths, or shorter than 2.
//   - ErrInvalidSamplePoints for:
//     an x that isn't strictly increasing, including one with a NaN,
//     an infinite x with InterpolatePCHIP, InterpolateSpline or InterpolateMakima
//   - ErrInvalidParameter for a NaN or infinite y with InterpolatePCHIP, InterpolateSpline or InterpolateMakima.
//   - ErrInvalidOption for ExtrapolateCurve without InterpolatePCHIP, InterpolateSpline or InterpolateMakima.
//
// Equivalent to:
//   - scipy.interpolate.interp1d(x, y, bounds_error=False)(xi)
//   - MATLAB interp1(x, y, xi)
func Interp1(x, y, xi []float64, opts ...Interp1Option) (yi []float64, err error) {
	cfg := interp1Config{interpolator: linearInterp{}, extrapolator: constantInterp(math.NaN())}
	for _, opt := range opts {
		opt(&cfg)
	}
	curve, isCurve := cfg.interpolator.(*curveInterp)
	if cfg.extrapolator == nil {
		if !isCurve {
			return nil, fmt.Errorf("%w: ExtrapolateCurve needs InterpolatePCHIP, InterpolateSpline or InterpolateMakima", ErrInvalidOption)
		}
		cfg.extrapolator = curve
	}
	if len(x) != len(y) || len(x) < 2 {
		return nil, fmt.Errorf("%w: x and y need the same length, at least 2, got %d and %d", ErrInvalidLength, len(x), len(y))
	}
	for i := 1; i < len(x); i++ {
		if !(x[i] > x[i-1]) { // false for NaN too
			return nil, fmt.Errorf("%w: x must be strictly increasing, x[%d] = %g and x[%d] = %g", ErrInvalidSamplePoints, i-1, x[i-1], i, x[i])
		}
	}
	if isCurve {
		if err = curve.fit(x, y); err != nil {
			return nil, err
		}
	}
	yi = make([]float64, len(xi))
	for j, q := range xi {
		switch {
		case math.IsNaN(q):
			yi[j] = math.NaN()
		case q < x[0] || q > x[len(x)-1]:
			yi[j] = cfg.extrapolator.extrapolate(x, y, q)
		default:
			yi[j] = cfg.interpolator.interpolate(x, y, q)
		}
	}
	return
}

// Interp1Option configures Interp1:
//
// Within x's range:
//   - InterpolateLinear,
//   - InterpolatePrevious,
//   - InterpolateNext,
//   - InterpolateNearest,
//   - InterpolatePCHIP,
//   - InterpolateSpline,
//   - InterpolateMakima
//
// Outside x's range:
//   - ExtrapolateLinear,
//   - ExtrapolateNearest,
//   - ExtrapolateConstant,
//   - ExtrapolateCurve.
type Interp1Option func(*interp1Config)

// InterpolateLinear draws a straight line between the samples either side.
// It's the default.
//
// Equivalent to:
//   - scipy.interpolate.interp1d's kind='linear', its default
//   - matlab interp1(x, y, xi, 'linear'), its default
func InterpolateLinear() Interp1Option {
	return func(c *interp1Config) { c.interpolator = linearInterp{} }
}

// InterpolatePrevious holds each sample's value until the next sample,
// which suits a value that changes in steps, such as a gear or a flag.
//
// Equivalent to:
//   - scipy.interpolate.interp1d's kind='previous'
//   - matlab interp1(x, y, xi, 'previous')
func InterpolatePrevious() Interp1Option {
	return func(c *interp1Config) { c.interpolator = previousInterp{} }
}

// InterpolateNext takes the value of the next sample
//
// Equivalent to:
//   - scipy.interpolate.interp1d's kind='next'
//   - matlab interp1(x, y, xi, 'next')
func InterpolateNext() Interp1Option {
	return func(c *interp1Config) { c.interpolator = nextInterp{} }
}

// InterpolateNearest takes the value of nearest sample, the later one when halfway.
//
// Equivalent to:
//   - scipy.interpolate.interp1d's kind='nearest-up', where 'nearest' takes the earlier sample when halfway
//   - MATLAB interp1(x, y, xi, 'nearest')
func InterpolateNearest() Interp1Option {
	return func(c *interp1Config) { c.interpolator = nearestInterp{} }
}

// InterpolatePCHIP draws a smooth curve that never goes beyond the samples either side.
// It rises only where the samples rise and is flat at each peak and trough,
// which suits a value that can't overshoot, such as a level that's never negative.
//
// Equivalent to:
//   - scipy.interpolate.PchipInterpolator(x, y)(xi)
//   - MATLAB interp1(x, y, xi, 'pchip')
func InterpolatePCHIP() Interp1Option {
	return func(c *interp1Config) { c.interpolator = &curveInterp{chooseSlopes: pchipSlopes} }
}

// InterpolateSpline draws a cubic spline (the smoothest curve) as its slope and curvature are both continuous.
// It's the most accurate for smooth samples with little noise, but overshoots either side of a sudden step.
// Every sample affects the whole curve.
// The first two intervals share one cubic, as do the last two, which is known as the not-a-knot condition.
//
// Equivalent to:
//   - scipy.interpolate.CubicSpline(x, y)(xi)
//   - MATLAB interp1(x, y, xi, 'spline')
func InterpolateSpline() Interp1Option {
	return func(c *interp1Config) { c.interpolator = &curveInterp{chooseSlopes: splineSlopes} }
}

// InterpolateMakima draws a modified Akima curve, which is flatter than a cubic spline next to a sudden step,
// and rounder at peaks and troughs than a curve that can't overshoot.
// Each sample affects only the three intervals either side of it.
//
// Equivalent to:
//   - scipy.interpolate.Akima1DInterpolator(x, y, method='makima')(xi),
//     except where y changes by less than about 1e-9 of its largest changes,
//     where SciPy uses a plain average
//   - MATLAB interp1(x, y, xi, 'makima')
func InterpolateMakima() Interp1Option {
	return func(c *interp1Config) { c.interpolator = &curveInterp{chooseSlopes: makimaSlopes} }
}

// ExtrapolateLinear continues the line through the first two points of x below its range,
// and through the last two above it.
//
// Equivalent to:
//   - scipy.interpolate.interp1d's fill_value='extrapolate'
//   - MATLAB interp1(x, y, xi, 'linear', 'extrap')
func ExtrapolateLinear() Interp1Option {
	return func(c *interp1Config) { c.extrapolator = linearInterp{} }
}

// ExtrapolateNearest holds the first value of y below x's range, and the last above it.
//
// Equivalent to:
//   - numpy.interp(xi, x, y)
//   - MATLAB griddedInterpolant(x, y, 'linear', 'nearest')
func ExtrapolateNearest() Interp1Option {
	return func(c *interp1Config) { c.extrapolator = nearestInterp{} }
}

// ExtrapolateConstant gives value everywhere outside x's range.
//
// Units: value is in y's unit
//
// Equivalent to:
//   - scipy.interpolate.interp1d's bounds_error=False, fill_value=value
//   - MATLAB interp1(x, y, xi, 'linear', value)
func ExtrapolateConstant(value float64) Interp1Option {
	return func(c *interp1Config) { c.extrapolator = constantInterp(value) }
}

// ExtrapolateCurve continues the first cubic of a curve below x's range, and the last above it.
// It needs InterpolatePCHIP, InterpolateSpline or InterpolateMakima.
// A cubic soon goes far from the samples, so it's only useful to about one interval beyond them.
//
// Equivalent to:
//   - extrapolate=True in scipy.interpolate's PchipInterpolator, CubicSpline and Akima1DInterpolator
//   - MATLAB interp1(x, y, xi, method, 'extrap')
func ExtrapolateCurve() Interp1Option {
	return func(c *interp1Config) { c.extrapolator = nil }
}

// FillMissing returns x with each NaN replaced as fill says.
// With FillLinear, fewer than two known samples leave x unchanged, as there's no line to draw.
//
//	y := dsp.FillMissing([]float64{1, math.NaN(), 3}, dsp.FillLinear()) // [1 2 3]
//
// Units: same as x
//
// Equivalent to:
//   - SciPy has none
//   - MATLAB fillmissing(x, 'linear'), or fillmissing(x, 'constant', value)
func FillMissing(x []float64, fill Fill) (y []float64) {
	if fill.constant {
		y = fillConstant(x, fill.value)
		return
	}
	y = fillLinear(x)
	return
}

// Fill is how FillMissing replaces missing samples, which are NaN:
// FillLinear, the zero Fill, or FillConstant.
type Fill struct {
	constant bool
	value    float64
}

// FillLinear fills each gap by linear interpolation between the known samples either side,
// and each end by extending the line through its nearest two.
// It's the zero Fill.
//
// Equivalent to:
//   - SciPy has none
//   - MATLAB fillmissing(x, 'linear')
func FillLinear() (fill Fill) {
	return
}

// FillConstant fills every missing sample with value.
// FillConstant(math.NaN()) leaves x as it is.
//
// Units: value is in x's unit
//
// Equivalent to:
//   - SciPy has none
//   - MATLAB fillmissing(x, 'constant', value)
func FillConstant(value float64) (fill Fill) {
	fill = Fill{constant: true, value: value}
	return
}

// interpolator is how Interp1 finds y at a q within x's range.
type interpolator interface {
	interpolate(x, y []float64, q float64) (v float64)
}

// extrapolator is how Interp1 finds y at a q outside x's range.
type extrapolator interface {
	extrapolate(x, y []float64, q float64) (v float64)
}

// interp1Config is Interp1's settings, built from Interp1Options.
type interp1Config struct {
	interpolator interpolator
	extrapolator extrapolator // or nil to continue the interpolator's curve
}

// linearInterp draws straight lines between the samples, and continues them beyond the ends.
type linearInterp struct{}

// interpolate is y itself on a sample point, and the line through the samples either side between them.
func (linearInterp) interpolate(x, y []float64, q float64) (v float64) {
	i := sort.SearchFloat64s(x, q) // the first x[i] >= q
	if x[i] == q {
		return y[i]
	}
	v = line(x[i-1], y[i-1], x[i], y[i], q)
	return
}

// extrapolate is the line through the two samples at the end nearest q.
func (linearInterp) extrapolate(x, y []float64, q float64) (v float64) {
	i := 0 // the first of the two
	if q > x[0] {
		i = len(x) - 2
	}
	v = line(x[i], y[i], x[i+1], y[i+1], q)
	return
}

// previousInterp holds each sample's value until the next
type previousInterp struct{}

// interpolate is the y of the last sample at or below q
func (previousInterp) interpolate(x, y []float64, q float64) (v float64) {
	i := sort.SearchFloat64s(x, q) // the first x[i] >= q
	if x[i] > q {
		i--
	}
	return y[i]
}

// nextInterp takes the next sample's value
type nextInterp struct{}

// interpolate is the y of the first sample at or after q
func (nextInterp) interpolate(x, y []float64, q float64) (v float64) {
	i := sort.SearchFloat64s(x, q) // the first x[i] >= q
	return y[i]
}

// nearestInterp takes the nearest sample's value, which beyond the ends is the end's
type nearestInterp struct{}

// interpolate is the y of the sample nearest q, the later one when halfway
func (nearestInterp) interpolate(x, y []float64, q float64) (v float64) {
	i := sort.SearchFloat64s(x, q) // the first x[i] >=q
	if x[i] > q && q-x[i-1] < x[i]-q {
		i--
	}
	return y[i]
}

// extrapolate is the y of the end nearest q.
func (nearestInterp) extrapolate(x, y []float64, q float64) (v float64) {
	if q < x[0] {
		return y[0]
	}
	return y[len(y)-1]
}

// constantInterp is the same value everywhere.
type constantInterp float64

// extrapolate is the constant.
func (c constantInterp) extrapolate(_, _ []float64, _ float64) (v float64) {
	return float64(c)
}

// line is the value at q of the straight line through (x0, y0) and (x1, y1),
// or the limit next to an infinite y.
func line(x0, y0, x1, y1, q float64) (v float64) {
	if v, ok := floats.InfiniteEnd(y0, y1, (q-x0)/(x1-x0)); ok {
		return v
	}
	slope := (y1 - y0) / (x1 - x0)
	v = slope*(q-x0) + y0
	return
}

// fillConstant replaces each NaN in x with value.
func fillConstant(x []float64, value float64) (y []float64) {
	y = make([]float64, len(x))
	copy(y, x)
	for i, v := range y {
		if math.IsNaN(v) {
			y[i] = value
		}
	}
	return
}

// fillLinear replaces each NaN in x by the line through the known samples either side of it,
// or, before the first or after the last known sample, through the nearest two.
func fillLinear(x []float64) (y []float64) {
	y = make([]float64, len(x))
	copy(y, x)
	known := knownIndices(x)
	if len(known) < 2 {
		return
	}
	k := 0 // known[k] and known[k+1] bracket the sample being filled
	for i, v := range x {
		if !math.IsNaN(v) {
			continue
		}
		for k+2 < len(known) && known[k+1] < i {
			k++
		}
		lo, hi := known[k], known[k+1]
		y[i] = line(float64(lo), x[lo], float64(hi), x[hi], float64(i))
	}
	return
}

// knownIndices is the index of every sample of x that isn't NaN.
func knownIndices(x []float64) (known []int) {
	for i, v := range x {
		if !math.IsNaN(v) {
			known = append(known, i)
		}
	}
	return
}
