package dsp

import (
	"fmt"
	"math"
	"sort"
)

// curveInterp joins neighbouring samples with cubics.
// Each cubic is fixed by the value and the slope at its two samples, so a kind of curve is a way of choosing slopes.
type curveInterp struct {
	chooseSlopes func(widths, gradients []float64) (slopes []float64)
	slopes       []float64 // of the curve at each sample, set by fit
}

// fit works out the curve's slope at each sample, which interpolate and extrapolate need
func (c *curveInterp) fit(x, y []float64) (err error) {
	for i := range x {
		if math.IsInf(x[i], 0) {
			return fmt.Errorf("%w: a curve needs finite samples, x[%d] = %g", ErrInvalidSamplePoints, i, x[i])
		}
		if math.IsNaN(y[i]) || math.IsInf(y[i], 0) {
			return fmt.Errorf("%w: a curve needs finite samples, y[%d] = %g", ErrInvalidParameter, i, y[i])
		}
	}
	widths := make([]float64, len(x)-1)    // of each interval between samples
	gradients := make([]float64, len(x)-1) // of the straight line across each interval
	for i := range widths {
		widths[i] = x[i+1] - x[i]
		gradients[i] = (y[i+1] - y[i]) / widths[i]
	}
	if len(widths) == 1 {
		c.slopes = []float64{gradients[0], gradients[0]} // two samples only make a straight line
		return
	}
	c.slopes = c.chooseSlopes(widths, gradients)
	return
}

// interpolate is the cubic through the samples either side of q
func (c *curveInterp) interpolate(x, y []float64, q float64) (v float64) {
	i := sort.SearchFloat64s(x, q) // the first x[i] >= q
	i = min(max(i-1, 0), len(x)-2) // the interval q is in, or the end one nearest it
	width := x[i+1] - x[i]
	gradient := (y[i+1] - y[i]) / width
	before, after := c.slopes[i], c.slopes[i+1]
	cubic := (before + after - 2*gradient) / width / width

	// measured from the nearer sample, so that the curve goes through both exactly
	if fromStart, fromEnd := q-x[i], q-x[i+1]; fromStart < -fromEnd {
		square := (3*gradient - 2*before - after) / width
		v = y[i] + fromStart*(before+fromStart*(square+fromStart*cubic))
	} else {
		square := (before + 2*after - 3*gradient) / width
		v = y[i+1] + fromEnd*(after+fromEnd*(square+fromEnd*cubic))
	}
	return
}

// extrapolate continues the cubic at the end nearest q
func (c *curveInterp) extrapolate(x, y []float64, q float64) (v float64) {
	return c.interpolate(x, y, q)
}

// pchipSlopes keeps the curve between the samples either side, with Fritsch and Butland's formula.
// Each slope is 0 at a peak, a trough or next to a flat interval,
// and otherwise a harmonic mean of the gradients either side, which is never more than 3 times the smaller.
func pchipSlopes(widths, gradients []float64) (slopes []float64) {
	last := len(widths) - 1
	slopes = make([]float64, len(widths)+1)
	slopes[0] = pchipEndSlope(widths[0], widths[1], gradients[0], gradients[1])
	for i := 1; i <= last; i++ {
		before, after := gradients[i-1], gradients[i]
		if before == 0 || after == 0 || (before > 0) != (after > 0) {
			continue // leaving 0
		}
		// the gradient of the narrower interval counts for more
		weightBefore := widths[i-1] + 2*widths[i]
		weightAfter := 2*widths[i-1] + widths[i]
		slopes[i] = (weightBefore + weightAfter) / (weightBefore/before + weightAfter/after)
	}
	slopes[last+1] = pchipEndSlope(widths[last], widths[last-1], gradients[last], gradients[last-1])
	return
}

// pchipEndSlope is the slope at an end sample of the parabola through the nearest three,
// limited so that the curve stays between the end two,
// width and gradient are the end interval's, and nextWidth and nextGradient those of the one beside it
func pchipEndSlope(width, nextWidth, gradient, nextGradient float64) (slope float64) {
	slope = ((2*width+nextWidth)*gradient - width*nextGradient) / (width + nextWidth)
	switch {
	case gradient == 0 || (slope > 0) != (gradient > 0):
		return 0
	case (gradient > 0) != (nextGradient > 0) && math.Abs(slope) > 3*math.Abs(gradient):
		return 3 * gradient
	}
	return
}

// makimaSlopes is the modified Akima formula.
// Each slope is an average of the gradients either side,
// where the side whose gradients are changing less, and are smaller, counts for more.
func makimaSlopes(widths, gradients []float64) (slopes []float64) {
	// a slope depends on two gradients either side, so two more at each end continue the last two in a line
	n := len(gradients)
	extended := make([]float64, n+4)
	copy(extended[2:], gradients)
	extended[1] = 2*extended[2] - extended[3]
	extended[0] = 2*extended[1] - extended[2]
	extended[n+2] = 2*extended[n+1] - extended[n]
	extended[n+3] = 2*extended[n+2] - extended[n+1]

	roughness := func(a, b float64) float64 { return math.Abs(b-a) + math.Abs(b+a)/2 }
	slopes = make([]float64, len(widths)+1)
	for i := range slopes {
		before, after := extended[i+1], extended[i+2]
		roughBefore := roughness(extended[i], before)
		roughAfter := roughness(after, extended[i+3])
		if total := roughBefore + roughAfter; total > 0 { // otherwise all four gradients are 0, and so is the slope
			slopes[i] = before*(roughAfter/total) + after*(roughBefore/total)
		}
	}
	return
}

// splineSlopes makes the curvature continuous at every sample, which takes a set of equations, one for each slope.
// The first two intervals share one cubic, and so do the last two, which is called not-a-knot
func splineSlopes(widths, gradients []float64) (slopes []float64) {
	last := len(widths) - 1
	if last == 1 {
		// the parabola through three samples
		bend := (gradients[1] - gradients[0]) / (widths[0] + widths[1])
		return []float64{gradients[0] - bend*widths[0], gradients[0] + bend*widths[0], gradients[1] + bend*widths[1]}
	}
	slopes = make([]float64, len(widths)+1)
	ratios := make([]float64, len(widths)+1) // slopes[i] = its value so far - ratios[i]*slopes[i+1]

	// down, taking the previous slope out of each equation
	firstTwo := widths[0] + widths[1]
	ratios[0] = firstTwo / widths[1]
	slopes[0] = splineEndValue(widths[0], widths[1], gradients[0], gradients[1]) / widths[1]
	for i := 1; i <= last; i++ {
		before, after := widths[i-1], widths[i]
		value := 3 * (after*gradients[i-1] + before*gradients[i])
		pivot := 2*(before+after) - after*ratios[i-1]
		ratios[i] = before / pivot
		slopes[i] = (value - after*slopes[i-1]) / pivot
	}
	lastTwo := widths[last] + widths[last-1]
	value := splineEndValue(widths[last], widths[last-1], gradients[last], gradients[last-1])
	slopes[last+1] = (value - lastTwo*slopes[last]) / (widths[last-1] - lastTwo*ratios[last])

	// and back up, putting the next slope in
	for i := last; i >= 0; i-- {
		slopes[i] -= ratios[i] * slopes[i+1]
	}
	return
}

// splineEndValue is the right hand side of the equation for an end slope.
// width and gradient are the end interval's, and nextWidth and nextGradient those of the one beside it
func splineEndValue(width, nextWidth, gradient, nextGradient float64) (value float64) {
	both := width + nextWidth
	return ((width+2*both)*nextWidth*gradient + width*width*nextGradient) / both
}
