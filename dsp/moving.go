package dsp

import (
	"fmt"
	"math"

	"github.com/cxd309/tukey/internal/floats"
)

// MovMean replaces each sample of x with the mean of the n samples centred on it,
// biased towards before when even n.
// Near the ends the window holds only the samples inside x.
// A window holding a NaN gives NaN, unless MovOmitNaN is given.
// Each mean is summed with compensation, so mixed size values retain accuracy.
// In testing run time is invariant of length n.
//
//	y, err := dsp.MovMean([]float64{1, 2, 6, 4}, 3) // [1.5, 3, 4, 5]
//
// Options:
//   - MovOmitNaN leaves NaN out of each window, where by default one NaN makes the result NaN
//
// Units:
//   - n is a number of samples
//   - y is in x's unit
//
// Returns: ErrInvalidLength for an n below 1
//
// Equivalent to:
//   - scipy.ndimage.uniform_filter1d(x, n), except near the ends, where it extends x
//   - matlab movmean(x, n)
func MovMean(x []float64, n int, opts ...MovOption) (y []float64, err error) {
	return moving[meanStat](x, n, opts)
}

// MovMax replaces each sample of x with the largest of the n samples centred on it,
// or for an even n, one more before the centre than after.
// Near the ends the window holds only the samples inside x.
// A window holding a NaN gives NaN, unless MovOmitNaN is given.
// In testing run time is invariant of length n.
//
//	y, err := dsp.MovMax([]float64{5, 1, 4, 2, 8}, 3) // [5, 5, 4, 8, 8]
//
// Options:
//   - MovOmitNaN leaves NaN out of each window, where by default one NaN makes the result NaN
//
// Units:
//   - n is a number of samples
//   - y is in x's unit
//
// Returns: ErrInvalidLength for an n below 1
//
// Equivalent to:
//   - scipy.ndimage.maximum_filter1d(x, n), except at a NaN
//   - matlab movmax(x, n, 'includenan'), or movmax(x, n) with MovOmitNaN
func MovMax(x []float64, n int, opts ...MovOption) (y []float64, err error) {
	return moving[maxStat](x, n, opts)
}

// MovMin replaces each sample of x with the smallest of the n samples centred on it,
// or for an even n, one more before the centre than after.
// Near the ends the window holds only the samples inside x.
// A window holding a NaN gives NaN, unless MovOmitNaN is given.
// In testing run time is invariant of length n.
//
//	y, err := dsp.MovMin([]float64{5, 1, 4, 2, 8}, 3) // [1, 1, 1, 2, 2]
//
// Options:
//   - MovOmitNaN leaves NaN out of each window, where by default one NaN makes the result NaN
//
// Units:
//   - n is a number of samples
//   - y is in x's unit
//
// Returns: ErrInvalidLength for an n below 1
//
// Equivalent to:
//   - scipy.ndimage.minimum_filter1d(x, n), except at a NaN
//   - matlab movmin(x, n, 'includenan'), or movmin(x, n) with MovOmitNaN
func MovMin(x []float64, n int, opts ...MovOption) (y []float64, err error) {
	return moving[minStat](x, n, opts)
}

// MovOption configures MovMean, MovMax, MovMin: MovOmitNaN
type MovOption func(*movConfig)

// MovOmitNaN leaves NaN out of each window, so a window gives NaN only if it holds nothing else.
//
// Equivalent to:
//   - no scipy equivalent
//   - matlab 'omitnan', default on movmax and movmin but not movmean
func MovOmitNaN() MovOption {
	return func(c *movConfig) { c.omitNaN = true }
}

// movConfig is the moving function's settings, built from MovOptions
type movConfig struct {
	omitNaN bool
}

// windowStat keeps a running statistic, such as a mean, as samples are added to it.
// S is the type itself, so meanStat is a windowStat[meanStat].
// Its zero value has no samples yet.
type windowStat[S any] interface {
	// add returns the statistic after adding the sample v.
	add(v float64) S
	// merge returns the statistic of its own samples and other's together.
	merge(other S) S
	// value returns the result, the statistic of every sample added so far.
	value() float64
}

// moving is the statistic S of the n samples centred on each sample of x
func moving[S windowStat[S]](x []float64, n int, opts []MovOption) (y []float64, err error) {
	var cfg movConfig
	for _, opt := range opts {
		opt(&cfg)
	}
	if n < 1 {
		return nil, fmt.Errorf("%w: a moving window needs a positive length, got %d", ErrInvalidLength, n)
	}
	window := slidingWindow[S]{x: x, omitNaN: cfg.omitNaN}
	y = make([]float64, len(x))
	for i := range x {
		window.slide(max(i-n/2, 0), min(i+(n-1)/2+1, len(x)))
		y[i] = window.value()
	}
	return
}

// slidingWindow is the statistic S of x[start:end], as both move forwards.
// Samples are never subtracted, so one that's gone leaves nothing behind.
// Instead, the window is in two parts:
//   - older is a stack of statistics, the top one for all the older samples,
//     and each below it for one sample fewer, so taking off the top drops a sample
//   - newer is the statistic of the samples after those
type slidingWindow[S windowStat[S]] struct {
	x          []float64
	omitNaN    bool
	start, end int
	older      []S
	newer      S
}

// slide moves the window on to x[start:end]
func (w *slidingWindow[S]) slide(start, end int) {
	for ; w.start < start; w.start++ {
		if len(w.older) == 0 {
			w.rebuild()
		}
		w.older = w.older[:len(w.older)-1]
	}
	for ; w.end < end; w.end++ {
		w.newer = w.with(w.newer, w.x[w.end])
	}
}

// rebuild moves ever sample from newer to older, working backwards from the last
func (w *slidingWindow[S]) rebuild() {
	var stat, empty S
	for i := w.end - 1; i >= w.start; i-- {
		stat = w.with(stat, w.x[i])
		w.older = append(w.older, stat)
	}
	w.newer = empty
}

// with is stat with v as well, unless v is a NaN to leave out
func (w *slidingWindow[S]) with(stat S, v float64) S {
	if w.omitNaN && math.IsNaN(v) {
		return stat
	}
	return stat.add(v)
}

// value is the statistic of the whole window
func (w *slidingWindow[S]) value() float64 {
	if len(w.older) == 0 {
		return w.newer.value()
	}
	return w.older[len(w.older)-1].merge(w.newer).value()
}

// meanStat is the mean of a window, NaN if it's empty
type meanStat struct {
	sum   floats.Sum
	count int
}

func (s meanStat) add(v float64) meanStat {
	s.sum.Add(v)
	s.count++
	return s
}

func (s meanStat) merge(other meanStat) meanStat {
	s.sum.AddSum(other.sum)
	s.count += other.count
	return s
}

func (s meanStat) value() float64 {
	return s.sum.Total() / float64(s.count)
}

// maxStat is the maximum of a window, NaN if it's empty or holds a NaN
type maxStat struct {
	largest float64
	any     bool // whether it has any samples yet
}

func (s maxStat) add(v float64) maxStat {
	if s.any {
		v = max(v, s.largest)
	}
	return maxStat{largest: v, any: true}
}

func (s maxStat) merge(other maxStat) maxStat {
	if !other.any {
		return s
	}
	return s.add(other.largest)
}

func (s maxStat) value() float64 {
	if !s.any {
		return math.NaN()
	}
	return s.largest
}

// minStat is the minimum of a window, NaN if it's empty of holds a NaN
type minStat struct {
	smallest float64
	any      bool // whether it has any samples yet
}

func (s minStat) add(v float64) minStat {
	if s.any {
		v = min(v, s.smallest)
	}
	return minStat{smallest: v, any: true}
}

func (s minStat) merge(other minStat) minStat {
	if !other.any {
		return s
	}
	return s.add(other.smallest)
}

func (s minStat) value() float64 {
	if !s.any {
		return math.NaN()
	}
	return s.smallest
}
