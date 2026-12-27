package dsp

import (
	"fmt"
	"math"
	"math/cmplx"
	"slices"

	"github.com/cxd309/tukey/fft"
	"github.com/cxd309/tukey/internal/floats"
)

// FindSignal returns the window of data closest to signal, by the sum of squared differences,
// with ties to the earliest window.
// By default it's SearchHybrid, exact at close to the cost of an FFT.
// A NaN in data makes its windows' distances NaN, and a NaN distance never wins.
//
//	match, err := dsp.FindSignal(recording, template)
//	found := recording[match.Start : match.Stop+1]
//
// Options:
//   - SearchHybrid (default) is exact, and close to the fastest,
//     SearchDirect is exact and the simplest, but the slowest, and
//     SearchFast is the fastest, but can confuse windows that are almost equally close
//
// Units:
//   - Start and Stop are sample indices, Stop inclusive
//   - Distance is in data's unit squared
//
// Returns: ErrSignalTooShort for an empty signal, or one longer than data.
//
// Equivalent to:
//   - SciPy has none
//   - MATLAB [istart, istop, dist] = findsignal(data, signal), with 0-based indices
func FindSignal(data, signal []float64, opts ...FindSignalOption) (match SignalMatch, err error) {
	if len(signal) == 0 || len(signal) > len(data) {
		return match, fmt.Errorf("%w: signal of length %d in data of length %d", ErrSignalTooShort, len(signal), len(data))
	}
	var cfg findSignalConfig
	for _, opt := range opts {
		opt(&cfg)
	}
	switch cfg.method {
	case searchDirect:
		match = findSignalDirect(data, signal)
	case searchFast:
		match, err = findSignalFast(data, signal)
	default:
		match, err = findSignalHybrid(data, signal)
	}
	return
}

// SignalMatch is the window of data closest to the signal FindSignal looks for.
type SignalMatch struct {
	Start    int     // a sample index
	Stop     int     // a sample index, inclusive, same as MATLAB's istop
	Distance float64 // the sum of squared differences, in data's unit squared
}

// FindSignalOption configures FindSignal: SearchHybrid, SearchDirect or SearchFast.
type FindSignalOption func(*findSignalConfig)

// SearchHybrid scores every window by FFT correlation,
// then rescores exactly each window that, within the correlation's rounding, could be the closest.
// It gives SearchDirect's answer at close to SearchFast's cost.
// It's the default.
//
// Equivalent to:
//   - SciPy has none
//   - MATLAB findsignal's answer, but exact where findsignal rounds
func SearchHybrid() FindSignalOption {
	return func(c *findSignalConfig) { c.method = searchHybrid }
}

// SearchDirect scores every window exactly,
// summing its squared differences with compensation, in O(len(data)·len(signal)).
// It's the simplest, but the slowest at every size measured,
// e.g. 77 s where SearchHybrid takes 29 ms, for a 30,000-sample signal in 400,000 samples.
//
// Equivalent to:
//   - SciPy has none
//   - MATLAB has none
func SearchDirect() FindSignalOption {
	return func(c *findSignalConfig) { c.method = searchDirect }
}

// SearchFast scores every window by FFT correlation alone, which rounds the same way as MATLAB's findsignal:
// a perfect match may not score exactly 0,
// and windows whose distances differ by less than that rounding may be confused.
// It's 2 to 5% faster than SearchHybrid,
// and about twice as fast on near-periodic data, where many windows are nearly as close as the best.
//
// Equivalent to:
//   - SciPy has none
//   - MATLAB findsignal
func SearchFast() FindSignalOption {
	return func(c *findSignalConfig) { c.method = searchFast }
}

// searchMethod is how FindSignal scores each window of data.
type searchMethod int

const (
	searchHybrid searchMethod = iota
	searchDirect
	searchFast
)

// findSignalConfig is FindSignal's settings, built from FindSignalOptions.
type findSignalConfig struct {
	method searchMethod
}

// findSignalDirect scores every window of data exactly,
// keeping the first of any equally close.
func findSignalDirect(data, signal []float64) (match SignalMatch) {
	m := len(signal)
	match.Distance = windowDistance(data[:m], signal)
	for start := 1; start+m <= len(data); start++ {
		if d := windowDistance(data[start:start+m], signal); closer(d, match.Distance) {
			match.Start, match.Distance = start, d
		}
	}
	match.Stop = match.Start + m - 1
	return
}

// windowDistance is the sum of squared differences between window and signal, summed with compensation.
func windowDistance(window, signal []float64) (distance float64) {
	var sum floats.Sum
	for i, v := range window {
		diff := v - signal[i]
		sum.Add(diff * diff)
	}
	distance = sum.Total()
	return
}

// closer reports whether distance d beats best.
// A NaN distance never wins, and anything that isn't NaN beats a NaN best,
// so NaN in the data can't hide a later match.
func closer(d, best float64) (ok bool) {
	ok = d < best || (math.IsNaN(best) && !math.IsNaN(d))
	return
}

// findSignalFast scores every window by distanceProfile,
// keeping the first of any equally close.
func findSignalFast(data, signal []float64) (match SignalMatch, err error) {
	profile, err := distanceProfile(data, signal)
	if err != nil {
		return match, err
	}
	for i, d := range profile {
		if closer(d, profile[match.Start]) {
			match.Start = i
		}
	}
	// a sum of squares can't be negative, though the expanded form can round below 0
	match.Distance = max(profile[match.Start], 0)
	match.Stop = match.Start + len(signal) - 1
	return
}

// distanceProfile is every window's distance from signal, by the expanded form,
// with the cross term from an FFT correlation:
//
//	Σ d² - 2·Σ d·t + Σ t²
//
// It rounds at the scale of the sums of squares rather than of each distance,
// so a perfect match can come out slightly above or below 0.
func distanceProfile(data, signal []float64) (profile []float64, err error) {
	m := len(signal)
	cross, err := crossCorrelation(data, signal)
	if err != nil {
		return nil, err
	}
	var signalSquares, windowSquares floats.Sum
	for _, v := range signal {
		signalSquares.Add(v * v)
	}
	for _, v := range data[:m] {
		windowSquares.Add(v * v)
	}
	profile = make([]float64, len(data)-m+1)
	for i := range profile {
		if i > 0 { // slide the window on one sample
			windowSquares.Add(-data[i-1] * data[i-1])
			windowSquares.Add(data[i+m-1] * data[i+m-1])
		}
		profile[i] = windowSquares.Total() - 2*cross[i] + signalSquares.Total()
	}
	return
}

// crossCorrelation is Σ data[i+j]·signal[j] for every window start i, by FFT:
// data's spectrum times the conjugate of signal's.
// Padding both to at least len(data) keeps the circular correlation from wrapping into any window.
func crossCorrelation(data, signal []float64) (cross []float64, err error) {
	size := fft.FastLength(len(data))
	dataSpectrum, err := fft.ForwardReal(data, fft.N(size))
	if err != nil {
		return nil, err
	}
	signalSpectrum, err := fft.ForwardReal(signal, fft.N(size))
	if err != nil {
		return nil, err
	}
	for k := range dataSpectrum {
		dataSpectrum[k] *= cmplx.Conj(signalSpectrum[k])
	}
	full, err := fft.InverseReal(dataSpectrum, size)
	if err != nil {
		return nil, err
	}
	cross = full[:len(data)-len(signal)+1]
	return
}

// findSignalHybrid scores every window by distanceProfile,
// then rescores exactly each window that, within the profile's rounding, could be the closest.
// Its start and distance are then SearchDirect's, at close to SearchFast's cost.
func findSignalHybrid(data, signal []float64) (match SignalMatch, err error) {
	profile, err := distanceProfile(data, signal)
	if err != nil {
		return match, err
	}
	cutoff := slices.Min(profile) + 2*profileErrorBound(data, signal)
	m := len(signal)
	match.Start = -1
	for i, p := range profile {
		if p > cutoff {
			continue
		}
		if d := windowDistance(data[i:i+m], signal); match.Start < 0 || closer(d, match.Distance) {
			match.Start, match.Distance = i, d
		}
	}
	match.Stop = match.Start + m - 1
	return
}

// profileErrorBound bounds distanceProfile's rounding error in any window.
// The FFT correlation's error scales with the whole of data and signal,
// and grows with the transform's depth.
// The final additions' error is within the same bound,
// as each window's sums of squares are within the whole's.
// The constant is generous, as too loose only costs extra windows rescored,
// where too tight could miss the closest.
// Only the bound's size matters, so its sums are plain, not compensated.
// TestProfileErrorBound checks it holds.
func profileErrorBound(data, signal []float64) (bound float64) {
	var squares float64
	for _, v := range data {
		squares += v * v
	}
	for _, v := range signal {
		squares += v * v
	}
	depth := math.Log2(float64(fft.FastLength(len(data)))) + 1
	bound = 16 * floats.Epsilon * depth * squares
	return
}
