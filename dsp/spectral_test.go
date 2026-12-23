package dsp

import (
	"math"
	"math/cmplx"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/cxd309/tukey/fft"
	"github.com/cxd309/tukey/window"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// ramp is 1, 2, ... n, whose segments' sums are easy to check by hand.
func ramp(n int) (x []float64) {
	x = make([]float64, n)
	for i := range x {
		x[i] = float64(i + 1)
	}
	return
}

// hann is a periodic Hann window of length n, the usual window for spectral analysis.
func hann(t *testing.T, n int) (w []float64) {
	t.Helper()
	w, err := window.Hann(n, window.Periodic())
	require.NoError(t, err)
	return
}

// noise is n samples of standard normal noise, the same every run.
func noise(n int, seed uint64) (x []float64) {
	rng := rand.New(rand.NewPCG(seed, seed+1))
	x = make([]float64, n)
	for i := range x {
		x[i] = rng.NormFloat64()
	}
	return
}

// assertComplexNear asserts got is within tol of want, element by element, relative to want's largest magnitude.
func assertComplexNear(t *testing.T, want, got []complex128, tol float64) {
	t.Helper()
	if !assert.Len(t, got, len(want)) {
		return
	}
	var scale float64
	for _, w := range want {
		scale = max(scale, cmplx.Abs(w))
	}
	for i := range want {
		assert.LessOrEqual(t, cmplx.Abs(got[i]-want[i]), tol*scale, "[%d]: got %v, want %v", i, got[i], want[i])
	}
}

// Segments are cut by hand here:
// a 4-sample boxcar over 1 to 10 at 2 Hz.
// The default overlap is half the window, so segments start every 2 samples, and each one's DC bin is its sum.
func TestSTFTSegments(t *testing.T) {
	boxcar := []float64{1, 1, 1, 1}
	cases := []struct {
		name  string
		x     []float64
		opts  []SpectralOption
		times []float64
		sums  []float64
	}{
		{"default overlap", ramp(10), nil, []float64{1, 2, 3, 4}, []float64{10, 18, 26, 34}},
		{"partial last segment dropped", ramp(11), nil, []float64{1, 2, 3, 4}, []float64{10, 18, 26, 34}},
		{"overlap 1", ramp(10), []SpectralOption{Overlap(1)}, []float64{1, 2.5, 4}, []float64{10, 22, 34}},
		{"no overlap", ramp(10), []SpectralOption{Overlap(0)}, []float64{1, 3}, []float64{10, 26}},
		{"one segment", ramp(4), nil, []float64{1}, []float64{10}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			tf, err := STFT(c.x, 2, boxcar, c.opts...)
			require.NoError(t, err)
			assert.Equal(t, c.times, tf.Times)
			assert.Equal(t, []float64{0, 0.5, 1}, tf.Frequencies) // NFFT is the window's length by default
			require.Len(t, tf.Values, len(c.sums))
			for i, sum := range c.sums {
				require.Len(t, tf.Values[i], 3)
				assert.Equal(t, complex(sum, 0), tf.Values[i][0], "segment %d's DC bin", i)
			}
		})
	}
}

// An odd window's default overlap rounds down, so segments start every 3 samples.
func TestSTFTDefaultOverlapOddWindow(t *testing.T) {
	tf, err := STFT(ramp(11), 1, []float64{1, 1, 1, 1, 1})
	require.NoError(t, err)
	assert.Equal(t, []float64{2.5, 5.5, 8.5}, tf.Times)
}

// At the FFT's own bins, AtFrequencies' direct sums agree with the FFT.
func TestSTFTAtFrequenciesMatchesBins(t *testing.T) {
	x, win := noise(600, 7), hann(t, 64)
	const fs = 100.0
	bins, err := STFT(x, fs, win)
	require.NoError(t, err)
	at, err := STFT(x, fs, win, AtFrequencies(bins.Frequencies))
	require.NoError(t, err)
	assert.Equal(t, bins.Frequencies, at.Frequencies)
	assert.Equal(t, bins.Times, at.Times)
	require.Len(t, at.Values, len(bins.Values))
	for i := range bins.Values {
		assertComplexNear(t, bins.Values[i], at.Values[i], 1e-13)
	}
}

// A real signal's negative frequencies are the conjugates of its positive ones,
// and two-sided frequencies are ordered as fft.Freq orders them.
func TestSTFTTwoSided(t *testing.T) {
	x, win := noise(300, 8), hann(t, 32)
	const fs = 50.0
	cases := []struct {
		name string
		nfft int
	}{
		{"even", 32},
		{"odd", 33},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			two, err := STFT(x, fs, win, NFFT(c.nfft), TwoSided())
			require.NoError(t, err)
			one, err := STFT(x, fs, win, NFFT(c.nfft))
			require.NoError(t, err)
			freq, err := fft.Freq(c.nfft, 1/fs)
			require.NoError(t, err)
			assert.Equal(t, freq, two.Frequencies)
			for i, spectrum := range two.Values {
				require.Len(t, spectrum, c.nfft)
				mirrored := make([]complex128, c.nfft)
				for k := range spectrum {
					mirrored[k] = cmplx.Conj(spectrum[(c.nfft-k)%c.nfft])
				}
				assertComplexNear(t, spectrum, mirrored, 1e-13)
				assertComplexNear(t, one.Values[i], spectrum[:len(one.Values[i])], 1e-13)
			}
		})
	}
}

// With each segment's mean removed, an offset added to the whole signal makes no difference.
// Without, it lands in the DC bin, scaled by the window's sum.
func TestSTFTSegmentDetrend(t *testing.T) {
	x, win := noise(256, 9), hann(t, 32)
	offset := make([]float64, len(x))
	for i, v := range x {
		offset[i] = v + 5
	}
	plain, err := STFT(x, 1, win, SegmentDetrend(DetrendConstant()))
	require.NoError(t, err)
	shifted, err := STFT(offset, 1, win, SegmentDetrend(DetrendConstant()))
	require.NoError(t, err)
	for i := range plain.Values {
		assertComplexNear(t, plain.Values[i], shifted.Values[i], 1e-13)
	}

	plain, err = STFT(x, 1, win)
	require.NoError(t, err)
	shifted, err = STFT(offset, 1, win)
	require.NoError(t, err)
	var windowSum float64
	for _, w := range win {
		windowSum += w
	}
	assert.InDelta(t, 5*windowSum, real(shifted.Values[0][0]-plain.Values[0][0]), 1e-12)
}

// STFT changes neither its inputs nor the frequencies given to AtFrequencies,
// even if the caller changes that slice after making the option.
func TestSTFTDoesNotShareInputs(t *testing.T) {
	x, win := noise(128, 10), hann(t, 16)
	frequencies := []float64{1, 2, 3}
	xBefore, winBefore := slices.Clone(x), slices.Clone(win)

	option := AtFrequencies(frequencies)
	frequencies[0] = 99
	tf, err := STFT(x, 10, win, option)
	require.NoError(t, err)
	assert.Equal(t, []float64{1, 2, 3}, tf.Frequencies)
	assert.Equal(t, xBefore, x)
	assert.Equal(t, winBefore, win)

	tf.Frequencies[1] = 99 // a second call isn't affected by changes to the first's result
	again, err := STFT(x, 10, win, option)
	require.NoError(t, err)
	assert.Equal(t, []float64{1, 2, 3}, again.Frequencies)
}

func TestSTFTInvalid(t *testing.T) {
	x, win := ramp(16), []float64{1, 1, 1, 1}
	cases := []struct {
		name   string
		x      []float64
		fs     float64
		window []float64
		opts   []SpectralOption
		want   error
	}{
		{"empty window", x, 1, nil, nil, ErrInvalidLength},
		{"window longer than x", x[:3], 1, win, nil, ErrSignalTooShort},
		{"NFFT shorter than window", x, 1, win, []SpectralOption{NFFT(3)}, ErrInvalidLength},
		{"no frequencies", x, 1, win, []SpectralOption{AtFrequencies(nil)}, ErrInvalidLength},
		{"zero fs", x, 0, win, nil, ErrInvalidParameter},
		{"negative fs", x, -1, win, nil, ErrInvalidParameter},
		{"NaN fs", x, math.NaN(), win, nil, ErrInvalidParameter},
		{"infinite fs", x, math.Inf(1), win, nil, ErrInvalidParameter},
		{"negative overlap", x, 1, win, []SpectralOption{Overlap(-1)}, ErrInvalidParameter},
		{"overlap of the whole window", x, 1, win, []SpectralOption{Overlap(4)}, ErrInvalidParameter},
		{"AtFrequencies with NFFT", x, 1, win, []SpectralOption{AtFrequencies([]float64{0.1}), NFFT(8)}, ErrInvalidOption},
		{"AtFrequencies two-sided", x, 1, win, []SpectralOption{AtFrequencies([]float64{0.1}), TwoSided()}, ErrInvalidOption},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, err := STFT(c.x, c.fs, c.window, c.opts...)
			assert.ErrorIs(t, err, c.want)
		})
	}
}

// Parseval:
// density summed over frequency is the windowed signal's power, sum((w·x)²) / sum(w²),
// so a boxcar's is x's mean square.
// One-sided, at even and odd lengths, as doubling every bin but DC and Nyquist keeps the total.
func TestPeriodogramParseval(t *testing.T) {
	const fs = 50.0
	for _, n := range []int{256, 255} {
		x := noise(n, 11)
		boxcar := make([]float64, n)
		for i := range boxcar {
			boxcar[i] = 1
		}
		for name, win := range map[string][]float64{"boxcar": boxcar, "hann": hann(t, n)} {
			t.Run(name+"/"+map[bool]string{true: "even", false: "odd"}[n%2 == 0], func(t *testing.T) {
				spectrum, err := Periodogram(x, fs, win)
				require.NoError(t, err)
				var total, power, squares float64
				for _, p := range spectrum.Power {
					total += p * fs / float64(n)
				}
				for i, v := range x {
					power += (win[i] * v) * (win[i] * v)
					squares += win[i] * win[i]
				}
				assert.InDelta(t, power/squares, total, 1e-12*power/squares)
			})
		}
	}
}

// With ScalingSpectrum, a sine on a bin reads its power, A²/2, at its frequency.
func TestPeriodogramSineSpectrum(t *testing.T) {
	const n, fs, amplitude = 64, 64.0, 3.0
	x := make([]float64, n)
	boxcar := make([]float64, n)
	for i := range x {
		x[i] = amplitude * math.Sin(2*math.Pi*8*float64(i)/fs) // 8 Hz is bin 8
		boxcar[i] = 1
	}
	spectrum, err := Periodogram(x, fs, boxcar, ScalingSpectrum())
	require.NoError(t, err)
	assert.Equal(t, 8.0, spectrum.Frequencies[8])
	assert.InDelta(t, amplitude*amplitude/2, spectrum.Power[8], 1e-12)
}

// One-sided power is two-sided power folded over:
// each positive frequency plus its negative mirror, with DC, and Nyquist for an even NFFT, left as they are.
func TestSpectrogramOneSidedFoldsTwoSided(t *testing.T) {
	x, win := noise(400, 12), hann(t, 32)
	for _, nfft := range []int{32, 33} {
		t.Run(map[bool]string{true: "even", false: "odd"}[nfft%2 == 0], func(t *testing.T) {
			one, err := Spectrogram(x, 1, win, NFFT(nfft))
			require.NoError(t, err)
			two, err := Spectrogram(x, 1, win, NFFT(nfft), TwoSided())
			require.NoError(t, err)
			require.Len(t, one.Values, len(two.Values))
			for i, folded := range two.Values {
				want := make([]float64, nfft/2+1)
				want[0] = folded[0]
				for k := 1; k < len(want); k++ {
					want[k] = folded[k] + folded[nfft-k]
					if nfft%2 == 0 && k == nfft/2 {
						want[k] = folded[k] // Nyquist is its own mirror
					}
				}
				assert.InDeltaSlice(t, want, one.Values[i], 1e-12*slices.Max(want), "segment %d", i)
			}
		})
	}
}

// Over a single segment there's nothing to average, so Welch is that segment's periodogram, with either average:
// the median of one value has no bias.
func TestWelchOneSegmentIsPeriodogram(t *testing.T) {
	x, win := noise(64, 13), hann(t, 64)
	want, err := Periodogram(x, 10, win)
	require.NoError(t, err)
	for _, average := range []SpectralOption{AverageMean(), AverageMedian()} {
		got, err := Welch(x, 10, win, average)
		require.NoError(t, err)
		assert.Equal(t, want, got)
	}
}

// The median of n exponentially distributed values falls below their mean by 1 - 1/2 + 1/3 - ... to the 1/n term for odd n,
// approaching ln 2 as n grows.
func TestMedianBias(t *testing.T) {
	cases := []struct {
		n    int
		want float64
	}{
		{1, 1},
		{2, 1},
		{3, 1 - 1.0/2 + 1.0/3},
		{4, 1 - 1.0/2 + 1.0/3},
		{5, 1 - 1.0/2 + 1.0/3 - 1.0/4 + 1.0/5},
	}
	for _, c := range cases {
		assert.InDelta(t, c.want, medianBias(c.n), 1e-15, "n=%d", c.n)
	}
	assert.InDelta(t, math.Ln2, medianBias(10001), 1e-4)
}

func TestPowerSpectraInvalid(t *testing.T) {
	x, win := ramp(16), []float64{1, 1, 1, 1}
	cases := []struct {
		name string
		call func() error
		want error
	}{
		{"Periodogram window shorter than x", func() error { _, err := Periodogram(x, 1, win); return err }, ErrInvalidLength},
		{"Overlap on Periodogram", func() error { _, err := Periodogram(x[:4], 1, win, Overlap(1)); return err }, ErrInvalidOption},
		{"AverageMedian on Periodogram", func() error { _, err := Periodogram(x[:4], 1, win, AverageMedian()); return err }, ErrInvalidOption},
		{"AverageMedian on Spectrogram", func() error { _, err := Spectrogram(x, 1, win, AverageMedian()); return err }, ErrInvalidOption},
		{"AtFrequencies on Spectrogram", func() error { _, err := Spectrogram(x, 1, win, AtFrequencies([]float64{0.1})); return err }, ErrInvalidOption},
		{"AtFrequencies on Welch", func() error { _, err := Welch(x, 1, win, AtFrequencies([]float64{0.1})); return err }, ErrInvalidOption},
		{"ScalingSpectrum on STFT", func() error { _, err := STFT(x, 1, win, ScalingSpectrum()); return err }, ErrInvalidOption},
		{"AverageMedian on STFT", func() error { _, err := STFT(x, 1, win, AverageMedian()); return err }, ErrInvalidOption},
		{"NaN in the window", func() error { _, err := Welch(x, 1, []float64{1, math.NaN(), 1, 1}); return err }, ErrInvalidParameter},
		{"infinite window", func() error { _, err := STFT(x, 1, []float64{1, 1, math.Inf(1), 1}); return err }, ErrInvalidParameter},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assert.ErrorIs(t, c.call(), c.want)
		})
	}
}

// A NaN segment makes the median unknown, so every bin is NaN, same as SciPy.
// An infinite sample does the same, as its segment's transform is NaN.
func TestWelchMedianOfNonFinite(t *testing.T) {
	win := []float64{1, 1, 1, 1, 1, 1, 1, 1}
	for _, v := range []float64{math.NaN(), math.Inf(1)} {
		x := noise(64, 3)
		x[20] = v
		median, err := Welch(x, 1, win, AverageMedian())
		require.NoError(t, err)
		for k, p := range median.Power {
			assert.True(t, math.IsNaN(p), "sample %g, bin %d", v, k)
		}
	}
}

// A signal's cross spectrum with itself is its power spectrum, exactly, whatever the options.
func TestCSDWithItselfIsWelch(t *testing.T) {
	x, win := noise(1000, 14), hann(t, 64)
	cases := []struct {
		name string
		opts []SpectralOption
	}{
		{"defaults", nil},
		{"median", []SpectralOption{AverageMedian()}},
		{"spectrum", []SpectralOption{ScalingSpectrum()}},
		{"two-sided, odd NFFT", []SpectralOption{TwoSided(), NFFT(75)}},
		{"detrended, overlap 10", []SpectralOption{SegmentDetrend(DetrendLinear()), Overlap(10)}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			want, err := Welch(x, 50, win, c.opts...)
			require.NoError(t, err)
			frequencies, pxx, err := CSD(x, x, 50, win, c.opts...)
			require.NoError(t, err)
			assert.Equal(t, want.Frequencies, frequencies)
			require.Len(t, pxx, len(want.Power))
			for k, p := range want.Power {
				assert.Equal(t, complex(p, 0), pxx[k], "bin %d", k)
			}
		})
	}
}

// Swapping x and y conjugates the cross spectrum, exactly.
func TestCSDSwapped(t *testing.T) {
	x, y, win := noise(500, 15), noise(500, 16), hann(t, 64)
	for name, average := range map[string]SpectralOption{"mean": AverageMean(), "median": AverageMedian()} {
		t.Run(name, func(t *testing.T) {
			_, pxy, err := CSD(x, y, 1, win, average)
			require.NoError(t, err)
			_, pyx, err := CSD(y, x, 1, win, average)
			require.NoError(t, err)
			for k := range pxy {
				assert.Equal(t, pxy[k], cmplx.Conj(pyx[k]), "bin %d", k)
			}
		})
	}
}

// Two sines on a bin, with y an eighth of a cycle behind x:
// with ScalingSpectrum the size is half the product of their amplitudes, and the phase is -π/4.
func TestCSDSinePhase(t *testing.T) {
	const fs, frequency, lag = 64.0, 8.0, math.Pi / 4
	x, y := make([]float64, 640), make([]float64, 640)
	for i := range x {
		angle := 2 * math.Pi * frequency * float64(i) / fs
		x[i], y[i] = 3*math.Sin(angle), 5*math.Sin(angle-lag)
	}
	frequencies, pxy, err := CSD(x, y, fs, hann(t, 64), ScalingSpectrum())
	require.NoError(t, err)
	assert.Equal(t, frequency, frequencies[8])
	assert.InDelta(t, 3*5/2.0, cmplx.Abs(pxy[8]), 1e-12)
	assert.InDelta(t, -lag, cmplx.Phase(pxy[8]), 1e-12)
}

// If y is x plus as much unrelated noise again, x explains half of y's power, so the coherence is about 1/2.
// If y is only noise it's about 1/n, for n separate segments.
func TestCoherenceOfNoise(t *testing.T) {
	const segments, length = 400, 64
	x, unrelated, win := noise(segments*length, 17), noise(segments*length, 18), hann(t, length)
	mixed := make([]float64, len(x))
	for i := range x {
		mixed[i] = x[i] + unrelated[i]
	}
	cases := []struct {
		name        string
		y           []float64
		want, delta float64
	}{
		{"half explained", mixed, 0.5, 0.03},
		{"unrelated", unrelated, 1.0 / segments, 0.6 / segments},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, cxy, err := Coherence(x, c.y, 1, win, Overlap(0))
			require.NoError(t, err)
			require.Len(t, cxy, length/2+1)
			mean, err := Mean(cxy)
			require.NoError(t, err)
			assert.InDelta(t, c.want, mean, c.delta)
		})
	}
}

// A scaled copy is fully explained, and so is anything over one segment, where there's nothing to average.
// Rounding never takes the coherence past 1,
// and signals so small that the product of their powers would underflow still give it.
func TestCoherenceIsOne(t *testing.T) {
	x, win := noise(2000, 19), hann(t, 64)
	scaled := func(gain float64) (y []float64) {
		y = make([]float64, len(x))
		for i, v := range x {
			y[i] = gain * v
		}
		return
	}
	cases := []struct {
		name string
		x, y []float64
	}{
		{"itself", x, x},
		{"scaled", x, scaled(-0.3)},
		{"tiny", scaled(1e-100), scaled(3e-100)},
		{"one segment", x[:64], noise(64, 20)},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, cxy, err := Coherence(c.x, c.y, 1, win)
			require.NoError(t, err)
			for k, v := range cxy {
				assert.InDelta(t, 1, v, 1e-12, "bin %d", k)
				assert.LessOrEqual(t, v, 1.0, "bin %d", k)
			}
		})
	}
}

// With no power in one of the signals there's nothing to explain, so every bin is NaN, same as SciPy.
func TestCoherenceOfZeros(t *testing.T) {
	x, zeros, win := noise(200, 21), make([]float64, 200), hann(t, 32)
	for name, pair := range map[string][2][]float64{"x": {zeros, x}, "y": {x, zeros}} {
		t.Run(name, func(t *testing.T) {
			_, cxy, err := Coherence(pair[0], pair[1], 1, win)
			require.NoError(t, err)
			for k, v := range cxy {
				assert.True(t, math.IsNaN(v), "bin %d: %g", k, v)
			}
		})
	}
}

// CSD and Coherence check the same things in the same way, apart from the options each accepts.
func TestCrossSpectraInvalid(t *testing.T) {
	csd := func(x, y []float64, fs float64, window []float64, opts ...SpectralOption) error {
		frequencies, pxy, err := CSD(x, y, fs, window, opts...)
		assert.Nil(t, frequencies)
		assert.Nil(t, pxy)
		return err
	}
	coherence := func(x, y []float64, fs float64, window []float64, opts ...SpectralOption) error {
		frequencies, cxy, err := Coherence(x, y, fs, window, opts...)
		assert.Nil(t, frequencies)
		assert.Nil(t, cxy)
		return err
	}
	x, win := ramp(16), []float64{1, 1, 1, 1}
	for name, call := range map[string]func(x, y []float64, fs float64, window []float64, opts ...SpectralOption) error{"CSD": csd, "Coherence": coherence} {
		t.Run(name, func(t *testing.T) {
			assert.ErrorIs(t, call(x, x[:15], 1, win), ErrInvalidLength, "y shorter than x")
			assert.ErrorIs(t, call(x[:15], x, 1, win), ErrInvalidLength, "y longer than x")
			assert.ErrorIs(t, call(x, x, 1, nil), ErrInvalidLength, "empty window")
			assert.ErrorIs(t, call(x, x, 1, win, NFFT(3)), ErrInvalidLength, "NFFT shorter than the window")
			assert.ErrorIs(t, call(x[:3], x[:3], 1, win), ErrSignalTooShort, "window longer than x")
			assert.ErrorIs(t, call(x, x, 0, win), ErrInvalidParameter, "zero fs")
			assert.ErrorIs(t, call(x, x, 1, []float64{1, math.NaN(), 1, 1}), ErrInvalidParameter, "NaN in the window")
			assert.ErrorIs(t, call(x, x, 1, win, Overlap(4)), ErrInvalidParameter, "overlap of the whole window")
			assert.ErrorIs(t, call(x, x, 1, win, AtFrequencies([]float64{0.1})), ErrInvalidOption, "AtFrequencies")
		})
	}
	for name, option := range map[string]SpectralOption{
		"TwoSided": TwoSided(), "ScalingDensity": ScalingDensity(), "ScalingSpectrum": ScalingSpectrum(),
		"AverageMean": AverageMean(), "AverageMedian": AverageMedian(),
	} {
		assert.ErrorIs(t, coherence(x, x, 1, win, option), ErrInvalidOption, "%s on Coherence", name)
	}
}

// ISTFT undoes STFT, working out NFFT and TwoSided from the frequencies.
// A sample that's only ever multiplied by 0 comes back as exactly 0, and a dropped partial segment is left off.
func TestISTFTRoundTrip(t *testing.T) {
	x := noise(1000, 22)
	boxcar := []float64{1, 1, 1, 1, 1, 1, 1, 1, 1, 1}
	cases := []struct {
		name    string
		window  []float64
		overlap []SpectralOption // for both
		opts    []SpectralOption // for STFT only
		length  int
		lost    []int
	}{
		{"periodic Hann", hann(t, 64), nil, nil, 992, []int{0}},
		{"odd window", hann(t, 65), []SpectralOption{Overlap(40)}, nil, 990, []int{0}},
		{"even NFFT", hann(t, 64), nil, []SpectralOption{NFFT(100)}, 992, []int{0}},
		{"odd NFFT", hann(t, 64), nil, []SpectralOption{NFFT(75)}, 992, []int{0}},
		{"two-sided", hann(t, 64), nil, []SpectralOption{TwoSided()}, 992, []int{0}},
		{"two-sided, odd NFFT", hann(t, 64), nil, []SpectralOption{TwoSided(), NFFT(75)}, 992, []int{0}},
		{"no overlap", boxcar, []SpectralOption{Overlap(0)}, nil, 1000, nil},
		{"window whose taps cancel", []float64{1, -1, -1, 1}, nil, nil, 1000, nil},
		{"window of one sample", []float64{2}, nil, nil, 1000, nil},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			tf, err := STFT(x, 50, c.window, slices.Concat(c.overlap, c.opts)...)
			require.NoError(t, err)
			got, err := ISTFT(tf, 50, c.window, c.overlap...)
			require.NoError(t, err)
			require.Len(t, got, c.length)
			want := slices.Clone(x[:c.length])
			for _, i := range c.lost {
				want[i] = 0
				assert.Zero(t, got[i], "sample %d", i)
			}
			assert.InDeltaSlice(t, want, got, 1e-11)
		})
	}
}

// Padding with a window of zeros at each end, as the doc comment advises, brings every sample back to rounding.
func TestISTFTPadded(t *testing.T) {
	x, win := noise(500, 23), hann(t, 64)
	padding := make([]float64, len(win))
	tf, err := STFT(slices.Concat(padding, x, padding), 1, win)
	require.NoError(t, err)
	got, err := ISTFT(tf, 1, win)
	require.NoError(t, err)
	assert.InDeltaSlice(t, x, got[len(win):len(win)+len(x)], 1e-14)
}

// For a changed transform, no signal's STFT is closer to it than the result's.
// So what's left over has no part along the STFT of any other signal.
func TestISTFTLeastSquares(t *testing.T) {
	const length = 32 * 9
	win := hann(t, 64)
	changed, err := STFT(noise(length, 24), 1, win, TwoSided())
	require.NoError(t, err)
	gains := noise(len(changed.Values)*len(win), 25)
	for i, spectrum := range changed.Values {
		for k := range spectrum {
			spectrum[k] *= complex(gains[i*len(win)+k], 0)
		}
	}
	x, err := ISTFT(changed, 1, win)
	require.NoError(t, err)
	nearest, err := STFT(x, 1, win, TwoSided())
	require.NoError(t, err)
	other, err := STFT(noise(length, 26), 1, win, TwoSided())
	require.NoError(t, err)

	var along, left, size float64
	for i, spectrum := range changed.Values {
		for k, v := range spectrum {
			difference := v - nearest.Values[i][k]
			along += real(cmplx.Conj(other.Values[i][k]) * difference)
			left += real(difference)*real(difference) + imag(difference)*imag(difference)
			size += real(other.Values[i][k])*real(other.Values[i][k]) + imag(other.Values[i][k])*imag(other.Values[i][k])
		}
	}
	scale := math.Sqrt(left * size)
	assert.Greater(t, scale, 0.01, "the change should leave segments that disagree")
	assert.InDelta(t, 0, along/scale, 1e-12)
}

// tf.Times are only checked if they're there, and neither tf nor window is changed.
func TestISTFTInputs(t *testing.T) {
	x, win := noise(300, 27), hann(t, 32)
	tf, err := STFT(x, 10, win)
	require.NoError(t, err)
	want, err := ISTFT(tf, 10, win)
	require.NoError(t, err)

	again, err := STFT(x, 10, win)
	require.NoError(t, err)
	assert.Equal(t, again, tf)
	assert.Equal(t, hann(t, 32), win)

	tf.Times = nil
	got, err := ISTFT(tf, 10, win)
	require.NoError(t, err)
	assert.Equal(t, want, got)
}

func TestISTFTInvalid(t *testing.T) {
	x, win, boxcar := noise(64, 28), hann(t, 8), []float64{1, 1, 1, 1, 1, 1, 1, 1}
	transform := func(window []float64, opts ...SpectralOption) (tf TimeFrequency[complex128]) {
		tf, err := STFT(x, 10, window, opts...)
		require.NoError(t, err)
		return
	}
	noSegments, shortSegment, longSegment := transform(win), transform(win), transform(win)
	noSegments.Values, noSegments.Times = nil, nil
	shortSegment.Values[2] = shortSegment.Values[2][:4]
	longSegment.Values[2] = append(longSegment.Values[2], 0)
	nanTimes := transform(win)
	nanTimes.Times[1] = math.NaN()

	cases := []struct {
		name   string
		tf     TimeFrequency[complex128]
		fs     float64
		window []float64
		opts   []SpectralOption
		want   error
	}{
		{"gaps between Hann windows", transform(win, Overlap(0)), 10, win, []SpectralOption{Overlap(0)}, ErrNotInvertible},
		{"window of zeros", transform(win), 10, make([]float64, 8), nil, ErrNotInvertible},
		{"no segments", noSegments, 10, win, nil, ErrSignalTooShort},
		{"empty window", transform(win), 10, nil, nil, ErrInvalidLength},
		{"segment with too few values", shortSegment, 10, win, nil, ErrInvalidLength},
		{"segment with too many values", longSegment, 10, win, nil, ErrInvalidLength},
		{"window longer than the transforms", transform(win), 10, hann(t, 16), []SpectralOption{Overlap(12)}, ErrInvalidLength},
		{"zero fs", transform(win), 0, win, nil, ErrInvalidParameter},
		{"NaN fs", transform(win), math.NaN(), win, nil, ErrInvalidParameter},
		{"NaN in the window", transform(win), 10, []float64{1, 1, 1, math.NaN(), 1, 1, 1, 1}, nil, ErrInvalidParameter},
		{"negative overlap", transform(win), 10, win, []SpectralOption{Overlap(-1)}, ErrInvalidParameter},
		{"overlap of the whole window", transform(win), 10, win, []SpectralOption{Overlap(8)}, ErrInvalidParameter},
		{"another fs", transform(win), 11, win, nil, ErrInvalidParameter},
		{"another overlap", transform(boxcar, Overlap(6)), 10, boxcar, nil, ErrInvalidParameter},
		{"NaN times", nanTimes, 10, win, nil, ErrInvalidParameter},
		{"AtFrequencies", transform(win, AtFrequencies([]float64{1, 1.5, 2})), 10, win, nil, ErrInvalidParameter},
		{"empty tf", TimeFrequency[complex128]{}, 10, win, nil, ErrInvalidParameter},
		{"NFFT", transform(win), 10, win, []SpectralOption{NFFT(8)}, ErrInvalidOption},
		{"TwoSided", transform(win), 10, win, []SpectralOption{TwoSided()}, ErrInvalidOption},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, err := ISTFT(c.tf, c.fs, c.window, c.opts...)
			assert.ErrorIs(t, err, c.want)
			assert.Nil(t, got)
		})
	}
}
