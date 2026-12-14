package dsp_test

import (
	"fmt"
	"log"
	"math"
	"math/cmplx"
	"slices"

	"github.com/cxd309/tukey/dsp"
	"github.com/cxd309/tukey/waveform"
	"github.com/cxd309/tukey/window"
)

func ExampleButter() {
	// a 2nd-order lowpass at 150Hz, for a signal sampled at 1000 Hz
	f, err := dsp.Butter(2, dsp.Lowpass(150.0/(1000.0/2)))
	if err != nil {
		log.Fatal(err)
	}
	b, a, err := f.BA()
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("b = %.4f\na = %.4f\n", b, a)
	// Output:
	// b = [0.1311 0.2622 0.1311]
	// a = [1.0000 -0.7478 0.2722]
}

func ExampleFiltFilt() {
	// a narrow pulse at sample 50
	x := make([]float64, 100)
	x[50] = 1

	f, err := dsp.Butter(2, dsp.Lowpass(0.1))
	if err != nil {
		log.Fatal(err)
	}
	b, a, err := f.BA()
	if err != nil {
		log.Fatal(err)
	}
	causal, err := dsp.Filter(b, a, x)
	if err != nil {
		log.Fatal(err)
	}
	zeroPhase, err := dsp.FiltFilt(b, a, x)
	if err != nil {
		log.Fatal(err)
	}

	// Filter delays the pulse, and FiltFilt smooths it but leaves it where it was
	fmt.Println("Filter peak at sample", peak(causal))
	fmt.Println("FiltFilt peak at sample", peak(zeroPhase))
	// Output:
	// Filter peak at sample 54
	// FiltFilt peak at sample 50
}

func ExampleBilinear() {
	// the Wk frequency weighting of ISO 2631-1, for ride comfort, at 250 Hz
	const fs = 250.0
	w1, w2, w3 := 2*math.Pi*0.4, 2*math.Pi*100.0, 2*math.Pi*12.5
	w5, w6 := 2*math.Pi*2.37, 2*math.Pi*3.35
	sections := []struct{ b, a []float64 }{
		{[]float64{1, 0, 0}, []float64{1, math.Sqrt2 * w1, w1 * w1}},         // highpass
		{[]float64{w2 * w2}, []float64{1, math.Sqrt2 * w2, w2 * w2}},         // lowpass
		{[]float64{w3, w3 * w3}, []float64{1, w3 / 0.63, w3 * w3}},           // acceleration to velocity
		{[]float64{1, w5 / 0.91, w5 * w5}, []float64{1, w6 / 0.91, w6 * w6}}, // upward step
	}

	sos := make(dsp.SOS, len(sections))
	for i, section := range sections {
		b, a, err := dsp.Bilinear(section.b, section.a, fs)
		if err != nil {
			log.Fatal(err)
		}
		copy(sos[i][:3], b)
		copy(sos[i][3:], a)
	}

	// filter a signal with dsp.SOSFilter(sos, x), or check the weighting's gain, here every 1 Hz
	_, h, err := dsp.SOSFreqz(sos, 125)
	if err != nil {
		log.Fatal(err)
	}
	// the analog filter's is 0.769 at 16 Hz, and the difference is the transform's squeeze, smaller at a higher fs
	for _, f := range []int{1, 4, 8, 16} {
		fmt.Printf("%d Hz: %.3f\n", f, cmplx.Abs(h[f]))
	}
	// Output:
	// 1 Hz: 0.482
	// 4 Hz: 0.968
	// 8 Hz: 1.036
	// 16 Hz: 0.761
}

func ExampleHzToNyquist() {
	// a 4th-order lowpass at 100 Hz, for a signal sampled at 1 kHz
	const fs = 1000.0
	wn, err := dsp.HzToNyquist(100.0, fs)
	if err != nil {
		log.Fatal(err)
	}
	f, err := dsp.Butter(4, dsp.Lowpass(wn))
	if err != nil {
		log.Fatal(err)
	}
	sos, err := f.SOS()
	if err != nil {
		log.Fatal(err)
	}

	// its response, labelled in Hz, is -3 dB at the cutoff
	w, h, err := dsp.SOSFreqz(sos, 500)
	if err != nil {
		log.Fatal(err)
	}
	hz, err := dsp.RadPerSampleToHz(w, fs)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("wn = %g\n", wn)
	fmt.Printf("%.0f Hz: %.2f dB\n", hz[100], 20*math.Log10(cmplx.Abs(h[100])))
	// Output:
	// wn = 0.2
	// 100 Hz: -3.01 dB
}

func ExampleWelch() {
	// two sines, at 62.5 Hz and 187.5 Hz, sampled at 1 kHz for 4 s
	const fs = 1000.0
	t, err := waveform.Timebase(4000, fs)
	if err != nil {
		log.Fatal(err)
	}
	low, err := waveform.Tone(t, 62.5, waveform.Phase(-90))
	if err != nil {
		log.Fatal(err)
	}
	high, err := waveform.Tone(t, 187.5, waveform.Phase(-90))
	if err != nil {
		log.Fatal(err)
	}
	x := make([]float64, len(t))
	for i := range x {
		x[i] = low[i] + 0.5*high[i]
	}

	// ScalingSpectrum reads each tone's power, A²/2, at its peak
	w, err := window.Hann(256, window.Periodic())
	if err != nil {
		log.Fatal(err)
	}
	spectrum, err := dsp.Welch(x, fs, w, dsp.ScalingSpectrum())
	if err != nil {
		log.Fatal(err)
	}
	for k, f := range spectrum.Frequencies {
		if f == 62.5 || f == 187.5 {
			fmt.Printf("%.1f Hz: %.3f\n", f, spectrum.Power[k])
		}
	}
	// Output:
	// 62.5 Hz: 0.500
	// 187.5 Hz: 0.125
}

func ExampleFindPeaks() {
	x := []float64{0, 2, 1, 3, 2.5, 2.8, 0, 4, 1, 0}

	// every local maximum, then only those standing at least 1.5 above their surroundings
	all, err := dsp.FindPeaks(x)
	if err != nil {
		log.Fatal(err)
	}
	prominent, err := dsp.FindPeaks(x, dsp.MinPeakProminence(1.5))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("all: %+v\n", all)
	fmt.Printf("prominent: %+v\n", prominent)
	// Output:
	// all: [{Index:1 Height:2} {Index:3 Height:3} {Index:5 Height:2.8} {Index:7 Height:4}]
	// prominent: [{Index:3 Height:3} {Index:7 Height:4}]
}

func ExampleEnvelope() {
	// a 50 Hz tone whose amplitude swings between 0.5 and 1.5 twice a second, sampled at 1 kHz for 1 s
	const fs = 1000.0
	t, err := waveform.Timebase(1000, fs)
	if err != nil {
		log.Fatal(err)
	}
	carrier, err := waveform.Tone(t, 50)
	if err != nil {
		log.Fatal(err)
	}
	swing, err := waveform.Tone(t, 2)
	if err != nil {
		log.Fatal(err)
	}
	x := make([]float64, len(t))
	for i := range x {
		x[i] = (1 + 0.5*swing[i]) * carrier[i]
	}

	upper, _, err := dsp.Envelope(x, dsp.EnvelopeAnalytic())
	if err != nil {
		log.Fatal(err)
	}
	for _, i := range []int{0, 125, 250} {
		fmt.Printf("t = %.3f s: %.2f\n", t[i], upper[i])
	}
	// Output:
	// t = 0.000 s: 1.50
	// t = 0.125 s: 1.00
	// t = 0.250 s: 0.50
}

func ExamplePercentile() {
	x := []float64{12, 3, 7, 1, 9, 15, 4, 8, 2, 10}

	median, err := dsp.Percentile(x, 50)
	if err != nil {
		log.Fatal(err)
	}
	upper, err := dsp.Percentile(x, 75)
	if err != nil {
		log.Fatal(err)
	}
	// MATLAB's prctile places a percentile differently between the sorted samples
	upperHazen, err := dsp.Percentile(x, 75, dsp.PercentileHazen())
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("median:", median)
	fmt.Println("75th:", upper)
	fmt.Println("75th, same as MATLAB:", upperHazen)
	// Output:
	// median: 7.5
	// 75th: 9.75
	// 75th, same as MATLAB: 10
}

func ExampleConvolve() {
	// a 101-tap lowpass at a fifth of Nyquist, by the window method
	w, err := window.Hamming(101)
	if err != nil {
		log.Fatal(err)
	}
	h, err := dsp.FIRWin(w, dsp.Lowpass(0.2))
	if err != nil {
		log.Fatal(err)
	}

	// filter a slow sine with a fast one on top, keeping x's length,
	// at 0.01 and 0.3 cycles per sample, so the times are the sample indices
	t, err := waveform.Timebase(1000, 1)
	if err != nil {
		log.Fatal(err)
	}
	slow, err := waveform.Tone(t, 0.01, waveform.Phase(-90))
	if err != nil {
		log.Fatal(err)
	}
	fast, err := waveform.Tone(t, 0.3, waveform.Phase(-90))
	if err != nil {
		log.Fatal(err)
	}
	x := make([]float64, len(t))
	for i := range x {
		x[i] = slow[i] + fast[i]
	}
	y, err := dsp.Convolve(x, h, dsp.ConvolveSame())
	if err != nil {
		log.Fatal(err)
	}

	// away from the ends, only the slow tone is left, less the passband's ripple
	worst := 0.0
	for i := 100; i < 900; i++ {
		worst = math.Max(worst, math.Abs(y[i]-slow[i]))
	}
	fmt.Printf("y matches the slow tone to within %.0e\n", worst)
	// Output:
	// y matches the slow tone to within 3e-03
}

func ExampleFindSignal() {
	// a short template hidden in a longer recording
	recording := []float64{0, 1, 0, -1, 0, 2, 5, 3, -2, 0, 1, 0}
	template := []float64{2, 5, 3}

	match, err := dsp.FindSignal(recording, template)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("samples %d to %d, distance %g\n", match.Start, match.Stop, match.Distance)
	// Output:
	// samples 5 to 7, distance 0
}

// peak is the index of v's largest value.
func peak(v []float64) (index int) {
	index = slices.Index(v, slices.Max(v))
	return
}
