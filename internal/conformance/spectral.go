package conformance

import (
	"fmt"
	"slices"

	"github.com/cxd309/tukey/dsp"
	"github.com/cxd309/tukey/internal/reference"
)

// complexRows is a complex matrix as stored in reference vector JSON, one row per segment.
type complexRows struct {
	Re [][]float64 `json:"re"`
	Im [][]float64 `json:"im"`
}

// rows is the matrix as complex values, one row per segment.
func (c complexRows) rows() (values [][]complex128) {
	values = make([][]complex128, len(c.Re))
	for i, row := range c.Re {
		values[i] = make([]complex128, len(row))
		for j, re := range row {
			values[i][j] = complex(re, c.Im[i][j])
		}
	}
	return
}

// flattened is the matrix as one slice, row by row, so it's compared at one scale.
func (c complexRows) flattened() (values []complex128) {
	return slices.Concat(c.rows()...)
}

type stftVector struct {
	reference.Meta
	Params struct {
		X        []float64 `json:"x"`
		FS       float64   `json:"fs"`
		Window   []float64 `json:"window"`
		Overlap  int       `json:"overlap"`
		NFFT     *int      `json:"nfft"` // or null for the window's length
		TwoSided bool      `json:"two_sided"`
	} `json:"params"`
	Output struct {
		Frequencies []float64   `json:"frequencies"`
		Times       []float64   `json:"times"`
		Values      complexRows `json:"values"`
	} `json:"output"`
}

// The stft suites.
// Measured: worst 2 ULP, 4.2e-16, against both, on tones_hamming255_nfft301, on both architectures.
// Tolerance: about 10 times the worst.
var (
	stftSciPySuite  = newSuite("STFT", reference.SourceSciPy, "stft", tolerance(1e-14), stftOutputs)
	stftMATLABSuite = newSuite("STFT", reference.SourceMATLAB, "stft", tolerance(1e-14), stftOutputs)
)

// stftOutputs pairs dsp.STFT's frequencies, times and values with a vector's.
func stftOutputs(v stftVector) (outputs []Output, err error) {
	p := v.Params
	opts := []dsp.SpectralOption{dsp.Overlap(p.Overlap)}
	if p.NFFT != nil {
		opts = append(opts, dsp.NFFT(*p.NFFT))
	}
	if p.TwoSided {
		opts = append(opts, dsp.TwoSided())
	}
	tf, err := dsp.STFT(p.X, p.FS, p.Window, opts...)
	if err != nil {
		return nil, err
	}
	outputs = []Output{
		{Name: "frequencies", Got: labelledAs(v.Output.Frequencies, tf.Frequencies, p.FS), Want: v.Output.Frequencies},
		{Name: "times", Got: tf.Times, Want: v.Output.Times},
		{Name: "values", GotComplex: flattenedValues(tf.Values), WantComplex: v.Output.Values.flattened()},
	}
	return
}

// labelledAs is frequencies with the negative ones moved up by fs, if want labels them that way.
// MATLAB labels a two-sided spectrum's upper half above Nyquist, where tukey and SciPy label it negative.
func labelledAs(want, frequencies []float64, fs float64) (labelled []float64) {
	if want[len(want)-1] <= fs/2 {
		return frequencies
	}
	labelled = make([]float64, len(frequencies))
	for i, f := range frequencies {
		if f < 0 {
			f += fs
		}
		labelled[i] = f
	}
	return
}

type stftFrequenciesVector struct {
	reference.Meta
	Params struct {
		X           []float64 `json:"x"`
		FS          float64   `json:"fs"`
		Window      []float64 `json:"window"`
		Overlap     int       `json:"overlap"`
		Frequencies []float64 `json:"frequencies"`
	} `json:"params"`
	Output struct {
		Frequencies []float64   `json:"frequencies"`
		Times       []float64   `json:"times"`
		Values      complexRows `json:"values"`
	} `json:"output"`
}

// The stft_frequencies suites.
// Measured: worst 1 ULP, 2.2e-16, against SciPy, on tones_between_bins,
// and 2.4e-13 against MATLAB, on band_zoom, on both architectures.
// Tolerance: about 10 times the worst.
// The SciPy side is summed exactly, with each twiddle's angle reduced exactly.
// MATLAB's frequency-vector path is that far from the exact sums itself, even at the FFT's own bins,
// where its FFT path is within 3e-16.
var (
	stftFrequenciesSciPySuite  = newSuite("STFT (AtFrequencies)", reference.SourceSciPy, "stft_frequencies", tolerance(1e-14), stftFrequenciesOutputs)
	stftFrequenciesMATLABSuite = newSuite("STFT (AtFrequencies)", reference.SourceMATLAB, "stft_frequencies", tolerance(1e-11), stftFrequenciesOutputs)
)

// stftFrequenciesOutputs pairs dsp.STFT, with AtFrequencies, with a vector's.
func stftFrequenciesOutputs(v stftFrequenciesVector) (outputs []Output, err error) {
	p := v.Params
	tf, err := dsp.STFT(p.X, p.FS, p.Window, dsp.Overlap(p.Overlap), dsp.AtFrequencies(p.Frequencies))
	if err != nil {
		return nil, err
	}
	outputs = []Output{
		{Name: "frequencies", Got: tf.Frequencies, Want: v.Output.Frequencies},
		{Name: "times", Got: tf.Times, Want: v.Output.Times},
		{Name: "values", GotComplex: flattenedValues(tf.Values), WantComplex: v.Output.Values.flattened()},
	}
	return
}

// flattenedValues is a TimeFrequency's values as one slice, segment by segment.
func flattenedValues(values [][]complex128) (flat []complex128) {
	for _, row := range values {
		flat = append(flat, row...)
	}
	return
}

type istftVector struct {
	reference.Meta
	Params struct {
		Frequencies []float64   `json:"frequencies"`
		Values      complexRows `json:"values"`
		FS          float64     `json:"fs"`
		Window      []float64   `json:"window"`
		Overlap     int         `json:"overlap"`
		NFFT        *int        `json:"nfft"`      // not passed on, as dsp.ISTFT works it out from the frequencies
		TwoSided    bool        `json:"two_sided"` // nor is this
	} `json:"params"`
	Output struct {
		X []float64 `json:"x"`
	} `json:"output"`
}

// The istft suites.
// Measured: worst 1.5e-13 against SciPy, on hann256_nfft512, and 4.3e-13 against MATLAB, on hann256, on arm64,
// and 6.5e-13, on hann256, and 2.6e-13, on hann256_nfft512, on amd64.
// Tolerance: about 15 times the worst.
// The worst is at the ends of the periodic Hann cases, where dividing by a tiny window magnifies rounding.
// SciPy and MATLAB differ from each other by as much there, and the other cases are within 4e-15.
var (
	istftSciPySuite  = newSuite("ISTFT", reference.SourceSciPy, "istft", tolerance(1e-11), istftOutputs)
	istftMATLABSuite = newSuite("ISTFT", reference.SourceMATLAB, "istft", tolerance(1e-11), istftOutputs)
)

// istftOutputs pairs dsp.ISTFT's signal with a vector's.
func istftOutputs(v istftVector) (outputs []Output, err error) {
	p := v.Params
	tf := dsp.TimeFrequency[complex128]{Frequencies: p.Frequencies, Values: p.Values.rows()}
	x, err := dsp.ISTFT(tf, p.FS, p.Window, dsp.Overlap(p.Overlap))
	if err != nil {
		return nil, err
	}
	return []Output{{Name: "x", Got: x, Want: v.Output.X}}, nil
}

type spectrogramVector struct {
	reference.Meta
	Params struct {
		X       []float64 `json:"x"`
		FS      float64   `json:"fs"`
		Window  []float64 `json:"window"`
		Overlap int       `json:"overlap"`
		NFFT    *int      `json:"nfft"`
		Scaling string    `json:"scaling"`
	} `json:"params"`
	Output struct {
		Frequencies []float64   `json:"frequencies"`
		Times       []float64   `json:"times"`
		Values      [][]float64 `json:"values"`
	} `json:"output"`
}

// The spectrogram suites.
// Measured: worst 3 ULP, 7.3e-16, against both, on chirp_hamming255_nfft301, on both architectures.
// Tolerance: about 10 times the worst.
var (
	spectrogramSciPySuite  = newSuite("Spectrogram", reference.SourceSciPy, "spectrogram", tolerance(1e-14), spectrogramOutputs)
	spectrogramMATLABSuite = newSuite("Spectrogram", reference.SourceMATLAB, "spectrogram", tolerance(1e-14), spectrogramOutputs)
)

// spectrogramOutputs pairs dsp.Spectrogram's frequencies, times and power with a vector's.
func spectrogramOutputs(v spectrogramVector) (outputs []Output, err error) {
	p := v.Params
	opts := append(powerOptions(p.Scaling, p.NFFT), dsp.Overlap(p.Overlap))
	tf, err := dsp.Spectrogram(p.X, p.FS, p.Window, opts...)
	if err != nil {
		return nil, err
	}
	outputs = []Output{
		{Name: "frequencies", Got: tf.Frequencies, Want: v.Output.Frequencies},
		{Name: "times", Got: tf.Times, Want: v.Output.Times},
		{Name: "values", Got: slices.Concat(tf.Values...), Want: slices.Concat(v.Output.Values...)},
	}
	return
}

type welchVector struct {
	reference.Meta
	Params struct {
		X       []float64 `json:"x"`
		FS      float64   `json:"fs"`
		Window  []float64 `json:"window"`
		Overlap int       `json:"overlap"`
		NFFT    *int      `json:"nfft"`
		Scaling string    `json:"scaling"`
		Average string    `json:"average"`
		Detrend string    `json:"detrend"`
	} `json:"params"`
	Output struct {
		Frequencies []float64 `json:"frequencies"`
		Power       []float64 `json:"power"`
	} `json:"output"`
}

// The welch suites.
// Measured: worst 5 ULP, 1.1e-15, against SciPy, and 6 ULP, 1.3e-15, against MATLAB on arm64,
// on chirp_hamming255_nfft512, on both architectures.
// Tolerance: about 10 times the worst.
// The median average, with its bias correction, and per-segment detrending match SciPy too.
// MATLAB's pwelch has neither, so those cases are SciPy only.
var (
	welchSciPySuite  = newSuite("Welch", reference.SourceSciPy, "welch", tolerance(1e-13), welchOutputs)
	welchMATLABSuite = newSuite("Welch", reference.SourceMATLAB, "welch", tolerance(1e-13), welchOutputs)
)

// welchOutputs pairs dsp.Welch's frequencies and power with a vector's.
func welchOutputs(v welchVector) (outputs []Output, err error) {
	p := v.Params
	opts, err := averagedOptions(p.Average, p.Detrend)
	if err != nil {
		return nil, err
	}
	opts = append(opts, powerOptions(p.Scaling, p.NFFT)...)
	opts = append(opts, dsp.Overlap(p.Overlap))
	spectrum, err := dsp.Welch(p.X, p.FS, p.Window, opts...)
	if err != nil {
		return nil, err
	}
	outputs = []Output{
		{Name: "frequencies", Got: spectrum.Frequencies, Want: v.Output.Frequencies},
		{Name: "power", Got: spectrum.Power, Want: v.Output.Power},
	}
	return
}

type periodogramVector struct {
	reference.Meta
	Params struct {
		X       []float64 `json:"x"`
		FS      float64   `json:"fs"`
		Window  []float64 `json:"window"`
		NFFT    *int      `json:"nfft"`
		Scaling string    `json:"scaling"`
	} `json:"params"`
	Output struct {
		Frequencies []float64 `json:"frequencies"`
		Power       []float64 `json:"power"`
	} `json:"output"`
}

// The periodogram suites.
// Measured: worst 5 ULP, 1.1e-15, against SciPy, on tones_hann_spectrum,
// and 2 ULP, 5.0e-16, against MATLAB, on tones_boxcar, on both architectures.
// Tolerance: about 10 times the worst.
var (
	periodogramSciPySuite  = newSuite("Periodogram", reference.SourceSciPy, "periodogram", tolerance(1e-13), periodogramOutputs)
	periodogramMATLABSuite = newSuite("Periodogram", reference.SourceMATLAB, "periodogram", tolerance(1e-14), periodogramOutputs)
)

// periodogramOutputs pairs dsp.Periodogram's frequencies and power with a vector's.
func periodogramOutputs(v periodogramVector) (outputs []Output, err error) {
	p := v.Params
	spectrum, err := dsp.Periodogram(p.X, p.FS, p.Window, powerOptions(p.Scaling, p.NFFT)...)
	if err != nil {
		return nil, err
	}
	outputs = []Output{
		{Name: "frequencies", Got: spectrum.Frequencies, Want: v.Output.Frequencies},
		{Name: "power", Got: spectrum.Power, Want: v.Output.Power},
	}
	return
}

type csdVector struct {
	reference.Meta
	Params struct {
		X        []float64 `json:"x"`
		Y        []float64 `json:"y"`
		FS       float64   `json:"fs"`
		Window   []float64 `json:"window"`
		Overlap  int       `json:"overlap"`
		NFFT     *int      `json:"nfft"`
		Scaling  string    `json:"scaling"`
		Average  string    `json:"average"`
		Detrend  string    `json:"detrend"`
		TwoSided bool      `json:"two_sided"`
	} `json:"params"`
	Output struct {
		Frequencies []float64 `json:"frequencies"`
		Values      struct {
			Re []float64 `json:"re"`
			Im []float64 `json:"im"`
		} `json:"values"`
	} `json:"output"`
}

// The csd suites.
// Measured: worst 4 ULP, 9.0e-16, against SciPy, on median on arm64, and 8.0e-16, on hamming255_nfft301, on amd64,
// and 2 ULP, 3.5e-16, against MATLAB, on hann256 and twosided.
// Tolerance: about 10 times the worst.
// MATLAB's cpsd averages X·conj(Y), where tukey and SciPy average conj(X)·Y, so its values are conjugated first.
// The median average and per-segment detrending are SciPy only, as cpsd has neither.
var (
	csdSciPySuite  = newSuite("CSD", reference.SourceSciPy, "csd", tolerance(1e-14), csdOutputs)
	csdMATLABSuite = newSuite("CSD", reference.SourceMATLAB, "csd", tolerance(1e-14), csdConjugateOutputs)
)

// csdOutputs pairs dsp.CSD's frequencies and values with a vector's.
func csdOutputs(v csdVector) (outputs []Output, err error) {
	p := v.Params
	opts, err := averagedOptions(p.Average, p.Detrend)
	if err != nil {
		return nil, err
	}
	opts = append(opts, powerOptions(p.Scaling, p.NFFT)...)
	opts = append(opts, dsp.Overlap(p.Overlap))
	if p.TwoSided {
		opts = append(opts, dsp.TwoSided())
	}
	frequencies, pxy, err := dsp.CSD(p.X, p.Y, p.FS, p.Window, opts...)
	if err != nil {
		return nil, err
	}
	want := make([]complex128, len(v.Output.Values.Re))
	for i, re := range v.Output.Values.Re {
		want[i] = complex(re, v.Output.Values.Im[i])
	}
	outputs = []Output{
		{Name: "frequencies", Got: labelledAs(v.Output.Frequencies, frequencies, p.FS), Want: v.Output.Frequencies},
		{Name: "values", GotComplex: pxy, WantComplex: want},
	}
	return
}

// csdConjugateOutputs is csdOutputs for a vector holding the conjugate of dsp.CSD's values.
func csdConjugateOutputs(v csdVector) (outputs []Output, err error) {
	im := make([]float64, len(v.Output.Values.Im))
	for i, value := range v.Output.Values.Im {
		im[i] = -value
	}
	v.Output.Values.Im = im
	return csdOutputs(v)
}

type coherenceVector struct {
	reference.Meta
	Params struct {
		X       []float64 `json:"x"`
		Y       []float64 `json:"y"`
		FS      float64   `json:"fs"`
		Window  []float64 `json:"window"`
		Overlap int       `json:"overlap"`
		NFFT    *int      `json:"nfft"`
		Detrend string    `json:"detrend"`
	} `json:"params"`
	Output struct {
		Frequencies []float64 `json:"frequencies"`
		Coherence   []float64 `json:"coherence"`
	} `json:"output"`
}

// The coherence suites.
// Measured: worst 35 ULP, 7.7e-15, against SciPy, and 21 ULP, 4.7e-15, against MATLAB, on unrelated on arm64.
// It's larger than CSD's, as it's relative to the largest coherence, which is small for unrelated signals.
// Tolerance: about 10 times the worst.
// Per-segment detrending is SciPy only, as mscohere has none.
var (
	coherenceSciPySuite  = newSuite("Coherence", reference.SourceSciPy, "coherence", tolerance(1e-13), coherenceOutputs)
	coherenceMATLABSuite = newSuite("Coherence", reference.SourceMATLAB, "coherence", tolerance(1e-13), coherenceOutputs)
)

// coherenceOutputs pairs dsp.Coherence's frequencies and coherence with a vector's.
func coherenceOutputs(v coherenceVector) (outputs []Output, err error) {
	p := v.Params
	opts, err := averagedOptions("mean", p.Detrend)
	if err != nil {
		return nil, err
	}
	opts = append(opts, powerOptions("density", p.NFFT)...)
	opts = append(opts, dsp.Overlap(p.Overlap))
	frequencies, cxy, err := dsp.Coherence(p.X, p.Y, p.FS, p.Window, opts...)
	if err != nil {
		return nil, err
	}
	outputs = []Output{
		{Name: "frequencies", Got: frequencies, Want: v.Output.Frequencies},
		{Name: "coherence", Got: cxy, Want: v.Output.Coherence},
	}
	return
}

type lombscargleVector struct {
	reference.Meta
	Params struct {
		X           []float64 `json:"x"`
		Times       []float64 `json:"times"`
		Frequencies []float64 `json:"frequencies"`
		Scaling     string    `json:"scaling"`
		FittedMean  bool      `json:"fitted_mean"`
	} `json:"params"`
	Output struct {
		Power []float64 `json:"power"`
	} `json:"output"`
}

// The lombscargle suites.
// Measured: worst 4.5e-13 against SciPy, on under_one_cycle_fitted_mean, and 4.3e-12 against MATLAB, on gaps,
// on both architectures.
// Tolerance: about 20 times the worst.
// MATLAB's worst is at half the sample rate, where the sine is 0 at every sample:
// plomb divides its rounding error by almost nothing, where tukey leaves it out.
// SciPy's is where the sine and the fitted mean are nearly alike, which magnifies rounding.
// A fitted mean is SciPy only, as plomb has none.
var (
	lombscargleSciPySuite  = newSuite("LombScargle", reference.SourceSciPy, "lombscargle", tolerance(1e-11), lombscargleOutputs)
	lombscargleMATLABSuite = newSuite("LombScargle", reference.SourceMATLAB, "lombscargle", tolerance(1e-10), lombscargleOutputs)
)

// lombscargleOutputs pairs dsp.LombScargle's power with a vector's.
func lombscargleOutputs(v lombscargleVector) (outputs []Output, err error) {
	p := v.Params
	var opts []dsp.SpectralOption
	switch p.Scaling {
	case "density":
	case "spectrum":
		opts = append(opts, dsp.ScalingSpectrum())
	case "normalized":
		opts = append(opts, dsp.ScalingNormalized())
	default:
		return nil, fmt.Errorf("unknown scaling %q", p.Scaling)
	}
	if p.FittedMean {
		opts = append(opts, dsp.FittedMean())
	}
	spectrum, err := dsp.LombScargle(p.X, p.Times, p.Frequencies, opts...)
	if err != nil {
		return nil, err
	}
	return []Output{{Name: "power", Got: spectrum.Power, Want: v.Output.Power}}, nil
}

// powerOptions is a vector's scaling and NFFT as SpectralOptions.
// An unknown scaling is left as the default, density.
func powerOptions(scaling string, nfft *int) (opts []dsp.SpectralOption) {
	if scaling == "spectrum" {
		opts = append(opts, dsp.ScalingSpectrum())
	}
	if nfft != nil {
		opts = append(opts, dsp.NFFT(*nfft))
	}
	return
}

// averagedOptions is a vector's average and per-segment detrending as SpectralOptions.
func averagedOptions(average, detrend string) (opts []dsp.SpectralOption, err error) {
	switch average {
	case "mean":
	case "median":
		opts = append(opts, dsp.AverageMedian())
	default:
		return nil, fmt.Errorf("unknown average %q", average)
	}
	switch detrend {
	case "none":
	case "constant":
		opts = append(opts, dsp.SegmentDetrend(dsp.DetrendConstant()))
	case "linear":
		opts = append(opts, dsp.SegmentDetrend(dsp.DetrendLinear()))
	default:
		return nil, fmt.Errorf("unknown detrend %q", detrend)
	}
	return
}
