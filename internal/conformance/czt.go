package conformance

import (
	"github.com/cxd309/tukey/dsp"
	"github.com/cxd309/tukey/internal/reference"
)

// complexNumber is one complex value as stored in reference vector JSON.
type complexNumber struct {
	Re float64 `json:"re"`
	Im float64 `json:"im"`
}

// value is the number as a complex128.
func (c complexNumber) value() (z complex128) {
	return complex(c.Re, c.Im)
}

type cztVector struct {
	reference.Meta
	Params struct {
		X reference.Complex `json:"x"`
		M int               `json:"m"`
		W complexNumber     `json:"w"`
		A complexNumber     `json:"a"`
	} `json:"params"`
	Output struct {
		Values reference.Complex `json:"values"`
	} `json:"output"`
}

// The czt suites.
// SciPy's vectors hold the sum worked out exactly, as scipy.signal.czt is itself up to 8.1e-13 from it.
// Measured: worst 3.1e-14 against the exact sum and 3.3e-12 against MATLAB, both on arc_long, on both architectures.
// Tolerance: about 30 times the worst.
// MATLAB has no case with a single sample, as its czt repeats the answer there.
var (
	cztSciPySuite  = newSuite("CZT", reference.SourceSciPy, "czt", tolerance(1e-12), cztOutputs)
	cztMATLABSuite = newSuite("CZT", reference.SourceMATLAB, "czt", tolerance(1e-10), cztOutputs)
)

// cztOutputs pairs dsp.CZT's values with a vector's.
func cztOutputs(v cztVector) (outputs []Output, err error) {
	p := v.Params
	x, err := p.X.Values()
	if err != nil {
		return nil, err
	}
	want, err := v.Output.Values.Values()
	if err != nil {
		return nil, err
	}
	values, err := dsp.CZT(x, p.M, p.W.value(), p.A.value())
	if err != nil {
		return nil, err
	}
	return []Output{{Name: "values", GotComplex: values, WantComplex: want}}, nil
}

type zoomFFTVector struct {
	reference.Meta
	Params struct {
		X  []float64 `json:"x"`
		FS float64   `json:"fs"`
		F1 float64   `json:"f1"`
		F2 float64   `json:"f2"`
		M  int       `json:"m"`
	} `json:"params"`
	Output struct {
		Frequencies []float64         `json:"frequencies"`
		Values      reference.Complex `json:"values"`
	} `json:"output"`
}

// The zoom_fft suites.
// SciPy's vectors hold the sum worked out exactly, as scipy.signal.zoom_fft is itself up to 6.8e-14 from it.
// Measured: worst 4.5e-15 against the exact sum, on other_rate, and 7.9e-12 against MATLAB, on mains,
// on both architectures.
// Tolerance: more than 10 times the worst.
var (
	zoomFFTSciPySuite  = newSuite("ZoomFFT", reference.SourceSciPy, "zoom_fft", tolerance(1e-13), zoomFFTOutputs)
	zoomFFTMATLABSuite = newSuite("ZoomFFT", reference.SourceMATLAB, "zoom_fft", tolerance(1e-10), zoomFFTOutputs)
)

// zoomFFTOutputs pairs dsp.ZoomFFT's frequencies and values with a vector's.
func zoomFFTOutputs(v zoomFFTVector) (outputs []Output, err error) {
	p := v.Params
	want, err := v.Output.Values.Values()
	if err != nil {
		return nil, err
	}
	frequencies, values, err := dsp.ZoomFFT(p.X, p.FS, p.F1, p.F2, p.M)
	if err != nil {
		return nil, err
	}
	outputs = []Output{
		{Name: "frequencies", Got: frequencies, Want: v.Output.Frequencies},
		{Name: "values", GotComplex: values, WantComplex: want},
	}
	return
}
