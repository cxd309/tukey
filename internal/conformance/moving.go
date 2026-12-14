package conformance

import (
	"github.com/cxd309/tukey/dsp"
	"github.com/cxd309/tukey/internal/reference"
)

type movingVector struct {
	reference.Meta
	Params struct {
		X       reference.Floats `json:"x"` // may hold NaN
		N       int              `json:"n"`
		OmitNaN bool             `json:"omit_nan"`
	} `json:"params"`
	Output struct {
		Y reference.Floats `json:"y"`
	} `json:"output"`
}

// The movmean suites.
// The SciPy vectors are the exact moving mean, rounded once,
// and match scipy.ndimage.uniform_filter1d away from the ends.
// Measured on both architectures: worst 2.2e-16 against the exact mean,
// and 1.4e-15 against MATLAB, on offset_n500, from MATLAB's own rounding.
var (
	movMeanSciPySuite  = newSuite("MovMean", reference.SourceSciPy, "movmean", tolerance(1e-14), movingOutputs(dsp.MovMean))
	movMeanMATLABSuite = newSuite("MovMean", reference.SourceMATLAB, "movmean", tolerance(1e-14), movingOutputs(dsp.MovMean))
)

// The movmax and movmin suites, which are exact, as each output is one of the samples.
// The SciPy vectors match scipy.ndimage's maximum_filter1d and minimum_filter1d away from the ends.
var (
	movMaxSciPySuite  = newSuite("MovMax", reference.SourceSciPy, "movmax", tolerance(0), movingOutputs(dsp.MovMax))
	movMaxMATLABSuite = newSuite("MovMax", reference.SourceMATLAB, "movmax", tolerance(0), movingOutputs(dsp.MovMax))
	movMinSciPySuite  = newSuite("MovMin", reference.SourceSciPy, "movmin", tolerance(0), movingOutputs(dsp.MovMin))
	movMinMATLABSuite = newSuite("MovMin", reference.SourceMATLAB, "movmin", tolerance(0), movingOutputs(dsp.MovMin))
)

// movingOutputs pairs a moving function's output with a vector's.
func movingOutputs(
	moving func(x []float64, n int, opts ...dsp.MovOption) ([]float64, error),
) func(v movingVector) ([]Output, error) {
	return func(v movingVector) (outputs []Output, err error) {
		var opts []dsp.MovOption
		if v.Params.OmitNaN {
			opts = append(opts, dsp.MovOmitNaN())
		}
		y, err := moving(v.Params.X, v.Params.N, opts...)
		if err != nil {
			return nil, err
		}
		outputs = []Output{{Name: "y", Got: y, Want: v.Output.Y}}
		return
	}
}
