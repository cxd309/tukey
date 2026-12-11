package conformance

import (
	"github.com/cxd309/tukey/dsp"
	"github.com/cxd309/tukey/internal/reference"
)

type movMeanVector struct {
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
	movMeanSciPySuite  = newSuite("MovMean", reference.SourceSciPy, "movmean", tolerance(1e-14), movMeanOutputs)
	movMeanMATLABSuite = newSuite("MovMean", reference.SourceMATLAB, "movmean", tolerance(1e-14), movMeanOutputs)
)

// movMeanOutputs pairs dsp.MovMean's output with a vector's.
func movMeanOutputs(v movMeanVector) (outputs []Output, err error) {
	var opts []dsp.MovOption
	if v.Params.OmitNaN {
		opts = append(opts, dsp.MovOmitNaN())
	}
	y, err := dsp.MovMean(v.Params.X, v.Params.N, opts...)
	if err != nil {
		return nil, err
	}
	outputs = []Output{{Name: "y", Got: y, Want: v.Output.Y}}
	return
}
