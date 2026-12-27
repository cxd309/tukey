package conformance

import (
	"github.com/cxd309/tukey/dsp"
	"github.com/cxd309/tukey/internal/reference"
)

type unwrapVector struct {
	reference.Meta
	Params struct {
		Phase     reference.Floats `json:"phase"` // may hold NaN
		Period    float64          `json:"period"`
		Threshold *float64         `json:"threshold"` // or nil for the default
	} `json:"params"`
	Output struct {
		Unwrapped reference.Floats `json:"unwrapped"`
	} `json:"output"`
}

// The unwrap suites.
// SciPy's vectors hold the answer worked out exactly, as numpy.unwrap adds up rounded corrections,
// and gives NaN for every sample after a NaN.
// Measured: no error at all against the exact answer and worst 2.0e-16 against MATLAB, on noisy,
// on both architectures.
// Tolerance: more than 10 times the worst for MATLAB, and a few roundings for SciPy.
// MATLAB has no case in degrees, as its period is always 2π.
var (
	unwrapSciPySuite  = newSuite("Unwrap", reference.SourceSciPy, "unwrap", tolerance(1e-15), unwrapOutputs)
	unwrapMATLABSuite = newSuite("Unwrap", reference.SourceMATLAB, "unwrap", tolerance(1e-14), unwrapOutputs)
)

// unwrapOutputs pairs dsp.Unwrap's phase with a vector's.
func unwrapOutputs(v unwrapVector) (outputs []Output, err error) {
	p := v.Params
	opts := []dsp.UnwrapOption{dsp.UnwrapPeriod(p.Period)}
	if p.Threshold != nil {
		opts = append(opts, dsp.UnwrapThreshold(*p.Threshold))
	}
	unwrapped, err := dsp.Unwrap(p.Phase, opts...)
	if err != nil {
		return nil, err
	}
	return []Output{{Name: "unwrapped", Got: unwrapped, Want: v.Output.Unwrapped}}, nil
}
