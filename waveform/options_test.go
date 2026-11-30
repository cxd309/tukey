package waveform

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

// Every option has a name of its own, for error messages.
func TestOptionNames(t *testing.T) {
	seen := map[string]optionKind{}
	for o := range optionCount {
		name := optionNames[o]
		assert.NotEmpty(t, name, "option %d has no name", o)
		if first, ok := seen[name]; ok {
			t.Errorf("options %d and %d are both named %q", first, o, name)
		}
		seen[name] = o
	}
}

// An option that doesn't apply is named in the error.
func TestOptionNamedInError(t *testing.T) {
	cases := []struct {
		opt  Option
		name string
	}{
		{Bandwidth(0.5), "Bandwidth doesn't apply"},
		{BandwidthLevel(-6), "BandwidthLevel doesn't apply"},
		{Phase(90), "Phase doesn't apply"},
	}
	for _, c := range cases {
		_, err := Square([]float64{0}, c.opt)
		assert.ErrorContains(t, err, c.name)
	}
}
