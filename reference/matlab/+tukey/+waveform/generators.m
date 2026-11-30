function g = generators()
    % GENERATORS The tukey/waveform categories MATLAB can reproduce, and how
    % each run function takes a SciPy vector's params and returns MATLAB's
    % output (encoded with the encode namespace) and a description,
    % or an empty output when MATLAB has no equivalent for that case
    %
    % chirp, from MATLAB's chirp.m in R2025a:
    % - linear is SciPy's formula
    % - quadratic with its default shape, "concave" for an up sweep and
    %   "convex" for a down sweep, has its vertex at t = 0, as SciPy's
    %   vertex_zero=True
    % - logarithmic is SciPy's formula
    %
    % square, from MATLAB's square.m in R2025a:
    % - duty is a percentage, so SciPy's duty is multiplied by 100
    % - mod(t, 2*pi) rounds near whole multiples of 2*pi, where SciPy's % is
    %   exact, so the two may differ at edges
    %
    % sawtooth, from MATLAB's sawtooth.m in R2025a:
    % - width is a fraction of the period, as SciPy's
    % - t is reduced with rem, which keeps t's sign, then scaled to a fraction
    %   of a cycle, so a tiny negative t at width 1 gives 1, where SciPy's %
    %   rounds it up to 2*pi and gives NaN
    %
    % gausspulse, from MATLAB's gauspuls.m in R2025a:
    % - the envelope is exp(-t^2/(2*tv)), with its variance tv from the same
    %   bandwidth as SciPy's a, but rounded differently
    % - the carrier is cospi(2*fc*t) and sinpi(2*fc*t), where SciPy rounds
    %   2*pi*fc*t first
    % - the cutoff is gauspuls("cutoff", fc, bw, bwr, tpr), where the envelope
    %   falls to tpr dB, sqrt(-2*tv*log(10^(tpr/20)))
    %
    % sinc, from the Signal Processing Toolbox in R2025a:
    % - the normalised sinc, sin(pi*x)/(pi*x), and 1 at x = 0, as SciPy's
    %
    % diric, from the Signal Processing Toolbox in R2025a:
    % - sin(n*x/2)/(n*sin(x/2)), and its limit where sin(x/2) is 0, as SciPy's
    %
    % rectpuls and tripuls, from the Signal Processing Toolbox in R2025a:
    % - SciPy has neither, so their vectors are exact, from SciPy's side
    % - rectpuls(t, w) is 1 for -w/2 <= t < w/2, open on the right
    % - tripuls(t, w, s) is a triangle of base w, peaking at s*w/2, closed at
    %   both ends, so a skew of 1 gives 1 at t = w/2
    %
    % gmonopuls, from the Signal Processing Toolbox in R2025a:
    % - SciPy has none, so its vectors are exact, from SciPy's side
    % - gmonopuls(t, fc) is 2*sqrt(e)*pi*fc*t.*exp(-2*(pi*fc*t).^2), peaking at
    %   1 at t = 1/(2*pi*fc)
    %
    % not reproduced:
    % - hyperbolic: no MATLAB method
    % - quadratic with its vertex at t1: MATLAB's other shape evaluates the
    %   sweep at fliplr(-t) with f0 and f1 swapped, so its output depends on
    %   t's span, order and orientation. On a row vector from 0 to t1 it is
    %   SciPy's sweep less a constant phase, and on a column it's reversed
    % - logarithmic with f0 = f1: MATLAB divides by log(f1/f0) = 0
    categories = {"waveform/chirp", "waveform/square", "waveform/sawtooth", ...
                  "waveform/gausspulse", "waveform/gausspulse_cutoff", ...
                  "waveform/sinc", "waveform/diric", "waveform/rectpuls", ...
                  "waveform/tripuls", "waveform/gmonopuls"};
    runs = {@chirpVector, @squareVector, @sawtoothVector, ...
            @gaussPulseVector, @gaussPulseCutoffVector, @sincVector, ...
            @diricVector, @rectpulsVector, @tripulsVector, ...
            @gmonopulsVector};
    g = struct("category", categories, "run", runs);
end

function [output, description] = chirpVector(params)
    output = [];
    description = "";
    if params.method == "hyperbolic" || ~params.vertex_zero || ...
       (params.method == "logarithmic" && params.f0 == params.f1)
        return
    end
    x = chirp(params.t, params.f0, params.t1, params.f1, params.method, ...
              params.phi);
    output = struct("x", encode.vec(x));
    description = sprintf("chirp(t, %.17g, %.17g, %.17g, ""%s"", %.17g)", ...
                          params.f0, params.t1, params.f1, params.method, ...
                          params.phi);
end

function [output, description] = squareVector(params)
    % square takes its duty cycle as a percentage, where SciPy's is a fraction
    duty = 100 * params.duty;
    x = square(params.t, duty);
    output = struct("x", encode.vec(x));
    description = sprintf("square(t, %.17g)", duty);
end

function [output, description] = sawtoothVector(params)
    x = sawtooth(params.t, params.duty);
    output = struct("x", encode.vec(x));
    description = sprintf("sawtooth(t, %.17g)", params.duty);
end

function [output, description] = gaussPulseVector(params)
    [inPhase, quadrature, envelope] = gauspuls(params.t, params.fc, ...
                                               params.bw, params.bwr);
    output = struct("in_phase", encode.vec(inPhase), ...
                    "quadrature", encode.vec(quadrature), ...
                    "envelope", encode.vec(envelope));
    description = sprintf("[yi, yq, ye] = gauspuls(t, %.17g, %.17g, %.17g)", ...
                          params.fc, params.bw, params.bwr);
end

function [output, description] = gaussPulseCutoffVector(params)
    tc = gauspuls("cutoff", params.fc, params.bw, params.bwr, params.tpr);
    output = struct("tc", encode.vec(tc));
    format = "gauspuls(""cutoff"", %.17g, %.17g, %.17g, %.17g)";
    description = sprintf(format, params.fc, params.bw, params.bwr, ...
                          params.tpr);
end

function [output, description] = sincVector(params)
    y = sinc(params.x);
    output = struct("y", encode.vec(y));
    description = "sinc(x)";
end

function [output, description] = diricVector(params)
    y = diric(params.x, params.n);
    output = struct("y", encode.vec(y));
    description = sprintf("diric(x, %d)", params.n);
end

function [output, description] = rectpulsVector(params)
    x = rectpuls(params.t, params.width);
    output = struct("x", encode.vec(x));
    description = sprintf("rectpuls(t, %.17g)", params.width);
end

function [output, description] = tripulsVector(params)
    x = tripuls(params.t, params.width, params.skew);
    output = struct("x", encode.vec(x));
    description = sprintf("tripuls(t, %.17g, %.17g)", params.width, ...
                          params.skew);
end

function [output, description] = gmonopulsVector(params)
    x = gmonopuls(params.t, params.fc);
    output = struct("x", encode.vec(x));
    description = sprintf("gmonopuls(t, %.17g)", params.fc);
end
