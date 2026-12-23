function g = spectral()
    % SPECTRAL Spectral analysis:
    % spectrogram's STFT, at FFT bins and at chosen frequencies, and its power,
    % istft, pwelch, periodogram, cpsd, mscohere, plomb and czt.
    % Every case passes its window as a vector and its FFT length explicitly,
    % as MATLAB's own defaults differ from SciPy's.
    % Time-frequency outputs are transposed to [segment][frequency],
    % tukey's layout.
    categories = {"stft", "stft_frequencies", "istft", ...
                  "spectrogram", "welch", "periodogram", "csd", "coherence", ...
                  "lombscargle", "czt", "zoom_fft"};
    runs = {@stftVector, @stftFrequenciesVector, @istftVector, ...
            @spectrogramVector, @welchVector, @periodogramVector, ...
            @csdVector, @coherenceVector, @lombscargleVector, ...
            @cztVector, @zoomFFTVector};
    g = struct("category", categories, "run", runs);
end

function [output, description] = stftVector(params)
    nfft = fftLength(params);
    if params.two_sided
        [s, f, t] = spectrogram(params.x, params.window, params.overlap, ...
                                nfft, params.fs, "twosided");
        description = ...
            "[S, F, T] = spectrogram(x, w, noverlap, nfft, fs, ""twosided"")";
    else
        [s, f, t] = spectrogram(params.x, params.window, params.overlap, ...
                                nfft, params.fs);
        description = "[S, F, T] = spectrogram(x, w, noverlap, nfft, fs)";
    end
    output = struct("frequencies", encode.vec(f), "times", encode.vec(t), ...
                    "values", complexRows(s.'));
end

function [output, description] = stftFrequenciesVector(params)
    % A vector in nfft's place evaluates the transform at those frequencies.
    [s, f, t] = spectrogram(params.x, params.window, params.overlap, ...
                            params.frequencies, params.fs);
    output = struct("frequencies", encode.vec(f), "times", encode.vec(t), ...
                    "values", complexRows(s.'));
    description = "[S, F, T] = spectrogram(x, w, noverlap, f, fs)";
end

function [output, description] = istftVector(params)
    % istft inverts the plain transform, so it needs no scaling.
    % jsondecode can give a single segment as a column, hence the reshape.
    n = numel(params.frequencies);
    s = complex(reshape(params.values.re, [], n), ...
                reshape(params.values.im, [], n)).';
    range = "onesided";
    if params.two_sided
        range = "twosided";
    end
    x = istft(s, params.fs, "Window", params.window, ...
              "OverlapLength", params.overlap, ...
              "FFTLength", fftLength(params), "FrequencyRange", range);
    output = struct("x", encode.vec(real(x)));
    description = "istft(S, fs, ""Window"", w, ""OverlapLength"", " + ...
                  "noverlap, ""FFTLength"", nfft, ""FrequencyRange"", """ + ...
                  range + """)";
end

function [output, description] = spectrogramVector(params)
    % The fourth output is the power, "psd" for SciPy's density and "power"
    % for its spectrum scaling.
    type = spectrumType(params.scaling);
    [~, f, t, p] = spectrogram(params.x, params.window, params.overlap, ...
                               fftLength(params), params.fs, type);
    output = struct("frequencies", encode.vec(f), "times", encode.vec(t), ...
                    "values", encode.rows(p.'));
    description = "[~, F, T, P] = spectrogram(x, w, noverlap, " + ...
                  "nfft, fs, """ + type + """)";
end

function [output, description] = welchVector(params)
    % pwelch averages with the mean only, and doesn't detrend each segment,
    % so those cases have no equivalent.
    output = [];
    description = "";
    if params.average ~= "mean" || params.detrend ~= "none"
        return
    end
    type = spectrumType(params.scaling);
    [p, f] = pwelch(params.x, params.window, params.overlap, ...
                    fftLength(params), params.fs, type);
    output = struct("frequencies", encode.vec(f), "power", encode.vec(p));
    description = "[pxx, f] = pwelch(x, w, noverlap, nfft, fs, """ + ...
                  type + """)";
end

function [output, description] = periodogramVector(params)
    type = spectrumType(params.scaling);
    [p, f] = periodogram(params.x, params.window, fftLength(params), ...
                         params.fs, type);
    output = struct("frequencies", encode.vec(f), "power", encode.vec(p));
    description = sprintf("[pxx, f] = periodogram(x, w, nfft, fs, ""%s"")", ...
                          type);
end

function [output, description] = csdVector(params)
    % cpsd gives a density only, averages with the mean only, and doesn't
    % detrend each segment, so the other cases have no equivalent.
    output = [];
    description = "";
    if params.scaling ~= "density" || params.average ~= "mean" || ...
            params.detrend ~= "none"
        return
    end
    range = "onesided";
    if params.two_sided
        range = "twosided";
    end
    [p, f] = cpsd(params.x, params.y, params.window, params.overlap, ...
                  fftLength(params), params.fs, range);
    output = struct("frequencies", encode.vec(f), "values", encode.complex(p));
    description = "[pxy, f] = cpsd(x, y, w, noverlap, nfft, fs, """ + ...
                  range + """)";
end

function [output, description] = coherenceVector(params)
    % mscohere doesn't detrend each segment
    output = [];
    description = "";
    if params.detrend ~= "none"
        return
    end
    [c, f] = mscohere(params.x, params.y, params.window, params.overlap, ...
                      fftLength(params), params.fs);
    output = struct("frequencies", encode.vec(f), "coherence", encode.vec(c));
    description = "[cxy, f] = mscohere(x, y, w, noverlap, nfft, fs)";
end

function [output, description] = lombscargleVector(params)
    % plomb always subtracts the mean, and can't fit one, so those cases have
    % no equivalent.
    output = [];
    description = "";
    if params.fitted_mean
        return
    end
    type = spectrumType(params.scaling);
    if params.scaling == "normalized"
        type = "normalized";
    end
    p = plomb(params.x, params.times, params.frequencies, type);
    description = "plomb(x, t, f, """ + type + """)";
    if type == "normalized"
        % It's over twice the variance, which is up to (n - 1) / 2, where
        % SciPy's is a share of the variance, up to 1.
        p = p * 2 / (numel(params.x) - 1);
        description = description + " * 2 / (n - 1)";
    end
    output = struct("power", encode.vec(p));
end

function [output, description] = cztVector(params)
    % czt repeats its answer for a single sample, as its FFT of a scalar is a
    % row where it expects a column, so that case has no equivalent.
    output = [];
    description = "";
    x = complex(params.x.re, params.x.im);
    if isscalar(x)
        return
    end
    y = czt(x, params.m, complex(params.w.re, params.w.im), ...
            complex(params.a.re, params.a.im));
    output = struct("values", encode.complex(y));
    description = "czt(x, m, w, a)";
end

function [output, description] = zoomFFTVector(params)
    % MATLAB has no zoom_fft, but its documentation does the same with czt.
    step = (params.f2 - params.f1) / params.m;
    w = exp(-2i * pi * step / params.fs);
    a = exp(2i * pi * params.f1 / params.fs);
    f = params.f1 + (0:params.m - 1) * step;
    output = struct("frequencies", encode.vec(f), ...
                    "values", encode.complex(czt(params.x, params.m, w, a)));
    description = "czt(x, m, exp(-2i*pi*(f2-f1)/(m*fs)), " + ...
                  "exp(2i*pi*f1/fs))";
end

function nfft = fftLength(params)
    % The window's length when the SciPy case leaves nfft out (null), as
    % MATLAB would otherwise round it up to a power of two of at least 256.
    nfft = params.nfft;
    if isempty(nfft)
        nfft = numel(params.window);
    end
end

function type = spectrumType(scaling)
    % MATLAB's name for SciPy's scaling.
    if scaling == "spectrum"
        type = "power";
    else
        type = "psd";
    end
end

function s = complexRows(m)
    % complexRows encodes a complex matrix as {"re": rows, "im": rows}.
    s = "{""re"": " + encode.rows(real(m)) + ", ""im"": " + ...
        encode.rows(imag(m)) + "}";
end
