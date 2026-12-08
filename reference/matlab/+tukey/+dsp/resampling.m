function g = resampling()
    % RESAMPLING Resampling: upfirdn, resample, decimate and interpft.
    categories = {"upfirdn", "resample_poly", "decimate", "resample"};
    runs = {@upfirdnVector, @resampleVector, @decimateVector, @interpftVector};
    g = struct("category", categories, "run", runs);
end

function [output, description] = upfirdnVector(params)
    % upfirdn takes x first and h second, the other way round to SciPy's,
    % with the same output length, ceil(((numel(x) - 1)*p + numel(h))/q).
    x = params.x(:);
    h = params.h(:);
    y = upfirdn(x, h, params.up, params.down);
    output = struct("y", encode.vec(y));
    description = sprintf("upfirdn(x, h, %d, %d)", params.up, params.down);
end

function [output, description] = resampleVector(params)
    % resample designs the same Kaiser-windowed filter as SciPy's
    % resample_poly by default, half-length 10*max(p, q) and beta 5.
    % resample(x, p, q, n, beta) sets the half-length factor and beta, and
    % resample(x, p, q, b) takes the filter itself. A null in the SciPy
    % params decodes as []. resample pads with zeros only, so SciPy's
    % antireflect cases have no equivalent.
    output = [];
    description = "";
    if params.padtype ~= "constant"
        return
    end
    x = params.x(:);
    p = params.up;
    q = params.down;
    if ~isempty(params.h)
        y = resample(x, p, q, params.h(:));
        description = sprintf("resample(x, %d, %d, b)", p, q);
    elseif ~isempty(params.half)
        y = resample(x, p, q, params.half, params.beta);
        description = sprintf("resample(x, %d, %d, %d, %g)", p, q, ...
                              params.half, params.beta);
    else
        y = resample(x, p, q);
        description = sprintf("resample(x, %d, %d)", p, q);
    end
    output = struct("y", encode.vec(y));
end

function [output, description] = decimateVector(params)
    % decimate's IIR mode is cheby1(n, 0.05, 0.8/r) through filtfilt on
    % (b, a), keeping every r-th sample ending at the last one. Its FIR mode
    % is fir1(n, 1/r), 30 by default where SciPy's is 20*q, with x extended
    % by odd reflection, keeping every r-th sample from the first. A null n
    % decodes as [], for the default order.
    x = params.x(:);
    r = params.q;
    args = {};
    if ~isempty(params.n)
        args{end + 1} = params.n;
    end
    if params.ftype == "fir"
        args{end + 1} = "fir";
    end
    y = decimate(x, r, args{:});
    output = struct("y", encode.vec(y));
    if isempty(params.n)
        description = sprintf("decimate(x, %d", r);
    else
        description = sprintf("decimate(x, %d, %d", r, params.n);
    end
    if params.ftype == "fir"
        description = description + ", ""fir"")";
    else
        description = description + ")";
    end
end

function [output, description] = interpftVector(params)
    % interpft pads x's spectrum with zeros, the same as SciPy's resample
    % when upsampling. When downsampling it interpolates up to a common
    % multiple and picks samples, which aliases, so those cases have no
    % equivalent.
    output = [];
    description = "";
    if params.num < numel(params.x)
        return
    end
    y = interpft(params.x(:), params.num);
    output = struct("y", encode.vec(y));
    description = sprintf("interpft(x, %d)", params.num);
end
