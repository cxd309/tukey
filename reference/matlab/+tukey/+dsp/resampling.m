function g = resampling()
    % RESAMPLING Resampling: upfirdn and resample.
    categories = {"upfirdn", "resample_poly"};
    runs = {@upfirdnVector, @resampleVector};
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
    % params decodes as [].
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
