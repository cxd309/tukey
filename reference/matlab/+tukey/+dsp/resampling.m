function g = resampling()
    % RESAMPLING Resampling: upfirdn.
    categories = {"upfirdn"};
    runs = {@upfirdnVector};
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
