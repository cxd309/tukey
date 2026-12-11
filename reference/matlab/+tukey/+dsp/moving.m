function g = moving()
    % MOVING Moving-window reductions: the mean, maximum and minimum
    categories = {"movmean", "movmax", "movmin"};
    runs = {@(params) movingVector(params, @movmean), ...
            @(params) movingVector(params, @movmax), ...
            @(params) movingVector(params, @movmin)};
    g = struct("category", categories, "run", runs);
end

function [output, description] = movingVector(params, fn)
    % the window is truncated at the ends by default. movmean includes NaN by
    % default, and movmax and movmin omit it, so it's always given.
    nanflag = "includenan";
    if params.omit_nan
        nanflag = "omitnan";
    end
    y = fn(params.x, params.n, nanflag);
    output = struct("y", encode.vec(y));
    description = sprintf("%s(x, %d, ""%s"")", func2str(fn), params.n, nanflag);
end
