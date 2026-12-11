function g = moving()
    % MOVING Moving-window reductions: the mean
    categories = {"movmean"};
    runs = {@movmeanVector};
    g = struct("category", categories, "run", runs);
end

function [output, description] = movmeanVector(params)
    % the window is truncated at the ends by default
    nanflag = "includenan";
    if params.omit_nan
        nanflag = "omitnan";
    end
    y = movmean(params.x, params.n, nanflag);
    output = struct("y", encode.vec(y));
    description = sprintf("movmean(x, %d, ""%s"")", params.n, nanflag);
end
