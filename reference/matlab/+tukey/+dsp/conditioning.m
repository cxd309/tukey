function g = conditioning()
    % CONDITIONING Conditioning and reductions: detrending, interpolation,
    % filling gaps, RMS.
    categories = {"detrend", "interp1", "fillmissing", "rms"};
    runs = {@detrendVector, @interp1Vector, @fillmissingVector, @rmsVector};
    g = struct("category", categories, "run", runs);
end

function [output, description] = detrendVector(params)
    y = detrend(params.x, params.type);
    output = struct("y", encode.vec(y));
    description = sprintf("detrend(x, ""%s"")", params.type);
end

function [output, description] = interp1Vector(params)
    % interp1 only extrapolates by the method it interpolates by, so
    % griddedInterpolant does the mixtures, and has the same methods
    [x, y, xi] = deal(params.x, params.y, params.xi);
    method = string(params.method);
    switch params.extrapolate
        case {"linear", "nearest"}
            if method == "linear" && params.extrapolate == "linear"
                yi = interp1(x, y, xi, "linear", "extrap");
                description = "interp1(x, y, xi, ""linear"", ""extrap"")";
            else
                f = griddedInterpolant(x, y, method, params.extrapolate);
                yi = f(xi);
                format = "griddedInterpolant(x, y, ""%s"", ""%s"")";
                description = sprintf(format, method, params.extrapolate);
            end
        case "curve"
            yi = interp1(x, y, xi, method, "extrap");
            format = "interp1(x, y, xi, ""%s"", ""extrap"")";
            description = sprintf(format, method);
        case "constant"
            yi = interp1(x, y, xi, method, params.value);
            description = sprintf("interp1(x, y, xi, ""%s"", %g)", ...
                                  method, params.value);
        otherwise
            % NaN outside the range of x, which the curves need to be told
            yi = interp1(x, y, xi, method, NaN);
            description = "interp1(x, y, xi)";
            if ismember(method, ["pchip", "spline", "makima"])
                description = sprintf("interp1(x, y, xi, ""%s"", NaN)", method);
            elseif method ~= "linear"
                description = sprintf("interp1(x, y, xi, ""%s"")", method);
            end
    end
    output = struct("yi", encode.vec(yi));
end

function [output, description] = fillmissingVector(params)
    if params.method == "constant"
        y = fillmissing(params.x, "constant", params.value);
        description = sprintf("fillmissing(x, ""constant"", %g)", params.value);
    else
        y = fillmissing(params.x, params.method);
        description = sprintf("fillmissing(x, ""%s"")", params.method);
    end
    output = struct("y", encode.vec(y));
end

function [output, description] = rmsVector(params)
    output = struct("rms", encode.vec(rms(params.x)));
    description = "rms(x)";
end
