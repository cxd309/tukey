function g = phase()
    % PHASE Phase unwrapping
    g = struct("category", "unwrap", "run", @unwrapVector);
end

function [output, description] = unwrapVector(params)
    % unwrap's period is always 2*pi, so the other cases have no equivalent.
    output = [];
    description = "";
    if params.period ~= 2 * pi
        return
    end
    if isempty(params.threshold)
        unwrapped = unwrap(params.phase);
        description = "unwrap(phase)";
    else
        unwrapped = unwrap(params.phase, params.threshold);
        description = sprintf("unwrap(phase, %g)", params.threshold);
    end
    output = struct("unwrapped", encode.vec(unwrapped));
end
