# The maps of the Poincare ball of curvature -c, the vectors of norm below 1 / sqrt(c), a point in each column
# (Ganea, Becigneul and Hofmann, 2018). They are written without mutation, so that Enzyme and Mooncake differentiate
# them in the layers; Manifolds.jl's Hyperbolic, whose points lie on the hyperboloid, holds the weights.

columnwise_dot(x, y) = sum(x .* y; dims = 1)
columnwise_norm(x) = sqrt.(max.(sum(abs2, x; dims = 1), eps(real(eltype(x)))^2))

"""
    conformal_factor(x, c)

`2 / (1 - c |x|^2)` for each column of `x`: the factor of the metric of the Poincare ball at `x`.
"""
conformal_factor(x, c) = 2 ./ (1 .- c .* sum(abs2, x; dims = 1))

"""
    mobius_add(x, y, c)

Mobius addition in the Poincare ball of curvature `-c`, column by column (Ungar, 2009).
"""
function mobius_add(x, y, c)
	xy = columnwise_dot(x, y)
	x2 = sum(abs2, x; dims = 1)
	y2 = sum(abs2, y; dims = 1)
	return ((1 .+ 2c .* xy .+ c .* y2) .* x .+ (1 .- c .* x2) .* y) ./ (1 .+ 2c .* xy .+ c^2 .* x2 .* y2)
end

"""
    expmap(x, v, c)

The exponential map of the Poincare ball at `x`, column by column.
"""
function expmap(x, v, c)
	vn = columnwise_norm(v)
	sc = sqrt(c)
	return mobius_add(x, tanh.(sc .* conformal_factor(x, c) .* vn ./ 2) .* v ./ (sc .* vn), c)
end

"""
    expmap0(v, c)

The exponential map of the Poincare ball at the origin, column by column: from the tangent space to the ball.
"""
function expmap0(v, c)
	vn = columnwise_norm(v)
	sc = sqrt(c)
	return tanh.(sc .* vn) .* v ./ (sc .* vn)
end

"""
    logmap0(y, c)

The logarithmic map of the Poincare ball at the origin, column by column: from the ball to the tangent space.
"""
function logmap0(y, c)
	yn = columnwise_norm(y)
	sc = sqrt(c)
	return atanh.(min.(sc .* yn, 1 - eps(real(eltype(y))))) .* y ./ (sc .* yn)
end

"""
    project_to_ball(x, c)

Each column of `x` brought inside the Poincare ball, at most `(1 - 1e-5) / sqrt(c)` from the origin.
"""
function project_to_ball(x, c)
	T = real(eltype(x))
	limit = (1 - T(1e-5)) / sqrt(T(c))
	return x .* min.(1, limit ./ columnwise_norm(x))
end
