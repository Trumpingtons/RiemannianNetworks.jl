# Riemannian flow matching (Chen and Lipman, 2024) on manifolds whose geodesics are known in closed form: the sphere
# Sphere(2), the rotations Rotations(3) and the torus Torus(n) of Manifolds.jl. A network learns a vector field that
# carries points drawn uniformly on the manifold to the data; samples follow it from uniform points.

wrap_angle(a) = mod(a + pi, 2pi) - pi

"""
    uniform_points(rng, M, n)

`n` points drawn uniformly on `M`: unit vectors in the columns of a `3 x n` matrix for `Sphere(2)`, rotations in a
`3 x 3 x n` array for `Rotations(3)`, angles in `[-pi, pi)` in the columns of a `d x n` matrix for `Torus(d)`.
"""
function uniform_points(rng::AbstractRNG, ::Sphere, n::Integer)
	u = randn(rng, 3, n)
	return u ./ columnwise_norm(u)
end
uniform_points(rng::AbstractRNG, ::Rotations, n::Integer) = stack(rand(rng, Rotations(3)) for _ in 1:n)
uniform_points(rng::AbstractRNG, M::Torus, n::Integer) = 2pi .* rand(rng, manifold_dimension(M), n) .- pi

"""
    flow_features(M, x)

The points `x` of `M` as the input of a network: the unit vectors for `Sphere(2)`, the nine entries of each rotation
for `Rotations(3)`, and the cosine and sine of each angle for `Torus(d)`, so that angles near `-pi` and `pi` are near.
"""
flow_features(::Sphere, x) = x
flow_features(::Rotations, x) = reshape(x, 9, :)
flow_features(::Torus, x) = vcat(cos.(x), sin.(x))

"""
    tangent_projection(M, x, v)

The vectors `v` made tangent to `M` at `x`, in the coordinates of [`flow_path`](@ref): for `Sphere(2)`, `v` less its
component along `x`; for `Rotations(3)` (three numbers, an angular velocity in the frame of the rotation) and
`Torus(d)` (one number for each angle), `v` as it is.
"""
tangent_projection(::Sphere, x, v) = v .- sum(x .* v; dims = 1) .* x
tangent_projection(::AbstractManifold, x, v) = v

"""
    flow_path(M, x0, x1, t)

The point `x_t` at time `t` of the geodesic from `x0` to `x1` on `M`, and its velocity `u_t`: the conditional path and
target of Riemannian flow matching (Chen and Lipman, 2024), for columns (slices for `Rotations(3)`) of `x0` and `x1`
and a time in `[0, 1]` for each, in `t`. On `Sphere(2)`, the great circle; on `Rotations(3)`, `R0 rotation_exp(t w)`
with `w = rotation_log(transpose(R0) R1)`, whose velocity `w` is the same all along it; on `Torus(d)`, each angle moves
at a constant rate by the shorter way round. A network trained to give `u_t` at `(x_t, t)` is a vector field that
carries the uniform points `x0` to the data `x1`.
"""
function flow_path(::Sphere, x0, x1, t)
	t = reshape(t, 1, :)
	theta = sphere_distance(x0, x1)
	s = max.(sin.(theta), sqrt(eps(eltype(theta))))
	near = theta .< 1.0e-6
	a = ifelse.(near, 1 .- t, sin.((1 .- t) .* theta) ./ s)
	b = ifelse.(near, t, sin.(t .* theta) ./ s)
	xt = a .* x0 .+ b .* x1
	da = ifelse.(near, -one.(theta), -theta .* cos.((1 .- t) .* theta) ./ s)
	db = ifelse.(near, one.(theta), theta .* cos.(t .* theta) ./ s)
	xt = xt ./ columnwise_norm(xt)
	return xt, tangent_projection(Sphere(2), xt, da .* x0 .+ db .* x1)
end
function flow_path(::Rotations, x0, x1, t)
	w = stack(rotation_log(transpose(x0[:, :, k]) * x1[:, :, k]) for k in axes(x0, 3))
	xt = stack(x0[:, :, k] * rotation_exp(t[k] .* w[:, k]) for k in axes(x0, 3))
	return xt, w
end
function flow_path(::Torus, x0, x1, t)
	delta = wrap_angle.(x1 .- x0)
	return wrap_angle.(x0 .+ reshape(t, 1, :) .* delta), delta
end

"""
    flow_step(M, x, v, h)

The points `x` of `M` moved for a time `h` along the tangent vectors `v` (in the coordinates of [`flow_path`](@ref)),
by the exponential map: along great circles, by `x rotation_exp(h v)`, or by adding `h v` to the angles.
"""
function flow_step(M::Sphere, x, v, h)
	v = tangent_projection(M, x, v)
	speed = columnwise_norm(v)
	a = h .* speed
	y = cos.(a) .* x .+ ifelse.(speed .> 0, sin.(a) ./ max.(speed, floatmin(eltype(speed))), h) .* v
	return y ./ columnwise_norm(y)
end
flow_step(::Rotations, x, v, h) = stack(x[:, :, k] * rotation_exp(h .* v[:, k]) for k in axes(x, 3))
flow_step(::Torus, x, v, h) = wrap_angle.(x .+ h .* v)

"""
    flow_sample(field, M, x0; steps = 100)

The points `x0` of `M` carried from time 0 to time 1 by the vector field `field(x, t)`, which returns a tangent vector
for each point at time `t`, in `steps` steps of [`flow_step`](@ref) (Euler's method on the manifold). With `x0`
drawn by [`uniform_points`](@ref) and `field` a network trained on [`flow_path`](@ref), the result is a sample of the
learnt distribution.
"""
function flow_sample(field, M::AbstractManifold, x0; steps::Integer = 100)
	x, h = x0, 1 / steps
	for k in 0:steps-1
		x = flow_step(M, x, field(x, k * h), h)
	end
	return x
end
