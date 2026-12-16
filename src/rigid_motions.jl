"""
    pose_exp(xi)

The rigid motion of the six numbers `xi = [w; v]`, a rotation `w` (axis times angle) and a velocity `v`, as a 4 x 4
matrix `[R p; 0 0 0 1]`: `R = rotation_exp(w)` and `p = V v`, with `V = I + b K + c K^2`, `K` the cross-product matrix
of `w`, `b = (1 - cos(t)) / t^2` and `c = (t - sin(t)) / t^3` for `t = |w|`, from their series when `t` is small (Sola,
Deray and Atchuthan, 2018). Moving along `xi` for a unit of time from the identity ends at this pose.
"""
function pose_exp(xi::AbstractVector)
	T = float(eltype(xi))
	w, v = xi[1:3], xi[4:6]
	t2 = sum(abs2, w)
	t = sqrt(t2)
	b = t2 < sqrt(eps(T)) ? T(0.5) - t2 / 24 : 2 * sin(t / 2)^2 / t2
	c = t2 < T(1.0e-2) ? T(1) / 6 - t2 / 120 + t2^2 / 5040 - t2^3 / 362880 : (t - sin(t)) / (t2 * t)
	K = [zero(T) -w[3] w[2]; w[3] zero(T) -w[1]; -w[2] w[1] zero(T)]
	K2 = K * K
	p = v .+ b .* (K * v) .+ c .* (K2 * v)
	return vcat(hcat(rotation_exp(w), p), T[0 0 0 1])
end

"""
    pose_log(P)

The six numbers `[w; v]` of the rigid motion `P`, a 4 x 4 matrix `[R p; 0 0 0 1]`, with `pose_exp(pose_log(P)) == P`:
`w = rotation_log(R)` and `v = V^-1 p`, `V^-1 = I - K / 2 + e K^2` with `e = (1 - (t / 2) cot(t / 2)) / t^2`, from its
series when `t` is small (Sola, Deray and Atchuthan, 2018).
"""
function pose_log(P::AbstractMatrix)
	T = float(eltype(P))
	w = rotation_log(P[1:3, 1:3])
	t2 = sum(abs2, w)
	if t2 < T(1.0e-2)
		e = T(1) / 12 + t2 / 720 + t2^2 / 30240 + t2^3 / 1209600
	else
		x = sqrt(t2) / 2
		e = (sin(x) - x * cos(x)) / (sin(x) * t2)
	end
	K = [zero(T) -w[3] w[2]; w[3] zero(T) -w[1]; -w[2] w[1] zero(T)]
	p = P[1:3, 4]
	return vcat(w, p .- (K * p) ./ 2 .+ e .* (K * (K * p)))
end

"""
    pose_inverse(P)

The inverse of the rigid motion `P`, `[transpose(R) -transpose(R) p; 0 0 0 1]`.
"""
function pose_inverse(P::AbstractMatrix)
	R = P[1:3, 1:3]
	return vcat(hcat(transpose(R), -(transpose(R) * P[1:3, 4])), eltype(P)[0 0 0 1])
end

"""
    ToPose()

Nine numbers in each column of the input, six for the rotation and three for the position, made into rigid motions,
an array of `4 x 4 x n`: the rotation by Gram-Schmidt, as [`ToRotation`](@ref) makes it (Zhou et al., 2019), and the
position as it is. Its losses are [`rotation_angle`](@ref) of the rotations and the distance between the positions.
"""
struct ToPose <: LuxCore.AbstractLuxLayer end
function (::ToPose)(x::AbstractMatrix, ps, st)
	R, _ = ToRotation()(x[1:6, :], ps, st)
	n = size(x, 2)
	z = zeros(eltype(R), 1, n)
	columns = reshape(R, 9, n)
	P = vcat(columns[1:3, :], z, columns[4:6, :], z, columns[7:9, :], z, x[7:9, :], ones(eltype(R), 1, n))
	return (reshape(P, 4, 4, n), st)
end

"""
    RigidMotionLayer(; eltype = Float32)

A learnable rigid motion of three-dimensional space, a rotation `R` on Manifolds.jl's `Rotations(3)`, where
[`RiemannianAdam`](@ref) keeps it, and a translation `p`, applied to the points in the columns of a `3 x n` input:
`R * x .+ p`. It aligns a shape with another when neither is centred, or places a model in a scene.
"""
struct RigidMotionLayer <: LuxCore.AbstractLuxLayer
	eltype::Type{<:AbstractFloat}
end
RigidMotionLayer(; eltype::Type{<:AbstractFloat} = Float32) = RigidMotionLayer(eltype)
LuxCore.initialparameters(rng::AbstractRNG, l::RigidMotionLayer) =
	(rotation = l.eltype.(rand(rng, Rotations(3))), translation = zeros(l.eltype, 3))
LuxCore.parameterlength(::RigidMotionLayer) = 12
(::RigidMotionLayer)(x::AbstractMatrix, ps, st) = (ps.rotation * x .+ ps.translation, st)
parameter_manifolds(::RigidMotionLayer, ps) = (rotation = Rotations(3), translation = Euclidean(3))

"""
    pose_matrix(ps)

The 4 x 4 matrix of the rigid motion of a [`RigidMotionLayer`](@ref)'s parameters.
"""
pose_matrix(ps) = vcat(hcat(ps.rotation, ps.translation), eltype(ps.rotation)[0 0 0 1])
