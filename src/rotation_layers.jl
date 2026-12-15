# Rotations of three-dimensional space, the group SO(3), Manifolds.jl's Rotations(3): maps between rotations and
# their axis-angle vectors, the angle between two rotations, a rotation from six numbers, a learnable rotation, and
# Vector Neurons, layers that turn with their input.

"""
    rotation_exp(w)

The rotation of angle `|w|` about the axis `w / |w|`, by Rodrigues' formula `I + a K + b K^2`, with `K` the
cross-product matrix of `w`, `a = sin(t) / t` and `b = (1 - cos(t)) / t^2` for `t = |w|`, from their series when
`t` is close to zero.
"""
function rotation_exp(w::AbstractVector)
	T = float(eltype(w))
	t2 = sum(abs2, w)
	if t2 < sqrt(eps(T))
		a = 1 - t2 / 6
		b = T(0.5) - t2 / 24
	else
		t = sqrt(t2)
		a = sin(t) / t
		b = 2 * sin(t / 2)^2 / t2
	end
	K = [zero(T) -w[3] w[2]; w[3] zero(T) -w[1]; -w[2] w[1] zero(T)]
	return Matrix{T}(I, 3, 3) .+ a .* K .+ b .* (K * K)
end

"""
    rotation_log(R)

The axis-angle vector `w` of the rotation `R`, with `rotation_exp(w) == R` and `|w|`, the angle, below pi. Rotations
close to a half turn have two vectors of nearly equal length, so that `w` changes quickly there.
"""
function rotation_log(R::AbstractMatrix)
	T = float(eltype(R))
	u = [R[3, 2] - R[2, 3], R[1, 3] - R[3, 1], R[2, 1] - R[1, 2]] ./ 2
	s2 = sum(abs2, u)
	c = (R[1, 1] + R[2, 2] + R[3, 3] - 1) / 2
	if s2 < sqrt(eps(T)) && c > 0
		f = 1 + s2 / 6
	else
		s = sqrt(s2)
		f = atan(s, c) / s
	end
	return f .* u
end

# Entry (j, k) of transpose(A) * B, slice by slice; a function of its own, as Enzyme cannot tell the activity of a
# closure that holds a constant array beside an active one.
slice_product(A, B, j, k) = sum(A[:, j:j, :] .* B[:, k:k, :]; dims = 1)


"""
    rotation_angle(R1, R2)

The angle of the rotation that takes `R1` to `R2`, `transpose(R1) * R2`, the geodesic distance of SO(3), between 0
and pi, written as `atan(sin, cos)` so that its gradient stays finite where the two meet. For arrays of `3 x 3 x n`,
the `n` angles of their slices.
"""
function rotation_angle(A::AbstractArray{<:Any,3}, B::AbstractArray{<:Any,3})
	T = float(promote_type(eltype(A), eltype(B)))
	c = (sum(A .* B; dims = (1, 2)) .- 1) ./ 2
	s2 = ((slice_product(A, B, 3, 2) .- slice_product(A, B, 2, 3)) .^ 2 .+ (slice_product(A, B, 1, 3) .- slice_product(A, B, 3, 1)) .^ 2 .+ (slice_product(A, B, 2, 1) .- slice_product(A, B, 1, 2)) .^ 2) ./ 4
	return vec(atan.(sqrt.(max.(s2, eps(T)^2)), c))
end
function rotation_angle(A::AbstractMatrix, B::AbstractMatrix)
	T = float(promote_type(eltype(A), eltype(B)))
	M = transpose(A) * B
	s2 = ((M[3, 2] - M[2, 3])^2 + (M[1, 3] - M[3, 1])^2 + (M[2, 1] - M[1, 2])^2) / 4
	return atan(sqrt(max(s2, eps(T)^2)), (tr(M) - 1) / 2)
end

"""
    ToRotation()

Six numbers in each column of the input, two vectors of three, made into a rotation by Gram-Schmidt: the first
vector divided by its length, the second's part orthogonal to it divided by its length, and their cross product,
the columns of a `3 x 3 x n` output. A network that predicts rotations this way has no discontinuity, as Euler
angles and quaternions do (Zhou et al., 2019); [`rotation_angle`](@ref) is its loss.
"""
struct ToRotation <: LuxCore.AbstractLuxLayer end
function (::ToRotation)(x::AbstractMatrix, ps, st)
	b1 = x[1:3, :] ./ columnwise_norm(x[1:3, :])
	a2 = x[4:6, :] .- columnwise_dot(b1, x[4:6, :]) .* b1
	b2 = a2 ./ columnwise_norm(a2)
	b3 = vcat(b1[2:2, :] .* b2[3:3, :] .- b1[3:3, :] .* b2[2:2, :],
		b1[3:3, :] .* b2[1:1, :] .- b1[1:1, :] .* b2[3:3, :],
		b1[1:1, :] .* b2[2:2, :] .- b1[2:2, :] .* b2[1:1, :])
	return (reshape(vcat(b1, b2, b3), 3, 3, :), st)
end

"""
    RotationLayer(; eltype = Float32)

A learnable rotation `R`, on Manifolds.jl's `Rotations(3)`, where [`RiemannianAdam`](@ref) keeps it, applied to
the points in the columns of a `3 x n` input: `R * x`. It aligns a shape with another, or with the axes, as part
of a network.
"""
struct RotationLayer <: LuxCore.AbstractLuxLayer
	eltype::Type{<:AbstractFloat}
end
RotationLayer(; eltype::Type{<:AbstractFloat} = Float32) = RotationLayer(eltype)
LuxCore.initialparameters(rng::AbstractRNG, l::RotationLayer) = (weight = l.eltype.(rand(rng, Rotations(3))),)
LuxCore.parameterlength(::RotationLayer) = 9
(::RotationLayer)(x::AbstractMatrix, ps, st) = (ps.weight * x, st)
parameter_manifolds(::RotationLayer, ps) = (weight = Rotations(3),)

# Vector Neurons (Deng et al., 2021): each feature is a vector of three entries, so that the input is an array of
# C x 3 x (points...), C channels of vectors at each point. A rotation R turns every vector, x to x R^T; the layers
# below commute with it.

# The input is copied before it is reshaped: Enzyme cannot tell the activity of a reshaped array that shares the
# memory of a constant one, such as data the loss captures, and asks for runtime activity.
vn_linear(W, x) = reshape(W * reshape(copy(x), size(x, 1), :), size(W, 1), Base.tail(size(x))...)

"""
    VNLinear(in => out; eltype = Float32)

The linear layer of Vector Neurons (Deng et al., 2021): each of the `out` vectors of a point a combination of its
`in` vectors, `W * x` for the `in x 3` features `x` of each point and a weight `W` of `out x in`. The input is
`in x 3 x n`, or with further dimensions, `in` channels of three-dimensional vectors at each point; a point cloud
of `3 x n` coordinates enters as `reshape(points, 1, 3, n)`. Rotating the input rotates the output: the layer is
equivariant under SO(3). The mean over the points keeps that, `sum(x; dims = 3) ./ size(x, 3)`. A
point with one vector has all its channels along it, which [`VNReLU`](@ref) can only keep or remove: give each point two
or more vectors, such as its position from the centroid and its offsets to its neighbours (Deng et al., 2021, use the
latter).
"""
struct VNLinear <: LuxCore.AbstractLuxLayer
	in::Int
	out::Int
	eltype::Type{<:AbstractFloat}
end
VNLinear(dims::Pair{<:Integer,<:Integer}; eltype::Type{<:AbstractFloat} = Float32) = VNLinear(dims.first, dims.second, eltype)
LuxCore.initialparameters(rng::AbstractRNG, l::VNLinear) = (weight = randn(rng, l.eltype, l.out, l.in) ./ l.eltype(sqrt(l.in)),)
LuxCore.parameterlength(l::VNLinear) = l.in * l.out
(::VNLinear)(x::AbstractArray, ps, st) = (vn_linear(ps.weight, x), st)

"""
    VNReLU(channels; negative_slope = 0, shared = false, eltype = Float32)

The nonlinearity of Vector Neurons (Deng et al., 2021): a learned direction `k` for each vector, a combination of
the point's vectors, and each vector `q` kept when it points along `k`, its component along `k` removed when it points
away: `q - min(q . k, 0) / |k|^2 k`. With `negative_slope` `a`, the output is `a q` plus `1 - a` times that, as in a
leaky ReLU. With `shared`, one direction serves all channels. Equivariant under SO(3), like [`VNLinear`](@ref).
"""
struct VNReLU <: LuxCore.AbstractLuxLayer
	channels::Int
	negative_slope::Float64
	shared::Bool
	eltype::Type{<:AbstractFloat}
end
VNReLU(channels::Integer; negative_slope::Real = 0, shared::Bool = false, eltype::Type{<:AbstractFloat} = Float32) =
	VNReLU(channels, Float64(negative_slope), shared, eltype)
LuxCore.initialparameters(rng::AbstractRNG, l::VNReLU) =
	(weight = randn(rng, l.eltype, l.shared ? 1 : l.channels, l.channels) ./ l.eltype(sqrt(l.channels)),)
LuxCore.parameterlength(l::VNReLU) = (l.shared ? 1 : l.channels) * l.channels
function (l::VNReLU)(x::AbstractArray, ps, st)
	T = eltype(x)
	k = vn_linear(ps.weight, x)
	d = sum(x .* k; dims = 2)
	projected = x .- (min.(d, 0) ./ (sum(abs2, k; dims = 2) .+ eps(T))) .* k
	a = T(l.negative_slope)
	return (a .* x .+ (1 - a) .* projected, st)
end

"""
    VNInvariant(channels; eltype = Float32)

The invariant layer of Vector Neurons (Deng et al., 2021): three vectors `t` made from each point's vectors by a
linear map, as [`VNLinear`](@ref) does, and each vector `q` replaced by its three coordinates in them, `q . t`. A
rotation turns `q` and `t` alike, so that the output, `channels x 3 x (points...)`, does not change: the features
from which a network classifies shapes whatever their orientation.
"""
struct VNInvariant <: LuxCore.AbstractLuxLayer
	channels::Int
	eltype::Type{<:AbstractFloat}
end
VNInvariant(channels::Integer; eltype::Type{<:AbstractFloat} = Float32) = VNInvariant(channels, eltype)
LuxCore.initialparameters(rng::AbstractRNG, l::VNInvariant) = (weight = randn(rng, l.eltype, 3, l.channels) ./ l.eltype(sqrt(l.channels)),)
LuxCore.parameterlength(l::VNInvariant) = 3 * l.channels
function (::VNInvariant)(x::AbstractArray, ps, st)
	t = vn_linear(ps.weight, x)
	C = size(x, 1)
	product = reshape(copy(x), C, 1, 3, :) .* reshape(t, 1, 3, 3, :)
	return (reshape(sum(product; dims = 3), C, 3, Base.tail(Base.tail(size(x)))...), st)
end
