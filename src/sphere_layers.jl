# Layers whose data or weights lie on spheres: unit vectors, one in each column, the points of Manifolds.jl's
# Sphere(n - 1) when the vectors have n entries.

"""
    ToSphere()

Each column of the input divided by its length, a point of the unit sphere: the normalised features of cosine
classifiers and of contrastive learning, whose embeddings are compared by the angles between them (Wang and Isola,
2020).
"""
struct ToSphere <: LuxCore.AbstractLuxLayer end
(::ToSphere)(x::AbstractVecOrMat, ps, st) = (x ./ columnwise_norm(x), st)

"""
    sphere_distance(x, y)

The great-circle distance between the columns of `x` and `y`, points of the unit sphere, written as
`2 atan(|x - y|, |x + y|)`: accurate for points close together and for points nearly opposite, with a finite
gradient where the two points meet.
"""
sphere_distance(x, y) = 2 .* atan.(columnwise_norm(x .- y), columnwise_norm(x .+ y))

"""
    CosineDense(in => out; scale = 10, eltype = Float32)

A dense layer of cosines, `scale * transpose(W) * x / |x|`, each of the `out` columns of the weight `W`, `in` by
`out`, a point of the unit sphere, on Manifolds.jl's `PowerManifold(Sphere(in - 1), out)`, where
[`RiemannianAdam`](@ref) keeps it. Each output is `scale` times the cosine of the angle between the input and a
column: the normalised softmax classifier (Wang et al., 2017), whose scores do not grow with the length of the
features, `scale` setting how sharp the softmax of them is.
"""
struct CosineDense <: LuxCore.AbstractLuxLayer
	in::Int
	out::Int
	scale::Float64
	eltype::Type{<:AbstractFloat}
end
CosineDense(dims::Pair{<:Integer,<:Integer}; scale::Real = 10, eltype::Type{<:AbstractFloat} = Float32) =
	CosineDense(dims.first, dims.second, Float64(scale), eltype)
function LuxCore.initialparameters(rng::AbstractRNG, l::CosineDense)
	W = randn(rng, l.eltype, l.in, l.out)
	return (weight = W ./ columnwise_norm(W),)
end
LuxCore.parameterlength(l::CosineDense) = l.in * l.out
function (l::CosineDense)(x::AbstractVecOrMat, ps, st)
	T = eltype(ps.weight)
	return (T(l.scale) .* (transpose(ps.weight) * (x ./ columnwise_norm(x))), st)
end
parameter_manifolds(l::CosineDense, ps) = (weight = PowerManifold(Sphere(l.in - 1), l.out),)

"""
    SphereEmbedding(n, d)

`n` points of the unit sphere of dimension `d`, the columns of a weight of `d + 1` rows, on Manifolds.jl's
`PowerManifold(Sphere(d), n)`, where [`RiemannianAdam`](@ref) keeps them. `layer(i, ps, st)` returns the points of the
indices `i`, which [`sphere_distance`](@ref) measures.
"""
struct SphereEmbedding <: LuxCore.AbstractLuxLayer
	n::Int
	d::Int
end
function LuxCore.initialparameters(rng::AbstractRNG, l::SphereEmbedding)
	u = randn(rng, Float32, l.d + 1, l.n)
	return (weight = u ./ columnwise_norm(u),)
end
LuxCore.parameterlength(l::SphereEmbedding) = (l.d + 1) * l.n
(l::SphereEmbedding)(i, ps, st) = (ps.weight[:, i], st)
parameter_manifolds(l::SphereEmbedding, ps) = (weight = PowerManifold(Sphere(l.d), l.n),)
