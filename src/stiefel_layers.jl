"""
    OrthDense(in => out, activation = identity; eltype = Float32)

A dense layer `activation.(transpose(W) * x .+ b)` whose weight `W`, `in` by `out` with `out <= in`, has orthonormal
columns, on Manifolds.jl's `Stiefel(in, out)`, where [`RiemannianAdam`](@ref) keeps it: its map preserves lengths
within the subspace it keeps, so that the signal neither grows nor fades through layers (Arjovsky, Shah and Bengio,
2016; Li, Fuxin and Todorovic, 2020).
"""
struct OrthDense{F} <: LuxCore.AbstractLuxLayer
	in::Int
	out::Int
	activation::F
	eltype::Type{<:AbstractFloat}
end
function OrthDense(dims::Pair{<:Integer,<:Integer}, activation = identity; eltype::Type{<:AbstractFloat} = Float32)
	dims.second <= dims.first || throw(ArgumentError("OrthDense: the output ($(dims.second)) must not be larger than the input ($(dims.first))"))
	return OrthDense(dims.first, dims.second, activation, eltype)
end
LuxCore.initialparameters(rng::AbstractRNG, l::OrthDense) =
	(weight = l.eltype.(rand(rng, Stiefel(l.in, l.out))), bias = zeros(l.eltype, l.out))
LuxCore.parameterlength(l::OrthDense) = l.in * l.out + l.out
(l::OrthDense)(x::AbstractVecOrMat, ps, st) = (l.activation.(transpose(ps.weight) * x .+ ps.bias), st)
parameter_manifolds(l::OrthDense, ps) = (weight = Stiefel(l.in, l.out), bias = Euclidean(l.out))
