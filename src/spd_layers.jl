# Layers of SPD matrices, a batch in an array of size n x n x batch (Huang and Van Gool, 2017).

"""
    BiMap(in => out; eltype = Float32)

`transpose(W) * X * W` for each SPD matrix `X` of a batch, `in` by `in`, where `W`, `in` by `out` with `out <= in`,
has orthonormal columns: an SPD matrix of size `out`. Its weight lies on the Stiefel manifold of Manifolds.jl, where
[`RiemannianAdam`](@ref) keeps it.
"""
struct BiMap <: LuxCore.AbstractLuxLayer
	in::Int
	out::Int
	eltype::Type{<:AbstractFloat}
end
function BiMap(dims::Pair{<:Integer,<:Integer}; eltype::Type{<:AbstractFloat} = Float32)
	dims.second <= dims.first || throw(ArgumentError("BiMap: the output ($(dims.second)) must not be larger than the input ($(dims.first))"))
	return BiMap(dims.first, dims.second, eltype)
end

LuxCore.initialparameters(rng::AbstractRNG, l::BiMap) = (weight = l.eltype.(rand(rng, Stiefel(l.in, l.out))),)
LuxCore.parameterlength(l::BiMap) = l.in * l.out
LuxCore.statelength(::BiMap) = 0
(l::BiMap)(X::AbstractArray{<:Real,3}, ps, st) = (bimap(X, ps.weight), st)
parameter_manifolds(l::BiMap, ps) = (weight = Stiefel(l.in, l.out),)

function bimap(X::AbstractArray{T,3}, W::AbstractMatrix) where {T}
	p = size(W, 2)
	Y = Array{promote_type(T, eltype(W))}(undef, p, p, size(X, 3))
	for b in axes(X, 3)
		Y[:, :, b] = transpose(W) * X[:, :, b] * W
	end
	return Y
end

"""
    ReEig(epsilon = 1e-4)

The eigenvalues of each SPD matrix below `epsilon` raised to it: the non-linearity of SPD networks, as ReLU's.
"""
struct ReEig <: LuxCore.AbstractLuxLayer
	epsilon::Float64
end
ReEig(; epsilon = 1e-4) = ReEig(epsilon)
(l::ReEig)(X::AbstractArray{T,3}, ps, st) where {T} = (eigmap(Rectify(T(l.epsilon)), X), st)

"""
    LogEig()

The logarithm of each SPD matrix: a symmetric matrix, in the flat space where the layers after it work.
"""
struct LogEig <: LuxCore.AbstractLuxLayer end
(::LogEig)(X::AbstractArray{T,3}, ps, st) where {T} = (eigmap(Logarithm(), X), st)

"""
    PowEig(p)

Each SPD matrix to the power `p`.
"""
struct PowEig <: LuxCore.AbstractLuxLayer
	p::Float64
end
(l::PowEig)(X::AbstractArray{T,3}, ps, st) where {T} = (eigmap(Power(T(l.p)), X), st)

"""
    SPDFlatten()

The upper triangle of each symmetric matrix, `n (n + 1) / 2` values, its off-diagonal entries times `sqrt(2)`, so
that the Euclidean norm of the vector is the Frobenius norm of the matrix: the input of the dense layers after
[`LogEig`](@ref).
"""
struct SPDFlatten <: LuxCore.AbstractLuxLayer end
function (::SPDFlatten)(X::AbstractArray{T,3}, ps, st) where {T}
	n = size(X, 1)
	Y = Array{T}(undef, n * (n + 1) ÷ 2, size(X, 3))
	r = sqrt(T(2))
	for b in axes(X, 3)
		k = 0
		for j in 1:n, i in 1:j
			k += 1
			Y[k, b] = i == j ? X[i, j, b] : r * X[i, j, b]
		end
	end
	return Y, st
end
