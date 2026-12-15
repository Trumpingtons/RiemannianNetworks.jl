"""
    SpectralFunction

A function applied to the eigenvalues of a symmetric matrix by [`eigmap`](@ref): [`Rectify`](@ref),
[`Logarithm`](@ref), [`Power`](@ref) or [`Exponential`](@ref).
"""
abstract type SpectralFunction end

symmetric_part(A) = (A .+ transpose(A)) ./ 2

"""
    Rectify(epsilon)

`max(lambda, epsilon)`: the eigenvalues below `epsilon` raised to it (ReEig, Huang and Van Gool, 2017).
"""
struct Rectify{T<:Real} <: SpectralFunction
	epsilon::T
end

"""
    Logarithm()

`log(lambda)`: the logarithm of an SPD matrix, the map from the manifold to the symmetric matrices at the identity
(LogEig, Huang and Van Gool, 2017; Arsigny et al., 2007).
"""
struct Logarithm <: SpectralFunction end

"""
    Power(p)

`lambda^p`: the power of an SPD matrix, its square root at `p = 1/2`.
"""
struct Power{T<:Real} <: SpectralFunction
	p::T
end

"""
    Exponential()

`exp(lambda)`: the exponential of a symmetric matrix, an SPD matrix.
"""
struct Exponential <: SpectralFunction end

value(f::Rectify, l) = max(l, oftype(l, f.epsilon))
derivative(f::Rectify, l) = l > f.epsilon ? one(l) : zero(l)
value(::Logarithm, l) = log(l)
derivative(::Logarithm, l) = inv(l)
value(f::Power, l) = l^oftype(l, f.p)
derivative(f::Power, l) = oftype(l, f.p) * l^(oftype(l, f.p) - 1)
value(::Exponential, l) = exp(l)
derivative(::Exponential, l) = exp(l)

"""
    eigmap(f, X)

For each symmetric matrix `X[:, :, b]` of a batch, `U * Diagonal(f.(lambda)) * transpose(U)`, where
`X[:, :, b] = U * Diagonal(lambda) * transpose(U)`. Its gradient is the Daleckii-Krein formula (Bhatia, 1997;
Ionescu, Vantzos and Sminchisescu, 2015), given to Enzyme as a rule and to ChainRules (and so to Mooncake), as Enzyme
and Mooncake cannot differentiate LAPACK's eigendecomposition.
"""
eigmap(f::SpectralFunction, X::AbstractArray{T,3}) where {T<:AbstractFloat} = first(eigmap_forward(f, X))

function eigmap_forward(f::SpectralFunction, X::AbstractArray{T,3}) where {T<:AbstractFloat}
	Y = similar(X)
	vectors = Vector{Matrix{T}}(undef, size(X, 3))
	values = Vector{Vector{T}}(undef, size(X, 3))
	for b in axes(X, 3)
		E = eigen(Symmetric(X[:, :, b]))
		vectors[b] = E.vectors
		values[b] = E.values
		Y[:, :, b] = E.vectors * Diagonal(map(l -> value(f, l), E.values)) * transpose(E.vectors)
	end
	return Y, (vectors, values)
end

# The Daleckii-Krein matrix: (f(li) - f(lj)) / (li - lj), and f'(li) where li and lj are equal
function loewner(f::SpectralFunction, l::AbstractVector{T}) where {T}
	n = length(l)
	L = Matrix{T}(undef, n, n)
	tolerance = sqrt(eps(T)) * max(one(T), maximum(abs, l))
	for j in 1:n, i in 1:n
		d = l[i] - l[j]
		L[i, j] = abs(d) > tolerance ? (value(f, l[i]) - value(f, l[j])) / d :
			(derivative(f, l[i]) + derivative(f, l[j])) / 2
	end
	return L
end

# The gradient of the input from that of the output, for symmetric inputs
function eigmap_pullback(f::SpectralFunction, cache, dY::AbstractArray{T,3}) where {T}
	vectors, values = cache
	dX = similar(dY)
	for b in axes(dY, 3)
		U = vectors[b]
		K = transpose(U) * symmetric_part(dY[:, :, b]) * U
		dX[:, :, b] = U * (loewner(f, values[b]) .* K) * transpose(U)
	end
	return dX
end

function ChainRulesCore.rrule(::typeof(eigmap), f::SpectralFunction, X::AbstractArray{T,3}) where {T<:AbstractFloat}
	Y, cache = eigmap_forward(f, X)
	eigmap_back(dY) = (NoTangent(), NoTangent(), eigmap_pullback(f, cache, unthunk(dY)))
	return Y, eigmap_back
end

function EnzymeRules.augmented_primal(config::EnzymeRules.RevConfigWidth{1}, ::EnzymeCore.Const{typeof(eigmap)},
		::Type{<:EnzymeCore.Annotation}, f::EnzymeCore.Const{<:SpectralFunction},
		X::EnzymeCore.Annotation{<:AbstractArray{T,3}}) where {T<:AbstractFloat}
	Y, cache = eigmap_forward(f.val, X.val)
	primal = EnzymeRules.needs_primal(config) ? Y : nothing
	shadow = EnzymeRules.needs_shadow(config) ? zero(Y) : nothing
	return EnzymeRules.AugmentedReturn(primal, shadow, (cache, shadow))
end

function EnzymeRules.reverse(::EnzymeRules.RevConfigWidth{1}, ::EnzymeCore.Const{typeof(eigmap)},
		::Type{<:EnzymeCore.Annotation}, tape, f::EnzymeCore.Const{<:SpectralFunction},
		X::EnzymeCore.Annotation{<:AbstractArray{T,3}}) where {T<:AbstractFloat}
	cache, dY = tape
	if X isa EnzymeCore.Duplicated && dY !== nothing
		X.dval .+= eigmap_pullback(f.val, cache, dY)
		fill!(dY, zero(T))
	end
	return (nothing, nothing)
end
