"""
    RiemannianAdam(manifold; eta = 1e-3, beta = (0.9, 0.999), epsilon = 1e-8,
        retraction = default_retraction_method(manifold), transport = default_vector_transport_method(manifold))

Adam on a manifold of Manifolds.jl (Becigneul and Ganea, 2019), a rule of Optimisers.jl: the Riemannian gradient
(ManifoldDiff.jl's, from the Euclidean one), its first moment carried from point to point by `transport`, its second
moment one number for each component (the whole matrix on Stiefel or SPD, each point of a `PowerManifold`), and the
step taken by `retraction`, so that the weight stays on the manifold.
"""
struct RiemannianAdam{M<:AbstractManifold,T<:AbstractFloat,R,V} <: Optimisers.AbstractRule
	manifold::M
	eta::T
	beta::Tuple{T,T}
	epsilon::T
	retraction::R
	transport::V
end
RiemannianAdam(manifold::AbstractManifold; eta = 1e-3, beta = (0.9, 0.999), epsilon = 1e-8,
	retraction = default_retraction_method(manifold), transport = default_vector_transport_method(manifold)) =
	RiemannianAdam(manifold, float(eta), (float(beta[1]), float(beta[2])), float(epsilon), retraction, transport)

Optimisers.init(o::RiemannianAdam, x::AbstractArray{T}) where {T} =
	(zero(x), zero(component_norms2(o.manifold, x, x)), (one(T), one(T)))

component_norms2(M::AbstractManifold, x, g) = norm(M, x, g)^2
component_norms2(M::AbstractPowerManifold, x, g) = [norm(M.manifold, x[M, i...], g[M, i...])^2 for i in get_iterator(M)]

scale_components(::AbstractManifold, X, s::Real) = X .* s
function scale_components(M::AbstractPowerManifold, X, s::AbstractArray)
	Y = copy(X)
	for (k, i) in enumerate(get_iterator(M))
		Y[M, i...] = X[M, i...] .* s[k]
	end
	return Y
end

# The point brought back onto the manifold after a step, so that rounding does not carry it away over many steps
restore(M::AbstractManifold, y) = project(M, y)
restore(::SymmetricPositiveDefinite, y) = symmetric_part(y)
restore(::Euclidean, y) = y

function Optimisers.apply!(o::RiemannianAdam, state, x::AbstractArray{T}, dx) where {T}
	m, v, (b1t, b2t) = state
	M = o.manifold
	b1, b2 = T(o.beta[1]), T(o.beta[2])
	g = ManifoldDiff.riemannian_gradient(M, x, dx)
	m = b1 .* m .+ (1 - b1) .* g
	v = b2 .* v .+ (1 - b2) .* component_norms2(M, x, g)
	b1t, b2t = b1t * b1, b2t * b2
	step = scale_components(M, (-T(o.eta) / (1 - b1t)) .* m, 1 ./ (sqrt.(v ./ (1 - b2t)) .+ T(o.epsilon)))
	y = restore(M, retract(M, x, step, o.retraction))
	m = vector_transport_to(M, x, m, y, o.transport)
	return (m, v, (b1t, b2t)), x .- y
end

"""
    parameter_manifolds(model, ps)

The manifold of each weight of `ps`, the parameters of the Lux model `model`, in a tree of the same shape:
Manifolds.jl's `Euclidean` unless a layer says otherwise, as [`BiMap`](@ref) does for its weight, on `Stiefel`.
"""
parameter_manifolds(layer, ps) = Functors.fmap(x -> Euclidean(size(x)...), ps; exclude = x -> x isa AbstractArray{<:Number})
parameter_manifolds(l::LuxCore.AbstractLuxWrapperLayer{name}, ps) where {name} = parameter_manifolds(getfield(l, name), ps)
parameter_manifolds(l::LuxCore.AbstractLuxContainerLayer{names}, ps) where {names} =
	NamedTuple{names}(map(n -> parameter_manifolds(getfield(l, n), getfield(ps, n)), names))
parameter_manifolds(layers::NamedTuple, ps::NamedTuple) =
	NamedTuple{keys(ps)}(map(k -> parameter_manifolds(getfield(layers, k), getfield(ps, k)), keys(ps)))

"""
    riemannian_setup(model, ps; eta = 1e-3, beta = (0.9, 0.999), epsilon = 1e-8,
        euclidean = Optimisers.Adam(eta, beta, epsilon), manifolds = parameter_manifolds(model, ps))

The state of Optimisers.jl for the parameters `ps` of `model`: [`RiemannianAdam`](@ref) for the weights on a
manifold, `euclidean` for the others. `Optimisers.update!(state, ps, gradient)` then trains them. `manifolds`, a
tree of the shape of `ps`, puts any weight on a manifold of Manifolds.jl.
"""
function riemannian_setup(model, ps; eta = 1e-3, beta = (0.9, 0.999), epsilon = 1e-8,
		euclidean::Optimisers.AbstractRule = Optimisers.Adam(eta, beta, epsilon), manifolds = parameter_manifolds(model, ps))
	rule(::Euclidean) = euclidean
	rule(M::AbstractManifold) = RiemannianAdam(M; eta, beta, epsilon)
	return Functors.fmap((x, M) -> Optimisers.Leaf(rule(M), Optimisers.init(rule(M), x)), ps, manifolds;
		exclude = x -> x isa AbstractArray{<:Number})
end
