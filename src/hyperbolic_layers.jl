# Layers of hyperbolic networks in the Poincare ball, a point in each column (Ganea, Becigneul and Hofmann, 2018;
# Chami et al., 2019), and embeddings on the hyperboloid (Nickel and Kiela, 2018).

"""
    mobius_matvec(W, x, c)

`W` applied to the points `x` of the Poincare ball as a Mobius matrix-vector product: the image of `x` mapped to the
origin's tangent space, multiplied by `W` and mapped back, rescaled so that it is the same at any curvature.
"""
function mobius_matvec(W, x, c)
	xn = columnwise_norm(x)
	Wx = W * x
	Wxn = columnwise_norm(Wx)
	sc = sqrt(c)
	return tanh.(Wxn ./ xn .* atanh.(min.(sc .* xn, 1 - eps(real(eltype(x)))))) .* Wx ./ (sc .* Wxn)
end

"""
    HypDense(in => out; c = 1.0, init_weight = glorot)

A hyperbolic dense layer: the Mobius product of `W` and each point `x` of the Poincare ball of curvature `-c`,
Mobius-added to the bias (Ganea, Becigneul and Hofmann, 2018); the bias is a vector of the tangent space at the origin, carried into the ball by
[`expmap0`](@ref), as in Chami et al. (2019).
"""
struct HypDense <: LuxCore.AbstractLuxLayer
	in::Int
	out::Int
	c::Float64
end
HypDense(dims::Pair{<:Integer,<:Integer}; c = 1.0) = HypDense(dims.first, dims.second, float(c))
function LuxCore.initialparameters(rng::AbstractRNG, l::HypDense)
	scale = sqrt(6.0f0 / (l.in + l.out))
	return (weight = scale .* (2 .* rand(rng, Float32, l.out, l.in) .- 1), bias = zeros(Float32, l.out, 1))
end
LuxCore.parameterlength(l::HypDense) = l.out * l.in + l.out
function (l::HypDense)(x::AbstractMatrix{T}, ps, st) where {T}
	c = T(l.c)
	y = mobius_add(mobius_matvec(ps.weight, x, c), expmap0(ps.bias, c), c)
	return project_to_ball(y, c), st
end

"""
    HypActivation(f; c = 1.0)

`f` applied in the tangent space at the origin: `expmap0(f.(logmap0(x)))`, the non-linearity of hyperbolic networks.
"""
struct HypActivation{F} <: LuxCore.AbstractLuxLayer
	f::F
	c::Float64
end
HypActivation(f; c = 1.0) = HypActivation(f, float(c))
(l::HypActivation)(x::AbstractMatrix{T}, ps, st) where {T} = (expmap0(l.f.(logmap0(x, T(l.c))), T(l.c)), st)

"""
    ToPoincare(; c = 1.0)

Euclidean vectors, as tangent vectors at the origin, into the Poincare ball, by [`expmap0`](@ref): the first layer
of a hyperbolic network.
"""
struct ToPoincare <: LuxCore.AbstractLuxLayer
	c::Float64
end
ToPoincare(; c = 1.0) = ToPoincare(float(c))
(l::ToPoincare)(x::AbstractMatrix{T}, ps, st) where {T} = (expmap0(x, T(l.c)), st)

"""
    FromPoincare(; c = 1.0)

Points of the Poincare ball to the tangent space at the origin, by [`logmap0`](@ref): before a Euclidean head.
"""
struct FromPoincare <: LuxCore.AbstractLuxLayer
	c::Float64
end
FromPoincare(; c = 1.0) = FromPoincare(float(c))
(l::FromPoincare)(x::AbstractMatrix{T}, ps, st) where {T} = (logmap0(x, T(l.c)), st)

"""
    HypGraphConv(in => out, A; c = 1.0)

A hyperbolic graph convolution (Chami et al., 2019) on the graph of the `n` by `n` matrix `A`, its adjacency matrix
with each row divided by its sum (and the node itself among its neighbours): [`HypDense`](@ref) on each node, then each
node's neighbours averaged in the tangent space at the origin. Its input holds a point of the Poincare ball in each of
`n` columns, one a node.
"""
struct HypGraphConv{M<:AbstractMatrix} <: LuxCore.AbstractLuxContainerLayer{(:dense,)}
	dense::HypDense
	adjacency::M
end
HypGraphConv(dims::Pair{<:Integer,<:Integer}, A::AbstractMatrix; c = 1.0) = HypGraphConv(HypDense(dims; c), A)
function (l::HypGraphConv)(x::AbstractMatrix{T}, ps, st) where {T}
	h, st_dense = l.dense(x, ps.dense, st.dense)
	c = T(l.dense.c)
	return project_to_ball(expmap0(logmap0(h, c) * transpose(l.adjacency), c), c), (dense = st_dense,)
end

"""
    poincare_distance(x, y, c)

The distance of the Poincare ball of curvature `-c` between the columns of `x` and `y`.
"""
function poincare_distance(x, y, c)
	sc = sqrt(c)
	return 2 ./ sc .* atanh.(min.(sc .* columnwise_norm(mobius_add(-x, y, c)), 1 - eps(real(eltype(x)))))
end

"""
    HyperbolicEmbedding(n, d)

`n` points of the hyperbolic space of dimension `d` (curvature -1), the columns of a weight of `d + 1` rows on the
hyperboloid, Manifolds.jl's `PowerManifold(Hyperbolic(d), n)`, where [`RiemannianAdam`](@ref) keeps them
(Nickel and Kiela, 2018). `layer(i, ps, st)` returns the points of the indices `i`; [`lorentz_distance`](@ref)
measures them and [`to_poincare`](@ref) draws them in the Poincare ball.
"""
struct HyperbolicEmbedding <: LuxCore.AbstractLuxLayer
	n::Int
	d::Int
end
function LuxCore.initialparameters(rng::AbstractRNG, l::HyperbolicEmbedding)
	u = 1.0f-3 .* randn(rng, Float32, l.d, l.n)
	return (weight = vcat(u, sqrt.(1 .+ sum(abs2, u; dims = 1))),)
end
LuxCore.parameterlength(l::HyperbolicEmbedding) = (l.d + 1) * l.n
(l::HyperbolicEmbedding)(i, ps, st) = (ps.weight[:, i], st)
parameter_manifolds(l::HyperbolicEmbedding, ps) = (weight = PowerManifold(Hyperbolic(l.d), l.n),)

"""
    lorentz_distance(x, y)

The hyperbolic distance between the columns of `x` and `y`, points of the hyperboloid whose last coordinate is the
time-like one, as in Manifolds.jl: `acosh(-<x, y>)`, with `<x, y>` the Minkowski product.
"""
function lorentz_distance(x, y)
	d = size(x, 1)
	inner = sum(x[1:d-1, :] .* y[1:d-1, :]; dims = 1) .- x[d:d, :] .* y[d:d, :]
	return acosh.(max.(-inner, 1 + sqrt(eps(real(eltype(x))))))
end

"""
    to_poincare(x)

Points of the hyperboloid, in columns, to the Poincare ball of the same curvature: `x[1:d] / (1 + x[d + 1])`.
"""
to_poincare(x) = x[1:end-1, :] ./ (1 .+ x[end:end, :])
