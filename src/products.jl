# Products of spaces of constant curvature (Gu, Sala, Gunel and Re, 2019): a point is a point of each factor, and the
# squared distance is the sum of the factors' squared distances.

"""
    ProductEmbedding(n; hyperbolic = 2, spherical = 2, euclidean = 2, curvature = true)

`n` points of a product of a hyperbolic space, a sphere and a Euclidean space, of the dimensions given (0 leaves a
factor out), the embedding of Gu, Sala, Gunel and Re (2019). Its weights: the hyperbolic points on the hyperboloid,
a power of Manifolds.jl's `Hyperbolic`; the spherical points, a power of `Sphere`; the Euclidean points; and, with
`curvature`, `scales`, the logarithms of two numbers that multiply the hyperbolic and the spherical distances, as
`1 / sqrt(|K|)` does for a factor of curvature `K`, so that each factor learns its curvature. `layer((i, j), ps, st)`
returns the distances between the points of the indices `i` and `j`, `sqrt(sum of the factors' squared distances)`;
[`product_distances`](@ref) gives each factor's.
"""
struct ProductEmbedding{H,S,E,C} <: LuxCore.AbstractLuxLayer
	n::Int
	hyperbolic::Int
	spherical::Int
	euclidean::Int
	curvature::Bool
end
ProductEmbedding(n::Integer; hyperbolic::Integer = 2, spherical::Integer = 2, euclidean::Integer = 2, curvature::Bool = true) =
	ProductEmbedding{hyperbolic > 0,spherical > 0,euclidean > 0,curvature}(n, hyperbolic, spherical, euclidean, curvature)

# Which factors there are, known from the type, so that the distances are type-stable
has_factors(::ProductEmbedding{H,S,E,C}) where {H,S,E,C} = (H, S, E, C)

function LuxCore.initialparameters(rng::AbstractRNG, l::ProductEmbedding)
	ps = NamedTuple()
	if l.hyperbolic > 0
		u = 1.0f-3 .* randn(rng, Float32, l.hyperbolic, l.n)
		ps = merge(ps, (hyperbolic = vcat(u, sqrt.(1 .+ sum(abs2, u; dims = 1))),))
	end
	if l.spherical > 0
		u = randn(rng, Float32, l.spherical + 1, l.n)
		ps = merge(ps, (spherical = u ./ sqrt.(sum(abs2, u; dims = 1)),))
	end
	l.euclidean > 0 && (ps = merge(ps, (euclidean = 1.0f-3 .* randn(rng, Float32, l.euclidean, l.n),)))
	l.curvature && (ps = merge(ps, (scales = zeros(Float32, 2),)))
	return ps
end
LuxCore.parameterlength(l::ProductEmbedding) =
	(l.hyperbolic > 0 ? (l.hyperbolic + 1) * l.n : 0) + (l.spherical > 0 ? (l.spherical + 1) * l.n : 0) +
	l.euclidean * l.n + (l.curvature ? 2 : 0)

function parameter_manifolds(l::ProductEmbedding, ps)
	M = NamedTuple()
	l.hyperbolic > 0 && (M = merge(M, (hyperbolic = PowerManifold(Hyperbolic(l.hyperbolic), l.n),)))
	l.spherical > 0 && (M = merge(M, (spherical = PowerManifold(Sphere(l.spherical), l.n),)))
	l.euclidean > 0 && (M = merge(M, (euclidean = Euclidean(l.euclidean, l.n),)))
	l.curvature && (M = merge(M, (scales = Euclidean(2),)))
	return M
end

"""
    product_distances(layer, ps, i, j)

The distances between the points of the indices `i` and `j` of a [`ProductEmbedding`](@ref) in each of its factors,
a named tuple with `hyperbolic`, `spherical` and `euclidean` (each a row, `nothing` for a factor left out), the
hyperbolic and spherical ones multiplied by their scales.
"""
function product_distances(l::ProductEmbedding, ps, i, j)
	T = Float32
	H, S, E, _ = has_factors(l)
	dh = H ? factor_scale(l, ps, 1) .* lorentz_distance(ps.hyperbolic[:, i], ps.hyperbolic[:, j]) : nothing
	ds = S ? factor_scale(l, ps, 2) .* sphere_distance(ps.spherical[:, i], ps.spherical[:, j]) : nothing
	de = E ? sqrt.(sum(abs2, ps.euclidean[:, i] .- ps.euclidean[:, j]; dims = 1) .+ eps(T)) : nothing
	return (hyperbolic = dh, spherical = ds, euclidean = de)
end

factor_scale(l::ProductEmbedding, ps, k) = has_factors(l)[4] ? exp.(ps.scales[k:k]) : ones(Float32, 1)

add_square(total, ::Nothing) = total
add_square(total, d) = total .+ d .^ 2

function (l::ProductEmbedding)(pairs::Tuple, ps, st)
	d = product_distances(l, ps, pairs[1], pairs[2])
	return (vec(sqrt.(add_square(add_square(add_square(0.0f0, d.hyperbolic), d.spherical), d.euclidean))), st)
end

"""
    product_curvatures(layer, ps)

The curvatures the hyperbolic and spherical factors of a [`ProductEmbedding`](@ref) have learnt, `-exp(-2 s1)` and
`exp(-2 s2)` for its scales `s`, -1 and 1 when it does not learn them, for the factors it has.
"""
function product_curvatures(l::ProductEmbedding, ps)
	H, S, _, C = has_factors(l)
	h = H ? (hyperbolic = C ? -exp(-2 * ps.scales[1]) : -1.0,) : NamedTuple()
	s = S ? (spherical = C ? exp(-2 * ps.scales[2]) : 1.0,) : NamedTuple()
	return merge(h, s)
end

"""
    triangle_curvature(D, A)

The curvature of a graph at each node, estimated from its triangles as Gu, Sala, Gunel and Re (2019) do: for a node
`m`, two of its neighbours `b` and `c`, and another node `a`, `(d(a,m)^2 + d(b,c)^2 / 4 - (d(a,b)^2 + d(a,c)^2) / 2)
/ (2 d(a,m))`, averaged over the pairs of neighbours and the other nodes. It is 0 for a straight line in a flat
space, below 0 where the graph branches as a tree does, and above 0 around cycles. `D` holds the
distances between the nodes along the graph, `A` its adjacency, 0 and 1. Nodes with fewer than two neighbours are
`NaN`.
"""
function triangle_curvature(D::AbstractMatrix, A::AbstractMatrix)
	n = size(D, 1)
	estimates = fill(NaN, n)
	for m in 1:n
		neighbours = findall(!=(0), view(A, m, :))
		length(neighbours) < 2 && continue
		total, count = 0.0, 0
		for (p, b) in enumerate(neighbours), c in neighbours[p+1:end], a in 1:n
			(a == m || a == b || a == c) && continue
			dam = D[a, m]
			total += (dam^2 + D[b, c]^2 / 4 - (D[a, b]^2 + D[a, c]^2) / 2) / (2 * dam)
			count += 1
		end
		count > 0 && (estimates[m] = total / count)
	end
	return estimates
end
