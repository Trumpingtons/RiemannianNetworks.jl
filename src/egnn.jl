# E(n)-equivariant graph convolution (Garcia Satorras, Hoogeboom and Welling, 2021): node features `h`, which do not
# change when the coordinates `x` are rotated, reflected or translated, and coordinates, which move with them.

sigmoid_linear(x) = x / (1 + exp(-x))

dense_parameters(rng, T, out, in; gain = 1) = (weight = T(gain) .* randn(rng, T, out, in) ./ T(sqrt(in)), bias = zeros(T, out))

"""
    EGNNConv(in => out; hidden = 64, edge_features = 0, velocity = false, adjacency = nothing, eltype = Float32)

The E(n)-equivariant graph convolution of Garcia Satorras, Hoogeboom and Welling (2021). Its input is a named tuple with
`h`, the `in` features of each node, `in x n x graphs`, and `x`, its coordinates, `D x n x graphs`; optionally `v`,
velocities like `x`, and `e`, `edge_features` numbers for each pair of nodes, `edge_features x n x n x graphs`. For each
pair of nodes joined by an edge (every pair, unless `adjacency`, an `n x n` matrix of 0 and 1, says otherwise), a
message `m_ij = phi_e(h_i, h_j, |x_i - x_j|^2, e_ij)`; each node's coordinates move by the mean of `(x_i - x_j)
phi_x(m_ij)` over the others, plus `phi_v(h_i) v_i` with `velocity`, `v` the velocities of the input, which every layer
passes on unchanged, as in the article; and its features become `phi_h(h_i, sum_j m_ij)`, plus `h_i` when `in == out`.
Each `phi` is a network of two dense layers with the activation `x / (1 + exp(-x))`, of `hidden` units. The output has
`h` and `x`, and passes `v` and `e` on, so that the layers chain. Rotating, reflecting or translating `x` (and rotating
`v`) moves the output's `x` the same way and leaves its `h` as it was: the layer is equivariant under E(n). Its weights
are Euclidean.
"""
struct EGNNConv{V,E,A} <: LuxCore.AbstractLuxLayer
	in::Int
	out::Int
	hidden::Int
	edge_features::Int
	velocity::Bool
	adjacency::A
	eltype::Type{<:AbstractFloat}
end
EGNNConv(dims::Pair{<:Integer,<:Integer}; hidden::Integer = 64, edge_features::Integer = 0, velocity::Bool = false,
	adjacency = nothing, eltype::Type{<:AbstractFloat} = Float32) =
	EGNNConv{velocity,edge_features > 0,typeof(adjacency)}(dims.first, dims.second, hidden, edge_features, velocity, adjacency, eltype)

# Whether the layer has velocities and edge features, known from its type, so that its output type is too
has_velocity(::EGNNConv{V}) where {V} = V
has_edge_features(::EGNNConv{V,E}) where {V,E} = E

function LuxCore.initialparameters(rng::AbstractRNG, l::EGNNConv)
	T, H = l.eltype, l.hidden
	edge = (first = dense_parameters(rng, T, H, 2 * l.in + 1 + l.edge_features), second = dense_parameters(rng, T, H, H))
	coord = (first = dense_parameters(rng, T, H, H), second = dense_parameters(rng, T, 1, H; gain = 1.0e-3))
	node = (first = dense_parameters(rng, T, H, l.in + H), second = dense_parameters(rng, T, l.out, H))
	ps = (edge = edge, coord = coord, node = node)
	return has_velocity(l) ? merge(ps, (vel = (first = dense_parameters(rng, T, H, l.in), second = dense_parameters(rng, T, 1, H)),)) : ps
end

two_layers(p, z) = p.second.weight * sigmoid_linear.(p.first.weight * z .+ p.first.bias) .+ p.second.bias

edge_mask(::Nothing, n, T) = reshape(T.(1 .- Matrix{Bool}(I, n, n)), 1, n, n, 1)
edge_mask(A::AbstractMatrix, n, T) = reshape(T.(A .!= 0) .* T.(1 .- Matrix{Bool}(I, n, n)), 1, n, n, 1)

function (l::EGNNConv)(input::NamedTuple, ps, st)
	# copies, so that reshaping the input does not alias data that Enzyme holds constant
	h, x = copy(input.h), copy(input.x)
	F, n, B = size(h)
	D = size(x, 1)
	T = eltype(x)
	mask = edge_mask(l.adjacency, n, T)
	diff = reshape(x, D, n, 1, B) .- reshape(x, D, 1, n, B)
	d2 = sum(abs2, diff; dims = 1)
	hi = repeat(reshape(h, F, n, 1, B), 1, 1, n, 1)
	hj = repeat(reshape(h, F, 1, n, B), 1, n, 1, 1)
	z = has_edge_features(l) ? vcat(hi, hj, d2, copy(input.e)) : vcat(hi, hj, d2)
	m = sigmoid_linear.(two_layers(ps.edge, reshape(z, size(z, 1), :)))
	weights = reshape(two_layers(ps.coord, m), 1, n, n, B) .* mask
	shift = reshape(sum(diff .* weights; dims = 3), D, n, B) ./ T(max(n - 1, 1))
	messages = reshape(sum(reshape(m, l.hidden, n, n, B) .* mask; dims = 3), l.hidden, n * B)
	update = reshape(two_layers(ps.node, vcat(reshape(h, F, :), messages)), l.out, n, B)
	h_new = l.in == l.out ? h .+ update : update
	if has_velocity(l)
		scale = reshape(two_layers(ps.vel, reshape(h, F, :)), 1, n, B)
		velocities = copy(input.v)
		output = (h = h_new, x = x .+ scale .* velocities .+ shift, v = velocities)
	else
		output = (h = h_new, x = x .+ shift)
	end
	return (has_edge_features(l) ? merge(output, (e = copy(input.e),)) : output), st
end
