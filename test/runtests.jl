using RiemannianNetworks
using RiemannianNetworks: eigmap
using Enzyme, Mooncake, Lux, Optimisers
using LinearAlgebra, Random, Test
using Manifolds
using RiemannianNetworks: Functors

rng = Xoshiro(1)
spd(n) = (A = randn(rng, n, 2n); Matrix(Symmetric(A * transpose(A) / (2n) + 0.1I)))
batch(n, B) = cat([spd(n) for _ in 1:B]...; dims = 3)
symmetric_direction(n, B) = (V = randn(rng, n, n, B); V .+ permutedims(V, (2, 1, 3)))
# The derivative of t -> f(x + t v) at 0, by central differences
central(f, x, v; h = 1e-6) = (f(x .+ h .* v) - f(x .- h .* v)) / (2h)
relative(a, b) = abs(a - b) / max(abs(b), 1e-10)

function enzyme_gradient(f, x)
	dx = zero(x)
	Enzyme.autodiff(Reverse, Const(f), Active, Duplicated(copy(x), dx))
	return dx
end
function mooncake_gradient(f, x)
	cache = Mooncake.prepare_gradient_cache(f, x)
	return Mooncake.value_and_gradient!!(cache, f, x)[2][2]
end

@testset "RiemannianNetworks" begin
	n, B = 6, 4
	X = batch(n, B)

	@testset "eigmap: $(nameof(typeof(f)))" for f in (Rectify(0.3), Logarithm(), Power(0.5), Exponential())
		W = randn(rng, n, n, B)
		loss(Y) = sum(W .* eigmap(f, Y))
		E = eigen(Symmetric(X[:, :, 1]))
		@test eigmap(f, X)[:, :, 1] ≈ E.vectors * Diagonal(RiemannianNetworks.value.(Ref(f), E.values)) * transpose(E.vectors)
		V = symmetric_direction(n, B)
		reference = central(loss, X, V)
		@test relative(dot(enzyme_gradient(loss, X), V), reference) < 1e-6
		@test relative(dot(mooncake_gradient(loss, X), V), reference) < 1e-6
	end

	@testset "BiMap and SPDFlatten" begin
		p = 3
		layer = BiMap(n => p; eltype = Float64)
		ps, st = Lux.setup(rng, layer)
		@test is_point(Stiefel(n, p), ps.weight; atol = 1e-10)
		Y, _ = layer(X, ps, st)
		@test size(Y) == (p, p, B)
		@test Y[:, :, 2] ≈ transpose(ps.weight) * X[:, :, 2] * ps.weight
		F, _ = SPDFlatten()(Y, (;), (;))
		@test size(F) == (p * (p + 1) ÷ 2, B)
		@test norm(F[:, 1]) ≈ norm(Y[:, :, 1])
		Wout = randn(rng, size(F))
		lossW(w) = sum(Wout .* first(SPDFlatten()(first(layer(X, (weight = w,), st)), (;), (;))))
		v = randn(rng, size(ps.weight))
		reference = central(lossW, ps.weight, v)
		@test relative(dot(enzyme_gradient(lossW, ps.weight), v), reference) < 1e-6
		@test relative(dot(mooncake_gradient(lossW, ps.weight), v), reference) < 1e-6
	end

	@testset "SPDNet: the gradient of a Lux chain" begin
		p = 4
		model = Chain(BiMap(n => p; eltype = Float64), ReEig(epsilon = 0.05), LogEig(), SPDFlatten(), Dense(p * (p + 1) ÷ 2 => 2))
		ps, st = Lux.setup(rng, model)
		ps = Lux.f64(ps)
		y = rand(rng, 1:2, B)
		target = Float64.(y .== transpose(1:2))
		lossfn(ps) = sum(abs2, first(model(X, ps, st)) .- transpose(target))
		dps = Enzyme.make_zero(ps)
		Enzyme.autodiff(Reverse, Const(lossfn), Active, Duplicated(ps, dps))
		dm = mooncake_gradient(lossfn, ps)
		v = Functors.fmap(x -> randn(rng, size(x)), ps)
		flat(t) = reduce(vcat, [vec(x) for x in Functors.fleaves(t) if x isa AbstractArray])
		shift(h) = Functors.fmap((x, d) -> x .+ h .* d, ps, v)
		reference = (lossfn(shift(1e-6)) - lossfn(shift(-1e-6))) / 2e-6
		@test relative(dot(flat(dps), flat(v)), reference) < 1e-6
		@test relative(dot(flat(Functors.fmap(identity, dm)), flat(v)), reference) < 1e-6
	end

	# Riemannian Adam from a random point to a minimum known in closed form, the weight on its manifold all the way
	function train!(M, x, f; eta = 0.05, steps = 600)
		x = copy(x)
		state = Optimisers.Leaf(RiemannianAdam(M; eta), Optimisers.init(RiemannianAdam(M; eta), x))
		for e in (eta, eta / 10, eta / 100)
			state = Optimisers.Leaf(RiemannianAdam(M; eta = e), state.state)
			for _ in 1:steps
				state, _ = Optimisers.update!(state, x, enzyme_gradient(f, x))
				is_point(M, x; atol = 1e-8) || error("left the manifold")
			end
		end
		return x
	end

	@testset "Riemannian Adam: Stiefel, the leading eigenvectors" begin
		A = spd(8)
		layer = BiMap(8 => 3; eltype = Float64)
		ps, st = Lux.setup(rng, layer)
		state = riemannian_setup(layer, ps; eta = 0.05)
		@test state.weight.rule isa RiemannianAdam{<:Stiefel}
		w = train!(Stiefel(8, 3), ps.weight, w -> -tr(transpose(w) * A * w))
		@test tr(transpose(w) * A * w) ≈ sum(eigvals(Symmetric(A))[end-2:end]) rtol = 1e-6
	end

	@testset "Riemannian Adam: Sphere, the leading eigenvector" begin
		A = spd(5)
		x = train!(Sphere(4), normalize(randn(rng, 5)), x -> -dot(x, A * x))
		@test dot(x, A * x) ≈ eigmax(Symmetric(A)) rtol = 1e-6
	end

	@testset "Riemannian Adam: Rotations, the nearest rotation" begin
		A = randn(rng, 3, 3)
		R = train!(Rotations(3), rand(rng, Rotations(3)), R -> sum(abs2, R .- A))
		F = svd(A)
		D = Diagonal([1, 1, sign(det(F.U * F.Vt))])
		@test R ≈ F.U * D * F.Vt atol = 1e-5
	end

	@testset "Riemannian Adam: SPD, the Riemannian mean" begin
		M = SymmetricPositiveDefinite(3)
		points = [spd(3) for _ in 1:4]
		# half the sum of squared distances, its Euclidean gradient written for the affine-invariant metric
		cost(P) = sum(distance(M, P, Q)^2 for Q in points) / 2
		x = copy(points[1])
		state = Optimisers.Leaf(RiemannianAdam(M; eta = 0.05), Optimisers.init(RiemannianAdam(M; eta = 0.05), x))
		for e in (0.05, 0.005, 0.0005), _ in 1:600
			state = Optimisers.Leaf(RiemannianAdam(M; eta = e), state.state)
			# the Euclidean gradient whose Riemannian gradient is -sum(log_P(Q))
			riemannian = -sum(log(M, x, Q) for Q in points)
			state, _ = Optimisers.update!(state, x, inv(x) * riemannian * inv(x))
		end
		@test is_point(M, x; atol = 1e-8)
		# the Riemannian mean: the logarithms of the points at it add up to zero (Manifolds.jl's mean() is, by default,
		# an approximation by geodesic interpolation)
		@test norm(M, x, sum(log(M, x, Q) for Q in points)) < 1e-9
	end

	@testset "Riemannian Adam: a PowerManifold of hyperbolic points, each to its target" begin
		M = PowerManifold(Hyperbolic(2), 5)
		target = rand(rng, M)
		start = rand(rng, M)
		minkowski(x, y) = x[1, :] .* y[1, :] .+ x[2, :] .* y[2, :] .- x[3, :] .* y[3, :]
		# the squared hyperbolic distance of each point to its target, cosh(d) = -<x, y> on the hyperboloid
		cost(x) = sum(acosh.(max.(-minkowski(x, target), 1 + 1e-12)) .^ 2)
		x = train!(M, start, cost; eta = 0.05)
		@test x ≈ target atol = 1e-4
	end

	@testset "Poincare ball maps" begin
		v = 0.3 .* randn(rng, 3, 5)
		@test logmap0(expmap0(v, 1.0), 1.0) ≈ v
		x = expmap0(randn(rng, 3, 5), 1.0)
		@test all(<(1), sqrt.(sum(abs2, x; dims = 1)))
		@test mobius_add(x, -x, 1.0) ≈ zero(x) atol = 1e-12
		@test mobius_add(zero(x), x, 1.0) ≈ x
		@test expmap(zero(v), v, 1.0) ≈ expmap0(v, 1.0)
		# the gradient of the maps by Enzyme and Mooncake
		W = randn(rng, 3, 5)
		f(u) = sum(W .* mobius_add(expmap0(u, 1.0), expmap(x, u, 1.0), 1.0))
		reference = central(f, v, W)
		@test relative(dot(enzyme_gradient(f, v), W), reference) < 1e-6
		@test relative(dot(mooncake_gradient(f, v), W), reference) < 1e-6
	end

	@testset "Hyperbolic distances against Manifolds.jl" begin
		H = Hyperbolic(2)
		x, y = rand(rng, H), rand(rng, H)
		@test only(lorentz_distance(reshape(x, :, 1), reshape(y, :, 1))) ≈ distance(H, x, y)
		px, py = to_poincare(reshape(x, :, 1)), to_poincare(reshape(y, :, 1))
		@test vec(px) ≈ convert(PoincareBallPoint, x).value
		@test only(poincare_distance(px, py, 1.0)) ≈ distance(H, x, y)
		@test only(poincare_distance(px, py, 1.0)) ≈ distance(H, PoincareBallPoint(vec(px)), PoincareBallPoint(vec(py)))
	end

	# The gradient of a Lux model's loss for its parameters, by Enzyme and by Mooncake, against central differences
	function check_model(model, input, out)
		ps, st = Lux.setup(rng, model)
		ps = Lux.f64(ps)
		lossfn(ps) = sum(out .* first(first(model(input, ps, st))))
		dps = Enzyme.make_zero(ps)
		Enzyme.autodiff(Reverse, Const(lossfn), Active, Duplicated(ps, dps))
		dm = mooncake_gradient(lossfn, ps)
		v = Functors.fmap(x -> randn(rng, size(x)), ps)
		flat(t) = reduce(vcat, [vec(x) for x in Functors.fleaves(t) if x isa AbstractArray])
		shift(h) = Functors.fmap((x, d) -> x .+ h .* d, ps, v)
		reference = (lossfn(shift(1e-6)) - lossfn(shift(-1e-6))) / 2e-6
		return relative(dot(flat(dps), flat(v)), reference), relative(dot(flat(dm), flat(v)), reference)
	end

	@testset "Hyperbolic network: the gradient" begin
		model = Chain(ToPoincare(), HypDense(4 => 3), HypActivation(tanh), HypDense(3 => 2), FromPoincare())
		x = 0.5 .* randn(rng, 4, 6)
		first_of(m) = (input, ps, st) -> (m(input, ps, st),)
		e, m = check_model(Chain(model, WrappedFunction(y -> (y,))), x, randn(rng, 2, 6))
		@test e < 1e-6
		@test m < 1e-6
	end

	@testset "Hyperbolic graph convolution: the gradient" begin
		n = 5
		A = Float64.([abs(i - j) <= 1 for i in 1:n, j in 1:n])
		A = A ./ sum(A; dims = 2)
		x = expmap0(0.5 .* randn(rng, 3, n), 1.0)
		e, m = check_model(Chain(HypGraphConv(3 => 2, A), HypGraphConv(2 => 2, A), WrappedFunction(y -> (y,))), x, randn(rng, 2, n))
		@test e < 1e-6
		@test m < 1e-6
	end

	@testset "OrthDense: the gradient and Riemannian Adam" begin
		model = Chain(OrthDense(6 => 4, tanh; eltype = Float64), Dense(4 => 2))
		x = randn(rng, 6, 8)
		e, m = check_model(Chain(model, WrappedFunction(y -> (y,))), x, randn(rng, 2, 8))
		@test e < 1e-6
		@test m < 1e-6
		ps, st = Lux.setup(rng, model)
		state = riemannian_setup(model, ps; eta = 0.01)
		@test state.layer_1.weight.rule isa RiemannianAdam{<:Stiefel}
		@test state.layer_1.bias.rule isa Optimisers.Adam
		@test state.layer_2.weight.rule isa Optimisers.Adam
		y = randn(rng, 2, 8)
		lossfn(ps) = sum(abs2, first(model(x, ps, st)) .- y)
		before = lossfn(ps)
		for _ in 1:300
			dps = Enzyme.make_zero(ps)
			Enzyme.autodiff(Reverse, Const(lossfn), Active, Duplicated(ps, dps))
			Optimisers.update!(state, ps, dps)
		end
		@test lossfn(ps) < before / 4
		@test is_point(Stiefel(6, 4), Float64.(ps.layer_1.weight); atol = 1e-5)
	end

	@testset "HyperbolicEmbedding: a tree" begin
		# a root, three children and two grandchildren under each: the loss of Nickel and Kiela (2017), each edge's
		# distance against those of the nodes it is not joined to
		edges = [(1, 2), (1, 3), (1, 4), (2, 5), (2, 6), (3, 7), (3, 8), (4, 9), (4, 10)]
		n = 10
		joined = falses(n, n)
		for (a, b) in edges
			joined[a, b] = joined[b, a] = true
		end
		layer = HyperbolicEmbedding(n, 2)
		ps, st = Lux.setup(rng, layer)
		ps = Lux.f64(ps)
		function lossfn(ps)
			total = zero(eltype(ps.weight))
			for (a, b) in edges
				d = vec(lorentz_distance(ps.weight[:, [a]], ps.weight))
				others = [k for k in 1:n if k != a && !joined[a, k]]
				total += d[b] + log(exp(-d[b]) + sum(exp.(-d[others])))
			end
			return total
		end
		state = riemannian_setup(layer, ps; eta = 0.05)
		@test state.weight.rule isa RiemannianAdam{<:PowerManifold}
		before = lossfn(ps)
		for _ in 1:500
			dps = Enzyme.make_zero(ps)
			Enzyme.autodiff(Reverse, Const(lossfn), Active, Duplicated(ps, dps))
			Optimisers.update!(state, ps, dps)
		end
		@test lossfn(ps) < before / 2
		@test is_point(PowerManifold(Hyperbolic(2), n), ps.weight; atol = 1e-8)
		# each edge shorter than the distance between the two ends' non-neighbours on average
		D = [only(lorentz_distance(ps.weight[:, [a]], ps.weight[:, [b]])) for a in 1:n, b in 1:n]
		@test maximum(D[a, b] for (a, b) in edges) < sum(D[.!joined .& .!I(n)]) / count(.!joined .& .!I(n))
	end
end
