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

	@testset "Sphere: ToSphere and sphere_distance" begin
		x = randn(rng, 4, 5)
		s, _ = ToSphere()(x, (;), (;))
		@test all(isapprox.(sum(abs2, s; dims = 1), 1; atol = 1e-14))
		y = first(ToSphere()(randn(rng, 4, 5), (;), (;)))
		# far apart, nearly the same and nearly opposite, against acos of the normalised points in BigFloat
		near = first(ToSphere()(s .+ 1e-7 .* randn(rng, 4, 5), (;), (;)))
		opposite = first(ToSphere()(-s .+ 1e-7 .* randn(rng, 4, 5), (;), (;)))
		reference(a, b) = [Float64(acos(clamp(dot(normalize(big.(a[:, j])), normalize(big.(b[:, j]))), -1, 1))) for j in axes(a, 2)]
		@test vec(sphere_distance(s, y)) ≈ reference(s, y) rtol = 1e-12
		@test vec(sphere_distance(s, near)) ≈ reference(s, near) rtol = 1e-6
		@test vec(sphere_distance(s, opposite)) ≈ reference(s, opposite) rtol = 1e-12
		@test vec(sphere_distance(s, y)) ≈ [distance(Sphere(3), s[:, j], y[:, j]) for j in 1:5] rtol = 1e-10
		W = randn(rng, 1, 5)
		loss(x) = sum(W .* sphere_distance(first(ToSphere()(x, (;), (;))), y))
		v = randn(rng, size(x))
		reference_derivative = central(loss, x, v)
		@test relative(dot(enzyme_gradient(loss, x), v), reference_derivative) < 1e-6
		@test relative(dot(mooncake_gradient(loss, x), v), reference_derivative) < 1e-6
		# where the two points meet, the gradient is finite
		@test all(isfinite, enzyme_gradient(z -> sum(sphere_distance(z, s)), s))
	end

	@testset "CosineDense: the gradient and Riemannian Adam" begin
		layer = CosineDense(5 => 3; scale = 4, eltype = Float64)
		ps, st = Lux.setup(rng, layer)
		@test is_point(PowerManifold(Sphere(4), 3), ps.weight; atol = 1e-12)
		x = randn(rng, 5, 8)
		out, _ = layer(x, ps, st)
		@test out[2, 3] ≈ 4 * dot(ps.weight[:, 2], x[:, 3]) / norm(x[:, 3])
		e, m = check_model(Chain(Dense(5 => 5, tanh), layer, WrappedFunction(y -> (y,))), x, randn(rng, 3, 8))
		@test e < 1e-6
		@test m < 1e-6
		# each weight to the direction of its class's mean, the minimum of the sum of minus the cosines
		labels = rand(rng, 1:3, 60)
		centres = randn(rng, 5, 3)
		data = centres[:, labels] .+ 0.3 .* randn(rng, 5, 60)
		target = Float64.(labels .== transpose(1:3))
		lossfn(ps) = -sum(transpose(target) .* first(layer(data, ps, st)))
		state = riemannian_setup(layer, ps; eta = 0.05)
		@test state.weight.rule isa RiemannianAdam{<:PowerManifold}
		for _ in 1:400
			dps = Enzyme.make_zero(ps)
			Enzyme.autodiff(Reverse, Const(lossfn), Active, Duplicated(ps, dps))
			Optimisers.update!(state, ps, dps)
		end
		@test is_point(PowerManifold(Sphere(4), 3), ps.weight; atol = 1e-8)
		unit = data ./ sqrt.(sum(abs2, data; dims = 1))
		best = reduce(hcat, [normalize(vec(sum(unit[:, labels .== k]; dims = 2))) for k in 1:3])
		@test ps.weight ≈ best atol = 1e-4
	end

	@testset "SphereEmbedding: each point to its target" begin
		layer = SphereEmbedding(6, 2)
		ps, st = Lux.setup(rng, layer)
		ps = Lux.f64(ps)
		targets = first(ToSphere()(randn(rng, 3, 6), (;), (;)))
		lossfn(ps) = sum(abs2, sphere_distance(first(layer(1:6, ps, st)), targets))
		state = riemannian_setup(layer, ps; eta = 0.05)
		@test state.weight.rule isa RiemannianAdam{<:PowerManifold}
		for _ in 1:600
			dps = Enzyme.make_zero(ps)
			Enzyme.autodiff(Reverse, Const(lossfn), Active, Duplicated(ps, dps))
			Optimisers.update!(state, ps, dps)
		end
		@test is_point(PowerManifold(Sphere(2), 6), ps.weight; atol = 1e-8)
		@test ps.weight ≈ targets atol = 1e-4
	end

	@testset "Rotations: exp, log and angle" begin
		cross_matrix(w) = [0 -w[3] w[2]; w[3] 0 -w[1]; -w[2] w[1] 0]
		for w in (randn(rng, 3), 1e-5 .* randn(rng, 3), 3.0 .* normalize(randn(rng, 3)))
			R = rotation_exp(w)
			@test R ≈ exp(cross_matrix(w)) rtol = 1e-12
			@test is_point(Rotations(3), R; atol = 1e-12)
			@test rotation_log(R) ≈ w rtol = 1e-8
		end
		R1, R2 = rand(rng, Rotations(3)), rand(rng, Rotations(3))
		@test rotation_angle(R1, R2) ≈ acos((tr(transpose(R1) * R2) - 1) / 2) rtol = 1e-12
		@test rotation_angle(R1, R1 * rotation_exp([0, 0, 1e-7])) ≈ 1e-7 rtol = 1e-6
		@test rotation_angle(cat(R1, R2; dims = 3), cat(R2, R2; dims = 3)) ≈ [rotation_angle(R1, R2), 0] atol = 1e-12
		w = randn(rng, 3)
		v = randn(rng, 3)
		loss(w) = rotation_angle(rotation_exp(w), R2) + sum(R1 .* rotation_exp(w))
		reference = central(loss, w, v)
		@test relative(dot(enzyme_gradient(loss, w), v), reference) < 1e-6
		@test relative(dot(mooncake_gradient(loss, w), v), reference) < 1e-6
		small(w) = sum(R1 .* rotation_exp(w))
		w0 = 1e-6 .* randn(rng, 3)
		@test relative(dot(enzyme_gradient(small, w0), v), central(small, w0, v; h = 1e-9)) < 1e-6
		@test all(isfinite, enzyme_gradient(R -> rotation_angle(R, R1), copy(R1)))
	end

	@testset "ToRotation: rotations from six numbers, the gradient" begin
		x = randn(rng, 6, 5)
		R, _ = ToRotation()(x, (;), (;))
		@test all(is_point(Rotations(3), R[:, :, j]; atol = 1e-12) for j in 1:5)
		@test R[:, 1, 2] ≈ normalize(x[1:3, 2])
		targets = cat([rand(rng, Rotations(3)) for _ in 1:5]...; dims = 3)
		loss(x) = sum(rotation_angle(first(ToRotation()(x, (;), (;))), targets))
		v = randn(rng, size(x))
		reference = central(loss, x, v)
		@test relative(dot(enzyme_gradient(loss, x), v), reference) < 1e-6
		@test relative(dot(mooncake_gradient(loss, x), v), reference) < 1e-6
	end

	@testset "RotationLayer: aligning a point cloud" begin
		layer = RotationLayer(; eltype = Float64)
		ps, st = Lux.setup(rng, layer)
		@test is_point(Rotations(3), ps.weight; atol = 1e-12)
		points = randn(rng, 3, 20)
		R0 = rand(rng, Rotations(3))
		target = R0 * points
		lossfn(ps) = sum(abs2, first(layer(points, ps, st)) .- target)
		state = riemannian_setup(layer, ps; eta = 0.05)
		@test state.weight.rule isa RiemannianAdam{<:Rotations}
		for _ in 1:600
			dps = Enzyme.make_zero(ps)
			Enzyme.autodiff(Reverse, Const(lossfn), Active, Duplicated(ps, dps))
			Optimisers.update!(state, ps, dps)
		end
		@test is_point(Rotations(3), ps.weight; atol = 1e-8)
		@test ps.weight ≈ R0 atol = 1e-5
	end

	@testset "Vector Neurons: equivariance, invariance and the gradient" begin
		equivariant = Chain(VNLinear(2 => 4; eltype = Float64), VNReLU(4; eltype = Float64), VNLinear(4 => 4; eltype = Float64),
			VNReLU(4; negative_slope = 0.2, shared = true, eltype = Float64))
		invariant = Chain(equivariant, VNInvariant(4; eltype = Float64))
		# two vectors at each point: its position from the centroid and its offset to the next point
		cloud = randn(rng, 3, 10)
		centred = cloud .- sum(cloud; dims = 2) ./ 10
		points = permutedims(cat(centred, circshift(cloud, (0, -1)) .- cloud; dims = 3), (3, 1, 2))
		R = rand(rng, Rotations(3))
		turn(x) = reshape(reshape(permutedims(x, (2, 1, 3)), 3, :) |> y -> R * y, 3, size(x, 1), size(x, 3)) |> y -> permutedims(y, (2, 1, 3))
		ps, st = Lux.setup(rng, invariant)
		ps = Lux.f64(ps)
		e, _ = equivariant(points, ps.layer_1, st.layer_1)
		@test first(equivariant(turn(points), ps.layer_1, st.layer_1)) ≈ turn(e) rtol = 1e-12
		f, _ = invariant(points, ps, st)
		@test size(f) == (4, 3, 10)
		@test first(invariant(turn(points), ps, st)) ≈ f rtol = 1e-10
		# a batch of clouds in a fourth dimension gives the clouds' outputs
		two = cat(points, turn(points); dims = 4)
		@test first(invariant(two, ps, st))[:, :, :, 2] ≈ f rtol = 1e-10
		e, m = check_model(Chain(invariant, WrappedFunction(y -> (y,))), points, randn(rng, 4, 3, 10))
		@test e < 1e-6
		@test m < 1e-6
	end
end
