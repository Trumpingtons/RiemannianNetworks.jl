"""
    RiemannianNetworks

Layers of neural networks whose data or weights lie on Riemannian manifolds, for Lux.jl, differentiated by Enzyme.jl
(and by Mooncake.jl, through its extension), and Riemannian Adam, which keeps each weight on its manifold of
Manifolds.jl.

- Symmetric positive definite (SPD) matrices: [`BiMap`](@ref), [`ReEig`](@ref), [`LogEig`](@ref), [`PowEig`](@ref),
  [`SPDFlatten`](@ref), with [`eigmap`](@ref), a function of the eigenvalues, and its gradient rule.
- Orthonormal weights: [`OrthDense`](@ref), on the Stiefel manifold.
- Hyperbolic networks: [`HypDense`](@ref), [`HypActivation`](@ref), [`ToPoincare`](@ref), [`FromPoincare`](@ref),
  [`HypGraphConv`](@ref), [`poincare_distance`](@ref), and embeddings on the hyperboloid, [`HyperbolicEmbedding`](@ref),
  [`lorentz_distance`](@ref), [`to_poincare`](@ref).
- The Poincare ball: [`mobius_add`](@ref), [`expmap`](@ref), [`expmap0`](@ref), [`logmap0`](@ref),
  [`conformal_factor`](@ref), [`project_to_ball`](@ref).
- Spheres: [`ToSphere`](@ref), [`sphere_distance`](@ref), [`CosineDense`](@ref), whose weights are unit vectors, and
  [`SphereEmbedding`](@ref).
- Rotations, SO(3): [`rotation_exp`](@ref), [`rotation_log`](@ref), [`rotation_angle`](@ref), [`ToRotation`](@ref),
  [`RotationLayer`](@ref), and Vector Neurons, which turn with their input: [`VNLinear`](@ref), [`VNReLU`](@ref),
  [`VNInvariant`](@ref).
- Rigid motions, SE(3): [`pose_exp`](@ref), [`pose_log`](@ref), [`pose_inverse`](@ref), [`ToPose`](@ref),
  [`RigidMotionLayer`](@ref), [`pose_matrix`](@ref), and the E(n)-equivariant graph convolution [`EGNNConv`](@ref).
- Products of manifolds: [`ProductEmbedding`](@ref), in a product of a hyperbolic space, a sphere and a flat space,
  each learning its curvature, [`product_distances`](@ref), [`product_curvatures`](@ref), and
  [`triangle_curvature`](@ref), the curvature of a graph from its triangles.
- Flows on manifolds, by Riemannian flow matching on the sphere, the rotations and the torus:
  [`uniform_points`](@ref), [`flow_path`](@ref), [`flow_features`](@ref), [`tangent_projection`](@ref),
  [`flow_step`](@ref), [`flow_sample`](@ref).
- Training: [`RiemannianAdam`](@ref), [`riemannian_setup`](@ref), [`parameter_manifolds`](@ref), for weights on any
  manifold of Manifolds.jl (Stiefel, Grassmann, SymmetricPositiveDefinite, Sphere, Rotations, Hyperbolic, and their
  powers and products).
"""
module RiemannianNetworks

using LinearAlgebra
using Random
using ChainRulesCore
using EnzymeCore
using EnzymeCore: EnzymeRules
using Functors
using LuxCore
using Optimisers
using ManifoldDiff
using Manifolds: Stiefel, Euclidean, SymmetricPositiveDefinite, Hyperbolic, Sphere, Rotations, Torus, PowerManifold,
	manifold_dimension
using ManifoldsBase: AbstractManifold, AbstractPowerManifold, get_iterator, retract, vector_transport_to, project,
	default_retraction_method, default_vector_transport_method

include("hyperbolic.jl")
include("spectral.jl")
include("spd_layers.jl")
include("stiefel_layers.jl")
include("hyperbolic_layers.jl")
include("sphere_layers.jl")
include("rotation_layers.jl")
include("rigid_motions.jl")
include("egnn.jl")
include("products.jl")
include("flows.jl")
include("optimisers.jl")

export mobius_add, expmap, expmap0, logmap0, conformal_factor, project_to_ball
export SpectralFunction, Rectify, Logarithm, Power, Exponential, eigmap
export BiMap, ReEig, LogEig, PowEig, SPDFlatten
export OrthDense
export mobius_matvec, HypDense, HypActivation, ToPoincare, FromPoincare, HypGraphConv, poincare_distance
export HyperbolicEmbedding, lorentz_distance, to_poincare
export ToSphere, sphere_distance, CosineDense, SphereEmbedding
export rotation_exp, rotation_log, rotation_angle, ToRotation, RotationLayer, VNLinear, VNReLU, VNInvariant
export pose_exp, pose_log, pose_inverse, ToPose, RigidMotionLayer, pose_matrix, EGNNConv
export ProductEmbedding, product_distances, product_curvatures, triangle_curvature
export uniform_points, flow_features, tangent_projection, flow_path, flow_step, flow_sample
export RiemannianAdam, riemannian_setup, parameter_manifolds

end
