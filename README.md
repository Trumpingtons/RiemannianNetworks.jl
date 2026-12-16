# RiemannianNetworks.jl

Layers of neural networks whose data or weights lie on Riemannian manifolds, for [Lux.jl](https://github.com/LuxDL/Lux.jl), differentiated by [Enzyme.jl](https://github.com/EnzymeAD/Enzyme.jl) or [Mooncake.jl](https://github.com/chalk-lab/Mooncake.jl), and trained by Riemannian Adam on the manifolds of [Manifolds.jl](https://github.com/JuliaManifolds/Manifolds.jl).

- **SPD matrices** (covariance matrices): `BiMap`, `ReEig`, `LogEig`, `PowEig`, `SPDFlatten`, as in SPDNet.
- **Orthonormal weights**: `OrthDense`, on the Stiefel manifold.
- **Hyperbolic networks**: `HypDense`, `HypActivation`, `HypGraphConv` in the Poincaré ball, and `HyperbolicEmbedding` on the hyperboloid.
- **Spheres**: `ToSphere`, `sphere_distance`, `CosineDense`, whose weights are unit vectors, and `SphereEmbedding`.
- **Rotations, SO(3)**: `ToRotation` (a rotation from six numbers), `RotationLayer`, `rotation_angle`, and Vector Neurons, `VNLinear`, `VNReLU` and `VNInvariant`, which turn with a point cloud.
- **Rigid motions, SE(3)**: `pose_exp`, `pose_log`, `ToPose`, `RigidMotionLayer`, and `EGNNConv`, an E(n)-equivariant graph convolution.
- **Products of manifolds**: `ProductEmbedding`, each factor learning its curvature, and `triangle_curvature` of a graph.
- **Flows on manifolds**: Riemannian flow matching on the sphere, the rotations and the torus, `flow_path` and `flow_sample`.
- **Training**: `RiemannianAdam`, a rule of Optimisers.jl for any manifold of Manifolds.jl, and `riemannian_setup`.

```julia
using RiemannianNetworks, Lux, Enzyme, Optimisers, Random

model = Chain(BiMap(16 => 8), ReEig(), LogEig(), SPDFlatten(), Dense(36 => 2))
ps, st = Lux.setup(Xoshiro(1), model)
state = riemannian_setup(model, ps; eta = 1e-2)   # Riemannian Adam for BiMap's weight, Adam for the others
```

Every gradient is checked against central differences, with Enzyme and with Mooncake; the vignette in `vignette/` describes the layers, the checks and their results.

## Installation

```julia
using Pkg
Pkg.Registry.add(url = "https://github.com/Trumpingtons/PollisRegistry")
Pkg.add("RiemannianNetworks")
```

MIT licence.
