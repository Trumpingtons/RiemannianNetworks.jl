module RiemannianNetworksMooncakeExt

using RiemannianNetworks
using RiemannianNetworks: eigmap, Rectify, Logarithm, Power, Exponential
using Mooncake

# The rule of eigmap given to Mooncake from its ChainRules rule, as Mooncake cannot differentiate LAPACK's
# eigendecomposition
for T in (Float32, Float64), F in (Rectify{T}, Logarithm, Power{T}, Exponential)
	@eval Mooncake.@from_rrule Mooncake.DefaultCtx Tuple{typeof(eigmap), $F, Array{$T,3}}
end

end
