export wignersurmise, unfoldedeigvals, unfoldedSpacings, numberVariance, spectralRigidity, gapRatios, meanGapRatio, fitGapRatioBeta, fitGapRatioBetaCI, fitGapRatioBetaDist, inverseParticipationRatio, participationEntropy, renyiParticipationEntropy, porterThomasTest, pooledPorterThomasTest

"""
```julia
wignersurmise(s ; beta)  
```
- `beta` : default `1`, 

    `1` for the spacing density corresponds to GOE(2) 

    ``p_1(s)=\\frac{\\pi s}{2} e^{-\\pi s^{2} / 4}``

    `2` for the spacing density corresponds to GUE(2) 

    ``p_2(s)=\\frac{32 s^{2}}{\\pi^{2}} e^{-4 s^{2} / \\pi}``

-  For more info see [Wigner surmise on Wikipedia](https://en.wikipedia.org/wiki/Wigner_surmise)


# Examples 
Evaluate Wigner surmise for GOE at `2`
```julia
wignersurmise(2)

0.1357605281502967
```

Evaluate Wigner surmise for GUE at `2`
```julia
wignersurmise(2,beta=2)

0.07962814352725955
```
"""
function wignersurmise(s::Real; beta=1::Int)
    if beta == 1
        return (pi / 2) * s * exp(-pi * s^2 / 4)
    elseif beta == 2
        return 32 * (s / pi)^2 * exp(-4 * s^2 / pi)
    end
end

"""
```julia
unfoldedeigvals(E; deg, goe)
```
- `E` : The array of eigenvalues
- `deg` : default `10`
- `goe` : default `false`
"""
function unfoldedeigvals(E::Array; deg=10::Int, goe=false::Bool)
    sort!(E)
    if goe
        return length(E) * cdf(Semicircle(2), E)
    end

    return polyfit(E, (x -> sum(E .< x)).(E), deg).(E)

end


"""
```julia
unfoldedSpacings(E; deg, goe)
```
- `E` : The array of eigenvalues
- `deg` : default `10`
- `goe` : default `false`
```
"""
function unfoldedSpacings(E::Array; deg=10::Int, goe=false::Bool)
    return diff(unfoldedeigvals(E, deg=deg, goe=goe))
end


"""
    numberVariance(E, l::Float64)

Number variance of the spectrum `E` at unfolded interval length `l`.
`E` is first unfolded (see [`unfoldedeigvals`](@ref)); for each unfolded
eigenvalue ``e`` let ``n_e(l)`` be the number of *other* unfolded
eigenvalues within distance ``l/2`` of ``e``. The return value is the
spectral average of ``(n_e(l) - l)^2`` — the empirical analogue of
``\\Sigma^2(l) = \\langle (n(l) - \\langle n(l)\\rangle)^2 \\rangle``,
which grows only logarithmically in ``l`` for rigid (random-matrix)
spectra and linearly for uncorrelated (Poisson) spectra. `E` is not
mutated.

The spectrum is rescaled affinely onto ``[-1, 1]`` before the
polynomial unfolding fit, as in [`spectralRigidity`](@ref): the fit
is affine-equivariant in exact arithmetic, but at large spectral
scale the raw Vandermonde system is too ill-conditioned for the fit
to track the counting function — before this rescaling, a Poisson
spectrum of 6000 levels returned ``\\Sigma^2`` in the hundreds of
thousands instead of ``\\approx l``. Calibration (seeded, this
implementation): Poisson spectra of 6000 levels reproduced
``\\Sigma^2(l) = l`` with ratios 0.97, 0.93, 0.90 and 0.84 at
``l = 5, 10, 20, 30`` (the ``l = 30`` ratio reads 0.79 on
Julia 1.10); at ``n = 300`` the ratios fall to 0.61–0.74,
because the degree-10 unfolding absorbs fluctuations on scales
``\\gtrsim n / 10`` — read ``\\Sigma^2`` comparatively at moderate
``n``, as with any polynomial unfolding.

# Examples
```julia
numberVariance(sort(randn(50)), 2.0)
```
"""
function numberVariance(E::Array, l::Float64)
    (isfinite(l) && l > 0) ||
        throw(ArgumentError("numberVariance needs a positive finite interval length, got $l"))
    return _number_variance_unfolded(_rescaled_unfolded(E), l)
end

# Copy `E`, validate it, and return its unfolded levels with the
# polynomial fit taken on the spectrum rescaled affinely onto
# [-1, 1] — the conditioning fix shared by numberVariance and
# spectralRigidity (see their docstrings).
function _rescaled_unfolded(E)
    raw = sort!(collect(Float64, E))
    length(raw) >= 2 ||
        throw(ArgumentError("a spectrum needs at least 2 eigenvalues, got $(length(raw))"))
    all(isfinite, raw) || throw(ArgumentError("a spectrum needs finite eigenvalues"))
    lo, hi = raw[1], raw[end]
    hi > lo || throw(ArgumentError("a spectrum needs a non-degenerate span"))
    return sort!(unfoldedeigvals(2 .* (raw .- (lo + hi) / 2) ./ (hi - lo)))
end

# Number variance at `l` of an already-unfolded spectrum.
function _number_variance_unfolded(E::Array, l::Float64)
    n = length(E)
    stat = 0
    for (i, e) in enumerate(E)
        n_e_l = 0
        temp1, temp2 = i - 1, i + 1
        while temp1 >= 1 && E[temp1] >= e - l / 2
            temp1 -= 1
            n_e_l += 1
        end
        while temp2 <= n && E[temp2] <= e + l / 2
            temp2 += 1
            n_e_l += 1
        end
        stat += (n_e_l - l)^2
    end

    return stat / n
end

"""
    numberVariance(E, ls::AbstractVector{<:Real})

Number-variance curve of the spectrum `E` over the interval lengths
`ls`: the spectrum is unfolded once (see [`unfoldedeigvals`](@ref))
and [`numberVariance`](@ref) is evaluated at every `l in ls` on that
shared unfolding, so `curve.sigma2[i] == numberVariance(E, ls[i])`
exactly. Returns a NamedTuple `(L, sigma2, poisson)`, where
`poisson = L` is the uncorrelated-levels reference
``\\Sigma^2(l) = l`` against which the curve is read (rigid spectra
grow only logarithmically). The shared unfolding is the
single-length method's rescaled one (see [`numberVariance`](@ref)).

# Examples
```julia
numberVariance(sort(randn(50)), [1.0, 2.0, 4.0])
```
"""
function numberVariance(E::Array, ls::AbstractVector{<:Real})
    L = collect(Float64, ls)
    isempty(L) && throw(ArgumentError("numberVariance needs at least one interval length"))
    all(isfinite, L) || throw(ArgumentError("numberVariance needs finite interval lengths"))
    all(>(0), L) || throw(ArgumentError("numberVariance needs positive interval lengths"))
    Eu = _rescaled_unfolded(E)
    return (L = L, sigma2 = [_number_variance_unfolded(Eu, l) for l in L], poisson = copy(L))
end

"""
    spectralRigidity(E, l::Float64)

Dyson–Mehta ``\\Delta_3`` spectral rigidity of the spectrum `E` at
unfolded interval length `l`. `E` is first unfolded (see
[`unfoldedeigvals`](@ref)); on each window ``(e, e + l]`` starting at an
unfolded eigenvalue ``e``, let ``N(t)`` be the staircase counting
function of the unfolded levels in the window. The return value is the
spectral average of

```math
\\Delta_3(l) = \\min_{A, B} \\frac{1}{l} \\int_0^l
\\bigl(N(t) - A t - B\\bigr)^2 \\, dt,
```

the mean-square deviation of the staircase from its best-fit straight
line — computed here in closed form from the window's level sums, so
each window costs one pass over its levels. Windows that would run
past the last unfolded level are dropped. `E` is not mutated.

``\\Delta_3`` is the integrated companion of [`numberVariance`](@ref):
the least-squares line absorbs the local density trend, so the
statistic probes long-range rigidity directly. Reference behaviour:

- uncorrelated (Poisson) levels: ``\\Delta_3(l) = l / 15``, growing
  linearly;
- a perfect lattice: ``\\Delta_3(l) = 1/12``, independent of ``l``;
- Gaussian ``\\beta``-ensembles: ``\\Delta_3(l) \\approx
  \\frac{1}{\\beta \\pi^2} \\log l + c_\\beta``, growing only
  logarithmically — the quantitative form of spectral rigidity.

Calibration (seeded, this implementation): Poisson spectra of 6000
levels reproduced ``l / 15`` with ratios 0.993–1.013 over
``l \\in [5, 40]``; `BetaHermite` spectra (``n = 900``, 8 spectra per
``\\beta``) gave log-slopes over ``l \\in [10, 40]`` of 0.0990, 0.0492
and 0.0267 against ``1 / (\\beta \\pi^2) = `` 0.1013, 0.0507 and
0.0253 at ``\\beta = 1, 2, 4``, with ``\\Delta_3(20) = `` 0.299, 0.211
and 0.153 — a few percent under the asymptotic slopes, the expected
finite-``l`` and unfolding-smoothing deficit.

The spectrum is rescaled affinely onto ``[-1, 1]`` before the
polynomial unfolding fit: the fit is affine-equivariant in exact
arithmetic, but at the ``\\sqrt{n}`` scale of this package's Wigner
spectra the raw Vandermonde system is too ill-conditioned for the fit
to track the counting function. The rescaling changes nothing in exact
arithmetic and makes the unfolding usable at any spectral scale.

Reference: Dyson & Mehta, "Statistical theory of the energy levels of
complex systems. IV", J. Math. Phys. 4, 701 (1963).

# Examples
```julia
spectralRigidity(float.(collect(1:400)), 10.0)   # lattice: ≈ 1/12
```
"""
function spectralRigidity(E::AbstractVector{<:Real}, l::Float64)
    l > 0 || throw(ArgumentError("spectralRigidity needs a positive interval length, got $l"))
    x = _rigidity_unfolded(E)
    l <= x[end] - x[1] ||
        throw(ArgumentError("interval length $l exceeds the unfolded spectral span"))
    return _delta3_unfolded(x, l)
end

# Validate `E` and return its unfolded levels on the rescaled spectrum
# (see the spectralRigidity docstring for why the rescaling is needed).
function _rigidity_unfolded(E::AbstractVector{<:Real})
    n = length(E)
    n >= 10 || throw(ArgumentError("spectralRigidity needs at least 10 eigenvalues, got $n"))
    all(isfinite, E) || throw(ArgumentError("spectralRigidity needs finite eigenvalues"))
    raw = sort!(collect(Float64, E))
    raw[end] > raw[1] ||
        throw(ArgumentError("spectralRigidity needs a non-degenerate spectrum"))
    return _rescaled_unfolded(E)
end

# Dyson-Mehta Delta_3 at `l` of an already-unfolded spectrum `x`.
function _delta3_unfolded(x::AbstractVector{Float64}, l::Float64)
    n = length(x)
    det = l^4 / 12
    total = 0.0
    count = 0
    for i in 1:n
        a = x[i]
        a + l > x[end] && break
        j = searchsortedlast(x, a + l)
        m = j - i
        S1 = 0.0
        S2 = 0.0
        T = 0.0
        for k in 1:m
            y = x[i + k] - a
            S1 += y
            S2 += y * y
            T += (2k - 1) * y
        end
        I0 = m * l - S1
        I1 = (m * l * l - S2) / 2
        I2 = m * m * l - T
        A = (I1 * l - (l^2 / 2) * I0) / det
        B = ((l^3 / 3) * I0 - (l^2 / 2) * I1) / det
        total += max(I2 - A * I1 - B * I0, 0.0) / l
        count += 1
    end
    return total / count
end

"""
    spectralRigidity(E, ls::AbstractVector{<:Real})

Rigidity curve of the spectrum `E` over the interval lengths `ls`:
the spectrum is unfolded once (the rescaled unfolding of the
single-length method) and ``\\Delta_3`` is evaluated at every
`l in ls` on that shared unfolding, so
`curve.delta3[i] == spectralRigidity(E, ls[i])` exactly. Returns a
NamedTuple `(L, delta3, poisson)`, where `poisson = L ./ 15` is the
uncorrelated-levels reference ``\\Delta_3(l) = l / 15`` against which
the curve is read; Gaussian ``\\beta``-ensemble curves grow only
logarithmically, with slope ``1 / (\\beta \\pi^2)`` in ``\\log l``
(see the single-length docstring for the seeded calibration of that
slope). This is the form in which ``\\Delta_3`` is used as a
diagnostic: its content is the `l`-dependence — linear for Poisson
levels, logarithmic for rigid spectra — which no single-length call
can show.

Calibration (seeded, this implementation): the Poisson spectrum of
the single-length calibration (6000 levels) gives curve ratios to
`L ./ 15` of 0.998, 0.984, 0.992 and 0.996 at `L = 5, 10, 20, 30`;
a perfect lattice gives `(1/12)(1 - 1/L^2)` at every `L`; a seeded
`BetaHermite(1, 900)` spectrum gives the log-slope
`(Δ₃(40) - Δ₃(10)) / log 4 = 0.107` against `1 / π² = 0.101`.

# Examples
```julia
spectralRigidity(float.(collect(1:400)), [5.0, 10.0, 20.0])   # lattice: delta3 ≈ 1/12 at every L
```
"""
function spectralRigidity(E::AbstractVector{<:Real}, ls::AbstractVector{<:Real})
    L = collect(Float64, ls)
    isempty(L) && throw(ArgumentError("spectralRigidity needs at least one interval length"))
    all(isfinite, L) || throw(ArgumentError("spectralRigidity needs finite interval lengths"))
    all(>(0), L) ||
        throw(ArgumentError("spectralRigidity needs positive interval lengths, got $L"))
    x = _rigidity_unfolded(E)
    span = x[end] - x[1]
    all(<=(span), L) ||
        throw(ArgumentError("interval length exceeds the unfolded spectral span $span"))
    return (L = L, delta3 = [_delta3_unfolded(x, l) for l in L], poisson = L ./ 15)
end

"""
    gapRatios(E)

Adjacent gap ratios of the spectrum `E`: with the spacings
``s_n = E_{n+1} - E_n`` of the sorted eigenvalues,

```math
r_n = \\frac{\\min(s_n, s_{n+1})}{\\max(s_n, s_{n+1})} \\in [0, 1].
```

Unlike the spacing distribution or [`numberVariance`](@ref), the ratio
needs no unfolding: the local level density cancels between consecutive
spacings, so `gapRatios` applies directly to a raw spectrum. A ratio of
exactly `0` is returned where both spacings of a pair vanish (a triple
degeneracy). `E` is not mutated. See [`meanGapRatio`](@ref) for the
standard summary statistic and its exact reference values.

Reference: Atas, Bogomolny, Giraud & Roux, "Distribution of the ratio
of consecutive level spacings in random matrix ensembles", Phys. Rev.
Lett. 110, 084101 (2013).

# Examples
```julia
gapRatios([0.0, 1.0, 3.0, 4.0])   # spacings 1, 2, 1 -> [0.5, 0.5]
```
"""
function gapRatios(E::AbstractVector{<:Real})
    n = length(E)
    n >= 3 || throw(ArgumentError("gapRatios needs at least 3 eigenvalues, got $n"))
    all(isfinite, E) || throw(ArgumentError("gapRatios needs finite eigenvalues"))
    s = diff(sort!(collect(E)))
    return [iszero(max(s[i], s[i + 1])) ? 0.0 : min(s[i], s[i + 1]) / max(s[i], s[i + 1])
            for i in 1:(length(s) - 1)]
end

"""
    meanGapRatio(E)

Mean adjacent gap ratio ``\\langle r \\rangle`` of the spectrum `E`
(see [`gapRatios`](@ref)). Because the ratio needs no unfolding, this
single number is the standard first diagnostic for the local statistics
of a spectrum. Exact / large-``n`` reference values (Atas et al. 2013):

- uncorrelated (Poisson) levels: ``2 \\log 2 - 1 \\approx 0.3863``,
- GOE (``\\beta = 1``): ``\\approx 0.5307``,
- GUE (``\\beta = 2``): ``\\approx 0.5996``,
- GSE (``\\beta = 4``): ``\\approx 0.6744``.

Finite spectra sit slightly above these bulk values; compare bulk
(interior) eigenvalues for a sharp test.

# Examples
```julia
meanGapRatio([0.0, 1.0, 3.0, 4.0])   # 0.5
```
"""
meanGapRatio(E::AbstractVector{<:Real}) = sum(gapRatios(E)) / (length(E) - 2)

# Mean of the Atas et al. (2013) Wigner-like surmise for the ratio
# distribution, P_beta(r) ∝ (r + r^2)^beta / (1 + r + r^2)^(1 + 3 beta / 2)
# on [0, 1], by Simpson quadrature on a fixed grid. Monotone increasing
# in beta, from ≈ 0.4086 at beta = 0 toward 1 as beta → ∞.
function _gap_ratio_surmise_mean(beta::Float64)
    n = 2000
    num = 0.0
    den = 0.0
    for i in 0:n
        r = i / n
        w = (i == 0 || i == n) ? 1.0 : (isodd(i) ? 4.0 : 2.0)
        f = (r + r^2)^beta / (1 + r + r^2)^(1 + 1.5 * beta)
        den += w * f
        num += w * r * f
    end
    return num / den
end

"""
    fitGapRatioBeta(E)

Effective Dyson index ``\\beta`` of the spectrum `E`, estimated by
inverting the mean adjacent gap ratio: returns the ``\\beta`` whose
Atas et al. (2013) Wigner-like surmise mean ``\\langle r \\rangle(\\beta)``
equals [`meanGapRatio`](@ref)`(E)`. The surmise mean is monotone in
``\\beta``, so the inversion is a bisection on ``[0, 64]``.

The estimate is an *effective* index, useful for intermediate-statistics
spectra (crossover ensembles, critical statistics): it is calibrated on
the 3-level surmise, not the exact large-``n`` ratio distribution, so
it carries a small systematic bias (seeded `BetaHermite` calibration:
true ``\\beta = 0.5, 1, 1.5, 2, 3, 4`` recovered as ``\\approx 0.39,
0.93, 1.55, 1.94, 2.77, 4.01`` from pooled bulk spectra). A mean ratio
at or below the surmise's ``\\beta = 0`` value ``\\approx 0.4086`` —
which includes the exact Poisson mean ``2 \\log 2 - 1 \\approx 0.3863``
— returns `0.0`; a mean ratio the surmise reaches only as
``\\beta \\to \\infty`` returns the bracket cap `64.0`.

Reference: Atas, Bogomolny, Giraud & Roux, Phys. Rev. Lett. 110,
084101 (2013).

# Examples
```julia
fitGapRatioBeta([0.0, 1.0, 3.0, 4.0])   # <r> = 0.5 -> beta ≈ 0.63
```
"""
function fitGapRatioBeta(E::AbstractVector{<:Real})
    return _beta_from_mean_ratio(meanGapRatio(E))
end

# Bisection inversion of the Atas surmise mean (see fitGapRatioBeta).
function _beta_from_mean_ratio(mr::Float64)
    mr <= _gap_ratio_surmise_mean(0.0) && return 0.0
    lo, hi = 0.0, 64.0
    _gap_ratio_surmise_mean(hi) <= mr && return hi
    for _ in 1:50
        mid = (lo + hi) / 2
        _gap_ratio_surmise_mean(mid) < mr ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

# Normalization Z(beta) of the Atas et al. (2013) surmise density
# P_beta(r) = (r + r^2)^beta / (Z(beta) (1 + r + r^2)^(1 + 3 beta / 2))
# on [0, 1], by Simpson quadrature on the same fixed grid as
# _gap_ratio_surmise_mean (whose num/den ratio makes the factor moot).
function _gap_ratio_surmise_norm(beta::Float64)
    n = 2000
    den = 0.0
    for i in 0:n
        r = i / n
        w = (i == 0 || i == n) ? 1.0 : (isodd(i) ? 4.0 : 2.0)
        den += w * (r + r^2)^beta / (1 + r + r^2)^(1 + 1.5 * beta)
    end
    return den / (3n)
end

"""
    fitGapRatioBetaDist(E)

Effective Dyson index ``\\beta`` of the spectrum `E`, estimated by
maximum likelihood against the full Atas et al. (2013) Wigner-like
surmise for the gap-ratio distribution,

```math
P_\\beta(r) = \\frac{1}{Z(\\beta)}
\\frac{(r + r^2)^\\beta}{(1 + r + r^2)^{1 + 3\\beta/2}},
\\qquad r \\in [0, 1],
```

maximizing ``\\sum_n \\log P_\\beta(r_n)`` over the observed adjacent
gap ratios ``r_n`` (see [`gapRatios`](@ref)) by golden-section search
on ``[0, 64]`` — the same bracket as [`fitGapRatioBeta`](@ref). Where
`fitGapRatioBeta` uses only the sample mean of the ratios, this
estimator uses their whole empirical distribution, so it is the
natural full-distribution counterpart; both are calibrated on the same
3-level surmise, so neither removes the surmise's systematic bias. A
spectrum containing an exactly degenerate adjacent pair (some
``r_n = 0``, zero density under every ``\\beta > 0`` surmise) returns
`0.0`.

Calibration (seeded `BetaHermite` bulk spectra — the middle ``m``
eigenvalues of a size-``3m/2`` spectrum — 100 trials per config, both
estimators on identical spectra): the likelihood fit's RMSE against
the true ``\\beta`` beat the mean inversion's in all twelve configs —
pooled RMSE 0.412 against 0.447 (a 7.9% reduction). Per-config RMSE
(mean / dist): at ``m = 100``, 0.274/0.223 (``\\beta = 0.5``),
0.363/0.305 (1), 0.511/0.504 (2), 0.964/0.907 (4); at ``m = 200``,
0.191/0.162, 0.269/0.240, 0.388/0.343, 0.647/0.598; at ``m = 400``,
0.130/0.104, 0.190/0.154, 0.260/0.220, 0.454/0.422. The gain is a
variance reduction, largest at small ``\\beta`` and small ``m``; the
remaining error at large ``\\beta`` is dominated by the spread of the
ratio distribution itself, which no surmise-calibrated estimator
removes.

Reference: Atas, Bogomolny, Giraud & Roux, Phys. Rev. Lett. 110,
084101 (2013).

# Examples
```julia
fitGapRatioBetaDist([0.0, 1.0, 3.0, 4.0])
```
"""
function fitGapRatioBetaDist(E::AbstractVector{<:Real})
    rs = gapRatios(E)  # validates E (length, finiteness)
    any(iszero, rs) && return 0.0
    sa = sum(log(r + r^2) for r in rs)
    sb = sum(log(1 + r + r^2) for r in rs)
    m = length(rs)
    loglik(beta) = beta * sa - (1 + 1.5 * beta) * sb -
                   m * log(_gap_ratio_surmise_norm(beta))
    lo, hi = 0.0, 64.0
    gr = (sqrt(5) - 1) / 2
    x1, x2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
    f1, f2 = loglik(x1), loglik(x2)
    for _ in 1:60
        if f1 < f2
            lo = x1
            x1, f1 = x2, f2
            x2 = lo + gr * (hi - lo)
            f2 = loglik(x2)
        else
            hi = x2
            x2, f2 = x1, f1
            x1 = hi - gr * (hi - lo)
            f1 = loglik(x1)
        end
    end
    return (lo + hi) / 2
end

# Linear-interpolation quantile of a sorted sample (no Statistics import).
function _sorted_quantile(sortedx::AbstractVector{Float64}, q::Float64)
    n = length(sortedx)
    n == 1 && return sortedx[1]
    pos = 1 + q * (n - 1)
    lo = floor(Int, pos)
    lo >= n && return sortedx[n]
    frac = pos - lo
    return sortedx[lo] * (1 - frac) + sortedx[lo + 1] * frac
end

# Effective beta of a spacing sequence: invert its mean adjacent gap ratio.
function _beta_from_spacings(s::AbstractVector{Float64})
    ratios = [iszero(max(s[i], s[i + 1])) ? 0.0 :
              min(s[i], s[i + 1]) / max(s[i], s[i + 1]) for i in 1:(length(s) - 1)]
    return _beta_from_mean_ratio(sum(ratios) / length(ratios))
end

# BCa (bias-corrected and accelerated) levels for a bootstrap distribution:
# z0 from the fraction of replicates below the point estimate, the
# acceleration `a` from leave-one-block-out jackknife estimates over the
# partition of the spacing sequence into blocks of length `bl` (the same
# blocking the bootstrap resamples). Efron, J. Amer. Statist. Assoc. 82
# (1987), 171-185.
function _bca_levels(estimates::AbstractVector{Float64}, beta::Float64,
                     s::AbstractVector{Float64}, bl::Int, level::Float64)
    nboot = length(estimates)
    prop = clamp(count(<(beta), estimates) / nboot, 0.5 / nboot, 1 - 0.5 / nboot)
    nd = Normal()
    z0 = quantile(nd, prop)
    m = length(s)
    nblocks = cld(m, bl)
    jack = Float64[]
    for k in 1:nblocks
        lo, hi = (k - 1) * bl + 1, min(k * bl, m)
        keep = [s[i] for i in 1:m if !(lo <= i <= hi)]
        length(keep) >= 2 && push!(jack, _beta_from_spacings(keep))
    end
    a = 0.0
    if length(jack) >= 2
        jm = sum(jack) / length(jack)
        den = sum((jm - x)^2 for x in jack)
        den > 0 && (a = sum((jm - x)^3 for x in jack) / (6 * den^1.5))
    end
    alpha = (1 - level) / 2
    adj(q) = cdf(nd, z0 + (z0 + quantile(nd, q)) / (1 - a * (z0 + quantile(nd, q))))
    return clamp(adj(alpha), 0.0, 1.0), clamp(adj(1 - alpha), 0.0, 1.0)
end

"""
    fitGapRatioBetaCI(E; level=0.95, nboot=1000, blocklength=nothing, method=:percentile, rng=Random.default_rng())

Sampling uncertainty for [`fitGapRatioBeta`](@ref): a circular block
bootstrap over the observed spacing sequence of `E`. Blocks of
`blocklength` consecutive spacings (default
``\\max(2, \\mathrm{round}(\\sqrt{m}))`` for ``m`` spacings) are resampled
with replacement until a full-length spacing sequence is rebuilt, so
each replicate's adjacent gap ratios keep the consecutive-pairing
``r_n = \\min(s_n, s_{n+1}) / \\max(s_n, s_{n+1})`` and the short-range
dependence between neighbouring ratios. Each replicate's mean ratio is
inverted through the same Atas et al. (2013) surmise as
`fitGapRatioBeta`.

With `method = :percentile` (the default) the returned interval is the
percentile band of the replicate estimates at `level`. With
`method = :bca` it is the BCa (bias-corrected and accelerated) band of
Efron (J. Amer. Statist. Assoc. 82, 1987): the percentile levels are
adjusted by a bias correction ``z_0`` from the replicate distribution
and an acceleration ``a`` from a jackknife over the same spacing blocks
the bootstrap resamples, so the blocking is consistent between the two.
Prefer BCa when the replicate distribution is skewed or the point
estimate sits off its centre (the usual case for short spectra, where
the surmise inversion is strongly nonlinear); prefer the percentile
band when a transparent, assumption-light summary is wanted. If every
replicate equals the point estimate (e.g. an equal-spaced spectrum)
both bands collapse onto it.

Returns a NamedTuple `(beta, lo, hi, level, nboot, blocklength, method)`,
where `beta` is the point estimate `fitGapRatioBeta(E)`. The band
measures sampling variation of ``\\langle r \\rangle`` only: it does not
remove the surmise's systematic bias documented in `fitGapRatioBeta`,
so for short spectra the band — not the point — is the honest summary.

Calibration (seeded `BetaHermite` bulk spectra, 20 trials per config,
95% level, `nboot = 400`): at bulk size 180 the percentile band covered
the truth 20/20 (``\\beta = 1``) and 18/20 (``\\beta = 2``), the BCa band
18/20 and 17/20; at bulk size 100 (short spectra) percentile covered
18/20 (``\\beta = 1``) and 19/20 (``\\beta = 2``), BCa 19/20 at both —
the two bands are comparable at these sizes, and neither removes the
surmise bias. In this package's test suite, bulk spectra of
`BetaHermite(2, 300)` recover ``\\beta = 2`` inside the 95% band under
both methods, and the band for an equal-spaced spectrum collapses onto
the bracket cap.

# Examples
```julia
fitGapRatioBetaCI(sort(randn(200)); rng=Random.MersenneTwister(1))
fitGapRatioBetaCI(sort(randn(200)); method=:bca, rng=Random.MersenneTwister(1))
```
"""
function fitGapRatioBetaCI(E::AbstractVector{<:Real}; level::Float64 = 0.95,
                           nboot::Int = 1000, blocklength::Union{Nothing,Int} = nothing,
                           method::Symbol = :percentile,
                           rng::Random.AbstractRNG = Random.default_rng())
    0 < level < 1 || throw(ArgumentError("level must lie in (0, 1), got $level"))
    nboot >= 20 || throw(ArgumentError("nboot must be at least 20, got $nboot"))
    method in (:percentile, :bca) ||
        throw(ArgumentError("method must be :percentile or :bca, got :$method"))
    beta = fitGapRatioBeta(E)  # validates E (length, finiteness)
    s = diff(sort!(collect(Float64, E)))
    m = length(s)
    bl = blocklength === nothing ? max(2, round(Int, sqrt(m))) : blocklength
    1 <= bl <= m || throw(ArgumentError("blocklength must lie in 1:$m, got $bl"))
    nblocks = cld(m, bl)
    estimates = Vector{Float64}(undef, nboot)
    for b in 1:nboot
        resampled = Vector{Float64}(undef, nblocks * bl)
        for k in 1:nblocks
            start = rand(rng, 1:m)
            for j in 0:(bl - 1)
                resampled[(k - 1) * bl + j + 1] = s[mod1(start + j, m)]
            end
        end
        resize!(resampled, m)
        estimates[b] = _beta_from_spacings(resampled)
    end
    sort!(estimates)
    alpha = (1 - level) / 2
    qlo, qhi = method === :bca ? _bca_levels(estimates, beta, s, bl, level) :
               (alpha, 1 - alpha)
    return (beta = beta,
            lo = _sorted_quantile(estimates, qlo),
            hi = _sorted_quantile(estimates, qhi),
            level = level, nboot = nboot, blocklength = bl, method = method)
end


"""
    inverseParticipationRatio(v)
    inverseParticipationRatio(V)

Inverse participation ratio (IPR) of a vector `v`,

```math
\\mathrm{IPR}(v) = \\frac{\\sum_i |v_i|^4}{\\left(\\sum_i |v_i|^2\\right)^2},
```

in ``[1/n, 1]`` for `v` of length `n`: a coordinate vector gives `1`
(fully localized), a flat vector gives the floor `1/n` (fully extended),
and the value is invariant under rescaling of `v`, so `v` need not be
normalized. For a matrix `V`, returns the IPR of each column — the
per-eigenvector diagnostic when the columns of `V` are eigenvectors.

For Haar-distributed eigenvectors the mean is exact at finite `n`:
`3/(n + 2)` in the real case (Porter–Thomas; Gaussian components) and
`2/(n + 1)` in the complex case, tending to `3/n` and `2/n`. A mean
well above those anchors signals localization. Sources: Porter &
Thomas, Phys. Rev. 104, 483 (1956); Mirlin, Phys. Rep. 326, 259
(2000). Calibration (seeded, before test bands): real Haar means
0.05769 and 0.01485 at `n = 50, 200` against the exact `3/(n + 2)`
values 0.05769 and 0.01485; complex Haar 0.03924 and 0.00995 against
`2/(n + 1)` = 0.03922 and 0.00995; GOE eigenvectors 0.02948 against
`3/102 = 0.02941` at `n = 100`.

# Examples
```julia
inverseParticipationRatio([1.0, 0.0, 0.0])   # 1.0: localized
inverseParticipationRatio(ones(4))           # 0.25: flat, 1/n
```
"""
function inverseParticipationRatio(v::AbstractVector{<:Number})
    isempty(v) && throw(ArgumentError("vector must be nonempty"))
    all(isfinite, v) || throw(ArgumentError("vector must contain only finite values"))
    w = abs2.(v)
    s2 = sum(w)
    s2 > 0 || throw(ArgumentError("vector must be nonzero"))
    return sum(w .^ 2) / s2^2
end

function inverseParticipationRatio(V::AbstractMatrix{<:Number})
    return [inverseParticipationRatio(view(V, :, j)) for j in axes(V, 2)]
end

"""
    participationEntropy(v)
    participationEntropy(V)

Participation entropy of a vector `v`: with weights
``w_i = |v_i|^2 / \\sum_j |v_j|^2``,

```math
S(v) = -\\sum_i w_i \\log w_i,
```

in ``[0, \\log n]`` for `v` of length `n`: a coordinate vector gives `0`
(fully localized), a flat vector gives the ceiling `log n` (fully
extended), and the value is invariant under rescaling of `v`, so `v`
need not be normalized. `exp(S)` is the effective number of occupied
components. For a matrix `V`, returns the entropy of each column.

This is the Shannon (Rényi-1) companion of
[`inverseParticipationRatio`](@ref) (the Rényi-2 case): the entropy is
less dominated by the largest component, so the pair separates "one big
component" from "broadly spread" localization that a single IPR value
conflates. For Haar-distributed eigenvectors the mean is exact at
finite `n`, in digamma form: ``\\psi(n/2 + 1) - \\psi(3/2)`` in the real
case and ``\\psi(n + 1) - \\psi(2)`` in the complex case, both below
``\\log n`` by a constant (real: ``\\log n - 0.7296\\ldots``; complex:
``\\log n - 0.4228\\ldots``).
Sources: Porter & Thomas, Phys. Rev. 104, 483 (1956); Mirlin, Phys.
Rep. 326, 259 (2000). Calibration (seeded, before test bands): real
Haar means 3.2015 and 4.5737 at `n = 50, 200` against the exact
3.2023 and 4.5737; complex Haar 3.4994 against 3.4992 at `n = 50`;
GOE eigenvectors 3.8855 against 3.8855 at `n = 100`.

# Examples
```julia
participationEntropy([1.0, 0.0, 0.0])   # 0.0: localized
participationEntropy(ones(4))           # log(4) ≈ 1.386: flat
```
"""
function participationEntropy(v::AbstractVector{<:Number})
    isempty(v) && throw(ArgumentError("vector must be nonempty"))
    all(isfinite, v) || throw(ArgumentError("vector must contain only finite values"))
    w = abs2.(v)
    s2 = sum(w)
    s2 > 0 || throw(ArgumentError("vector must be nonzero"))
    p = w ./ s2
    return -sum(pi -> pi > 0 ? pi * log(pi) : zero(pi), p)
end

function participationEntropy(V::AbstractMatrix{<:Number})
    return [participationEntropy(view(V, :, j)) for j in axes(V, 2)]
end

"""
    renyiParticipationEntropy(v, q)
    renyiParticipationEntropy(V, q)

Rényi participation entropy of order `q >= 0` of a vector `v`: with
weights ``w_i = |v_i|^2 / \\sum_j |v_j|^2``,

```math
S_q(v) = \\frac{\\log \\sum_i w_i^q}{1 - q},
```

in ``[0, \\log n]`` for `v` of length `n`, nonincreasing in `q`: a
coordinate vector gives `0` at every `q` (fully localized), a flat
vector gives `log n` at every `q` (fully extended), and the value is
invariant under rescaling of `v`, so `v` need not be normalized. For
a matrix `V`, returns the entropy of each column. `exp(S_q)` is the
effective number of occupied components at resolution `q`.

This is the one-parameter family that
[`participationEntropy`](@ref) (the continuous limit `q = 1`, to
which `q == 1` delegates exactly) and
[`inverseParticipationRatio`](@ref) (`S_2 = -log IPR` exactly) are
the `q = 1` and `q = 2` cases of; `q = 0` counts the support,
``S_0 = \\log |\\{i : v_i \\ne 0\\}|``, and larger `q` weights the
largest components ever more heavily. The `q`-dependence — the
multifractal spectrum of the eigenvector — distinguishes fractal
eigenvectors at a critical point (nontrivial `q`-dependence between
the extended and localized limits) from both. Sources: Mirlin,
Phys. Rep. 326, 259 (2000); Evers & Mirlin, Rev. Mod. Phys. 80,
1355 (2008).

For Haar-distributed eigenvectors the weights are Dirichlet
(``\\alpha = 1/2`` real, ``\\alpha = 1`` complex), so
``E[\\sum_i w_i^q]`` is closed form in Gamma functions for every
`q`; ``E[S_q]`` itself is closed only at `q = 1` (the digamma
anchors of `participationEntropy`). Calibration (seeded, before
test bands): the Dirichlet anchor ``E[\\sum_i w_i^q]`` matched to
``\\le 0.1\\%`` at `q = 0.5, 1.5, 3` for `n = 50, 200` (real) and
`n = 50` (complex); seeded mean `S_q` at those configs were
3.469 / 3.015 / 2.674 (`n = 50` real), 4.849 / 4.373 / 3.983
(`n = 200` real) and 3.675 / 3.358 / 3.075 (`n = 50` complex).

# Examples
```julia
renyiParticipationEntropy([1.0, 0.0, 0.0], 2.0)   # 0.0: localized
renyiParticipationEntropy(ones(4), 0.5)           # log(4) ≈ 1.386: flat
```
"""
function renyiParticipationEntropy(v::AbstractVector{<:Number}, q::Real)
    (isfinite(q) && q >= 0) ||
        throw(ArgumentError("order q must be finite and >= 0"))
    isempty(v) && throw(ArgumentError("vector must be nonempty"))
    all(isfinite, v) || throw(ArgumentError("vector must contain only finite values"))
    w = abs2.(v)
    s2 = sum(w)
    s2 > 0 || throw(ArgumentError("vector must be nonzero"))
    p = w ./ s2
    q == 0 && return log(count(>(0), p))
    q == 1 && return participationEntropy(v)
    m = maximum(p)
    return (q * log(m) + log(sum((p ./ m) .^ q))) / (1 - q)
end

function renyiParticipationEntropy(V::AbstractMatrix{<:Number}, q::Real)
    return [renyiParticipationEntropy(view(V, :, j), q) for j in axes(V, 2)]
end

# Porter-Thomas null CDF of a rescaled component y = n * w_i: chi-square
# with 1 dof (real case), Exp(1) (complex case).
_porter_thomas_cdf(y::Real, complex_::Bool) =
    complex_ ? cdf(Exponential(1.0), y) : cdf(Chisq(1), y)

# KS distance between the empirical CDF of the rescaled components
# `y` (sorted internally) and the Porter-Thomas null CDF.
function _porter_thomas_D(y::AbstractVector{<:Real}, complex_::Bool)
    ys = sort(y)
    n = length(ys)
    D = 0.0
    for (i, v) in enumerate(ys)
        f = _porter_thomas_cdf(v, complex_)
        D = max(D, abs(i / n - f), abs((i - 1) / n - f))
    end
    return D
end

"""
    porterThomasTest(v; nboot=2000, rng=Random.default_rng())
    porterThomasTest(V; nboot=2000, rng=Random.default_rng())

Porter–Thomas goodness-of-fit test of a vector `v`'s components
against the extended (Haar) eigenvector law: with weights
``w_i = |v_i|^2 / \\sum_j |v_j|^2``, the rescaled components
``y_i = n w_i`` of a Haar-distributed eigenvector follow the
Porter–Thomas law exactly in distribution — ``\\chi^2_1`` in the real
case, ``\\mathrm{Exp}(1)`` in the complex case (the case is read off
`eltype(v)`). The statistic is the Kolmogorov–Smirnov distance
``D = \\sup_y |F_{\\mathrm{emp}}(y) - F_{\\mathrm{PT}}(y)|`` between
the empirical CDF of the `y_i` and that law; `v` need not be
normalized (the weights are scale-invariant). For a matrix `V`,
returns a vector with one result per column — the per-eigenvector
test when the columns of `V` are eigenvectors.

Returns a NamedTuple `(statistic, pvalue, nboot)`. The p-value is
Monte Carlo, NOT the textbook Kolmogorov p-value: the components of
one vector are weakly dependent through the norm constraint
``\\sum_i w_i = 1``, and the calibration below shows the iid KS
p-value is badly conservative under that dependence (mean p-value
0.63 real / 0.67 complex, rejection 0.01 at the nominal 0.05 level,
`n = 20`–`200`). Instead, `nboot` Haar vectors of the same length
and type are drawn from `rng` (Gaussian vectors, normalized — the
Haar direction), the statistic is recomputed for each, and
`pvalue = (1 + #{D_b >= D}) / (nboot + 1)`, so the p-value is never
reported as exactly 0. A small p-value is evidence against the
extended/Haar component law — e.g. localization. Note the KS
statistic is a distributional-shape test: it is powerful against
shape changes affecting many components (a vector supported on half
its coordinates rejects at rate 1.00) but weak against a single large
component on an extended background (one component carrying weight
0.2 rejects at rate 0.20 real / 0.54 complex at `n = 100`), which
[`inverseParticipationRatio`](@ref) catches directly; the two are
companions, not substitutes.

Sources: Porter & Thomas, Phys. Rev. 104, 483 (1956); Mirlin, Phys.
Rep. 326, 259 (2000). Calibration (seeded, before test bands):
the iid KS p-value failure above (2000 Haar draws per config,
asymptotic and exact-Beta-marginal nulls alike); the Monte Carlo
p-value is uniform under the null — over 300 outer Haar vectors
with `nboot = 500`, mean p-value 0.47–0.51 and rejection at the
0.05 level 0.037–0.060 at `n = 50, 100`, real and complex.

# Examples
```julia
porterThomasTest(randn(Random.MersenneTwister(1), 100); rng=Random.MersenneTwister(2))
porterThomasTest(ones(50); rng=Random.MersenneTwister(2))   # flat: D = 0.683, p at the floor
```
"""
function porterThomasTest(v::AbstractVector{<:Number}; nboot::Integer = 2000,
                          rng::Random.AbstractRNG = Random.default_rng())
    n = length(v)
    n >= 8 || throw(ArgumentError("porterThomasTest requires at least 8 components"))
    all(isfinite, v) || throw(ArgumentError("vector must contain only finite values"))
    nboot >= 100 || throw(ArgumentError("nboot must be at least 100"))
    w = abs2.(v)
    s2 = sum(w)
    s2 > 0 || throw(ArgumentError("vector must be nonzero"))
    complex_ = eltype(v) <: Complex
    D = _porter_thomas_D(n .* w ./ s2, complex_)
    cnt = 0
    for _ in 1:nboot
        u = complex_ ? randn(rng, ComplexF64, n) : randn(rng, Float64, n)
        wu = abs2.(u)
        cnt += _porter_thomas_D(n .* wu ./ sum(wu), complex_) >= D
    end
    return (statistic = D, pvalue = (1 + cnt) / (nboot + 1), nboot = nboot)
end

function porterThomasTest(V::AbstractMatrix{<:Number}; nboot::Integer = 2000,
                          rng::Random.AbstractRNG = Random.default_rng())
    return [porterThomasTest(view(V, :, j); nboot = nboot, rng = rng) for j in axes(V, 2)]
end

# Pooled KS statistic of a matrix: rescale each column's weights by
# the column length n (rows), pool all n * k rescaled components, and
# take the KS distance of the pooled sample against the
# Porter-Thomas law.
function _pooled_porter_thomas_D(V::AbstractMatrix{<:Number}, complex_::Bool)
    n = size(V, 1)
    y = Vector{Float64}(undef, n * size(V, 2))
    idx = 0
    for j in axes(V, 2)
        w = abs2.(view(V, :, j))
        s2 = sum(w)
        s2 > 0 || throw(ArgumentError("every column of the matrix must be nonzero"))
        for i in axes(V, 1)
            idx += 1
            y[idx] = n * w[i] / s2
        end
    end
    return _porter_thomas_D(y, complex_)
end

# A Haar-distributed m x k matrix with orthonormal columns: the Q
# factor of a Gaussian m x k matrix. Component magnitudes (the only
# thing the pooled statistic reads) are invariant under the QR
# sign/phase conventions.
function _haar_columns(rng::Random.AbstractRNG, m::Integer, k::Integer, complex_::Bool)
    G = complex_ ? randn(rng, ComplexF64, m, k) : randn(rng, Float64, m, k)
    return Matrix(qr(G).Q)
end

"""
    pooledPorterThomasTest(V; nboot=2000, rng=Random.default_rng())

Pooled Porter–Thomas goodness-of-fit test of a whole eigenvector
matrix `V` against the extended (Haar) law — the whole-matrix
companion of [`porterThomasTest`](@ref), which tests one vector (or
each column separately). Every column is rescaled as in
`porterThomasTest` (``y_{ij} = n |V_{ij}|^2 / \\sum_i |V_{ij}|^2``,
``n`` = number of rows), all ``n k`` rescaled components
(``k`` = number of columns) are pooled into one sample, and the
statistic is the single Kolmogorov–Smirnov distance of that pooled
sample against the Porter–Thomas law (``\\chi^2_1`` real,
``\\mathrm{Exp}(1)`` complex, read off `eltype(V)`). Columns need
not be normalized (each is rescaled by its own norm), and `V` need
not be square, but it must have at least 2 and at most `n` columns.

Returns a NamedTuple `(statistic, pvalue, nboot)`. The p-value is
Monte Carlo over WHOLE Haar matrices — `nboot` Haar matrices of the
same size and type (orthonormal columns, from the QR factorization
of a Gaussian matrix drawn from `rng`), the pooled statistic
recomputed for each, and
`pvalue = (1 + #{D_b >= D}) / (nboot + 1)`. Calibrating with whole
matrices, rather than with independent vectors, preserves both
dependence structures of the null: the within-column norm
constraint ``\\sum_i w_{ij} = 1`` and the between-column
orthogonality of an eigenvector matrix. A small p-value is evidence
that the eigenvector system as a whole departs from the extended /
Haar component law — e.g. a fractal or localized phase, where many
eigenvectors deviate together in a way per-column tests dilute.

Choice of statistic (seeded comparison, before implementation):
the pooled KS distance was compared against the mean per-column
distance ``\\bar D`` at matched whole-Haar-matrix calibration
(2,000 calibration replicates; 500 fresh null and 500
Rosenzweig–Porter replicates per case, real unless noted). Both
statistics calibrate (fresh null rejection at the nominal 0.05
level: pooled 0.048 / mean-``\\bar D`` 0.048 at ``n = 40`` real,
0.038 / 0.052 complex, 0.042 / 0.040 at ``n = 20``). Against
Rosenzweig–Porter matrices (``H_{ii} \\sim N(0,1)``,
``H_{ij} \\sim N(0, n^{-\\gamma})``) the pooled statistic was the
more powerful in the fractal-relevant range: at ``n = 40``,
``\\gamma = 0.7`` power 0.690 vs 0.636, ``\\gamma = 0.85`` 0.994
vs 0.972, ``\\gamma \\ge 1.5`` both 1.000; at ``n = 20``,
``\\gamma = 1.0`` 0.878 vs 0.844. Only at ``\\gamma = 0.5``
(near-ergodic, both near the null) did ``\\bar D`` read higher,
0.124 vs 0.088. The pooled KS statistic is therefore the one
implemented here. Sources: Porter & Thomas, Phys. Rev. 104, 483
(1956); Rosenzweig & Porter, Phys. Rev. B 42, 4473 (1960);
Mirlin, Phys. Rep. 326, 259 (2000).

# Examples
```julia
pooledPorterThomasTest(randn(Random.MersenneTwister(1), 40, 40); rng=Random.MersenneTwister(2))
```
"""
function pooledPorterThomasTest(V::AbstractMatrix{<:Number}; nboot::Integer = 2000,
                                rng::Random.AbstractRNG = Random.default_rng())
    n, k = size(V)
    n >= 8 || throw(ArgumentError("pooledPorterThomasTest requires at least 8 rows"))
    2 <= k <= n ||
        throw(ArgumentError("pooledPorterThomasTest requires between 2 and $n columns, got $k"))
    all(isfinite, V) || throw(ArgumentError("matrix must contain only finite values"))
    nboot >= 100 || throw(ArgumentError("nboot must be at least 100"))
    complex_ = eltype(V) <: Complex
    D = _pooled_porter_thomas_D(V, complex_)
    cnt = 0
    for _ in 1:nboot
        cnt += _pooled_porter_thomas_D(_haar_columns(rng, n, k, complex_), complex_) >= D
    end
    return (statistic = D, pvalue = (1 + cnt) / (nboot + 1), nboot = nboot)
end
