# Under Construction


```@docs
wignersurmise
```

```@docs
unfoldedeigvals
```

```@docs
unfoldedSpacings
```

```@docs
numberVariance
```

## Spectral rigidity

The Dyson–Mehta $\Delta_3$ statistic is the integrated companion of
the number variance: on each window of unfolded length $l$ it measures
the mean-square deviation of the staircase counting function from its
best-fit straight line. Uncorrelated (Poisson) levels give
$\Delta_3(l) = l / 15$; rigid random-matrix spectra grow only
logarithmically, $\Delta_3(l) \approx \frac{1}{\beta \pi^2} \log l +
c_\beta$.

```@docs
spectralRigidity
```

Both statistics also have curve overloads — `spectralRigidity(E, ls)`
and `numberVariance(E, ls)` evaluate over a vector of lengths on one
shared unfolding and return the analytic Poisson reference
($l / 15$ for $\Delta_3$, $l$ for $\Sigma^2$) alongside, since the
diagnostic content is the curve's $l$-dependence: linear for Poisson
levels, logarithmic for rigid spectra.

```@example
using RandomMatrix
lat = float.(collect(1:400))
spectralRigidity(lat, [5.0, 10.0, 20.0])   # lattice: Δ₃ ≈ 1/12 at every length
```

## Adjacent gap ratios

The adjacent gap ratio $r_n = \min(s_n, s_{n+1}) / \max(s_n, s_{n+1})$
of consecutive spacings needs no unfolding — the local level density
cancels in the ratio — so its mean is a one-number diagnostic of the
local statistics: $\langle r \rangle \approx 0.3863$ for uncorrelated
(Poisson) levels, $0.5307$ (GOE), $0.5996$ (GUE) and $0.6744$ (GSE)
(Atas, Bogomolny, Giraud & Roux, Phys. Rev. Lett. 110, 084101 (2013)).

```@docs
gapRatios
```

```@docs
meanGapRatio
```

```@docs
fitGapRatioBeta
```

```@docs
fitGapRatioBetaCI
```

```@docs
fitGapRatioBetaDist
```

`fitGapRatioBetaCI` reports the percentile band by default; pass
`method = :bca` for the BCa (bias-corrected and accelerated) band —
the percentile levels adjusted by the replicate distribution's bias
correction and a jackknife acceleration over the same spacing blocks
the bootstrap resamples. Prefer BCa for short spectra, where the
replicate distribution is skewed; the docstring records the seeded
coverage calibration of both bands.

```@example
using RandomMatrix, Random
E = rand(MersenneTwister(42), BetaHermite(2, 200))
meanGapRatio(E[41:160])   # bulk of a GUE spectrum: near the 0.5996 anchor
```

## Eigenvector delocalization

The statistics above consume a spectrum; the inverse participation
ratio consumes eigenvectors. For a unit vector $v$,
$\mathrm{IPR}(v) = \sum_i |v_i|^4$ lies in $[1/n, 1]$: $1$ for a
coordinate vector (localized), $1/n$ for a flat vector (extended).
Haar eigenvectors average exactly $3/(n+2)$ (real) and $2/(n+1)$
(complex) at finite $n$; a mean well above those anchors signals
localization (Porter & Thomas 1956; Mirlin 2000).

```@docs
inverseParticipationRatio
```

```@example
using RandomMatrix, LinearAlgebra, Random
F = eigen((A = randn(MersenneTwister(42), 60, 60); (A + A') / 2))
round.(inverseParticipationRatio(F.vectors)[1:3], digits=4)   # near 3/62 ≈ 0.048
```

Its Shannon companion is the participation entropy
$S(v) = -\sum_i w_i \log w_i$ over the weights $w_i = |v_i|^2$, in
$[0, \log n]$: $0$ for a coordinate vector, $\log n$ for a flat
vector, with $\exp(S)$ the effective number of occupied components.
The IPR is the Rényi-2 case and the entropy the Rényi-1 case; the
entropy is less dominated by the largest component, so the pair
separates "one big component" from "broadly spread" localization.
Haar eigenvectors average exactly $\psi(n/2+1) - \psi(3/2)$ (real)
and $\psi(n+1) - \psi(2)$ (complex) at finite $n$.

```@docs
participationEntropy
```

```@example
using RandomMatrix, LinearAlgebra, Random
F = eigen((A = randn(MersenneTwister(42), 60, 60); (A + A') / 2))
round.(participationEntropy(F.vectors)[1:3], digits=4)   # near ψ(31) − ψ(3/2) ≈ 3.381
```

Both are cases of the Rényi family
$S_q(v) = \log \sum_i w_i^q \,/\, (1 - q)$: the entropy is the
$q = 1$ limit, $S_2 = -\log \mathrm{IPR}$, $S_0$ counts the
support, and $S_q$ is nonincreasing in $q$, with larger $q$
weighting the largest components more heavily. The
$q$-dependence itself — the multifractal spectrum — is what
distinguishes fractal eigenvectors at a critical point from both
extended and localized ones (Mirlin 2000; Evers & Mirlin 2008).
For Haar eigenvectors $E[\sum_i w_i^q]$ is closed form in Gamma
functions (the weights are Dirichlet), which anchors the family's
calibration at every $q$.

```@docs
renyiParticipationEntropy
```

```@example
using RandomMatrix, LinearAlgebra, Random
F = eigen((A = randn(MersenneTwister(42), 60, 60); (A + A') / 2))
round.(renyiParticipationEntropy(F.vectors, 2)[1:3], digits=4)   # S_2 = −log IPR, near log(62/3) ≈ 3.03
```

The moment diagnostics above summarize the component weights; the
Porter–Thomas test checks the component *distribution* itself. For
an extended (Haar) eigenvector the rescaled components
$y_i = n |v_i|^2$ follow the Porter–Thomas law — $\chi^2_1$ in the
real case, $\mathrm{Exp}(1)$ in the complex case — so a
Kolmogorov–Smirnov distance between their empirical CDF and that
law, with a Monte Carlo p-value (the textbook KS p-value is badly
conservative here, because the components are weakly dependent
through $\sum_i w_i = 1$; the docstring records the calibration),
tests the shape the moments can miss. It complements the IPR:
powerful against shape changes affecting many components, weak
against a single large component, which the IPR catches directly.

```@docs
porterThomasTest
pooledPorterThomasTest
```

```@example
using RandomMatrix, LinearAlgebra, Random
F = eigen((A = randn(MersenneTwister(42), 60, 60); (A + A') / 2))
porterThomasTest(F.vectors[:, 1]; rng=MersenneTwister(7))   # a GOE eigenvector: p not small
```


## Spectral form factor

The spectral form factor is the dynamical companion of the spacing
statistics above: where `numberVariance` probes level correlations
in the spectrum domain, `spectralFormFactor` probes them in the
time domain, through the dip–ramp–plateau structure of the
ensemble-averaged form factor. Both functions take a `beta`
keyword for the finite-temperature form factor
$|Z(\beta + it)|^2 / Z(\beta)^2$ (the default `beta = 0` is the
zero-temperature case).

```@docs
spectralFormFactor
```

```@docs
ensembleSpectralFormFactor
```

```@example
using RandomMatrix, Random
specs = [rand(MersenneTwister(42), BetaHermite(2, 100)) for _ in 1:50]
parts = ensembleSpectralFormFactor(specs, [0.5, 2.0, 6.3]; unfold=true)
parts.total   # decays, ramps, and approaches the plateau 1/100
```
