# RandomMatrix.jl

[![CI](https://github.com/weiyang2048/RandomMatrix.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/weiyang2048/RandomMatrix.jl/actions/workflows/CI.yml)
[![Documentation](https://img.shields.io/badge/docs-dev-blue.svg)](https://weiyang2048.github.io/RandomMatrix.jl/dev/)

A package for Random Matrix Theory, providing functionalities to sample from matrix-valued distributions and more.

Since v0.4.0 it also covers the spiked covariance model and the BBP phase transition (`spikeLocation`, `spikeOverlap`, `estimateSpike`), Marčenko–Pastur covariance cleaning (`cleanCovariance` with the rotationally invariant estimator and eigenvalue clipping, plus Ledoit–Wolf and OAS linear shrinkage from data: `ledoitWolf`, `oas`), the Tracy–Widom distributions (`TracyWidom`, with Johnstone's largest-eigenvalue test `twTest`, his greatest-root MANOVA test `manovaTWTest` (with `manovaTWScaling`), and the unbalanced Jacobi edge correction `jacobiTWScaling`, `jacobiTWCDF`, `jacobiTWThreshold`), general-β ensemble eigenvalue sampling from the Dumitriu–Edelman tridiagonal models (`BetaHermite`, `BetaLaguerre`) and the Killip–Nenciu bidiagonal model (`BetaJacobi`, the MANOVA spectrum at any β > 0) and CMV model (`BetaCircular`, the circular ensemble's eigenangles at any β > 0), the Wachter law for MANOVA / Jacobi spectra (`Wachter`, the limiting law of the eigenvalues of `(A + B)^{-1} A` for two independent Wisharts, with method-of-moments fitting of the aspect ratios from a spectrum: `fitWachter`, and the spiked MANOVA BBP transition on top of it: `manovaThreshold`, `manovaSpikeLocation`, `manovaSpikeVariance`), spectral form factor diagnostics (`spectralFormFactor`, `ensembleSpectralFormFactor`, including the finite-temperature form factor), spectral spacing and eigenvector-delocalization diagnostics (`gapRatios`, `numberVariance`, `spectralRigidity`, `inverseParticipationRatio`, `participationEntropy`, `renyiParticipationEntropy`, the Porter–Thomas component test `porterThomasTest`, and its pooled whole-matrix companion `pooledPorterThomasTest`), the general-population limiting spectral law via the Silverstein equation (`silversteinLaw`), and numerical free probability (`freeAdd`, `freeMul`, `freeCompress`, `rTransform`, `sTransform`).

The documentation for the package can be found at **[Documentation 🔗](https://weiyang2048.github.io/RandomMatrix.jl/dev/)**. Release history is in [CHANGELOG.md](CHANGELOG.md).

***
The package is registered, to use the package, you can add it by
```julia
using Pkg
Pkg.add("RandomMatrix")
```

## Quick example

```julia
using RandomMatrix

rand(GOE(3))          # Gaussian Orthogonal Ensemble
rand(GUE(3))          # Gaussian Unitary Ensemble
randUnitary(3)        # Haar-distributed unitary matrix
randToeplitz(4)       # random Hermitian Toeplitz matrix
pdf(MarchenkoPastur(0.5), 1.0)   # Marčenko–Pastur density
```
