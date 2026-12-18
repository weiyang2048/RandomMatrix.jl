using RandomMatrix
using Distributions: Normal, Semicircle, cdf, Gamma, Poisson, Uniform, DiscreteUniform, quantile
using LinearAlgebra
using Random
using Test
using Aqua

Random.seed!(20261024)

@testset "IID matrices" begin
    @test randDiagonal(2) !== nothing
    @test randDiagonal(4) isa Diagonal
    @test size(randDiagonal(4)) == (4, 4)
    @test randTriangular(1:3, 3, upper=false, Diag=false) isa LowerTriangular
    @test randTriangular(3) isa UpperTriangular
    @test size(randMatrix(10)) == (10, 10)
    @test size(randMatrix(3, 2)) == (3, 2)
    @test !isreal(randMatrix(10) |> eigvals)
end

@testset "Hermitian / symmetric ensembles" begin
    @test isreal(randHermitian(3) |> eigvals)
    @test ishermitian(randHermitian(5))
    @test issymmetric(randSymmetric(5))
    @test randHermitian(ComplexNormal(im, 2), 3, diag=Elliptic(0.1, c=im, R=9)) !== nothing
    G = rand(GOE(4))
    @test size(G) == (4, 4)
    @test issymmetric(G)
    @test size(rand(GOE(4), norm=true)) == (4, 4)
    U = rand(GUE(4))
    @test size(U) == (4, 4)
    @test ishermitian(U)
end

@testset "Unitary / orthogonal" begin
    U = randUnitary(5)
    @test U' * U ≈ I
    O = randOrthogonal(5)
    @test O' * O ≈ I
    @test isreal(O)
    H = rand(Haar(2, 4))
    @test H' * H ≈ I
    C = rand(COE(4))
    @test C' * C ≈ I
    P = randPermutation(6)
    @test size(P) == (6, 6)
    @test all(sum(P, dims=1) .== 1)
    @test all(sum(P, dims=2) .== 1)
    Pf = randPermutation(10, fix=7)
    @test sum(Pf[i, i] for i in 1:10) >= 7
end

@testset "Structured matrices" begin
    T = randToeplitz(4)
    @test all(T[i, j] == T[i + 1, j + 1] for i in 1:3, j in 1:3)
    H = randHankel(4)
    @test all(H[i, j] == H[i + 1, j - 1] for i in 1:3, j in 2:4)
    S1 = randStochastic(4, type=1)
    @test all(sum(S1, dims=2) .≈ 1)
    S2 = randStochastic(4, type=2)
    @test all(sum(S2, dims=1) .≈ 1)
    S3 = randStochastic(4)
    @test all(sum(S3, dims=2) .≈ 1)
    @test all(sum(S3, dims=1) .≈ 1)
    A = randErdosRenyi(6, 0.5)
    @test size(A) == (6, 6)
    E = randElliptic(4)
    @test size(E) == (4, 4)
    # r is a pair correlation: the valid range is [-1, 1]. Outside it the
    # call used to leak a PosDefException from the bivariate-normal
    # construction inside preNORTA. The endpoints are exact: r = 1 is the
    # Hermitian case, r = -1 the exactly antisymmetric one.
    @test size(randElliptic(4, r=1.0)) == (4, 4)
    @test size(randElliptic(4, r=-0.999)) == (4, 4)
    @test_throws ArgumentError randElliptic(4, r=1.5)
    @test_throws ArgumentError randElliptic(4, r=-2.0)
    @test_throws ArgumentError randElliptic(4, r=NaN)
    @test_throws ArgumentError randElliptic(4, r=Inf)
    # r = -1: exactly antisymmetric by construction, with a zero diagonal,
    # and realizable only for entry laws symmetric about 0 (a negated draw
    # must have the same law as a draw).
    Am = randElliptic(50, r=-1.0)
    @test iszero(Am + transpose(Am))
    @test iszero(diag(Am))
    Au = randElliptic(Uniform(-2, 2), 50, r=-1.0)
    @test iszero(Au + transpose(Au))
    Ad = randElliptic(DiscreteUniform(-1, 1), 20, r=-1.0)
    @test iszero(Ad + transpose(Ad))
    @test_throws ArgumentError randElliptic(Poisson(10), 4, r=-1.0)
    @test_throws ArgumentError randElliptic(Normal(1, 1), 4, r=-1.0)
    @test_throws ArgumentError randElliptic(Uniform(0, 1), 4, r=-1.0)
    # Spectrum at r = -1: purely imaginary eigenvalues in +- pairs, the
    # imaginary parts semicircular with radius 2*sigma (sigma = 1 here:
    # m2 = 1, m4 = 2). Bands from calibration (n = 800, 30 reps pooled:
    # max|Re lambda| = 5.6e-16, pairing deviation 0, m2 = 0.9986,
    # m4 = 1.9956), widened for a single draw.
    ev = eigvals(randElliptic(400, r=-1.0, norm=true))
    @test maximum(abs.(real.(ev))) < 1e-8
    sim = sort(imag.(ev))
    @test maximum(abs.(sim .+ reverse(sim))) < 1e-8
    @test abs(sum(sim .^ 2) / length(sim) - 1) < 0.1
    @test abs(sum(sim .^ 4) / length(sim) - 2) < 0.3
end

@testset "Scalar distributions" begin
    @test pdf(MarchenkoPastur(rand()), 0) == 0
    @test pdf(MarchenkoPastur(0.5), -1.0) == 0
    @test pdf(MarchenkoPastur(0.5), 10.0) == 0
    @test pdf(MarchenkoPastur(0.5), 1.0) > 0
    @test rand(MarchenkoPastur(0.5)) >= 0
    @test eltype(rand(ComplexNormal(), 3)) == ComplexF64
    @test mean(ComplexNormal(1 + 2im, 3)) == 1 + 2im
    @test abs(rand(Circular(0, 1))) <= 1
    @test mean(Circular(2 + im, 5)) == 2 + im
    @test abs(rand(Elliptic(0.5, c=0, R=1))) <= 2
    @test Gaussian(1, 0, 1) isa Normal
    @test Gaussian(2, 0, 1) isa ComplexNormal
    @test stieltjes(Semicircle(2))(0) isa Number
end

@testset "Wachter law" begin
    # Constructor domain: gamma_i > 0 and gamma1 + gamma2 - gamma1*gamma2 > 0.
    @test_throws ArgumentError Wachter(0.0, 0.5)
    @test_throws ArgumentError Wachter(0.5, -1.0)
    @test_throws ArgumentError Wachter(3.0, 3.0)  # n1 + n2 <= p: A + B singular
    @test Wachter() == Wachter(0.5, 0.5)
    # Mean and variance closed forms.
    @test mean(Wachter(0.25, 0.5)) ≈ 2 / 3
    @test mean(Wachter(0.5, 0.25)) ≈ 1 / 3
    @test var(Wachter(0.5, 0.5)) ≈ 0.0625
    @test var(Wachter(0.25, 0.5)) ≈ 0.125^2 / 0.75^3
    # Support edges for (0.5, 0.5): (sqrt(3) -/+ 1)^2 / 8 form, 0.066987.../0.933012...
    d = Wachter(0.5, 0.5)
    @test pdf(d, 0.06) == 0
    @test pdf(d, 0.94) == 0
    @test pdf(d, -0.1) == 0
    @test pdf(d, 1.1) == 0
    @test pdf(d, 0.5) ≈ 1.1026577908435842 atol = 1e-12
    @test pdf(Wachter(0.25, 0.5), 0.5) ≈ 1.2732395447351628 atol = 1e-12
    # Swap symmetry: 1 - X for X ~ Wachter(g1, g2) is Wachter(g2, g1).
    @test pdf(Wachter(0.25, 0.5), 0.4) ≈ pdf(Wachter(0.5, 0.25), 0.6) atol = 1e-14
    @test mean(Wachter(0.25, 0.5)) ≈ 1 - mean(Wachter(0.5, 0.25))
    # cdf: endpoints, symmetry point, and a numerically integrated anchor.
    @test cdf(d, -1.0) == 0
    @test cdf(d, 0.0) == 0
    @test cdf(d, 1.0) == 1
    @test cdf(d, 0.5) ≈ 0.5 atol = 1e-10
    @test cdf(d, 0.25) ≈ 0.21634689593878545 atol = 1e-8
    @test cdf(Wachter(0.25, 0.5), 0.5) ≈ 0.23791808825216623 atol = 1e-8
    @test cdf(Wachter(1.0, 0.5), 0.8889) ≈ 1.0 atol = 1e-3  # edge touches 0 at gamma1 = 1
    @test cdf(Wachter(1.0, 0.5), 0.8) ≈ 0.9427508529513049 atol = 1e-10
    # Atoms: gamma1 > 1 puts mass 1 - 1/gamma1 at 0, gamma2 > 1 at 1.
    da = Wachter(1.5, 0.5)
    @test pdf(da, 0) ≈ 1 / 3
    @test pdf(da, 1) == 0
    @test cdf(da, 0.0) ≈ 1 / 3
    @test mean(da) ≈ 0.25
    db = Wachter(0.5, 1.5)
    @test pdf(db, 1) ≈ 1 / 3
    @test cdf(db, prevfloat(1.0)) ≈ 2 / 3 atol = 1e-6
    # Sampling: range, moments, atom frequencies (seeded, generous bands).
    Random.seed!(20261101)
    xs = rand(d, 20_000)
    @test all(0 .<= xs .<= 1)
    @test mean(xs) ≈ 0.5 atol = 0.01
    @test var(xs) ≈ 0.0625 atol = 0.005
    Random.seed!(20261102)
    xa = rand(da, 20_000)
    @test count(==(0.0), xa) / 20_000 ≈ 1 / 3 atol = 0.02
    @test mean(xa) ≈ 0.25 atol = 0.01
    # MANOVA simulation calibration: eigenvalues of (A + B)^{-1} A for
    # p = 120, n1 = 240 (gamma1 = 0.5), n2 = 480 (gamma2 = 0.25).
    Random.seed!(20261103)
    p, n1, n2 = 120, 240, 480
    evals = Float64[]
    for _ in 1:40
        X = randn(p, n1)
        Y = randn(p, n2)
        A = X * X'
        B = Y * Y'
        L = cholesky(Symmetric(A + B)).L
        M = L \ A / L'
        append!(evals, eigvals(Symmetric((M + M') / 2)))
    end
    dm = Wachter(0.5, 0.25)
    @test mean(evals) ≈ mean(dm) atol = 0.01
    @test var(evals) ≈ var(dm) atol = 0.005
    for (lo, hi) in [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8)]
        emp = count(x -> lo <= x < hi, evals) / length(evals)
        theo = cdf(dm, hi) - cdf(dm, lo) + (lo == 0.0 ? cdf(dm, 0.0) : 0.0)
        @test emp ≈ theo atol = 0.03
    end
    # fitWachter: method-of-moments inversion of the law's mean/variance.
    # The inversion is algebraically exact — the fitted law's moments
    # reproduce the input spectrum's moments to roundoff.
    Random.seed!(20261108)
    xs = rand(Wachter(0.5, 0.25), 5_000)
    f = fitWachter(xs)
    @test mean(Wachter(f.γ₁, f.γ₂)) ≈ mean(xs) atol = 1e-12
    @test var(Wachter(f.γ₁, f.γ₂)) ≈ var(xs; corrected = false) atol = 1e-12
    @test f.γ₁ ≈ 0.5 atol = 0.03   # seeded fit: (0.5044, 0.2468)
    @test f.γ₂ ≈ 0.25 atol = 0.03
    # Pooled MANOVA spectrum above (true gamma1 = 0.5, gamma2 = 0.25):
    # seeded fit (0.5042, 0.2523).
    fm = fitWachter(evals)
    @test fm.γ₁ ≈ 0.5 atol = 0.02
    @test fm.γ₂ ≈ 0.25 atol = 0.02
    # Atom regime (gamma1 = 1.5 > 1): seeded fit (1.5022, 0.4998).
    Random.seed!(20261112)
    xa2 = rand(da, 20_000)
    fa = fitWachter(xa2)
    @test fa.γ₁ ≈ 1.5 atol = 0.02
    @test fa.γ₂ ≈ 0.5 atol = 0.02
    # Degenerate / impossible spectra throw.
    @test_throws ArgumentError fitWachter(Float64[])
    @test_throws ArgumentError fitWachter([0.5, 1.2])
    @test_throws ArgumentError fitWachter(fill(0.5, 10))        # zero variance
    @test_throws ArgumentError fitWachter(zeros(10))            # single atom at 0
    @test_throws ArgumentError fitWachter([0.0, 1.0, 0.0, 1.0]) # Bernoulli bound
    @test_throws ArgumentError fitWachter([0.5, NaN])
end

@testset "Kesten-McKay law and regular graphs" begin
    @test_throws ArgumentError KestenMcKay(0)
    @test_throws ArgumentError KestenMcKay(1)
    @test_throws ArgumentError KestenMcKay(-3)
    @test KestenMcKay() == KestenMcKay(3)

    for d in 2:5
        law = KestenMcKay(d)
        @test mean(law) == 0.0
        @test var(law) == Float64(d)
        @test minimum(law) == -2 * sqrt(d - 1)
        @test maximum(law) == 2 * sqrt(d - 1)
        @test pdf(law, 0.0) ≈ sqrt(d - 1) / (π * d) atol = 1e-14
        @test pdf(law, 3.0 * sqrt(d - 1)) == 0.0
        @test cdf(law, 0.0) ≈ 0.5 atol = 1e-12
        @test cdf(law, -3.0 * sqrt(d - 1)) == 0.0
        @test cdf(law, 3.0 * sqrt(d - 1)) == 1.0
    end
    @test pdf(KestenMcKay(3), 0.0) ≈ sqrt(2) / (3π) atol = 1e-15
    @test cdf(KestenMcKay(3), 1.0) ≈ 0.6525935483 atol = 1e-9
    @test cdf(KestenMcKay(5), 1.0) ≈ 0.6276913953 atol = 1e-9

    # Moments of the density are the closed-walk counts on the
    # d-regular tree; checked by Simpson quadrature in x = a sin(theta)
    # against the density itself (calibration: errors <= 1.4e-12).
    function pdf_moment(d, k; n = 40_000)
        a = 2 * sqrt(d - 1)
        h = π / n
        s = 0.0
        for i in 0:n
            θ = -π / 2 + i * h
            x = a * sin(θ)
            w = (i == 0 || i == n) ? 1.0 : (isodd(i) ? 4.0 : 2.0)
            s += w * x^k * pdf(KestenMcKay(d), x) * a * cos(θ)
        end
        return s * h / 3
    end
    for d in 3:5
        @test pdf_moment(d, 2) ≈ d atol = 1e-8
        @test pdf_moment(d, 4) ≈ 2 * d^2 - d atol = 1e-8
        @test pdf_moment(d, 6) ≈ 5 * d^3 - 6 * d^2 + 2 * d atol = 1e-8
    end

    # d = 2 is the arcsine law on [-2, 2].
    for x in (-1.5, -0.7, 0.0, 0.3, 1.2, 1.9)
        @test pdf(KestenMcKay(2), x) ≈ 1 / (π * sqrt(4 - x^2)) atol = 1e-14
    end
    @test cdf(KestenMcKay(2), 1.0) ≈ 2 / 3 atol = 1e-11
    @test cdf(KestenMcKay(2), 0.5) ≈ 0.5 + asin(0.25) / π atol = 1e-11
    @test pdf(KestenMcKay(2), 2.0) == Inf
    @test pdf(KestenMcKay(2), -2.0) == Inf
    @test pdf(KestenMcKay(3), 2 * sqrt(2)) == 0.0
    @test pdf(KestenMcKay(3), -2 * sqrt(2)) == 0.0

    # Large d: sqrt(d) * rho_d(sqrt(d) x) -> semicircle density.
    let d = 1000
        xs = range(-1.9, 1.9, length = 761)
        superr = maximum(abs(sqrt(d) * pdf(KestenMcKay(d), sqrt(d) * x) -
                             sqrt(4 - x^2) / (2π)) for x in xs)
        @test superr < 1e-3  # calibration: 2.3e-4
    end

    # rand from the law (seeded; calibration mean +0.0007, var 2.9815).
    xs = rand(Random.Xoshiro(20261113), KestenMcKay(3), 20_000)
    @test all(abs.(xs) .<= 2 * sqrt(2))
    @test abs(mean(xs)) < 0.05
    @test abs(var(xs; corrected = false) - 3) < 0.15

    # randRegularGraph: exact regularity and the exact trivial
    # eigenvalue d, for the shipped (seeded) draws.
    for (n, d) in ((30, 2), (60, 3), (40, 4))
        A = randRegularGraph(Random.Xoshiro(7), n, d)
        @test issymmetric(A)
        @test all(diag(A) .== 0)
        @test all(x -> x in (0, 1), A)
        @test all(sum(A, dims = 2) .== d)
        @test eigmax(Symmetric(A)) ≈ d atol = 1e-8
    end
    @test_throws ArgumentError randRegularGraph(5, 3)   # n * d odd
    @test_throws ArgumentError randRegularGraph(4, 4)   # d > n - 1
    @test_throws ArgumentError randRegularGraph(4, -1)
    @test randRegularGraph(6, 0) == zeros(Int, 6, 6)
    @test all(sum(randRegularGraph(Random.Xoshiro(3), 10, 1), dims = 2) .== 1)

    # Bulk spectrum vs the law: pool the non-trivial eigenvalues
    # (lambda = d removed, one per graph here) over seeded graphs.
    # Bands set from calibration runs of exactly these configurations:
    # (200, 3): m2 dev -0.030, m4 dev -0.263, sup CDF distance 0.0053;
    # (120, 4): m2 dev -0.101, m4 dev -1.219, sup CDF distance 0.0117.
    for (n, d, R, seed, tol2, tol4, tolcdf) in (
            (200, 3, 25, 20261113, 0.15, 1.0, 0.02),
            (120, 4, 25, 20261114, 0.30, 3.0, 0.03))
        rng = Random.Xoshiro(seed)
        pooled = Float64[]
        for _ in 1:R
            A = randRegularGraph(rng, n, d)
            ev = eigvals(Symmetric(A))
            k = count(x -> abs(x - d) < 1e-6, ev)
            @test k >= 1
            append!(pooled, ev[1:end-k])
        end
        sort!(pooled)
        m = length(pooled)
        @test abs(mean(pooled .^ 2) - d) < tol2
        @test abs(mean(pooled .^ 4) - (2 * d^2 - d)) < tol4
        grid = range(-2 * sqrt(d - 1), 2 * sqrt(d - 1), length = 41)
        supdist = maximum(abs(count(y -> y <= x, pooled) / m -
                              cdf(KestenMcKay(d), x)) for x in grid)
        @test supdist < tolcdf
    end
end

@testset "Spacing and transformations" begin
    @test wignersurmise(2) ≈ 0.1357605281502967
    @test wignersurmise(2, beta=2) ≈ 0.07962814352725955
    E = sort(randn(50))
    @test length(unfoldedSpacings(E)) == 49
    @test numberVariance(float.(collect(1:20)), 2.0) >= 0
    # Adjacent gap ratios: exact deterministic anchors
    @test gapRatios([0.0, 1.0, 3.0, 4.0]) == [0.5, 0.5]
    @test gapRatios([3.0, 0.0, 4.0, 1.0]) == [0.5, 0.5]  # sorts internally
    @test gapRatios(float.(collect(1:10))) == ones(8)    # equal spacings
    @test gapRatios([0.0, 0.0, 0.0, 1.0]) == [0.0, 0.0]  # degenerate pair -> 0
    @test meanGapRatio([0.0, 1.0, 3.0, 4.0]) == 0.5
    @test_throws ArgumentError gapRatios([1.0, 2.0])
    @test_throws ArgumentError gapRatios([1.0, NaN, 3.0])
    Ecopy = [3.0, 0.0, 4.0, 1.0]
    gapRatios(Ecopy)
    @test Ecopy == [3.0, 0.0, 4.0, 1.0]  # input not mutated
    # Seeded calibration against the Atas et al. (2013) anchors:
    # Poisson 2 log 2 - 1 = 0.3863, GOE 0.5307, GUE 0.5996 (bulk values;
    # finite spectra sit slightly above, bands set from the prototype run)
    grng = MersenneTwister(20261123)
    @test abs(meanGapRatio(rand(grng, 4000)) - (2 * log(2) - 1)) < 0.02
    for (beta, anchor) in ((1, 0.5307), (2, 0.5996))
        pooled = Float64[]
        for _ in 1:40
            bulk = rand(grng, BetaHermite(beta, 120))[21:100]
            append!(pooled, gapRatios(bulk))
        end
        @test abs(sum(pooled) / length(pooled) - anchor) < 0.02
    end
    # fitGapRatioBeta: surmise-mean inversion (Atas et al. 2013).
    # Deterministic anchors: <r> = 0.5 inverts to beta ≈ 0.63 (prototype);
    # equal spacings give <r> = 1, reached only as beta -> Inf (cap 64).
    @test abs(fitGapRatioBeta([0.0, 1.0, 3.0, 4.0]) - 0.63) < 0.05
    @test fitGapRatioBeta(float.(collect(1:10))) == 64.0
    @test_throws ArgumentError fitGapRatioBeta([1.0, 2.0])
    # Seeded calibration (bands from the 2026-11-24 prototype run):
    # Poisson spectra clamp to 0; a BetaHermite(2) bulk spectrum
    # recovers beta within the surmise's systematic bias.
    @test fitGapRatioBeta(rand(MersenneTwister(20261124), 4000)) == 0.0
    brng = MersenneTwister(20261124)
    bspect = rand(brng, BetaHermite(2, 300))[61:240]
    @test abs(fitGapRatioBeta(bspect) - 2) < 0.8
    # fitGapRatioBetaCI: block bootstrap over the spacing sequence.
    # Deterministic anchors: equal spacings collapse onto the cap;
    # argument validation; seeded reproducibility under a fixed rng.
    ci_flat = fitGapRatioBetaCI(float.(collect(1:50)); rng = MersenneTwister(1), nboot = 50)
    @test ci_flat.beta == 64.0 && ci_flat.lo == 64.0 && ci_flat.hi == 64.0
    @test_throws ArgumentError fitGapRatioBetaCI(bspect; level = 1.5)
    @test_throws ArgumentError fitGapRatioBetaCI(bspect; nboot = 5)
    @test_throws ArgumentError fitGapRatioBetaCI([1.0, 2.0])
    ci1 = fitGapRatioBetaCI(bspect; rng = MersenneTwister(20261125), nboot = 200)
    ci2 = fitGapRatioBetaCI(bspect; rng = MersenneTwister(20261125), nboot = 200)
    @test ci1 == ci2
    @test ci1.lo <= ci1.beta <= ci1.hi
    @test ci1.lo <= 2 <= ci1.hi  # seeded BetaHermite(2) bulk: band covers the truth
    @test ci1.blocklength == max(2, round(Int, sqrt(length(bspect) - 1)))
    @test ci1.method === :percentile
    # fitGapRatioBetaCI method=:bca — BCa band (Efron 1987): same bootstrap
    # replicates, levels adjusted by z0 and the block-jackknife acceleration.
    # Calibration before bands (2026-11-26 prototype, 20 trials/config,
    # nboot=400): bulk 180 — BCa 18/20 (beta=1), 17/20 (beta=2);
    # bulk 100 — BCa 19/20 at both betas; comparable to percentile.
    cib_flat = fitGapRatioBetaCI(float.(collect(1:50)); method = :bca,
                                 rng = MersenneTwister(1), nboot = 50)
    @test cib_flat.beta == 64.0 && cib_flat.lo == 64.0 && cib_flat.hi == 64.0
    @test_throws ArgumentError fitGapRatioBetaCI(bspect; method = :studentized)
    cib1 = fitGapRatioBetaCI(bspect; method = :bca, rng = MersenneTwister(20261125), nboot = 200)
    cib2 = fitGapRatioBetaCI(bspect; method = :bca, rng = MersenneTwister(20261125), nboot = 200)
    @test cib1 == cib2
    @test cib1.method === :bca
    @test cib1.lo <= cib1.beta <= cib1.hi
    @test cib1.lo <= 2 <= cib1.hi  # same seeded spectrum: BCa band covers the truth
    # BCa and percentile share the replicate stream, so on this spectrum
    # the bands are close (both centred on the same bootstrap distribution).
    @test abs(cib1.lo - ci1.lo) < 0.5 && abs(cib1.hi - ci1.hi) < 0.5
    # fitGapRatioBetaDist: full-distribution (surmise likelihood) fit.
    # Anchors: the two-ratio toy [0.5, 0.5] maximizes the surmise
    # likelihood at beta ≈ 2.32; equal spacings push beta to the cap;
    # a Poisson spectrum sits at the beta = 0 boundary.
    @test abs(fitGapRatioBetaDist([0.0, 1.0, 3.0, 4.0]) - 2.32) < 0.05
    @test fitGapRatioBetaDist(float.(collect(1:10))) > 63.9
    @test_throws ArgumentError fitGapRatioBetaDist([1.0, 2.0])
    @test fitGapRatioBetaDist(rand(MersenneTwister(20261124), 4000)) < 0.01
    # Seeded calibration (2026-11-27, 100 trials/config, bulk = middle m
    # of BetaHermite(beta, 3m/2)): dist RMSE beat the mean inversion in
    # all 12 configs; pooled 0.412 vs 0.447. Same seeded spectrum as
    # the fitGapRatioBeta test above: recovers beta = 2 well inside
    # the mean estimator's tolerance.
    @test abs(fitGapRatioBetaDist(bspect) - 2) < 0.8
    # spectralRigidity: Dyson-Mehta Delta_3. Deterministic anchors:
    # on a perfect lattice every window has the same staircase, and
    # the closed form gives Delta_3(l) = (1/12)(1 - 1/l^2) exactly
    # (verified against an independent piecewise-integration
    # implementation to 3e-13 before these bands were set).
    lat = float.(collect(1:400))
    @test spectralRigidity(lat, 10.0) ≈ (1 / 12) * (1 - 1 / 100) atol = 1e-6
    @test spectralRigidity(lat, 20.0) ≈ (1 / 12) * (1 - 1 / 400) atol = 1e-6
    @test_throws ArgumentError spectralRigidity([1.0, 2.0], 1.0)
    @test_throws ArgumentError spectralRigidity([1.0:9.0..., NaN], 1.0)
    @test_throws ArgumentError spectralRigidity(lat, 0.0)
    @test_throws ArgumentError spectralRigidity(lat, -1.0)
    @test_throws ArgumentError spectralRigidity(lat, 500.0)  # beyond the span
    @test_throws ArgumentError spectralRigidity(fill(1.0, 20), 1.0)
    Ecopy2 = [3.0, 0.0, 4.0, 1.0, 8.0, 2.0, 5.0, 7.0, 6.0, 9.0]
    spectralRigidity(Ecopy2, 2.0)
    @test Ecopy2 == [3.0, 0.0, 4.0, 1.0, 8.0, 2.0, 5.0, 7.0, 6.0, 9.0]  # not mutated
    # Poisson anchor: Delta_3(l) = l / 15. Seeded draws of 6000 levels
    # landed within 3.5% of l / 15 at l = 10, 20, 30 (calibration
    # 2026-12-01); the band is set at 8%.
    prng = MersenneTwister(20261201)
    pois = sort(rand(prng, 6000)) .* 6000
    @test abs(spectralRigidity(pois, 20.0) - 20 / 15) < 0.08 * (20 / 15)
    # Gaussian anchors: Delta_3 grows only logarithmically, with
    # log-slope 1 / (beta pi^2). Seeded BetaHermite(n = 900) spectra
    # (calibration 2026-12-01, 8 spectra per beta): Delta_3(20) =
    # 0.297 +- 0.008 (beta = 1), 0.207 +- 0.005 (beta = 2); the
    # prototype's log-slopes over [10, 40] sat within 6% of
    # 1 / (beta pi^2). Bands are several sd wide and far from the
    # Poisson value 20 / 15 at the same l.
    g1 = rand(MersenneTwister(20261210), BetaHermite(1, 900))
    g2 = rand(MersenneTwister(20261210), BetaHermite(2, 900))
    @test abs(spectralRigidity(g1, 20.0) - 0.30) < 0.03
    @test abs(spectralRigidity(g2, 20.0) - 0.21) < 0.025
    @test spectralRigidity(g1, 20.0) > spectralRigidity(g2, 20.0)
    # Rigidity / number-variance curves over an L grid (2026-12-05):
    # one shared unfolding, exact agreement with the single-L calls.
    # Calibration before bands (prototype, seeded as above): Poisson
    # 6000 levels Δ₃/(L/15) = 0.998/0.984/0.992/0.996 at L = 5/10/20/30;
    # GOE900 log-slope (Δ₃(40)-Δ₃(10))/log 4 = 0.107 vs 1/π² = 0.101.
    Ls = [5.0, 10.0, 20.0, 30.0]
    curv = spectralRigidity(pois, Ls)
    @test curv.L == Ls && curv.poisson == Ls ./ 15
    @test curv.delta3 == [spectralRigidity(pois, l) for l in Ls]
    @test all(abs.(curv.delta3 ./ curv.poisson .- 1) .< 0.08)
    latc = spectralRigidity(lat, [5.0, 10.0, 20.0])
    @test latc.delta3 ≈ (1 / 12) .* (1 .- 1 ./ [25.0, 100.0, 400.0]) atol = 1e-6
    gc = spectralRigidity(g1, [10.0, 40.0])
    @test abs((gc.delta3[2] - gc.delta3[1]) / log(4) - 1 / pi^2) < 0.02
    @test_throws ArgumentError spectralRigidity(lat, Float64[])
    @test_throws ArgumentError spectralRigidity(lat, [10.0, -1.0])
    @test_throws ArgumentError spectralRigidity(lat, [10.0, NaN])
    @test_throws ArgumentError spectralRigidity(lat, [10.0, 500.0])
    @test_throws ArgumentError spectralRigidity([1.0, 2.0], [1.0])
    # numberVariance curve: shared unfolding, exact single-L agreement.
    # The small-lattice values are NOT pinned exactly: at n = 20 the
    # degree-10 fit is delicate and its last digits vary across Julia
    # / LAPACK builds (measured [1.2, 2.2], [1.2, 2.15] and [0.5, 1.0]
    # under the rescaled unfolding; the pre-fix raw unfolding gave
    # [1.7, 1.9]) — what is stable is the scale: a lattice's Sigma^2
    # stays O(1), far under the Poisson reference L itself.
    lat20 = float.(collect(1:20))
    nvc = numberVariance(copy(lat20), [2.0, 4.0])
    @test nvc.L == [2.0, 4.0] && nvc.poisson == [2.0, 4.0]
    @test nvc.sigma2 == [numberVariance(copy(lat20), 2.0), numberVariance(copy(lat20), 4.0)]
    @test all(0 .< nvc.sigma2 .< 3.0)
    @test_throws ArgumentError numberVariance(copy(lat20), Float64[])
    @test_throws ArgumentError numberVariance(copy(lat20), [2.0, 0.0])
    # numberVariance Poisson anchor at scale (fix 2026-12-06): the raw
    # unfolding returned Sigma^2 in the hundreds of thousands on this
    # spectrum; the rescaled unfolding reproduces Sigma^2(L) = L with
    # ratios 0.97/0.93/0.90/0.84 at L = 5/10/20/30 on Julia 1.13
    # (calibration prototype, seeded as the Delta_3 anchor above) and
    # 0.79 at L = 30 on Julia 1.10 — band 25% covers both.
    for l in [5.0, 10.0, 20.0, 30.0]
        @test abs(numberVariance(pois, l) / l - 1) < 0.25
    end
    # GOE separation at L = 20: Sigma^2 = 2.94 seeded (prototype),
    # far under the Poisson value at the same L.
    @test 0.5 < numberVariance(g1, 20.0) < 6.0
    @test numberVariance(g1, 20.0) < numberVariance(pois, 20.0) / 4
    @test_throws ArgumentError numberVariance(copy(lat20), 0.0)
    @test_throws ArgumentError numberVariance(copy(lat20), -1.0)
    @test_throws ArgumentError numberVariance(copy(lat20), NaN)
    Ecopy3 = [3.0, 0.0, 4.0, 1.0, 8.0, 2.0, 5.0, 7.0, 6.0, 9.0]
    numberVariance(Ecopy3, 2.0)
    @test Ecopy3 == [3.0, 0.0, 4.0, 1.0, 8.0, 2.0, 5.0, 7.0, 6.0, 9.0]  # not mutated
    # inverseParticipationRatio: exact deterministic anchors
    @test inverseParticipationRatio([1.0, 0.0, 0.0]) == 1.0
    @test inverseParticipationRatio(ones(4)) == 0.25
    @test inverseParticipationRatio([3.0, 4.0]) ≈ 0.5392 atol = 1e-12
    @test inverseParticipationRatio(3.7 .* [0.6, 0.8]) ≈ inverseParticipationRatio([0.6, 0.8])
    @test inverseParticipationRatio([1.0 + 0im, 0.0 + 0im]) == 1.0
    @test inverseParticipationRatio(ones(ComplexF64, 4) ./ 2) ≈ 0.25
    @test inverseParticipationRatio([1.0 0.0; 0.0 1.0; 0.0 0.0]) == [1.0, 1.0]
    @test inverseParticipationRatio(hcat(ones(4), [1.0, 0.0, 0.0, 0.0])) ≈ [0.25, 1.0]
    @test_throws ArgumentError inverseParticipationRatio(Float64[])
    @test_throws ArgumentError inverseParticipationRatio([0.0, 0.0])
    @test_throws ArgumentError inverseParticipationRatio([1.0, NaN])
    @test_throws ArgumentError inverseParticipationRatio([1.0, Inf])
    # Seeded Haar calibration (bands from the prototype, seed 20261208):
    # exact finite-n means are 3/(n+2) real and 2/(n+1) complex.
    irng = MersenneTwister(20261208)
    for (n, anchorv) in ((50, 3 / 52), (200, 3 / 202))
        vals = Float64[]
        for _ in 1:200
            Q = Matrix(qr(randn(irng, n, n)).Q)
            append!(vals, inverseParticipationRatio(Q))
        end
        @test abs(mean(vals) - anchorv) < 0.05 * anchorv
    end
    vals = Float64[]
    for _ in 1:200
        Q = Matrix(qr(randn(irng, ComplexF64, 50, 50)).Q)
        append!(vals, inverseParticipationRatio(Q))
    end
    @test abs(mean(vals) - 2 / 51) < 0.05 * (2 / 51)
    # GOE eigenvectors sit at the real Haar anchor.
    gvals = Float64[]
    for _ in 1:100
        A2 = randn(irng, 100, 100); A2 = (A2 + A2') / 2
        append!(gvals, inverseParticipationRatio(eigen(A2).vectors))
    end
    @test abs(mean(gvals) - 3 / 102) < 0.05 * (3 / 102)
    # participationEntropy: exact deterministic anchors
    @test participationEntropy([1.0, 0.0, 0.0]) == 0.0
    @test participationEntropy(ones(4)) ≈ log(4) atol = 1e-12
    @test participationEntropy([3.0, 4.0]) ≈ -(0.36 * log(0.36) + 0.64 * log(0.64)) atol = 1e-12
    @test participationEntropy(3.7 .* [0.6, 0.8]) ≈ participationEntropy([0.6, 0.8])
    @test participationEntropy([1.0 + 0im, 0.0 + 0im]) == 0.0
    @test participationEntropy(ones(ComplexF64, 4) ./ 2) ≈ log(4) atol = 1e-12
    @test participationEntropy([1.0 0.0; 0.0 1.0; 0.0 0.0]) == [0.0, 0.0]
    @test participationEntropy(hcat(ones(4), [1.0, 0.0, 0.0, 0.0])) ≈ [log(4), 0.0]
    @test_throws ArgumentError participationEntropy(Float64[])
    @test_throws ArgumentError participationEntropy([0.0, 0.0])
    @test_throws ArgumentError participationEntropy([1.0, NaN])
    @test_throws ArgumentError participationEntropy([1.0, Inf])
    # Seeded Haar calibration (bands from the prototype, seed 20261211):
    # exact finite-n means are psi(n/2+1)-psi(3/2) real, psi(n+1)-psi(2)
    # complex; numeric anchors 3.2023 / 4.5737 (real n=50/200), 3.4992
    # (complex n=50), 3.8855 (GOE n=100).
    prng = MersenneTwister(20261211)
    for (n, anchorv) in ((50, 3.202252538873397), (200, 4.5736718787595105))
        vals = Float64[]
        for _ in 1:200
            Q = Matrix(qr(randn(prng, n, n)).Q)
            append!(vals, participationEntropy(Q))
        end
        @test abs(mean(vals) - anchorv) < 0.02 * anchorv
    end
    vals = Float64[]
    for _ in 1:200
        Q = Matrix(qr(randn(prng, ComplexF64, 50, 50)).Q)
        append!(vals, participationEntropy(Q))
    end
    @test abs(mean(vals) - 3.499205338329425) < 0.02 * 3.499205338329425
    gvals = Float64[]
    for _ in 1:100
        A2 = randn(prng, 100, 100); A2 = (A2 + A2') / 2
        append!(gvals, participationEntropy(eigen(A2).vectors))
    end
    @test abs(mean(gvals) - 3.885499699449315) < 0.02 * 3.885499699449315
    # renyiParticipationEntropy: exact deterministic anchors and the
    # exact per-vector identities S_1 == participationEntropy,
    # S_2 == -log(IPR), S_0 == log(support size).
    rv = [0.3, -0.5, 0.8, 0.1, 0.0]
    @test renyiParticipationEntropy([1.0, 0.0, 0.0], 2.0) == 0.0
    @test renyiParticipationEntropy(rv, 0) ≈ log(4)
    @test renyiParticipationEntropy(rv, 1) ≈ participationEntropy(rv)
    @test renyiParticipationEntropy(rv, 2) ≈ -log(inverseParticipationRatio(rv))
    @test renyiParticipationEntropy(ones(7), 0.5) ≈ log(7) atol = 1e-12
    @test renyiParticipationEntropy(ones(7), 3) ≈ log(7) atol = 1e-12
    @test renyiParticipationEntropy(3.7 .* rv, 1.5) ≈ renyiParticipationEntropy(rv, 1.5)
    @test issorted([renyiParticipationEntropy(rv, q) for q in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0)], rev = true)
    @test renyiParticipationEntropy([1.0 + 0im, 0.0 + 0im], 1.5) == 0.0
    @test renyiParticipationEntropy(hcat(ones(4), [1.0, 0.0, 0.0, 0.0]), 2) ≈ [log(4), 0.0]
    @test_throws ArgumentError renyiParticipationEntropy(Float64[], 1.5)
    @test_throws ArgumentError renyiParticipationEntropy([0.0, 0.0], 1.5)
    @test_throws ArgumentError renyiParticipationEntropy([1.0, NaN], 1.5)
    @test_throws ArgumentError renyiParticipationEntropy([1.0, 1.0], -0.5)
    @test_throws ArgumentError renyiParticipationEntropy([1.0, 1.0], Inf)
    @test_throws ArgumentError renyiParticipationEntropy([1.0, 1.0], NaN)
    # Seeded Haar calibration (bands from the prototype, seed 20261213):
    # E[sum w^q] matched its exact Dirichlet Gamma anchors to <= 0.1%
    # at q = 0.5/1.5/3; mean S_q anchors 3.4692/3.0149/2.6736 (real
    # n=50), 4.8489/4.3727/3.9834 (real n=200), 3.6750/3.3577/3.0745
    # (complex n=50).
    rrng = MersenneTwister(20261213)
    for (n, anchors) in ((50, (3.4692, 3.0149, 2.6736)), (200, (4.8489, 4.3727, 3.9834)))
        for (q, anchorv) in zip((0.5, 1.5, 3.0), anchors)
            vals = Float64[]
            for _ in 1:100
                Q = Matrix(qr(randn(rrng, n, n)).Q)
                append!(vals, renyiParticipationEntropy(Q, q))
            end
            @test abs(mean(vals) - anchorv) < 0.02 * anchorv
        end
    end
    for (q, anchorv) in zip((0.5, 1.5, 3.0), (3.6750, 3.3577, 3.0745))
        vals = Float64[]
        for _ in 1:100
            Q = Matrix(qr(randn(rrng, ComplexF64, 50, 50)).Q)
            append!(vals, renyiParticipationEntropy(Q, q))
        end
        @test abs(mean(vals) - anchorv) < 0.02 * anchorv
    end
    # porterThomasTest: exact deterministic anchors (D against the
    # Porter-Thomas CDF, from the prototype): a flat real vector has
    # every y_i = 1, so D = F_chi1(1) = 0.6827; flat complex
    # D = 1 - exp(-1) = 0.6321; a coordinate vector has D = 1 - 1/n.
    # Both extremes sit at the Monte Carlo p-value floor 1/(nboot+1).
    pt_rng = MersenneTwister(20261217)
    rflat = porterThomasTest(ones(50); nboot = 400, rng = pt_rng)
    @test rflat.statistic ≈ 0.682689492137086 atol = 1e-12
    @test rflat.pvalue == 1 / 401
    @test rflat.nboot == 400
    @test porterThomasTest(ones(ComplexF64, 50); nboot = 400, rng = pt_rng).statistic ≈
        1 - exp(-1) atol = 1e-12
    rcoord = porterThomasTest([1.0; zeros(49)]; nboot = 400, rng = pt_rng)
    @test rcoord.statistic ≈ 1 - 1 / 50 atol = 1e-12
    @test rcoord.pvalue == 1 / 401
    # Scale invariance and the matrix (per-column) form.
    @test porterThomasTest(3.7 .* ones(50); nboot = 400, rng = pt_rng).statistic ≈
        rflat.statistic
    @test porterThomasTest(hcat(ones(50), [1.0; zeros(49)]); nboot = 400, rng = pt_rng) isa
        Vector{<:NamedTuple}
    @test_throws ArgumentError porterThomasTest(ones(7))
    @test_throws ArgumentError porterThomasTest(zeros(50))
    @test_throws ArgumentError porterThomasTest([ones(49); NaN])
    @test_throws ArgumentError porterThomasTest(ones(50); nboot = 50)
    # Seeded null calibration (bands from the phase-2 prototype, seed
    # 20261217: mean p 0.47-0.51, rejection @0.05 in 0.037-0.060 over
    # 300 outer reps at n=50/100): 100 Haar vectors at n=60, nboot=400
    # — mean p-value near 1/2, rejection count at 0.05 in a generous
    # band around the nominal 5.
    ps = Float64[]
    for _ in 1:100
        push!(ps, porterThomasTest(randn(pt_rng, 60); nboot = 400, rng = pt_rng).pvalue)
    end
    @test 0.35 < mean(ps) < 0.65
    @test count(<(0.05), ps) <= 12
    psc = Float64[]
    for _ in 1:100
        push!(psc, porterThomasTest(randn(pt_rng, ComplexF64, 60); nboot = 400, rng = pt_rng).pvalue)
    end
    @test 0.35 < mean(psc) < 0.65
    @test count(<(0.05), psc) <= 12
    # Power anchor: vectors supported on half their coordinates
    # rejected at rate 1.00 in the prototype.
    ph = Float64[]
    for _ in 1:20
        v = randn(pt_rng, 60); v[31:60] .= 0
        push!(ph, porterThomasTest(v; nboot = 400, rng = pt_rng).pvalue)
    end
    @test count(<(0.05), ph) >= 18
    # pooledPorterThomasTest: deterministic anchors. A flat matrix
    # has every pooled y = 1, so the pooled D equals the flat-vector
    # D; a matrix whose every column is the same coordinate vector
    # pools to the coordinate distribution, D = 1 - 1/n. Both sit at
    # the p-value floor.
    ppt_rng = MersenneTwister(20261218)
    pflat = pooledPorterThomasTest(ones(50, 10); nboot = 400, rng = ppt_rng)
    @test pflat.statistic ≈ 0.682689492137086 atol = 1e-12
    @test pflat.pvalue == 1 / 401
    @test pflat.nboot == 400
    @test pooledPorterThomasTest(ones(ComplexF64, 50, 10); nboot = 400, rng = ppt_rng).statistic ≈
        1 - exp(-1) atol = 1e-12
    Vcoord = repeat([1.0; zeros(49)], 1, 10)
    pcoord = pooledPorterThomasTest(Vcoord; nboot = 400, rng = ppt_rng)
    @test pcoord.statistic ≈ 1 - 1 / 50 atol = 1e-12
    @test pcoord.pvalue == 1 / 401
    # Per-column scale invariance.
    @test pooledPorterThomasTest(ones(50, 10) .* (1:10)'; nboot = 400, rng = ppt_rng).statistic ≈
        pflat.statistic
    @test_throws ArgumentError pooledPorterThomasTest(ones(7, 4))
    @test_throws ArgumentError pooledPorterThomasTest(ones(50, 1))
    @test_throws ArgumentError pooledPorterThomasTest(ones(10, 20))
    @test_throws ArgumentError pooledPorterThomasTest(zeros(50, 10))
    @test_throws ArgumentError pooledPorterThomasTest([ones(49, 10); fill(NaN, 1, 10)])
    @test_throws ArgumentError pooledPorterThomasTest(ones(50, 10); nboot = 50)
    # Seeded null calibration over whole Haar matrices (the
    # statistic-choice study: both candidate statistics calibrated,
    # fresh null rejection 0.038-0.052 at the nominal 0.05 level):
    # mean p-value near 1/2, rejection count in a generous band.
    pps = Float64[]
    for _ in 1:60
        Q = Matrix(qr(randn(ppt_rng, 30, 30)).Q)
        push!(pps, pooledPorterThomasTest(Q; nboot = 400, rng = ppt_rng).pvalue)
    end
    @test 0.35 < mean(pps) < 0.65
    @test count(<(0.05), pps) <= 8
    ppsc = Float64[]
    for _ in 1:40
        Q = Matrix(qr(randn(ppt_rng, ComplexF64, 30, 30)).Q)
        push!(ppsc, pooledPorterThomasTest(Q; nboot = 400, rng = ppt_rng).pvalue)
    end
    @test 0.35 < mean(ppsc) < 0.65
    @test count(<(0.05), ppsc) <= 6
    # Power anchor: a matrix supported on half its rows in every
    # column is rejected decisively.
    Vh = randn(ppt_rng, 60, 60); Vh[31:60, :] .= 0
    @test pooledPorterThomasTest(Vh; nboot = 400, rng = ppt_rng).pvalue < 0.05
    A = randHermitian(6)
    R = Resolvent(A)
    @test R(0.5 + 0.1im) * (A - (0.5 + 0.1im) * I) ≈ I atol = 1e-8
    @test (1 ± 0.5) == [0.5, 1.5]
end

@testset "Sampling" begin
    A = rand(3, 4)
    B = rand(4, 2)
    S = randSampling(A, B, k=2)
    @test size(S) == (4, 2)
end

@testset "Spiked covariance / BBP" begin
    γ = 0.5
    @test bbpThreshold(γ) ≈ 1 + sqrt(γ)
    @test spikeLocation(4.0, γ) ≈ 4 * (1 + γ / 3)
    @test spikeOverlap(4.0, γ) ≈ (1 - γ / 9) / (1 + γ / 3)
    @test estimateSpike(spikeLocation(4.0, γ), γ) ≈ 4.0 atol = 1e-10
    # Subcritical spike: sticks to the bulk edge, zero overlap, no Gaussian variance.
    @test spikeLocation(1.3, γ) ≈ (1 + sqrt(γ))^2
    @test spikeOverlap(1.3, γ) == 0.0
    @test isnan(spikeVariance(1.3, γ, 400))
    @test spikeVariance(4.0, γ, 400) ≈ 2 * 16 * (1 - γ / 9) / 400
    # Rectangular case.
    @test svdThreshold(0.25) ≈ 0.25^0.25
    @test svdSpikeLocation(2.0, 0.25) ≈ sqrt(5 * (1 + 0.25 / 4))
    @test collect(svdSpikeOverlaps(2.0, 0.25)) ≈ [(16 - 0.25) / (4 * 4.25), (16 - 0.25) / (4 * 5)]
    @test svdSpikeOverlaps(0.5, 0.25) == (0.0, 0.0)
    # Simulation: outlier location within fluctuation scale; subcritical sticks near edge.
    S = randSpikedCovariance(200, 400, [4.0])
    @test abs(eigmax(S) - spikeLocation(4.0, γ)) < 3.5 * sqrt(spikeVariance(4.0, γ, 400))
    S2 = randSpikedCovariance(200, 400, [1.3])
    @test eigmax(S2) < (1 + sqrt(γ))^2 + 0.35
end

@testset "Spiked covariance / general H" begin
    t2, w2 = [1.0, 4.0], [0.5, 0.5]
    # Anchor 1: H = delta_1 and H = delta_{sigma^2} reduce to the
    # scalar layer. Calibrated 2026-11-13: agreement at rounding
    # error (<= 5e-16 relative) across gamma in {0.1,...,4} before
    # these bands were set.
    for γ in (0.25, 0.5, 1.0, 2.0), σ2 in (1.0, 2.5)
        σ = sqrt(σ2)
        @test bbpThreshold([σ2], [1.0], γ) ≈ bbpThreshold(γ; σ) atol = 1e-10
        for l in σ2 .* (1.2, 2.0, 4.0, 8.0)
            @test spikeLocation(l, [σ2], [1.0], γ) ≈ spikeLocation(l, γ; σ) atol = 1e-10
            @test spikeOverlap(l, [σ2], [1.0], γ) ≈ spikeOverlap(l, γ; σ) atol = 1e-10
        end
        @test estimateSpike(spikeLocation(6 * σ2, γ; σ), [σ2], [1.0], γ) ≈ 6 * σ2 atol = 1e-8
    end
    # Anchor 2: two-point H, closed forms. psi(10) = 10 * 43/36 and
    # the overlap is 287/387 exactly; the threshold and the stuck
    # location (the bulk edge) are pinned to the calibrated values,
    # and the edge agrees with the Silverstein critical values.
    γ = 0.5
    lc = bbpThreshold(t2, w2, γ)
    @test lc ≈ 6.010035004366989 atol = 1e-9
    @test spikeLocation(2.0, t2, w2, γ) ≈ 9.29994995023861 atol = 1e-9
    @test spikeLocation(2.0, t2, w2, γ) ≈
          RandomMatrix._silverstein_edges(t2, w2, γ)[end] atol = 1e-9
    @test spikeLocation(lc, t2, w2, γ) ≈ 9.29994995023861 atol = 1e-9
    @test spikeOverlap(2.0, t2, w2, γ) == 0.0
    @test dTransform(10.0, t2, w2, γ) ≈ 430 / 36 atol = 1e-12
    @test spikeLocation(10.0, t2, w2, γ) ≈ 430 / 36 atol = 1e-12
    @test spikeOverlap(10.0, t2, w2, γ) ≈ 287 / 387 atol = 1e-12
    @test estimateSpike(430 / 36, t2, w2, γ) ≈ 10.0 atol = 1e-8
    @test estimateSpike(9.0, t2, w2, γ) ≈ lc atol = 1e-9
    # Input forms: FreeMeasure delegates to nodes/weights (exact);
    # a Distributions law is its quantile grid (exact same path).
    μ = discreteLaw(t2, w2)
    @test bbpThreshold(μ, γ) == lc
    @test spikeLocation(10.0, μ, γ) == spikeLocation(10.0, t2, w2, γ)
    @test spikeOverlap(10.0, μ, γ) == spikeOverlap(10.0, t2, w2, γ)
    @test estimateSpike(430 / 36, μ, γ) == estimateSpike(430 / 36, t2, w2, γ)
    @test dTransform(10.0, μ, γ) == dTransform(10.0, t2, w2, γ)
    U = Uniform(0.5, 2.5)
    qpts = quantile.(Ref(U), [(i - 0.5) / 401 for i in 1:401])
    @test spikeLocation(8.0, U, γ) == spikeLocation(8.0, qpts, fill(1.0, 401), γ)
    @test bbpThreshold(U, γ) == bbpThreshold(qpts, fill(1.0, 401), γ)
    # Errors.
    @test_throws ArgumentError dTransform(4.0, t2, w2, γ)
    @test_throws ArgumentError bbpThreshold([0.0], [1.0], γ)
    @test_throws ArgumentError bbpThreshold(t2, w2, 0.0)
    @test_throws ArgumentError spikeLocation(4.0, [-1.0], [1.0], γ)
    @test_throws ArgumentError spikeLocation(4.0, Float64[], Float64[], γ)
    @test_throws ArgumentError spikeLocation(4.0, [1.0, 2.0], [1.0], γ)
    # Anchor 3: formed-matrix simulation against the spread two-point
    # bulk. Bands from the 2026-11-13 calibration run (same seeds and
    # construction): supercritical location deviated -0.065, overlap
    # +0.004; the sub-threshold top eigenvalue centred 0.106 below the
    # edge (Tracy-Widom centring) with overlap 0.0004.
    function simtop(θ; reps=40)
        rng = MersenneTwister(20261113)
        p, n = 400, 800
        evals = vcat(fill(1.0, 200), fill(4.0, 199), [θ])
        Q = Matrix(qr(randn(rng, p, p)).Q)
        A = Q * Diagonal(sqrt.(evals)) * Q'
        u = Q[:, end]
        tops, ovs = Float64[], Float64[]
        for _ in 1:reps
            X = A * randn(rng, p, n) / sqrt(n)
            F = eigen(Symmetric(X * X'))
            push!(tops, F.values[end])
            push!(ovs, abs2(dot(F.vectors[:, end], u)))
        end
        return sum(tops) / reps, sum(ovs) / reps
    end
    θsup = 2.2 * lc
    mt, mo = simtop(θsup)
    @test abs(mt - spikeLocation(θsup, t2, w2, γ)) < 0.25
    @test abs(mo - spikeOverlap(θsup, t2, w2, γ)) < 0.03
    mt2, mo2 = simtop(2.0)
    bp = spikeLocation(2.0, t2, w2, γ)
    @test bp - 0.3 < mt2 < bp + 0.05
    @test mo2 < 0.02
end

@testset "Spiked MANOVA / BBP" begin
    γ₁, γ₂ = 0.5, 0.5
    ρ = sqrt(γ₁ + γ₂ - γ₁ * γ₂)
    x₋ = γ₂ * (γ₁ - ρ)^2 / (γ₁ + γ₂)^2
    x₊ = γ₂ * (γ₁ + ρ)^2 / (γ₁ + γ₂)^2
    @test manovaThreshold(γ₁, γ₂) ≈ (1 + ρ) / (1 - γ₂)
    # Supercritical upper spike: phi(6) = 16.5 and t = phi (γ₂ = γ₁),
    # so the MANOVA location is 16.5 / 17.5.
    @test manovaSpikeLocation(6.0, γ₁, γ₂) ≈ 16.5 / 17.5
    # The map is continuous at both critical values: it returns the
    # Wachter support edges.
    θ₊ = manovaThreshold(γ₁, γ₂)
    θ₋ = (1 - ρ) / (1 - γ₂)
    @test manovaSpikeLocation(θ₊, γ₁, γ₂) ≈ x₊ atol = 1e-12
    @test manovaSpikeLocation(θ₋, γ₁, γ₂) ≈ x₋ atol = 1e-12
    # Subcritical spikes stick to the nearer edge.
    @test manovaSpikeLocation(2.0, γ₁, γ₂) ≈ x₊
    @test manovaSpikeLocation(0.5, γ₁, γ₂) ≈ x₋
    # Supercritical lower spike, phi and the t/(1+t) map spelt out.
    λlow = 0.1 * (0.1 - 0.5) / (0.05 - 1)
    @test manovaSpikeLocation(0.1, γ₁, γ₂) ≈ λlow / (1 + λlow)
    # Asymmetric ratios, checked against the map spelt out.
    θ, a, b = 5.0, 0.25, 0.5
    λa = θ * (θ - 1 + a) / ((1 - b) * θ - 1)
    ta = (b / a) * λa
    @test manovaSpikeLocation(θ, a, b) ≈ ta / (1 + ta)
    @test manovaThreshold(a, b) ≈ (1 + sqrt(a + b - a * b)) / (1 - b)
    @test_throws ArgumentError manovaThreshold(0.5, 1.0)
    @test_throws ArgumentError manovaThreshold(0.0, 0.5)
    @test_throws ArgumentError manovaSpikeLocation(-1.0, γ₁, γ₂)
    # Fluctuation variance: deterministic anchors are the p-scaled
    # values from the DJO Prop. 11 formula, validated against
    # simulation grids before the bands were fixed (see the simulation
    # variance check at the end of this testset).
    @test manovaSpikeVariance(6.0, γ₁, γ₂, 100) * 100 ≈ 0.0058475635152019974 atol = 1e-12
    @test manovaSpikeVariance(0.1, γ₁, γ₂, 100) * 100 ≈ 0.0038577611830804938 atol = 1e-12
    @test manovaSpikeVariance(5.0, 0.25, 0.5, 200) * 200 ≈ 0.0017342138515128755 atol = 1e-12
    # Independent spelling of the formula for an asymmetric case:
    # Fisher variance from h = theta - 1, then the (g2/g1)/(1+t)^2
    # Jacobian of the map t -> t/(1+t), t = (g2/g1) phi.
    θv, a2, b2 = 4.0, 0.5, 0.25
    hv = θv - 1
    denv = (1 - b2) * θv - 1
    VFv = 2 * (a2 + b2 - a2 * b2) * hv^2 * θv^2 * (hv^2 - b2 * θv^2 - a2) / denv^4
    tv = (b2 / a2) * (θv * (θv - 1 + a2) / denv)
    @test manovaSpikeVariance(θv, a2, b2, 100) ≈ (b2 / a2)^2 / (1 + tv)^4 * VFv / 100 atol = 1e-14
    # Inside the critical window (and at its edges) there is no
    # Gaussian variance at the 1/p scale.
    @test isnan(manovaSpikeVariance(2.0, γ₁, γ₂, 100))
    @test isnan(manovaSpikeVariance(θ₊, γ₁, γ₂, 100))
    @test isnan(manovaSpikeVariance(θ₋, γ₁, γ₂, 100))
    # Complex data halves the variance; bad inputs throw.
    @test manovaSpikeVariance(6.0, γ₁, γ₂, 100; real=false) ≈
        manovaSpikeVariance(6.0, γ₁, γ₂, 100) / 2
    @test_throws ArgumentError manovaSpikeVariance(-1.0, γ₁, γ₂, 100)
    @test_throws ArgumentError manovaSpikeVariance(6.0, 0.5, 1.0, 100)
    @test_throws ArgumentError manovaSpikeVariance(6.0, γ₁, γ₂, 0)
    # Simulation: eigenvalues of (A + B)^{-1} A with A ~ W_p(Σ, n₁),
    # Σ = diag(θ, 1, ..., 1), B ~ W_p(I, n₂).
    function manova_eigs(θ, p, n₁, n₂)
        G = randn(n₁, p)
        G[:, 1] .*= sqrt(θ)
        A = Matrix(Symmetric(G' * G))
        H = randn(n₂, p)
        B = Matrix(Symmetric(H' * H))
        C = cholesky(Symmetric(A + B))
        M = (C.L \ A) / C.U
        return eigvals(Symmetric((M + M') / 2))
    end
    avg = xs -> sum(xs) / length(xs)  # Statistics is loaded further down this file
    p, n₁, n₂, reps = 100, 200, 200, 6
    top = [maximum(manova_eigs(6.0, p, n₁, n₂)) for _ in 1:reps]
    @test avg(top) ≈ manovaSpikeLocation(6.0, γ₁, γ₂) atol = 0.02
    stuck = [maximum(manova_eigs(2.0, p, n₁, n₂)) for _ in 1:reps]
    @test x₊ - 0.06 < avg(stuck) < x₊ + 0.05
    bot = [minimum(manova_eigs(0.1, p, n₁, n₂)) for _ in 1:reps]
    @test avg(bot) ≈ manovaSpikeLocation(0.1, γ₁, γ₂) atol = 0.015
    # Simulation: empirical variance of the outlier against
    # manovaSpikeVariance, both sides of the window. The band is
    # generous (120 reps; the 2026-11-06 calibration grids at
    # p = 100-200 with 300-1500 reps gave ratios 0.86-1.10 across
    # nine (theta, g1, g2) points, Fisher and MANOVA scales alike).
    empvar(xs) = (m = avg(xs); sum((xs .- m) .^ 2) / (length(xs) - 1))
    p₂, n₃ = 80, 160
    tops = [maximum(manova_eigs(6.0, p₂, n₃, n₃)) for _ in 1:120]
    @test 0.45 < empvar(tops) / manovaSpikeVariance(6.0, γ₁, γ₂, p₂) < 2.0
    bots = [minimum(manova_eigs(0.1, p₂, n₃, n₃)) for _ in 1:120]
    @test 0.45 < empvar(bots) / manovaSpikeVariance(0.1, γ₁, γ₂, p₂) < 2.0
end

@testset "Spiked Wigner / BBP" begin
    # Exact algebra: threshold sigma, location theta + sigma^2/theta,
    # overlap 1 - sigma^2/theta^2, estimator inverting the location map.
    @test wignerThreshold() == 1.0
    @test wignerThreshold(; σ=2.0) == 2.0
    @test wignerSpikeLocation(2.0) ≈ 2.5
    @test wignerSpikeLocation(-2.0) ≈ -2.5
    @test wignerSpikeLocation(3.0; σ=2.0) ≈ 3 + 4 / 3
    @test wignerSpikeOverlap(2.0) ≈ 0.75
    @test wignerSpikeOverlap(-3.0) ≈ 1 - 1 / 9
    @test wignerSpikeOverlap(2.0; σ=0.5) ≈ 1 - 0.25 / 4
    for σ in (0.5, 1.0, 2.0), θ in (1.2σ, 1.5σ, 2σ, 3σ, 10σ, -1.5σ, -3σ)
        @test wignerEstimateSpike(wignerSpikeLocation(θ; σ); σ) ≈ θ atol = 1e-12
    end
    # Continuity at the transition: the location map reaches the edge.
    @test wignerSpikeLocation(1.0) == 2.0
    @test wignerSpikeLocation(-1.0) == -2.0
    @test wignerSpikeLocation(1.0 + 1e-9) ≈ 2.0 atol = 1e-6
    @test wignerSpikeOverlap(1.0) == 0.0
    # Subcritical spike: sticks to the nearer edge, zero overlap, the
    # estimator returns the threshold, no Gaussian variance.
    @test wignerSpikeLocation(0.7) == 2.0
    @test wignerSpikeLocation(-0.7) == -2.0
    @test wignerSpikeLocation(0.0) == 2.0
    @test wignerSpikeOverlap(0.7) == 0.0
    @test wignerEstimateSpike(1.9) == 1.0
    @test wignerEstimateSpike(-1.9) == -1.0
    @test wignerEstimateSpike(0.0) == 1.0
    @test isnan(wignerSpikeVariance(0.7, 400))
    @test isnan(wignerSpikeVariance(1.0, 400))
    @test_throws ArgumentError wignerThreshold(; σ=0.0)
    @test_throws ArgumentError wignerSpikeLocation(2.0; σ=-1.0)
    @test_throws ArgumentError wignerSpikeVariance(2.0, 0)
    @test_throws ArgumentError randSpikedWigner(3, [1.0, 2.0, 3.0])
    # Fluctuation variance: Gaussian anchors (CDF 2009, Thm. 2.3):
    # Var = c sigma^2 (1 - sigma^2/theta^2) / n, c = 2 real, 1 complex.
    @test wignerSpikeVariance(2.0, 400) ≈ 2 * (1 - 1 / 4) / 400
    @test wignerSpikeVariance(2.0, 400; real=false) ≈ (1 - 1 / 4) / 400
    @test wignerSpikeVariance(3.0, 100; σ=2.0) ≈ 2 * 4 * (1 - 4 / 9) / 100
    @test wignerSpikeVariance(-2.0, 400) ≈ wignerSpikeVariance(2.0, 400)
    # The m4 (Thm. 2.2) path reduces exactly to the Gaussian formula at
    # the Gaussian fourth moment, and separates from it for Rademacher
    # entries (m4 = sigma^4): at theta = 2, sigma = 1 the coordinate-
    # direction variance is 1.21875 / n against the Gaussian 1.5 / n,
    # confirmed by simulation in calibration (empirical 1.184, n = 300,
    # 1000 reps).
    @test wignerSpikeVariance(2.0, 400; m4=3.0) ≈ wignerSpikeVariance(2.0, 400)
    @test wignerSpikeVariance(2.0, 400; real=false, m4=2.0) ≈
        wignerSpikeVariance(2.0, 400; real=false)
    @test wignerSpikeVariance(2.0, 1; m4=1.0) ≈ 1.21875
    @test wignerSpikeVariance(2.0, 1; m4=1.0) < wignerSpikeVariance(2.0, 1)
    # Sampler shape and symmetry.
    M = randSpikedWigner(50, [2.0])
    @test M isa Symmetric
    @test size(M) == (50, 50)
    # Simulation (calibration 2026-11-13, seed 20261113: location biases
    # <= 0.006 and overlaps within 0.01 at n = 400; bands are several
    # fluctuation scales wide, in the style of the covariance testset).
    S = randSpikedWigner(400, [2.0])
    @test abs(eigmax(S) - wignerSpikeLocation(2.0)) < 3.5 * sqrt(wignerSpikeVariance(2.0, 400))
    Sneg = randSpikedWigner(400, [-2.0])
    @test abs(eigmin(Sneg) - wignerSpikeLocation(-2.0)) < 3.5 * sqrt(wignerSpikeVariance(-2.0, 400))
    # Subcritical spike sticks to the edge within a few TW scales
    # (calibration max over 200 reps at n = 400 was 2.041).
    S2 = randSpikedWigner(400, [0.7])
    @test eigmax(S2) < 2.0 + 0.15
    # Empirical variance of the outlier against wignerSpikeVariance
    # (band in the style of the MANOVA testset; calibration at n = 400,
    # 300 reps gave the ratio 0.88).
    wempvar(xs) = (m = sum(xs) / length(xs); sum((xs .- m) .^ 2) / (length(xs) - 1))
    tops = [eigmax(randSpikedWigner(200, [2.0])) for _ in 1:120]
    @test 0.45 < wempvar(tops) / wignerSpikeVariance(2.0, 200) < 2.0
end

using Statistics: mean, std

@testset "Covariance cleaning" begin
    p, n = 300, 600
    γ = p / n
    X = randn(p, n) / sqrt(n)
    S = Symmetric(X * X')
    ev = eigvals(S)
    @test fitMarchenkoPastur(ev, γ) ≈ 1.0 atol = 0.06
    @test fitMarchenkoPastur(ev, γ; method=:median) ≈ 1.0 atol = 0.06
    # MP median across regimes: for gamma > 1 the law has an atom at 0 of
    # mass 1 - 1/gamma, so the median is 0 for gamma >= 2 and lies inside
    # the continuous part for 1 < gamma < 2. Check against an independent
    # midpoint-rule CDF of the density (plus the atom).
    function mp_cdf(γ, x)
        a, _ = RandomMatrix._mp_edges(γ, 1.0)
        atom = γ > 1 ? 1 - 1 / γ : 0.0
        x <= a && return atom
        d = MarchenkoPastur(γ, 1.0)
        npts = 100_000
        h = (x - a) / npts
        return atom + h * sum(pdf(d, a + (i - 0.5) * h) for i in 1:npts)
    end
    for γm in (0.25, 0.5, 1.0, 1.5)
        @test mp_cdf(γm, RandomMatrix._mp_median(γm)) ≈ 0.5 atol = 2e-3
    end
    @test RandomMatrix._mp_median(2.0) == 0.0
    @test RandomMatrix._mp_median(3.0) == 0.0
    # Median matching at gamma = 1 (previously sigma^2 = Inf) and in (1, 2).
    X1 = randn(500, 500) / sqrt(500)
    ev1 = eigvals(Symmetric(X1 * X1'))
    @test fitMarchenkoPastur(ev1, 1.0; method=:median) ≈ 1.0 atol = 0.08
    X2 = randn(600, 400) / sqrt(400)
    ev2 = eigvals(Symmetric(X2 * X2'))
    @test fitMarchenkoPastur(ev2, 1.5; method=:median) ≈ 1.0 atol = 0.08
    @test_throws ArgumentError fitMarchenkoPastur(ev2, 2.5; method=:median)
    cl = clipEigenvalues(ev, γ)
    @test sum(cl) ≈ sum(ev) atol = 1e-8
    ξ = rieEigenvalues(ev, γ)
    @test abs(mean(ξ) - 1) < 0.10
    @test std(ξ) < 0.13
    # Spiked population: losses ordered sample > clip > RIE, RIE near oracle.
    d = vcat([6.0, 3.0], fill(1.5, 48), fill(0.7, p - 50))
    Q = Matrix(qr(randn(p, p)).Q)
    Σ = Symmetric(Q * Diagonal(d) * Q')
    X2 = Q * Diagonal(sqrt.(d)) * Q' * randn(p, n) / sqrt(n)
    S2 = Symmetric(X2 * X2')
    F = eigen(S2)
    ora = [dot(F.vectors[:, i], Σ * F.vectors[:, i]) for i in 1:p]
    loss(M) = sum(abs2, M - Σ)
    Srie = F.vectors * Diagonal(rieEigenvalues(F.values, γ)) * F.vectors'
    Sora = F.vectors * Diagonal(ora) * F.vectors'
    Sclip = cleanCovariance(Matrix(S2), n; method=:clip)
    @test loss(Srie) < loss(Matrix(Sclip)) < loss(Matrix(S2))
    @test loss(Srie) < 1.6 * loss(Sora)
    # RIE bracketing of an isolated spike: xi < l < lambda.
    ξ2 = rieEigenvalues(F.values, γ)
    @test ξ2[end] < 6.0 < F.values[end]
    @test_throws ArgumentError cleanCovariance(Matrix(S2), div(n, 2) - 1; method=:rie)
end

@testset "Linear shrinkage (Ledoit-Wolf / OAS)" begin
    # Exact anchors on fixed data matrices (rows = variables, columns =
    # observations), computed independently in Python: a direct numpy
    # implementation of Ledoit & Wolf (2004) agreed with scikit-learn
    # 1.9.1's ledoit_wolf to <= 3e-16 on all three datasets (intensities
    # and matrices). The OAS anchors follow Chen et al. (2010) Eq. (23)
    # WITH the 2/p terms; scikit-learn's oas omits them (its docstring
    # says so) and gives 0.8792 / 1.0 / 0.9578 on datasets A / B / C
    # instead of the values below.
    XA = [1.2 -0.4 0.7 2.1 -1.3 0.3;
          0.5 1.8 -0.9 0.2 1.1 -0.6;
          -1.0 0.3 1.4 -0.2 0.8 1.9;
          0.9 -1.5 0.1 1.6 -0.7 0.4]
    @test ledoitWolfShrinkage(XA) ≈ 0.4106843530339546 atol = 1e-10
    @test oasShrinkage(XA) ≈ 0.7906303094510234 atol = 1e-10
    @test Matrix(ledoitWolf(XA)) ≈ [1.1155896627359558 -0.2799249323088716 -0.2570071015935254 0.5690169969038816;
                                    -0.2799249323088716 0.9212791980279846 -0.25929888466505996 -0.3251057985762684;
                                    -0.2570071015935254 -0.25929888466505996 0.9662963655045576 -0.17253852552839222;
                                    0.5690169969038816 -0.3251057985762684 -0.17253852552839222 1.0193347737315017] atol = 1e-10
    @test Matrix(oas(XA)) ≈ [1.0446928026739652 -0.09945060301076389 -0.0913084483783037 0.20215806787451182;
                             -0.09945060301076389 0.9756589630401777 -0.09212266384154968 -0.11550227928618544;
                             -0.0913084483783037 -0.09212266384154968 0.9916524810682246 -0.06129879273295037;
                             0.20215806787451182 -0.11550227928618544 -0.06129879273295037 1.0104957532176324] atol = 1e-10
    XB = [2.0 0.5 -1.0 1.5 0.0;
          -0.5 1.0 0.5 -1.5 2.0;
          1.0 -2.0 0.5 0.5 -1.0]
    @test ledoitWolfShrinkage(XB) ≈ 0.3850459032766104 atol = 1e-10
    @test oasShrinkage(XB) ≈ 0.9567736142588255 atol = 1e-10
    @test Matrix(ledoitWolf(XB)) ≈ [1.1964733991472363 -0.5104119002804134 0.22753301578765417;
                                    -0.5104119002804134 1.393258710098721 -0.5780568509199863;
                                    0.22753301578765417 -0.5780568509199863 1.270267890754043] atol = 1e-10
    XC = [0.3 1.1 -0.8 0.6;
          -1.2 0.4 0.9 -0.1;
          1.5 -0.6 0.2 1.0;
          0.7 0.7 -1.4 0.5;
          -0.9 1.3 0.8 -1.1] # p = 5 > n = 4: S is singular.
    @test ledoitWolfShrinkage(XC) ≈ 0.4696509105739964 atol = 1e-10
    @test oasShrinkage(XC) ≈ 0.8991967509906638 atol = 1e-10

    # Structural properties on seeded random data, including p > n:
    # Symmetric PSD outputs, intensities in [0, 1], exact trace
    # preservation, and consistency of the estimator with its intensity.
    rng = MersenneTwister(20261030)
    for (p, n) in ((40, 120), (120, 40), (30, 30))
        X = randn(rng, p, n)
        Xc = X .- mean(X; dims=2)
        S = (Xc * Xc') / n
        m = tr(S) / p
        for (est, int) in ((ledoitWolf, ledoitWolfShrinkage), (oas, oasShrinkage))
            Σ̂ = est(X)
            ρ = int(X)
            @test Σ̂ isa Symmetric
            @test 0 <= ρ <= 1
            @test eigmin(Σ̂) > 0 # rho > 0 here, so the estimate is PD even for p > n
            @test tr(Σ̂) ≈ tr(S) atol = 1e-8
            @test Matrix(Σ̂) ≈ (1 - ρ) * S + ρ * m * I atol = 1e-10
        end
    end

    # Identity population (Sigma = I): the target IS the population
    # covariance, so both intensities are near 1 and the Frobenius loss
    # against I collapses relative to the sample covariance.
    p, n = 100, 100
    X = randn(rng, p, n)
    Xc = X .- mean(X; dims=2)
    S = (Xc * Xc') / n
    @test ledoitWolfShrinkage(X) > 0.9
    @test oasShrinkage(X) > 0.9
    @test sum(abs2, Matrix(ledoitWolf(X)) - I) < 0.01 * sum(abs2, S - I)
    @test sum(abs2, Matrix(oas(X)) - I) < 0.01 * sum(abs2, S - I)

    # Spread diagonal population: both estimators beat the sample
    # covariance in Frobenius loss, with moderate intensities.
    d = vcat([8.0, 4.0, 2.0], range(0.4, 1.6; length=47))
    Σ = Diagonal(d)
    X2 = Diagonal(sqrt.(d)) * randn(rng, length(d), 200)
    X2c = X2 .- mean(X2; dims=2)
    S2 = (X2c * X2c') / 200
    loss(M) = sum(abs2, M - Σ)
    @test 0.1 < ledoitWolfShrinkage(X2) < 0.4 # 0.200 at this seed
    @test 0.1 < oasShrinkage(X2) < 0.4 # 0.196 at this seed
    @test loss(Matrix(ledoitWolf(X2))) < loss(S2)
    @test loss(Matrix(oas(X2))) < loss(S2)

    # Ledoit-Wolf (2003) constant-correlation target. Reference
    # intensities and matrices from an independent implementation of
    # the papers' formulas (the pi / rho / gamma sums written out
    # entrywise), separate from the package code; scikit-learn has
    # no constant-correlation variant to compare against.
    @test ledoitWolfShrinkage(XA; target=:constant_correlation) ≈ 0.2614421011797 atol = 1e-10
    @test ledoitWolfShrinkage(XB; target=:constant_correlation) ≈ 0.2489178887215023 atol = 1e-10
    @test ledoitWolfShrinkage(XC; target=:constant_correlation) ≈ 0.40189467737310935 atol = 1e-10
    Σcc_A = [1.1922222222222223 -0.411847911115839 -0.385771629132592 0.6464581529422336;
        -0.411847911115839 0.8625 -0.3791272100991172 -0.4641360306085983;
        -0.385771629132592 -0.3791272100991172 0.9388888888888888 -0.275389129435672;
        0.6464581529422336 -0.4641360306085983 -0.275389129435672 1.0288888888888889]
    Σcc_B = [1.14 -0.7334061130731484 0.1757046021364959;
        -0.7334061130731484 1.46 -0.8216702000857754;
        0.1757046021364959 -0.8216702000857754 1.26]
    @test Matrix(ledoitWolf(XA; target=:constant_correlation)) ≈ Σcc_A atol = 1e-10
    @test Matrix(ledoitWolf(XB; target=:constant_correlation)) ≈ Σcc_B atol = 1e-10
    # The default target is the identity target, unchanged.
    @test ledoitWolf(XA) == ledoitWolf(XA; target=:identity)
    @test ledoitWolfShrinkage(XA) == ledoitWolfShrinkage(XA; target=:identity)

    # Structural properties on seeded random data with varied scales,
    # including p > n: Symmetric PD output, intensity in [0, 1], the
    # estimator equals (1 - rho) S + rho F with F rebuilt from S, and
    # the diagonal of S is preserved (the target shares it).
    rngcc = MersenneTwister(20261031)
    for (p, n) in ((40, 120), (120, 40), (30, 30))
        X = randn(rngcc, p, n) .* (0.5 .+ rand(rngcc, p))
        Xc = X .- mean(X; dims=2)
        S = (Xc * Xc') / n
        v = diag(S)
        sd = sqrt.(v)
        R = S ./ (sd * sd')
        rbar = (sum(R) - p) / (p * (p - 1))
        F = rbar .* (sd * sd')
        for i in 1:p
            F[i, i] = v[i]
        end
        Σ̂ = ledoitWolf(X; target=:constant_correlation)
        ρ = ledoitWolfShrinkage(X; target=:constant_correlation)
        @test Σ̂ isa Symmetric
        @test 0 <= ρ <= 1
        @test eigmin(Σ̂) > 0 # rho > 0 here, so PD even for p > n
        @test Matrix(Σ̂) ≈ (1 - ρ) .* S .+ ρ .* F atol = 1e-10
        @test diag(Σ̂) ≈ v atol = 1e-12
    end

    # Equicorrelated population (correlation 0.5, varied scales): the
    # target family contains the population, so the estimate beats
    # the sample covariance in Frobenius loss (same protocol as the
    # identity-population check above).
    p, n = 60, 300
    d = collect(range(0.5, 2.0; length=p))
    Σeq = Diagonal(d) * (fill(0.5, p, p) + Diagonal(fill(0.5, p))) * Diagonal(d)
    Xeq = cholesky(Σeq).L * randn(rng, p, n)
    Xeqc = Xeq .- mean(Xeq; dims=2)
    Seq = (Xeqc * Xeqc') / n
    @test sum(abs2, Matrix(ledoitWolf(Xeq; target=:constant_correlation)) - Σeq) <
        sum(abs2, Seq - Σeq)

    # Degenerate and invalid inputs.
    X0 = fill(2.5, 4, 7) # constant data: S = 0, the target itself
    @test Matrix(ledoitWolf(X0)) == zeros(4, 4)
    @test Matrix(oas(X0)) == zeros(4, 4)
    @test ledoitWolfShrinkage(X0) == 1.0 # degenerate convention (see docstring)
    @test oasShrinkage(X0) == 1.0
    @test ledoitWolf([1 2 3; 4 5 6; 7 8 10]) isa Symmetric{Float64} # integer input
    @test_throws ArgumentError ledoitWolf(randn(rng, 5, 1)) # n = 1
    @test_throws ArgumentError oas(reshape([1.0], 1, 1))
    @test_throws ArgumentError ledoitWolfShrinkage(zeros(0, 4)) # no variables
    @test_throws ArgumentError ledoitWolf([1.0 NaN; 2.0 3.0; 4.0 5.0])
    @test_throws ArgumentError oasShrinkage([1.0 Inf; 2.0 3.0; 4.0 5.0])

    # Degenerate and invalid inputs for the constant-correlation
    # target specifically.
    @test Matrix(ledoitWolf(X0; target=:constant_correlation)) == zeros(4, 4)
    @test ledoitWolfShrinkage(X0; target=:constant_correlation) == 1.0 # gamma = 0 convention
    @test Matrix(ledoitWolf(reshape(1.0:5.0, 1, 5); target=:constant_correlation)) ==
        fill(2.0, 1, 1) # p = 1: S = F, the estimate is S itself
    @test ledoitWolfShrinkage(reshape(1.0:5.0, 1, 5); target=:constant_correlation) == 1.0
    @test ledoitWolf([1 2 4; 3 5 4]; target=:constant_correlation) isa Symmetric{Float64}
    @test_throws ArgumentError ledoitWolf(XA; target=:bogus) # unknown target
    @test_throws ArgumentError ledoitWolfShrinkage(XA; target=:bogus)
    @test_throws ArgumentError ledoitWolf(XA[:, 1:1]; target=:constant_correlation) # n = 1
    @test_throws ArgumentError ledoitWolf(fill(NaN, 3, 4); target=:constant_correlation)
end

@testset "Tracy-Widom" begin
    using Distributions: cdf, pdf, quantile
    @test mean(TracyWidom(1)) ≈ -1.2065335745820
    @test mean(TracyWidom(2)) ≈ -1.771086807411
    @test mean(TracyWidom(4)) ≈ -2.306884893241
    @test var(TracyWidom(2)) ≈ 0.8131947928329
    # Published quantile anchors (Johnstone / El Karoui / Bejan tables).
    @test quantile(TracyWidom(1), 0.05) ≈ -3.18 atol = 0.02
    @test quantile(TracyWidom(1), 0.95) ≈ 0.98 atol = 0.02
    @test quantile(TracyWidom(2), 0.5) ≈ -1.81 atol = 0.02
    @test quantile(TracyWidom(2), 0.95) ≈ -0.23 atol = 0.02
    @test quantile(TracyWidom(4), 0.05) ≈ -3.4556 atol = 0.01
    @test quantile(TracyWidom(4), 0.95) ≈ -1.0904 atol = 0.01
    @test quantile(TracyWidom(4), 0.99) ≈ -0.5447 atol = 0.01
    d2 = TracyWidom(2)
    @test cdf(d2, quantile(d2, 0.3)) ≈ 0.3 atol = 1e-3
    xs = -6:0.005:3
    @test sum(pdf.(d2, xs)) * 0.005 ≈ 1.0 atol = 0.01
    @test 0 < cdf(TracyWidom(3), 0.0) < 1
    @test isfinite(rand(TracyWidom(3)))
    μ, σ = twScaling(400, 200)
    @test μ ≈ (sqrt(399) + sqrt(200))^2 / 400
    @test σ > 0
    # Johnstone's Tracy-Widom test for the largest eigenvalue:
    # deterministic anchors from the TW quantiles.
    μt, σt = twScaling(400, 100)
    r = twTest(μt + σt * quantile(TracyWidom(1), 0.95), 400, 100)
    @test keys(r) == (:statistic, :pvalue)
    @test r.statistic ≈ quantile(TracyWidom(1), 0.95)
    @test r.pvalue ≈ 0.05 atol = 2e-3
    @test twTest(μt, 400, 100).pvalue ≈ 1 - cdf(TracyWidom(1), 0.0)
    r2 = twTest(μt + σt * quantile(TracyWidom(2), 0.95), 400, 100; beta=2)
    @test r2.statistic ≈ quantile(TracyWidom(2), 0.95)
    @test r2.pvalue ≈ 0.05 atol = 2e-3
    # The p-value decreases as lambda grows and stays in [0, 1].
    ps = [twTest(λ, 400, 100).pvalue for λ in (2.1, 2.246, 2.3, 2.5)]
    @test issorted(ps; rev=true) && all(p -> 0 <= p <= 1, ps)
    @test_throws ArgumentError twTest(2.3, 400, 100; beta=4)
    @test_throws ArgumentError twTest(2.3, 400, 100; beta=3)
    @test_throws ArgumentError twTest(2.3, 1, 100)
    @test_throws ArgumentError twTest(2.3, 400, 0)
    @test_throws ArgumentError twTest(NaN, 400, 100)
    @test_throws ArgumentError twTest(Inf, 400, 100)
    # Simulation calibration under the null (identity population
    # covariance): the scaled statistic follows TW_1 / TW_2 and the
    # test rejects at about the nominal rate — slightly conservatively
    # at these sizes (a 400-trial calibration at (400, 100) gave mean
    # statistic -1.24 against the TW_1 mean -1.207, rejection 0.033 at
    # the 5% level, mean p-value 0.504).
    rngtw = MersenneTwister(20261101)
    zs = map(1:250) do _
        X = randn(rngtw, 400, 100)
        twTest(eigmax(Symmetric(X' * X) ./ 400), 400, 100).statistic
    end
    @test -1.5 < mean(zs) < -0.9
    @test 0.005 < mean(z -> z > quantile(TracyWidom(1), 0.95), zs) < 0.11
    @test 0.38 < mean(1 .- cdf.(TracyWidom(1), zs)) < 0.62
    zc = map(1:150) do _
        X = randn(rngtw, ComplexF64, 400, 100)
        twTest(eigmax(Hermitian(X' * X) ./ 400), 400, 100; beta=2).statistic
    end
    @test -2.1 < mean(zc) < -1.45
    # The beta = 4 branch of the DE sampler: the raw rescaled edge is
    # the stochastic-Airy variable (mean -2.05520, var 0.41092), and
    # the sampler's 2^(1/6) multiplication must land it on the classic
    # TracyWidom(4) moments. Seeded; bands carry the finite-N bias at
    # N = 1000 (~+0.01-0.03 on the mean) and the Monte Carlo error
    # (se ~ 0.011 at 4000 reps). The wrong direction would give
    # mean ~ -1.83 and var ~ 0.26, far outside both bands.
    rng4 = Xoshiro(20261106)
    xs4 = [RandomMatrix._tw_tridiagonal_sample(rng4, 4; N=1000) for _ in 1:4000]
    @test -2.306884893241 - 0.08 < mean(xs4) < -2.306884893241 + 0.08
    @test 0.5177237207726 - 0.10 < var(xs4) < 0.5177237207726 + 0.10
end

@testset "Tracy-Widom general beta" begin
    using Distributions: cdf, pdf, quantile
    # The Bloemendal solver against the analytic laws at beta = 1, 2
    # and, under the 2^(1/6) SAO -> classic rescaling, at beta = 4
    # (the pdf picks up the Jacobian factor 2^(1/6)). Bands are set
    # from the calibration runs: at beta = 2 (the most accurate
    # reference) the solver agrees to 2.4e-6 in the cdf; at beta = 1
    # and 4 the shipped analytic tables' own accuracy (~7e-5 and
    # ~5e-5, attained in the tails) sets the floor.
    for (β, tolF, tolf) in ((1.0, 2e-4, 5e-4), (2.0, 1e-5, 1e-5),
                            (4.0, 1.5e-4, 1.5e-4))
        s, F, f = RandomMatrix._tw_beta_solve(β)
        d = TracyWidom(Int(β))
        sc = β == 4.0 ? 2^(1 / 6) : 1.0
        @test maximum(abs.(F .- cdf.(d, sc .* s))) < tolF
        @test maximum(abs.(f .- sc .* pdf.(d, sc .* s))) < tolf
    end
    # Solver moments against the analytic constants at beta = 1, 2.
    t1 = RandomMatrix._tw_gen_table(1.0)
    @test t1.mean ≈ -1.2065335745820 atol = 1e-3
    @test t1.var ≈ 1.607781034581 atol = 1e-3
    t2 = RandomMatrix._tw_gen_table(2.0)
    @test t2.mean ≈ -1.771086807411 atol = 1e-3
    @test t2.var ≈ 0.8131947928329 atol = 1e-3
    # General-beta moments, calibrated against Dumitriu-Edelman Monte
    # Carlo (finite-N bias accounted) before the bands were set.
    @test mean(TracyWidom(0.5)) ≈ -0.10500 atol = 0.01
    @test var(TracyWidom(0.5)) ≈ 3.19670 atol = 0.02
    @test mean(TracyWidom(3)) ≈ -1.96050 atol = 0.01
    @test var(TracyWidom(3)) ≈ 0.54569 atol = 0.01
    @test mean(TracyWidom(6)) ≈ -2.14979 atol = 0.01
    @test var(TracyWidom(6)) ≈ 0.27520 atol = 0.01
    # Large beta: the law concentrates at the first Airy zero
    # -2.338107, with published asymptotics mean ~ -2.33811 + 1.12/beta
    # and var ~ 1.6697/beta.
    @test -2.338107 < mean(TracyWidom(20)) < mean(TracyWidom(10)) <
          mean(TracyWidom(3))
    @test mean(TracyWidom(20)) ≈ -2.338107 + 1.12 / 20 atol = 0.005
    @test var(TracyWidom(20)) ≈ 1.6697 / 20 atol = 0.005
    # cdf/pdf/quantile coherence at a general beta.
    d3 = TracyWidom(3)
    for p in (0.05, 0.25, 0.5, 0.75, 0.95)
        @test cdf(d3, quantile(d3, p)) ≈ p atol = 2e-3
    end
    xs3 = -7:0.005:3
    @test sum(pdf.(d3, xs3)) * 0.005 ≈ 1.0 atol = 0.01
    @test all(>=(0), pdf.(d3, xs3))
    # The Dumitriu-Edelman sampler and the computed law describe the
    # same distribution (seeded; bands carry the sampler's finite-N
    # bias at N = 250 and Monte Carlo error at 4000 reps).
    rng = MersenneTwister(20261113)
    xs = [rand(rng, d3) for _ in 1:4000]
    @test mean(xs) ≈ mean(d3) atol = 0.06
    @test var(xs) ≈ var(d3) atol = 0.06
    @test maximum(abs.(cdf.(d3, sort(xs)) .- (1:4000) ./ 4000)) < 0.045
end

@testset "MANOVA Tracy-Widom test" begin
    using Distributions: cdf, quantile
    # Real scaling recomputed independently from Johnstone's eq. (6).
    γa = 2 * asin(sqrt((min(50, 50) - 1 / 2) / (100 + 50 - 1)))
    φa = 2 * asin(sqrt((max(50, 50) - 1 / 2) / (100 + 50 - 1)))
    μr = 2 * log(tan((φa + γa) / 2))
    σr = (16 / (100 + 50 - 1)^2 / (sin(φa + γa)^2 * sin(φa) * sin(γa)))^(1 / 3)
    @test manovaTWScaling(50, 100, 50) == (μr, σr)
    # Complex scaling: the Theorem 2 weighted constants, pinned at the
    # values of the calibration prototype (an independent implementation
    # of the same formulas, validated by simulation below and in the
    # 2026-11-09 calibration: 1500 reps at three configurations gave
    # z mean -1.849 / -1.764 / -1.785 against the TW_2 mean -1.771).
    μc, σc = manovaTWScaling(50, 100, 50; beta=2)
    @test μc ≈ 2.079395707874801 atol = 1e-12
    @test σc ≈ 0.12651634469655962 atol = 1e-12
    # Deterministic anchors from the TW quantiles, both betas.
    invlogit(w) = 1 / (1 + exp(-w))
    for (beta, μ, σ) in ((1, μr, σr), (2, μc, σc))
        q95 = quantile(TracyWidom(beta), 0.95)
        r = manovaTWTest(invlogit(μ + σ * q95), 50, 100, 50; beta=beta)
        @test keys(r) == (:statistic, :pvalue)
        @test r.statistic ≈ q95
        @test r.pvalue ≈ 0.05 atol = 2e-3
        @test manovaTWTest(invlogit(μ), 50, 100, 50; beta=beta).pvalue ≈
              1 - cdf(TracyWidom(beta), 0.0)
    end
    # The p-value decreases as theta grows and stays in [0, 1].
    ps = [manovaTWTest(θ, 50, 100, 50).pvalue for θ in (0.85, 0.88, 0.90, 0.92)]
    @test issorted(ps; rev=true) && all(p -> 0 <= p <= 1, ps)
    @test_throws ArgumentError manovaTWTest(0.9, 50, 100, 50; beta=4)
    @test_throws ArgumentError manovaTWTest(0.9, 50, 100, 50; beta=3)
    @test_throws ArgumentError manovaTWTest(0.0, 50, 100, 50)
    @test_throws ArgumentError manovaTWTest(1.0, 50, 100, 50)
    @test_throws ArgumentError manovaTWTest(1.2, 50, 100, 50)
    @test_throws ArgumentError manovaTWTest(NaN, 50, 100, 50)
    @test_throws ArgumentError manovaTWTest(0.9, 1, 100, 50)
    @test_throws ArgumentError manovaTWTest(0.9, 50, 1, 50)
    @test_throws ArgumentError manovaTWTest(0.9, 50, 100, 1)
    # Angle fractions leave (0, 1) when max(p, n) >= m + n - 1/2.
    @test_throws ArgumentError manovaTWTest(0.5, 100, 10, 10)
    @test_throws ArgumentError manovaTWTest(0.5, 100, 10, 10; beta=2)
    # Simulation calibration under the null at (p, m, n) = (50, 100, 50):
    # the scaled statistic follows TW_1 / TW_2 and the test rejects at
    # about the nominal rate (calibration prototype, 2000 / 1500 reps:
    # real mean -1.145, rejection 0.047; complex mean -1.764, rejection
    # 0.047 — bands here carry the smaller in-suite rep counts).
    function manova_theta_max(rng, p, m, n; complex::Bool=false)
        if complex
            X = (randn(rng, m, p) .+ im .* randn(rng, m, p)) ./ sqrt(2)
            Y = (randn(rng, n, p) .+ im .* randn(rng, n, p)) ./ sqrt(2)
            A, B = Hermitian(X' * X), Hermitian(Y' * Y)
            C = cholesky(Hermitian(Matrix(A + B)))
            return eigmax(Hermitian(C.L \ Matrix(B) / C.L'))
        end
        X = randn(rng, m, p); Y = randn(rng, n, p)
        A, B = Symmetric(X' * X), Symmetric(Y' * Y)
        C = cholesky(Symmetric(Matrix(A + B)))
        return eigmax(Symmetric(C.L \ Matrix(B) / C.L'))
    end
    rngm = MersenneTwister(20261109)
    zs = [manovaTWTest(manova_theta_max(rngm, 50, 100, 50), 50, 100, 50).statistic
          for _ in 1:250]
    @test -1.55 < mean(zs) < -0.85
    @test 0.005 < mean(z -> z > quantile(TracyWidom(1), 0.95), zs) < 0.11
    zc = [manovaTWTest(manova_theta_max(rngm, 50, 100, 50; complex=true),
                        50, 100, 50; beta=2).statistic for _ in 1:200]
    @test -2.05 < mean(zc) < -1.5
end

@testset "Beta ensembles" begin
    using Distributions: insupport
    # API shape: multivariate Distributions types whose rand returns
    # the sorted spectrum.
    dh = BetaHermite(2, 40)
    @test length(dh) == 40
    λ0 = rand(MersenneTwister(7), dh)
    @test length(λ0) == 40 && issorted(λ0)
    @test size(rand(MersenneTwister(7), dh, 3)) == (40, 3)
    @test rand(MersenneTwister(7), dh) == λ0   # seeded reproducibility
    @test mean(dh) == zeros(40)
    @test insupport(dh, λ0)
    @test !insupport(dh, reverse(λ0))
    dl = BetaLaguerre(1, 60, 30)
    @test length(dl) == 30
    μ0 = rand(MersenneTwister(7), dl)
    @test issorted(μ0) && minimum(μ0) >= 0
    @test insupport(dl, μ0)
    # Validation.
    @test_throws ArgumentError BetaHermite(0, 5)
    @test_throws ArgumentError BetaHermite(-2, 5)
    @test_throws ArgumentError BetaHermite(NaN, 5)
    @test_throws ArgumentError BetaHermite(2, 0)
    @test_throws ArgumentError BetaLaguerre(0, 10, 5)
    @test_throws ArgumentError BetaLaguerre(1, 10, 0)
    @test_throws ArgumentError BetaLaguerre(1, 0, 5)
    # Degenerate sizes: n = 1 Hermite is a single normal; p = 1
    # Laguerre is a scaled chi-square with E[lam] = n exactly.
    @test length(rand(MersenneTwister(3), BetaHermite(2, 1))) == 1
    rng1 = MersenneTwister(20261108)
    @test 44 < mean(rand(rng1, BetaLaguerre(2, 50, 1))[1] for _ in 1:400) < 56
    # Simulation calibration (bands fixed from a 2000/400-rep
    # calibration at N = 200, n = 400, p = 100: trace fingerprints
    # matched the exact identities to 1e-3, bulk moments to ~0.01,
    # edge means to ~0.09 at beta = 1, 2).
    #
    # Hermite trace identity E[sum lam^2] = 2N/beta + N(N-1) is exact,
    # and the scaled bulk moments tend to the semicircle values 1, 2.
    rngh = MersenneTwister(20261109)
    for β in (0.5, 1.0, 2.0, 4.0, 3.7)
        N = 120
        specs = [rand(rngh, BetaHermite(β, N)) for _ in 1:300]
        exact = 2N / β + N * (N - 1)
        @test 0.99 < mean(sum(abs2, λ) for λ in specs) / exact < 1.01
        @test 0.94 < mean(mean(abs2, λ) for λ in specs) / N < 1.06
        @test 1.8 < mean(mean(λ .^ 4) for λ in specs) / N^2 < 2.2
    end
    # Hermite edge vs TracyWidom at beta = 1, 2 (calibration means
    # -1.296, -1.762 at N = 200; the bands carry the finite-N bias).
    rnge = MersenneTwister(20261110)
    for (β, lo, hi) in ((1.0, -1.55, -0.9), (2.0, -1.98, -1.58))
        w = [200^(1 / 6) * (maximum(rand(rnge, BetaHermite(β, 200))) - 2 * sqrt(200))
             for _ in 1:300]
        @test lo < mean(w) < hi
    end
    # Laguerre trace identity E[sum lam] = n p is exact; on the 1/n
    # scale the bulk tends to MarchenkoPastur(p/n) (mean 1, second
    # moment 1 + p/n) and the lower edge to (1 - sqrt(p/n))^2.
    rngl = MersenneTwister(20261111)
    for β in (0.5, 1.0, 2.0, 4.0, 3.7)
        specs = [rand(rngl, BetaLaguerre(β, 200, 50)) for _ in 1:300]
        @test 0.99 < mean(sum, specs) / (200 * 50) < 1.01
        @test 0.97 < mean(mean(μ) for μ in specs) / 200 < 1.03
        @test 1.18 < mean(mean(abs2, μ) for μ in specs) / 200^2 < 1.32
        @test 0.15 < mean(minimum(μ) for μ in specs) / 200 < 0.38
    end
    # Singular Laguerre, n < p: the spectrum is p - n exact zeros
    # plus the n positive eigenvalues of the dual (Gram-swapped)
    # ensemble, so the trace identity E[sum lam] = n p still holds
    # and the positive part carries the dual's bulk moments
    # (MarchenkoPastur(n/p) on the 1/p scale; same bands as the
    # (200, 50) block above, whose draws the positive part equals
    # in law).
    dls = BetaLaguerre(1, 30, 60)
    @test length(dls) == 60
    μs0 = rand(MersenneTwister(7), dls)
    @test length(μs0) == 60 && issorted(μs0)
    @test count(==(0.0), μs0) == 30 && all(>(0), μs0[31:end])
    @test insupport(dls, μs0)
    @test size(rand(MersenneTwister(7), dls, 3)) == (60, 3)
    @test rand(MersenneTwister(7), dls) == μs0   # seeded reproducibility
    # The positive part is exactly a draw of the swapped ensemble:
    # same bidiagonal builder, same RNG stream.
    @test μs0[31:end] == rand(MersenneTwister(7), BetaLaguerre(1, 60, 30))
    # Rank-one edge: n = 1 leaves a single positive eigenvalue.
    μ1 = rand(MersenneTwister(3), BetaLaguerre(2, 1, 5))
    @test count(==(0.0), μ1) == 4 && μ1[end] > 0
    rngs = MersenneTwister(20261113)
    for β in (0.5, 1.0, 2.0, 4.0, 3.7)
        specs = [rand(rngs, BetaLaguerre(β, 50, 200)) for _ in 1:300]
        @test all(s -> count(==(0.0), s) == 150, specs)
        @test 0.99 < mean(sum, specs) / (50 * 200) < 1.01
        pos = [s[151:end] for s in specs]
        @test 0.97 < mean(mean, pos) / 200 < 1.03
        @test 1.18 < mean(mean(abs2, μ) for μ in pos) / 200^2 < 1.32
    end
    # Hard-edge regression tests (2026-11-14). The bidiagonal builder
    # once paired the BB' diagonal with the B'B off-diagonal, so the
    # assembled tridiagonal was neither Gram matrix: invisible in the
    # bulk and at the soft edge (every test above passed), but at the
    # square hard edge it produced negative eigenvalues at beta = 1
    # and an E[n lambda_min] inflated ~30x at beta = 2. These tests
    # look at the hard edge directly.
    using Distributions: Chisq
    # (i) Spectra are nonnegative at every beta and shape, singular
    # shapes included (their zeros are the exact structural ones).
    rngn = MersenneTwister(20261117)
    for (β, n, p) in ((1, 100, 100), (2, 100, 100), (4, 100, 100),
                      (1, 30, 60), (2, 50, 200), (0.5, 80, 80))
        @test all(λ -> minimum(λ) >= -1e-10,
                  (rand(rngn, BetaLaguerre(β, n, p)) for _ in 1:100))
    end
    # (ii) Moment anchor at the square hard edge: E[n lambda_min] at
    # n = p = 100 has finite-n mean 0.698 (beta = 1) / 1.001
    # (beta = 2), calibrated from the corrected sampler at 20,000
    # reps (se 0.007, sd ~1.0). The bands are +-0.15, about +-6.5
    # standard errors at the 2,000 reps used here; on the pre-fix
    # code the same statistics were -27 and +35.
    rnghe = MersenneTwister(20261118)
    @test 0.55 < mean(100 * minimum(rand(rnghe, BetaLaguerre(1, 100, 100)))
                      for _ in 1:2000) < 0.85
    @test 0.85 < mean(100 * minimum(rand(rnghe, BetaLaguerre(2, 100, 100)))
                      for _ in 1:2000) < 1.15
    # (iii) Same-draws consistency: on identical chi draws the
    # builder's spectrum equals the spectrum of the explicitly formed
    # Gram matrix B'B (whose spectrum in turn equals that of BB').
    let β = 2.0, n = 60, p = 60
        T = RandomMatrix._beta_laguerre_tridiagonal(Xoshiro(99), β, n, p)
        rngd = Xoshiro(99)
        d = [sqrt(rand(rngd, Chisq(β * (n - i + 1)))) / sqrt(β) for i in 1:p]
        e = [sqrt(rand(rngd, Chisq(β * (p - i + 1)))) / sqrt(β) for i in 2:p]
        B = zeros(p, p)
        for i in 1:p
            B[i, i] = d[i]
        end
        for k in 1:(p - 1)
            B[k + 1, k] = e[k]
        end
        @test eigvals(T) ≈ eigvals(Hermitian(Matrix(B' * B))) atol = 1e-8
    end
    # Laguerre edge vs Johnstone scaling at beta = 1 (calibration
    # mean -1.224 at (400, 100), 400 reps).
    μt, σt = twScaling(400, 100)
    rngw = MersenneTwister(20261112)
    z = [(maximum(rand(rngw, BetaLaguerre(1, 400, 100))) / 400 - μt) / σt
         for _ in 1:150]
    @test -1.55 < mean(z) < -0.9
    # Jacobi ensemble (Killip-Nenciu model). Calibration ran before
    # these bands were set (prototype with the dense formed M, then
    # the shipped sampler): against formed MANOVA matrices at
    # beta = 1, 2 the pooled moments matched to ~0.003 and the pooled
    # KS distance was 0.005 at (p, n1, n2) = (20, 40, 60), 400 reps;
    # the Wachter bulk and the manovaTW edge means below matched at
    # the same accuracy.
    dj = BetaJacobi(2, 40, 80, 120)
    @test length(dj) == 40
    λj0 = rand(MersenneTwister(7), dj)
    @test length(λj0) == 40 && issorted(λj0) && all(λ -> 0 <= λ <= 1, λj0)
    @test insupport(dj, λj0)
    @test !insupport(dj, reverse(λj0))
    @test size(rand(MersenneTwister(7), dj, 3)) == (40, 3)
    @test rand(MersenneTwister(7), dj) == λj0   # seeded reproducibility
    @test mean(dj) == fill(80 / 200, 40)
    # Validation: beta > 0, p >= 1, n_i >= 1, and n1 + n2 >= p
    # (below that A + B is singular and (A + B)^{-1} A undefined).
    @test_throws ArgumentError BetaJacobi(0, 10, 20, 20)
    @test_throws ArgumentError BetaJacobi(-1, 10, 20, 20)
    @test_throws ArgumentError BetaJacobi(NaN, 10, 20, 20)
    @test_throws ArgumentError BetaJacobi(1, 0, 20, 20)
    @test_throws ArgumentError BetaJacobi(1, 10, 0, 20)
    @test_throws ArgumentError BetaJacobi(1, 10, 20, 0)
    @test_throws ArgumentError BetaJacobi(1, 10, 4, 5)
    # p = 1: the single eigenvalue is Beta(beta n1/2, beta n2/2).
    rngj1 = MersenneTwister(20261125)
    x1 = [rand(rngj1, BetaJacobi(2, 1, 7, 11))[1] for _ in 1:4000]
    @test 0.36 < mean(x1) < 0.42        # Beta(7, 11) mean 7/18 = 0.3889
    @test 0.009 < var(x1) < 0.017       # Beta(7, 11) var 0.0126
    # Trace identity E[sum lam] = p n1/(n1 + n2) is exact at every
    # beta (calibration ratios 0.997-1.003 at 300 reps).
    rngjt = MersenneTwister(20261121)
    for β in (0.5, 1.0, 2.0, 4.0, 3.7)
        specs = [rand(rngjt, BetaJacobi(β, 30, 45, 75)) for _ in 1:300]
        @test 0.98 < mean(sum, specs) / (30 * 45 / 120) < 1.02
        @test all(λ -> 0 <= minimum(λ) && maximum(λ) <= 1, specs)
    end
    # Pooled moments vs formed MANOVA matrices at beta = 1, 2
    # (calibration: model 0.4006/0.0494/0.1257 and 0.3994/0.0479/
    # 0.1230 for mean/var/m3; MANOVA 0.4009/0.0500/0.1268 and
    # 0.4002/0.0479/0.1235).
    rngjm = MersenneTwister(20261122)
    for β in (1.0, 2.0)
        xs = reduce(vcat, [rand(rngjm, BetaJacobi(β, 20, 40, 60))
                           for _ in 1:300])
        @test 0.385 < mean(xs) < 0.415
        @test 0.043 < var(xs; corrected = false) < 0.055
        @test 0.112 < mean(xs .^ 3) < 0.138
    end
    rngmf = MersenneTwister(20261126)
    ys = reduce(vcat, [
        begin
            Am = let X = randn(rngmf, 40, 20); X' * X end
            Bm = let X = randn(rngmf, 60, 20); X' * X end
            eigvals(Symmetric(Am), Symmetric(Am + Bm))
        end for _ in 1:300])
    xs1 = reduce(vcat, [rand(rngmf, BetaJacobi(1, 20, 40, 60))
                        for _ in 1:300])
    @test abs(mean(xs1) - mean(ys)) < 0.008
    @test abs(var(xs1; corrected = false) - var(ys; corrected = false)) < 0.006
    @test abs(mean(xs1 .^ 3) - mean(ys .^ 3)) < 0.010
    # Wachter bulk: (p, n1, n2) = (100, 200, 150) has gamma = (0.5, 2/3),
    # Wachter mean 0.5714, var 0.0700 (calibration 0.5714 / 0.0705).
    rngjw = MersenneTwister(20261123)
    xw = reduce(vcat, [rand(rngjw, BetaJacobi(1, 100, 200, 150))
                       for _ in 1:200])
    @test 0.555 < mean(xw) < 0.588
    @test 0.062 < var(xw; corrected = false) < 0.079
    # Swap symmetry: 1 .- spectrum of the (n2, n1) ensemble has the
    # (n1, n2) law (calibration m2 0.2079 vs reflected 0.2077).
    rngjs = MersenneTwister(20261124)
    xa = reduce(vcat, [rand(rngjs, BetaJacobi(2, 20, 40, 60))
                       for _ in 1:300])
    xb = reduce(vcat, [1 .- rand(rngjs, BetaJacobi(2, 20, 60, 40))
                        for _ in 1:300])
    @test abs(mean(xa .^ 2) - mean(xb .^ 2)) < 0.012
    # Singular Jacobi regimes (n_i < p, n1 + n2 >= p): the spectrum
    # is p - n1 exact zeros, p - n2 exact ones, and the eigenvalues
    # in (0, 1) are a nonsingular dual ensemble (Gram swap).
    # Calibration against formed MANOVA matrices at beta = 1, 2
    # (400 reps): atom counts exact at every rep, and interior
    # pooled mean/var/m3 matched the dual draws to ~0.004 at
    # (30, 18, 45), (30, 45, 18) and (30, 20, 22).
    # (a) n1 < p <= n2: the dual is BetaJacobi(beta, n1, p,
    # n1 + n2 - p), drawn through the same builder, same stream.
    dja = BetaJacobi(1, 30, 18, 45)
    λa = rand(MersenneTwister(7), dja)
    @test length(λa) == 30 && issorted(λa)
    @test count(==(0.0), λa) == 12 && all(λ -> 0 < λ < 1, λa[13:end])
    @test insupport(dja, λa)
    @test size(rand(MersenneTwister(7), dja, 3)) == (30, 3)
    @test rand(MersenneTwister(7), dja) == λa   # seeded reproducibility
    @test λa[13:end] == rand(MersenneTwister(7), BetaJacobi(1, 18, 30, 33))
    @test mean(dja) == fill(18 / 63, 30)
    # (b) n2 < p <= n1: the reflection of the dual ensemble.
    djb = BetaJacobi(2, 30, 45, 18)
    λb = rand(MersenneTwister(7), djb)
    @test count(==(1.0), λb) == 12 && all(λ -> 0 < λ < 1, λb[1:18])
    @test λb[1:18] ==
          1 .- reverse(rand(MersenneTwister(7), BetaJacobi(2, 18, 30, 33)))
    # (c) Both singular: the dual is
    # BetaJacobi(beta, n1 + n2 - p, n2, n1).
    djc = BetaJacobi(1, 30, 20, 22)
    λc = rand(MersenneTwister(7), djc)
    @test count(==(0.0), λc) == 10 && count(==(1.0), λc) == 8
    @test all(λ -> 0 < λ < 1, λc[11:22])
    @test λc[11:22] == rand(MersenneTwister(7), BetaJacobi(1, 12, 22, 20))
    # Boundary n1 + n2 == p: no interior eigenvalues at all.
    λd = rand(MersenneTwister(7), BetaJacobi(1, 30, 14, 16))
    @test count(==(0.0), λd) == 16 && count(==(1.0), λd) == 14
    # Trace identity in the singular regimes, at every beta.
    rngjsg = MersenneTwister(20261127)
    for β in (0.5, 1.0, 2.0, 4.0, 3.7)
        specs = [rand(rngjsg, BetaJacobi(β, 30, 18, 45)) for _ in 1:300]
        @test all(s -> count(==(0.0), s) == 12, specs)
        @test 0.98 < mean(sum, specs) / (30 * 18 / 63) < 1.02
        specs = [rand(rngjsg, BetaJacobi(β, 30, 20, 22)) for _ in 1:300]
        @test all(s -> count(==(0.0), s) == 10 &&
                       count(==(1.0), s) == 8, specs)
        @test 0.98 < mean(sum, specs) / (30 * 20 / 42) < 1.02
    end
    # Interior moments vs formed singular MANOVA matrices at
    # beta = 1 (same comparison style as the nonsingular block
    # above; formed interior pooled over the (0, 1) eigenvalues).
    rngjf = MersenneTwister(20261129)
    ys = reduce(vcat, [
        begin
            Am = let X = randn(rngjf, 18, 30); X' * X end
            Bm = let X = randn(rngjf, 45, 30); X' * X end
            filter(λ -> 1e-8 < λ < 1 - 1e-8,
                   eigvals(Symmetric(Am), Symmetric(Am + Bm)))
        end for _ in 1:300])
    xs = reduce(vcat, [rand(rngjf, BetaJacobi(1, 30, 18, 45))[13:end]
                       for _ in 1:300])
    @test abs(mean(xs) - mean(ys)) < 0.008
    @test abs(var(xs; corrected = false) - var(ys; corrected = false)) < 0.006
    @test abs(mean(xs .^ 3) - mean(ys .^ 3)) < 0.010
    # Same-draws consistency: the tridiagonal assembly's spectrum
    # equals the spectrum of the explicitly formed M M' on identical
    # Killip-Nenciu factor draws.
    let β = 2.0, p = 30, n1 = 50, n2 = 70
        T = RandomMatrix._beta_jacobi_tridiagonal(Xoshiro(99), β, p, n1, n2)
        d, s = RandomMatrix._beta_jacobi_factors(Xoshiro(99), β, p, n1, n2)
        M = zeros(p, p)
        for i in 1:p
            M[i, i] = d[i]
        end
        for k in 1:(p - 1)
            M[k + 1, k] = s[k]
        end
        @test eigvals(T) ≈ eigvals(Hermitian(M * transpose(M))) atol = 1e-10
    end
    # Jacobi edge vs Johnstone's MANOVA scaling at beta = 1, 2: our
    # numerator Wishart A (n1 dof) is the hypothesis matrix of
    # manovaTWScaling(p, m, n), so m = n2, n = n1 (calibration z means
    # -1.121 at beta = 1 and -1.765 at beta = 2, 400 reps at
    # (40, 80, 120); TW means -1.207 / -1.771).
    for (β, lo, hi) in ((1, -1.65, -0.75), (2, -2.05, -1.45))
        μj, σj = manovaTWScaling(40, 120, 80; beta = β)
        rngje = MersenneTwister(20261120 + β)
        zj = [(log(maximum(λ) / (1 - maximum(λ))) - μj) / σj
              for λ in (rand(rngje, BetaJacobi(β, 40, 80, 120))
                        for _ in 1:300)]
        @test lo < mean(zj) < hi
    end
    # Circular ensemble (Killip-Nenciu CMV model). Calibration ran
    # before these bands were set (standalone pilot of the
    # construction, then the shipped sampler on the seeds below):
    # unitarity and |eigvals| = 1 to machine precision; coefficient
    # means E|alpha_k|^2 matched 2/(2 + beta(n-k-1)); the n = 2
    # anchor, the beta = 2 trace moments and the spacing E[s^2]
    # below all matched their exact / Haar values (Haar spacing
    # pilot 1.1809 at beta = 2).
    dc = BetaCircular(2, 40)
    @test length(dc) == 40
    θ0 = rand(MersenneTwister(7), dc)
    @test length(θ0) == 40 && issorted(θ0) && all(θ -> -π < θ <= π, θ0)
    @test insupport(dc, θ0)
    @test !insupport(dc, reverse(θ0))
    @test size(rand(MersenneTwister(7), dc, 3)) == (40, 3)
    @test rand(MersenneTwister(7), dc) == θ0   # seeded reproducibility
    # Validation: beta > 0 (finite) and n >= 1.
    @test_throws ArgumentError BetaCircular(0, 10)
    @test_throws ArgumentError BetaCircular(-1, 10)
    @test_throws ArgumentError BetaCircular(NaN, 10)
    @test_throws ArgumentError BetaCircular(Inf, 10)
    @test_throws ArgumentError BetaCircular(1, 0)
    # n = 1: the single eigenangle is uniform on the circle
    # (calibration means -0.0002 / -0.0091 at 4,000 reps).
    rngc1 = MersenneTwister(20261130)
    u1 = [rand(rngc1, BetaCircular(2, 1))[1] for _ in 1:4000]
    @test abs(mean(cos, u1)) < 0.04 && abs(mean(sin, u1)) < 0.04
    # Same-draws consistency + unitarity: the builder's CMV matrix
    # is unitary with spectrum on the circle, and its eigenangles
    # are exactly what rand returns on the same stream.
    let β = 2.0, n = 25
        C = RandomMatrix._beta_circular_cmv(Xoshiro(99), β, n)
        @test C' * C ≈ I
        @test all(λ -> abs(abs(λ) - 1) < 1e-10, eigvals(C))
        @test sort(angle.(eigvals(C))) ≈
              rand(Xoshiro(99), BetaCircular(β, n)) atol = 1e-8
    end
    # n = 2 exact anchor at every beta: E|tr C|^2 = 4/(beta + 2),
    # from E cos(theta_1 - theta_2) = -beta/(beta + 2) under the
    # |e^{iθ_1} - e^{iθ_2}|^beta density (calibration deviations
    # <= 0.040 at 4,000 reps).
    rngc2 = MersenneTwister(20261201)
    for β in (0.5, 1.0, 2.0, 4.0, 3.7)
        v = mean(abs2(sum(exp.(im .* rand(rngc2, BetaCircular(β, 2)))))
                 for _ in 1:4000)
        @test abs(v - 4 / (β + 2)) < 0.09
    end
    # Rotation invariance at every beta: E tr C = 0 (calibration
    # |mean| <= 0.052 at 1,500 reps) and the mean count in a half
    # circle is n/2 (uniform one-point density; calibration
    # 19.98-20.05).
    rngc3 = MersenneTwister(20261202)
    for β in (0.5, 1.0, 2.0, 4.0)
        specs = [rand(rngc3, BetaCircular(β, 40)) for _ in 1:1500]
        @test abs(mean(sum(exp.(im .* θ)) for θ in specs)) < 0.55
        @test 19.0 < mean(count(θ -> -π / 2 < θ < π / 2, s)
                          for s in specs) < 21.0
    end
    # beta = 2 is the CUE: E|tr C^k|^2 = min(k, n) exactly
    # (Diaconis-Shahshahani; calibration deviations <= 0.017 at
    # 3,000 reps).
    rngc4 = MersenneTwister(20261203)
    specs = [rand(rngc4, BetaCircular(2, 30)) for _ in 1:3000]
    for k in (1, 2, 3)
        @test abs(mean(abs2(sum(exp.(im .* k .* θ))) for θ in specs) - k) < 0.18
    end
    # beta = 1 is the COE: E|tr C|^2 against formed symmetric
    # unitary matrices V = U'U with U Haar (calibration 1.944 for
    # the sampler vs 1.956 formed, 3,000 reps each).
    rngc6 = MersenneTwister(20261206)
    xs = mean(abs2(sum(exp.(im .* rand(rngc6, BetaCircular(1, 30)))))
              for _ in 1:3000)
    Random.seed!(20261206)
    ys = mean(abs2(tr(begin
                U = randUnitary(30)
                transpose(U) * U
            end)) for _ in 1:3000)
    @test abs(xs - ys) < 0.12
    # Spacing: unfolded cyclic gaps s have mean exactly 1, and
    # E[s^2] decreases with beta as the repulsion strengthens
    # (calibration at n = 60, 800 reps: 1.285 / 1.181 / 1.103 for
    # beta = 1 / 2 / 4; the beta = 2 value matches Haar unitary
    # spectra, pilot 1.1809).
    rngc5 = MersenneTwister(20261205)
    function gapm2(β)
        acc = 0.0
        cnt = 0
        for _ in 1:800
            θ = rand(rngc5, BetaCircular(β, 60))
            gaps = diff(vcat(θ, θ[1] + 2π)) .* (60 / (2π))
            acc += sum(abs2, gaps)
            cnt += length(gaps)
        end
        return acc / cnt
    end
    @test 1.24 < gapm2(1.0) < 1.33
    @test 1.14 < gapm2(2.0) < 1.22
    @test 1.07 < gapm2(4.0) < 1.14
end

@testset "Free probability" begin
    sc = semicircleLaw(1.0)
    @test freeMean(sc) ≈ 0.0 atol = 1e-10
    @test freeVar(sc) ≈ 1.0 atol = 0.02
    @test rTransform(sc, 0.1im) ≈ 0.1im atol = 5e-4
    fp = freePoissonLaw(0.5)
    @test freeMean(fp) ≈ 1.0 atol = 0.01
    @test freeVar(fp) ≈ 0.5 atol = 0.02
    # The Chebyshev discretization resolves the lower-edge density
    # spike for gamma near 1 (uniform grid: mean 2.3% high at 0.99,
    # all-NaN weights at gamma = 1, where pdf(MarchenkoPastur(1), 0)
    # is NaN).
    for g in (0.99, 1.0, 1.01, 2.0)
        fpg = freePoissonLaw(g)
        @test all(isfinite, fpg.weights)
        @test freeMean(fpg) ≈ 1.0 atol = 2e-3
        @test freeVar(fpg) ≈ g atol = 2e-3
    end
    @test freeMean(freePoissonLaw(1.0; scale=2.0)) ≈ 2.0 atol = 4e-3
    @test freeVar(freePoissonLaw(1.0; scale=2.0)) ≈ 4.0 atol = 8e-3
    @test rTransform(fp, 0.1) ≈ 1 / (1 - 0.05) atol = 1e-3
    @test sTransform(fp, 0.3) ≈ 1 / (1 + 0.5 * 0.3) atol = 1e-3
    # Semicircle boxplus semicircle: variances add.
    ss = freeAdd(semicircleLaw(1.0), semicircleLaw(1.0))
    @test freeMean(ss) ≈ 0.0 atol = 1e-8
    @test freeVar(ss) ≈ 2.0 atol = 0.05
    # Atom rule: MP_3 boxplus MP_3 has an atom of mass 1/3 at 0.
    aa = freeAdd(freePoissonLaw(3.0), freePoissonLaw(3.0))
    @test length(freeAtoms(aa)) == 1 && freeAtoms(aa)[1][1] == 0.0 && freeAtoms(aa)[1][2] ≈ 1 / 3
    # Shift by a Dirac: mean shifts, variance unchanged.
    sh = freeAdd(fp, diracLaw(1.0))
    @test freeMean(sh) ≈ 2.0 atol = 0.01
    @test freeVar(sh) ≈ 0.5 atol = 0.02
end

@testset "Free multiplicative convolution" begin
    mm = freeMul(freePoissonLaw(0.5; npoints=401), freePoissonLaw(0.25; npoints=401); npoints=401)
    @test freeMean(mm) ≈ 1.0 atol = 0.05
    @test freeVar(mm) ≈ 0.75 atol = 0.08   # m2 = 1 + gamma + delta
    # A Dirac factor dilates exactly.
    dil = freeMul(diracLaw(2.0), freePoissonLaw(0.5; npoints=401))
    @test freeMean(dil) ≈ 2.0 atol = 0.01
    @test freeVar(dil) ≈ 2.0 atol = 0.02
    # Atom at 0 under boxtimes: max of the two masses.
    at = freeMul(freePoissonLaw(3.0; npoints=401), freePoissonLaw(0.5; npoints=401); npoints=401)
    @test length(freeAtoms(at)) == 1 && freeAtoms(at)[1][1] == 0.0 && freeAtoms(at)[1][2] ≈ 2 / 3
    @test_throws ArgumentError freeMul(semicircleLaw(1.0), freePoissonLaw(0.5))
end

@testset "Free multiplicative convolution (exact moment anchors)" begin
    # Exact moments of MP_g boxtimes MP_d from the S-transform
    # (series reversion of chi(w) = w / ((1+w)(1+g w)(1+d w))):
    # m1 = 1, m2 = 1 + g + d, m3 as tabulated. Tolerances are about
    # 3x the errors measured at the default resolution (2026-10-28):
    # (0.5, 0.25) errs 0.5/0.9/1.5%, (1, 0.5) errs 5.4/6.0/7.4% — the
    # latter is the eps^(1/3) boundary-leak regime documented in
    # freeMul's docstring.
    mom(μ, k) = sum(w * x^k for (x, w) in zip(μ.nodes, μ.weights))
    a1 = freeMul(freePoissonLaw(0.5), freePoissonLaw(0.25))
    @test mom(a1, 1) ≈ 1.0 atol = 0.02
    @test mom(a1, 2) ≈ 1.75 atol = 0.05
    @test mom(a1, 3) ≈ 3.9375 atol = 0.18
    a2 = freeMul(freePoissonLaw(1.0), freePoissonLaw(0.5))
    @test mom(a2, 1) ≈ 1.0 atol = 0.1
    @test mom(a2, 2) ≈ 2.5 atol = 0.25
    @test mom(a2, 3) ≈ 8.25 atol = 0.85
    # MP_1 boxtimes MP_1 (the x^(-2/3) singularity case): regression
    # guard — finite weights and a mean in the documented band.
    a3 = freeMul(freePoissonLaw(1.0), freePoissonLaw(1.0))
    @test all(isfinite, a3.weights)
    @test mom(a3, 1) ≈ 1.0 atol = 0.15
end

@testset "Free compression" begin
    mom(μ, k) = sum(w * x^k for (x, w) in zip(μ.nodes, μ.weights))
    mp(k, γ) = k == 1 ? 1.0 : k == 2 ? 1 + γ : 1 + 3γ + γ^2
    fp = freePoissonLaw(0.5)
    # Validation and the two exact special cases.
    @test_throws ArgumentError freeCompress(fp, 0.0)
    @test_throws ArgumentError freeCompress(fp, -0.5)
    @test_throws ArgumentError freeCompress(fp, 1.5)
    id = freeCompress(fp, 1.0)
    @test id.nodes == fp.nodes && id.weights == fp.weights && id.atoms == fp.atoms
    d = freeCompress(diracLaw(2.0), 0.3)
    @test freeMean(d) == 2.0 && freeVar(d) == 0.0 && freeAtoms(d) == [2.0 => 1.0]
    # Headline anchor: MP_gamma compressed by tau is MP_{tau*gamma}
    # (R-transform identity R_{mu_tau}(w) = R_mu(tau*w); cumulants
    # scale as kappa_n -> tau^(n-1) kappa_n). Tolerances are about 3x
    # the errors measured at the default resolution (2026-11-06):
    # atom-free cases err <= 0.9% on m3, atom cases <= 1.3%.
    for (γ, τ, tol) in ((0.5, 0.5, (0.005, 0.01, 0.03)),
                        (0.5, 0.25, (0.005, 0.01, 0.03)),
                        (0.25, 0.8, (0.005, 0.01, 0.02)),
                        (1.0, 0.5, (0.01, 0.02, 0.05)),
                        (2.0, 0.75, (0.01, 0.03, 0.15)),
                        (3.0, 0.5, (0.01, 0.03, 0.3)))
        c = freeCompress(freePoissonLaw(γ), τ)
        for k in 1:3
            @test mom(c, k) ≈ mp(k, τ * γ) atol = tol[k]
        end
        # ... and it agrees with a freshly built MP_{tau*gamma} law.
        ref = freePoissonLaw(τ * γ)
        @test freeMean(c) ≈ freeMean(ref) atol = tol[1]
        @test freeVar(c) ≈ freeVar(ref) atol = tol[2]
    end
    # Atom at 0: MP_2 (mass 1/2) compressed by 3/4 keeps an atom of
    # (1/2 - 1/4)/(3/4) = 1/3; compressed by 1/2 the atom disappears
    # exactly at tau*gamma = 1.
    at1 = freeAtoms(freeCompress(freePoissonLaw(2.0), 0.75))
    @test length(at1) == 1 && at1[1][1] == 0.0 && at1[1][2] ≈ 1 / 3
    @test isempty(freeAtoms(freeCompress(freePoissonLaw(2.0), 0.5)))
    at2 = freeAtoms(freeCompress(freePoissonLaw(3.0), 0.5))
    @test length(at2) == 1 && at2[1][1] == 0.0 && at2[1][2] ≈ 1 / 3
    # Atoms away from 0 follow the same threshold rule, and the mean
    # is preserved exactly (kappa_1 is not scaled).
    cm = freeCompress(discreteLaw([1.0, 3.0], [0.7, 0.3]), 0.75)
    atm = freeAtoms(cm)
    @test length(atm) == 2 && atm[1][1] == 1.0 && atm[1][2] ≈ 0.6 &&
          atm[2][1] == 3.0 && atm[2][2] ≈ 1 / 15
    @test freeMean(cm) ≈ 1.6 atol = 0.01
    cz = freeCompress(discreteLaw([0.0, 2.0], [0.8, 0.2]), 0.5)
    atz = freeAtoms(cz)
    @test length(atz) == 1 && atz[1][1] == 0.0 && atz[1][2] ≈ 0.6
    @test freeMean(cz) ≈ 0.4 atol = 0.01
    # Semicircle: variance sigma^2 -> tau * sigma^2.
    cs = freeCompress(semicircleLaw(2.0), 0.5)
    @test freeMean(cs) ≈ 0.0 atol = 1e-8
    @test freeVar(cs) ≈ 2.0 atol = 0.06
    # Bernoulli (+-1): no atoms survive at tau = 1/2, and the moments
    # follow cumulant scaling (m2 = tau, m4 = 2 tau^2 - tau^3).
    cb = freeCompress(discreteLaw([-1.0, 1.0], [0.5, 0.5]), 0.5)
    @test isempty(freeAtoms(cb))
    @test mom(cb, 2) ≈ 0.5 atol = 0.01
    @test mom(cb, 4) ≈ 0.375 atol = 0.01
    # Compression commutes with dilation: MP_0.5 at scale 2,
    # compressed by 1/2, is MP_0.25 at scale 2.
    cd = freeCompress(freePoissonLaw(0.5; scale=2.0), 0.5)
    @test freeMean(cd) ≈ 2.0 atol = 0.01
    @test freeVar(cd) ≈ 1.0 atol = 0.03
    # Simulation anchor: the ESD moments of a principal submatrix
    # retaining half the coordinates of a Wishart matrix (gamma = 1/2)
    # track the compressed law MP_{1/4}. Seeded; the band is ~5x the
    # Monte Carlo sd of the 10-rep mean measured at these sizes.
    Random.seed!(20261106)
    p, N, reps = 400, 800, 10
    msub = div(p, 2)
    emp = zeros(reps, 3)
    for r in 1:reps
        X = randn(p, N) ./ sqrt(N)
        S = X * X'
        ev = eigvals(Symmetric(S[1:msub, 1:msub]))
        for k in 1:3
            emp[r, k] = mean(ev .^ k)
        end
    end
    cc = freeCompress(freePoissonLaw(0.5), 0.5)
    for k in 1:3
        @test mean(emp[:, k]) ≈ mom(cc, k) atol = (0.02, 0.03, 0.06)[k]
    end
end

@testset "Silverstein equation (general-population law)" begin
    # Anchors calibrated before the bands below were set
    # (hidden_files/silverstein_proto.jl + silverstein_calib.jl):
    # H = delta_1 reproduces MarchenkoPastur (edges exact, density to
    # ~1e-3 interior), the closed-form moments hold to <= 0.3% at the
    # default resolution across all population shapes below (0.9% for
    # the delta_1 mean at gamma = 1, whose density diverges at 0), and the
    # two-mass support splitting matches formed-matrix simulation.
    # H = delta_1 is MarchenkoPastur: moments gamma-exact.
    for γ in (0.25, 0.5, 1.0, 2.0)
        F = silversteinLaw([1.0], [1.0], γ)
        @test freeMean(F) ≈ 1.0 atol = 0.02
        @test freeVar(F) ≈ γ atol = 0.03 * γ + 0.01
    end
    # Density against the closed form (freeDensity's own smoothing
    # included; the largest deviation sits at the lower edge).
    F = silversteinLaw([1.0], [1.0], 0.5)
    for x in (0.5, 1.0, 1.5, 2.0, 2.5)
        @test freeDensity(F, [x])[1] ≈ pdf(MarchenkoPastur(0.5), x) atol = 0.008
    end
    # Outside the support the density vanishes (MP edges 0.0858, 2.914).
    @test freeDensity(F, [3.5])[1] < 0.005
    # Exact atom rule: max(H({0}), 1 - 1/gamma).
    @test freeAtoms(silversteinLaw([1.0], [1.0], 2.0)) == [0.0 => 0.5]
    @test isempty(freeAtoms(silversteinLaw([1.0], [1.0], 0.5)))
    @test freeAtoms(silversteinLaw([0.0, 2.0], [0.3, 0.7], 0.5)) == [0.0 => 0.3]
    @test freeAtoms(silversteinLaw([0.0, 2.0], [0.3, 0.7], 3.0)) ==
        [0.0 => 1 - 1 / 3]
    # Closed-form moments for multi-mass populations:
    # m1 = E_H[t], m2 = E_H[t^2] + gamma (E_H[t])^2.
    for (pts, ms, γ) in (([1.0, 4.0], [0.5, 0.5], 0.1),
                         ([1.0, 4.0], [0.5, 0.5], 1.5),
                         ([0.5, 2.0, 5.0], [0.3, 0.4, 0.3], 0.8),
                         ([0.0, 2.0], [0.3, 0.7], 0.5))
        F = silversteinLaw(pts, ms, γ)
        μ1 = sum(ms .* pts)
        μ2 = sum(ms .* pts .^ 2) + γ * μ1^2
        @test freeMean(F) ≈ μ1 atol = 0.04 * μ1
        @test freeVar(F) ≈ μ2 - μ1^2 atol = 0.04 * (μ2 - μ1^2)
    end
    # Two-mass support splitting: at gamma = 0.1 the inverse-map
    # edges are [0.555, 1.408] U [2.485, 6.052] -- the gap midpoint
    # carries only the smoothing tails, the cluster interiors do not.
    F2 = silversteinLaw([1.0, 4.0], [0.5, 0.5], 0.1)
    @test freeDensity(F2, [1.95])[1] < 0.02
    @test freeDensity(F2, [0.9])[1] > 0.3
    @test freeDensity(F2, [4.0])[1] > 0.08
    # Formed-matrix check of the splitting (seeded): no eigenvalues
    # in the predicted gap, extremes at the predicted outer edges.
    Random.seed!(20261113)
    p, γ = 300, 0.1
    n = round(Int, p / γ)
    sq = sqrt.(vcat(fill(1.0, p ÷ 2), fill(4.0, p - p ÷ 2)))
    X = randn(p, n) ./ sqrt(n)
    ev = eigvals(Symmetric((sq .* X) * (sq .* X)'))
    @test count(x -> 1.55 < x < 2.35, ev) / p < 0.01
    @test 0.35 < ev[1] < 0.75
    @test 5.6 < ev[end] < 6.5
    # At gamma = 0.5 the same population has a single interval:
    # the former gap is populated.
    @test freeDensity(silversteinLaw([1.0, 4.0], [0.5, 0.5], 0.5), [1.95])[1] > 0.05
    # FreeMeasure entry point: H the Marcenko-Pastur grid law itself
    # (E_H[t] = 1, E_H[t^2] = 1.5), gamma = 0.4: m1 = 1, var = 0.9.
    F3 = silversteinLaw(freePoissonLaw(0.5), 0.4)
    @test freeMean(F3) ≈ 1.0 atol = 0.02
    @test freeVar(F3) ≈ 0.9 atol = 0.03
    # Distributions entry point: H = Gamma(2, 1.5) (mean 3,
    # E[t^2] = 13.5), gamma = 0.5: m1 = 3, var = 18 - 9 = 9. The
    # bands include the quantile-discretization error of the
    # unbounded population (measured 3.006 / 9.006 at hpoints = 401).
    F4 = silversteinLaw(Gamma(2, 1.5), 0.5)
    @test freeMean(F4) ≈ 3.0 atol = 0.1
    @test freeVar(F4) ≈ 9.0 atol = 0.45
    # Degenerate population and validation.
    @test silversteinLaw([0.0], [1.0], 0.5).nodes == [0.0]
    @test_throws ArgumentError silversteinLaw([1.0], [1.0], 0.0)
    @test_throws ArgumentError silversteinLaw([1.0], [1.0], -1.0)
    @test_throws ArgumentError silversteinLaw([-1.0, 2.0], [0.5, 0.5], 0.5)
    @test_throws ArgumentError silversteinLaw([1.0], [-1.0], 0.5)
    @test_throws ArgumentError silversteinLaw(Float64[], Float64[], 0.5)
end

@testset "Free Bessel laws" begin
    mom(μ, k) = sum(w * x^k for (x, w) in zip(μ.nodes, μ.weights))
    # Domain: (s, t) in (0, Inf)^2 minus the critical rectangle
    # (0, 1) x (1, Inf) (BBCC Definition 1.4); all three entry points
    # share the validation.
    @test_throws ArgumentError FreeBessel(0.5, 2.0)
    @test_throws ArgumentError FreeBessel(0.0, 1.0)
    @test_throws ArgumentError FreeBessel(2.0, 0.0)
    @test_throws ArgumentError FreeBessel(-1.0, 1.0)
    @test_throws ArgumentError FreeBessel(NaN, 1.0)
    @test_throws ArgumentError freeBesselMoments(0.5, 2.0, 3)
    @test_throws ArgumentError freeBesselSupport(0.5, 2.0)
    @test freeBesselMoments(0.5, 1.0, 1) == [1.0]   # rectangle boundary is in-domain
    # Exact moments: Fuss-Catalan anchors at t = 1 (BBCC Theorem 5.2).
    @test freeBesselMoments(2, 1, 5) ≈ [1, 3, 12, 55, 273] atol = 1e-10
    @test freeBesselMoments(3, 1, 5) ≈ [1, 4, 22, 140, 969] atol = 1e-10
    @test freeBesselMoments(2, 0.5, 4) ≈ [0.5, 1.0, 2.625, 7.875] atol = 1e-10
    @test freeBesselMoments(2, 2, 4) ≈ [2.0, 10.0, 66.0, 498.0] atol = 1e-8
    # The Fuss-Narayana formula against an independent recursion from
    # the defining equation f = 1 + z f^s (f + t - 1) (series
    # reversion, as in _free_compress_series_pow): agreement to
    # < 2e-12 measured at these non-integer cases, k <= 8.
    function series_pow_fb(m, alpha, K)
        g = zeros(K + 1)
        g[1] = 1.0
        for n in 1:K
            acc = 0.0
            for j in 1:n
                acc += (j * (alpha + 1.0) - n) * m[j + 1] * g[n - j + 1]
            end
            g[n + 1] = acc / (n * m[1])
        end
        return g
    end
    function moments_eq(s, t, K)
        m = zeros(K + 1)
        m[1] = 1.0
        for n in 1:K
            g = series_pow_fb(m, s, n - 1)
            h = zeros(n)
            h[1] = t
            h[2:end] .= m[2:n]
            c = zeros(2n - 1)
            for i in 1:n, j in 1:n
                c[i + j - 1] += g[i] * h[j]
            end
            m[n + 1] = c[n]
        end
        return m[2:end]
    end
    for (s, t) in ((2.5, 1.0), (1.5, 0.8), (2.0, 3.0))
        @test freeBesselMoments(s, t, 8) ≈ moments_eq(s, t, 8) atol = 1e-9
    end
    # Support and atom (BBCC Theorems 2.1, 3.1, 3.2; the paper's
    # tabulated values, matched to machine precision in calibration).
    sup_cases = [  # (s, t, lo, hi, atom)
        (2, 1, 0.0, 6.75, 0.0),
        (3, 1, 0.0, 256 / 27, 0.0),
        (2, 0.5, 0.02835013639061783, 4.409149863609382, 0.5),
        (3, 0.5, 0.010699944289941846, 5.84115190756191, 0.5),
        (2, 2, 0.0, 11.090169943749475, 0.0),
        (2, 3, 0.0, 15.273773638989788, 0.0),
        (1, 2, (1 - sqrt(2))^2, (1 + sqrt(2))^2, 0.0),
        (1, 0.5, (1 - sqrt(0.5))^2, (1 + sqrt(0.5))^2, 0.5)]
    for (s, t, lo, hi, at) in sup_cases
        sup = freeBesselSupport(s, t)
        @test sup.lo ≈ lo atol = 1e-9
        @test sup.hi ≈ hi atol = 1e-9
        @test sup.atom ≈ at atol = 1e-12
    end
    # The grid law against the exact moments. Bands are ~30x the worst
    # relative errors measured at the default resolution in
    # calibration (0.13% at (3, 1), <= 0.03% elsewhere).
    for (s, t) in ((2, 1), (3, 1), (2, 0.5), (2, 2), (2, 3), (1.5, 2),
                   (1, 2), (1, 0.5), (2.5, 1), (1.5, 0.8))
        μ = FreeBessel(s, t)
        @test all(isfinite, μ.weights)
        ex = freeBesselMoments(s, t, 4)
        for k in 1:4
            @test mom(μ, k) ≈ ex[k] atol = 5e-3 * ex[k]
        end
        @test freeMean(μ) ≈ t atol = 5e-3 * t
    end
    # The atom is carried exactly, and only for t < 1.
    @test freeAtoms(FreeBessel(2, 0.5)) == [0.0 => 0.5]
    at = freeAtoms(FreeBessel(1.5, 0.8))
    @test length(at) == 1 && at[1][1] == 0.0
    @test at[1][2] ≈ 0.2 atol = 1e-12
    @test isempty(freeAtoms(FreeBessel(2, 1)))
    @test isempty(freeAtoms(FreeBessel(2, 2)))
    # s = 1 dictionary: pi_{1,t} is the dilation by t of MP_{1/t}.
    @test mom(FreeBessel(1, 0.5), 3) ≈ mom(freePoissonLaw(2.0; scale=0.5), 3) atol = 2e-3
    @test mom(FreeBessel(1, 0.5), 3) ≈ 1.375 atol = 2e-3
    # Singular-edge rates, read off the constructor's grid sweep
    # (interior-seeded continuation; isolated small-x evaluation can
    # land on the wrong branch). At s = 2, t > 1:
    # pi rho(x) sqrt(x) -> 1/sqrt(t - 1) = 0.7071 at t = 3, matched to
    # 0.2% in calibration; at t = 1: rho(x) x^{2/3} ->
    # sin(2 pi/3)/pi = 0.2757, approached from below.
    sup = freeBesselSupport(2, 3)
    u = range(0, 1; length=2001)
    xs = sup.lo .+ (sup.hi - sup.lo) .* u .^ 3
    rho = RandomMatrix._fb_density(2.0, 3.0, xs)
    idx = findall(x -> 1e-5 < x < 5e-3, xs)
    @test all(v -> abs(v / (1 / sqrt(2.0)) - 1) < 0.02, π .* rho[idx] .* sqrt.(xs[idx]))
    sup = freeBesselSupport(2, 1)
    xs = sup.lo .+ (sup.hi - sup.lo) .* u .^ 3
    rho = RandomMatrix._fb_density(2.0, 1.0, xs)
    idx = findall(x -> 1e-4 < x < 1e-3, xs)
    @test all(v -> abs(v / (sin(2π / 3) / π) - 1) < 0.10, rho[idx] .* xs[idx] .^ (2 / 3))
    # Cross-check against the package's own machinery (fast route):
    # for s >= 1, t <= 1, pi_{s,t} renormalized is the free compression
    # of pi_{s,1} by t (BBCC's compression description), so
    # freeCompress(FreeBessel(2, 1), 1/2) must have the continuous
    # moments of pi_{2,1/2} divided by t, and no atom. Errors measured
    # in calibration: 0.5-2.9% (freeCompress's own budget on a law with
    # an x^(-2/3) edge); bands ~3x. The freeMul cross-check
    # (pi_{2,1} = MP_1 boxtimes MP_1, moments within freeMul's
    # documented 11-15% budget) is a calibration script, not a suite
    # test — see hidden_files/freebessel_freemul_calibration.jl.
    cc = freeCompress(FreeBessel(2, 1), 0.5)
    @test isempty(freeAtoms(cc))
    for (k, tol) in ((1, 0.015), (2, 0.065), (3, 0.28), (4, 1.4))
        @test mom(cc, k) ≈ freeBesselMoments(2, 0.5, 4)[k] / 0.5 atol = tol
    end
end

@testset "Random features law (Mei-Montanari)" begin
    # Anchors calibrated before the bands below were set
    # (/tmp/rf_proto.jl + rf_proto2.jl, 2026-11-13): the mu1 = 0
    # reduction reproduces MarchenkoPastur to ~5e-4 on the mean and
    # <= 2e-3 on the interior density; the composed law's first two
    # moments carry a positive solver bias of 0.6--1.5% at the default
    # eps (0.1% at eps = 5e-5); formed-matrix simulations at
    # (d, n, m) = (300, 450, 375) match the ReLU/erf bulk moments to
    # within rep-to-rep sd and put the ReLU outlier at 1.014--1.019
    # times mu0^2 * m. (The quadratic activation (x^2-1)/sqrt(2) is
    # NOT simulated in this testset: its entry kurtosis is 15, and its
    # empirical moments are still biased ~9% high on m2 at d = 300 --
    # a finite-size effect, not the limit; the mu1 = 0 case is
    # anchored on the exact Marchenko-Pastur reduction instead.)
    μ0r, μ1r, μsr = 1 / sqrt(2π), 0.5, sqrt(0.25 - 1 / (2π))
    μ1e, μse = 2 / sqrt(3π), sqrt((2 / π) * asin(2 / 3) - 4 / (3π))
    θ1r, θ1e = μ1r^2 + μsr^2, μ1e^2 + μse^2

    # Hermite quadrature: polynomials and smooth activations are
    # spectral; ReLU converges like 1/K in mu0/muStar (mu1 exact).
    c = hermiteCoefficients(identity)
    @test c[1] ≈ 0.0 atol = 1e-12
    @test c[2] ≈ 1.0 atol = 1e-12
    @test c[3] ≈ 0.0 atol = 1e-12
    c = hermiteCoefficients(x -> (x^2 - 1) / sqrt(2))
    @test c[1] ≈ 0.0 atol = 1e-12
    @test c[2] ≈ 0.0 atol = 1e-12
    @test c[3] ≈ 1.0 atol = 1e-12
    c = hermiteCoefficients(x -> max(x, zero(x)))
    @test c[1] ≈ μ0r atol = 2e-3
    @test c[2] ≈ μ1r atol = 1e-12
    @test c[3] ≈ μsr atol = 2e-3
    c = hermiteCoefficients(x -> max(x, zero(x)); npoints=1024)
    @test c[1] ≈ μ0r atol = 2.5e-4
    erffun = x -> 2 * cdf(Normal(), x * sqrt(2)) - 1
    c = hermiteCoefficients(erffun)
    @test c[1] ≈ 0.0 atol = 1e-10
    @test c[2] ≈ μ1e atol = 1e-10
    @test c[3] ≈ μse atol = 1e-10
    ct64 = hermiteCoefficients(tanh; npoints=64)
    ct256 = hermiteCoefficients(tanh; npoints=256)
    @test all(abs.(collect(ct64) .- collect(ct256)) .< 1e-7)
    @test_throws ArgumentError hermiteCoefficients(tanh; npoints=1)

    # mu1 = 0: exactly MarchenkoPastur(gamma, sqrt(nu)) (mu0 inert).
    F = randomFeaturesLaw(0.3, 0.0, sqrt(0.7), 1.5, 1.25)
    @test freeMean(F) ≈ 0.7 atol = 0.005
    @test freeVar(F) ≈ 0.49 * (5 / 6) atol = 0.005
    for x in (0.389, 1.283, 2.178)
        @test freeDensity(F, [x])[1] ≈ pdf(MarchenkoPastur(5 / 6, sqrt(0.7)), x) atol = 0.005
    end
    F = randomFeaturesLaw(0.0, 0.0, sqrt(1.3), 0.8, 2.0)   # gamma = 2.5
    @test freeAtoms(F) == [0.0 => 0.6]
    @test freeMean(F) ≈ 1.3 atol = 0.005

    # Exact moment formulas for the composed law (bands cover the
    # calibrated 0.6-1.5% solver bias at the default eps).
    F = randomFeaturesLaw(μ0r, μ1r, μsr, 1.5, 1.25)
    m2r = μ1r^4 * 2.25 + 2 * μ1r^2 * μsr^2 + μsr^4 + (5 / 6) * θ1r^2
    @test freeMean(F) ≈ θ1r atol = 0.02 * θ1r
    @test sum(F.weights .* F.nodes .^ 2) ≈ m2r atol = 0.04 * m2r
    # eps refinement removes most of the bias (erf parameters).
    Fe = randomFeaturesLaw(0.0, μ1e, μse, 1.5, 1.25; eps=5e-5)
    m2e = μ1e^4 * 2.25 + 2 * μ1e^2 * μse^2 + μse^4 + (5 / 6) * θ1e^2
    @test freeMean(Fe) ≈ θ1e atol = 0.0015
    @test sum(Fe.weights .* Fe.nodes .^ 2) ≈ m2e atol = 0.003

    # Linear activation: product Wishart MP_phi (x) MP_gamma, exact
    # moments m1 = 1, m2 = 1 + phi + gamma; atom rules from both
    # rectangles (population atom when phi > 1, sampling atom when
    # gamma > 1, whichever is larger).
    F = randomFeaturesLaw(0.0, 1.0, 0.0, 1.5, 1.25)
    @test freeMean(F) ≈ 1.0 atol = 0.02
    @test sum(F.weights .* F.nodes .^ 2) ≈ 1 + 1.25 + 5 / 6 atol = 0.12
    # (Atom mass compared to 1e-12, not ==: the composed population
    # path accumulates a 1-ulp normalization rounding that differs
    # between Julia 1.10 and 1.13 -- 0.6000000000000001 vs 0.6.)
    let a = freeAtoms(randomFeaturesLaw(0.0, 1.0, 0.0, 2.0, 2.5))
        @test length(a) == 1
        @test a[1].first == 0.0
        @test a[1].second ≈ 0.6 atol = 1e-12
    end
    @test freeAtoms(randomFeaturesLaw(0.0, 1.0, 0.0, 0.5, 0.75)) == [0.0 => 1 - 1 / 1.5]

    # mu0 never enters the construction; presets and the function
    # method land on the coefficient law.
    Fa = randomFeaturesLaw(0.0, μ1r, μsr, 1.5, 1.25)
    Fb = randomFeaturesLaw(0.7, μ1r, μsr, 1.5, 1.25)
    @test Fa.nodes == Fb.nodes && Fa.weights == Fb.weights
    @test freeMean(randomFeaturesLaw(:relu, 1.5, 1.25)) ≈ freeMean(Fa) atol = 1e-12
    @test freeMean(randomFeaturesLaw(x -> max(x, zero(x)), 1.5, 1.25)) ≈
        freeMean(Fa) atol = 0.005
    @test freeMean(randomFeaturesLaw(:erf, 1.5, 1.25)) ≈ θ1e atol = 0.02 * θ1e
    # Constant activation: bulk collapses to delta_0.
    @test randomFeaturesLaw(1.0, 0.0, 0.0, 1.5, 1.25).nodes == [0.0]

    # Formed-matrix simulation (seeded): ReLU bulk moments with the
    # mu0 outlier dropped, the outlier itself, and erf bulk moments
    # against the exact formulas. (d, n, m) = (200, 300, 250).
    Random.seed!(20261113)
    d2, n2, m2 = 200, 300, 250
    reps = 8
    relu = x -> max(x, zero(x))
    bmean, bm2, spikes = 0.0, 0.0, Float64[]
    emean, em2 = 0.0, 0.0
    for _ in 1:reps
        X = randn(d2, n2); W = randn(m2, d2)
        Φ = relu.((W * X) ./ sqrt(d2))
        ev = eigvals(Symmetric((Φ * Φ') ./ n2))
        push!(spikes, ev[end])
        bulk = ev[1:end-1]
        bmean += sum(bulk) / m2
        bm2 += sum(bulk .^ 2) / m2
        Φe = erffun.((W * X) ./ sqrt(d2))
        eve = eigvals(Symmetric((Φe * Φe') ./ n2))
        emean += sum(eve) / m2
        em2 += sum(eve .^ 2) / m2
    end
    @test bmean / reps ≈ θ1r atol = 0.02
    @test bm2 / reps ≈ m2r atol = 0.03
    @test 1.0 < mean(spikes) / (μ0r^2 * m2) < 1.05
    @test emean / reps ≈ θ1e atol = 0.01
    @test em2 / reps ≈ m2e atol = 0.03

    # Validation.
    @test_throws ArgumentError randomFeaturesLaw(0.0, 0.5, 0.3, 0.0, 1.25)
    @test_throws ArgumentError randomFeaturesLaw(0.0, 0.5, 0.3, 1.5, -1.0)
    @test_throws ArgumentError randomFeaturesLaw(0.0, 0.5, -0.3, 1.5, 1.25)
    @test_throws ArgumentError randomFeaturesLaw(0.0, NaN, 0.3, 1.5, 1.25)
    @test_throws ArgumentError randomFeaturesLaw(:bogus, 1.5, 1.25)
end

@testset "Brown measure (Haagerup-Larsen / single ring)" begin
    # Anchors are the worked examples of Haagerup & Larsen, J.
    # Funct. Anal. 176 (2000), verified against the primary text;
    # bands are ~3x the errors measured in calibration
    # (brown_proto.jl / brown_calib.jl, 2026-11-13) before the
    # tests were written. The radial moment identity tested below
    # is int |z|^{2k} dmu = int_0^1 S_nu(u-1)^{-k} du -- NOT the
    # *-moments of nu (for the circular element the two sides are
    # 1/(k+1) vs the Catalan numbers).
    radmoment(bm, k) = sum(0.5 * (bm.radius[i]^(2k) + bm.radius[i + 1]^(2k)) *
                           (bm.cdf[i + 1] - bm.cdf[i])
                           for i in 1:length(bm.radius) - 1)
    # Endpoint-corrected trapezoid of S_nu(u-1)^{-k} over [0, 1]
    # through the package's independent sTransform path.
    function sint(μ, bm, k; npts=4001)
        us = range(0.0, 1.0; length=npts)
        vals = [u == 0 ? bm.inner^(2k) : u == 1 ? bm.outer^(2k) :
                real(sTransform(μ, u - 1))^(-k) for u in us]
        return sum((vals[i] + vals[i + 1]) / 2 * (us[i + 1] - us[i])
                   for i in 1:npts - 1)
    end

    # Singular cases: nu = delta_c is the uniform circle law
    # (Haagerup-Larsen Prop. 4.6(i)); nu = delta_0 is delta_0.
    bm = brownMeasure([1.0], [1.0])
    @test bm.inner == bm.outer == 1.0 && bm.atom0 == 0.0
    @test isempty(bm.density) && isnan(brownDensity(bm, 1.0))
    @test radialCDF(bm, 0.999) == 0.0 && radialCDF(bm, 1.0) == 1.0
    @test brownMeasure([4.0], [1.0]).outer == 2.0
    bm = brownMeasure([0.0], [1.0])
    @test bm.atom0 == 1.0 && bm.outer == 0.0 && radialCDF(bm, 0.0) == 1.0

    # Circular element (HL Ex. 5.1): nu = MP_1, uniform unit disk.
    # (The freePoissonLaw grid carries a node at 0, weight 8e-4:
    # atom0 is that artifact, and the density is asserted on the
    # bulk, away from the grid's near-0 discreteness.)
    bm = brownMeasure(freePoissonLaw(1.0))
    @test bm.atom0 <= 1e-3 && bm.inner == 0.0
    @test bm.outer ≈ 1.0 atol = 1e-9
    for r in (0.25, 0.5, 0.75, 0.9)
        @test radialCDF(bm, r) ≈ r^2 atol = 1e-6
        @test brownDensity(bm, r) ≈ 1 / pi atol = 1e-9
    end
    for k in 1:3
        @test radmoment(bm, k) ≈ 1 / (k + 1) atol = 1e-5
    end
    @test all(isfinite, bm.density) && all(>=(0), bm.density)
    @test brownDensity(bm, 1.5) == 0.0 && radialCDF(bm, -1.0) == 0.0
    @test brownDensity(bm, 0.3 + 0.4im) ≈ brownDensity(bm, 0.5)

    # HL Ex. 5.2: free Poisson nu_c. c = 2: density 1/pi on the
    # annulus [1, sqrt(2)], radial CDF r^2 - 1. c = 0.5: atom 1/2
    # at 0 plus density 1/pi on the disk of radius sqrt(0.5).
    bm = brownMeasure(freePoissonLaw(0.5; scale=2.0))
    @test bm.inner ≈ 1.0 atol = 1e-9
    @test bm.outer ≈ sqrt(2) atol = 1e-9
    @test radialCDF(bm, 1.2) ≈ 0.44 atol = 1e-6
    @test brownDensity(bm, 1.2) ≈ 1 / pi atol = 1e-9
    bm = brownMeasure(freePoissonLaw(2.0; scale=0.5))
    @test bm.atom0 ≈ 0.5 atol = 1e-9
    @test bm.inner == 0.0
    @test bm.outer ≈ sqrt(0.5) atol = 1e-9
    @test radialCDF(bm, 0.4) ≈ 0.66 atol = 1e-6
    @test brownDensity(bm, 0.4) ≈ 1 / pi atol = 1e-9

    # HL Ex. 5.3: Bernoulli nu = 0.5 delta_0 + 0.5 delta_1: atom
    # 1/2 at 0, radial CDF 0.5/(1 - r^2), density
    # 0.5/(pi (1 - r^2)^2) on the disk of radius sqrt(0.5).
    bm = brownMeasure([0.0, 1.0], [0.5, 0.5])
    @test bm.atom0 == 0.5 && bm.inner == 0.0
    @test bm.outer ≈ sqrt(0.5) atol = 1e-12
    for r in (0.2, 0.4, 0.6)
        @test radialCDF(bm, r) ≈ 0.5 / (1 - r^2) atol = 1e-6
        @test brownDensity(bm, r) ≈ 0.5 / (pi * (1 - r^2)^2) atol = 1e-6
    end
    @test radialCDF(bm, 0.0) == 0.5

    # Two-point nu: exact radii sqrt(1.6), sqrt(2.5); median radius
    # exactly sqrt(2); the CDF maps onto the mass coordinate (u at
    # the sTransform radii); moment identity to ~1e-4 calibrated,
    # measured 4e-7 worst at k = 3.
    bm = brownMeasure([1.0, 4.0], [0.5, 0.5])
    @test bm.inner ≈ sqrt(1.6) atol = 1e-10
    @test bm.outer ≈ sqrt(2.5) atol = 1e-10
    @test radialCDF(bm, sqrt(2.0)) ≈ 0.5 atol = 1e-9
    @test radialCDF(bm, bm.inner) == 0.0 && radialCDF(bm, bm.outer) == 1.0
    μ2 = discreteLaw([1.0, 4.0], [0.5, 0.5])
    for u in (0.1, 0.3, 0.5, 0.7, 0.9)
        r = sqrt(1 / real(sTransform(μ2, u - 1)))
        @test radialCDF(bm, r) ≈ u atol = 1e-6
    end
    for k in 1:3
        @test radmoment(bm, k) ≈ sint(μ2, bm, k) atol = 1e-5
    end

    # Distribution input (quantile grid): Gamma(2, 1.5) has
    # E[T] = 3, E[1/T] = 2/3 exactly; grid errors measured at
    # hpoints = 401 (outer 4e-4, inner 1.3e-2); moment identity
    # holds against the same grid's S-transform.
    using Distributions: quantile
    bm = brownMeasure(Gamma(2, 1.5))
    @test bm.outer ≈ sqrt(3) atol = 0.005
    @test bm.inner ≈ sqrt(1.5) atol = 0.02
    qs = [(i - 0.5) / 401 for i in 1:401]
    μg = discreteLaw(quantile.(Ref(Gamma(2, 1.5)), qs), fill(1.0, 401))
    @test radmoment(bm, 1) ≈ sint(μg, bm, 1) atol = 1e-5

    # Validation.
    @test_throws ArgumentError brownMeasure(Float64[], Float64[])
    @test_throws ArgumentError brownMeasure([-1.0, 2.0], [0.5, 0.5])
    @test_throws ArgumentError brownMeasure([1.0], [-1.0])
    @test_throws ArgumentError brownMeasure([1.0], [0.0])

    # Formed-matrix simulation (GKZ single ring): A = U P, U Haar,
    # P = diag(1 x250, 2 x250) for the two-point nu. Calibrated at
    # this seed/size: pooled KS 0.031 (deviation in the finite-n
    # edge layers), interior point deviations <= 6e-3, extremes
    # overshoot the outer radius by ~2.3% on average.
    Random.seed!(20261113)
    n = 500
    bm = brownMeasure([1.0, 4.0], [0.5, 0.5])
    allmod = Float64[]; allang = ComplexF64[]
    maxmod = Float64[]; minmod = Float64[]
    for rep in 1:10
        U = randUnitary(n)
        P = Diagonal(vcat(fill(1.0, n ÷ 2), fill(2.0, n - n ÷ 2)))
        ev = eigvals(U * P)
        m = abs.(ev)
        append!(allmod, m); append!(allang, ev ./ m)
        push!(maxmod, maximum(m)); push!(minmod, minimum(m))
    end
    sort!(allmod)
    Ntot = length(allmod)
    ks = 0.0
    for (i, x) in enumerate(allmod)
        F = radialCDF(bm, x)
        ks = max(ks, abs(F - i / Ntot), abs(F - (i - 1) / Ntot))
    end
    @test ks <= 0.06
    ecdf(r) = count(x -> x <= r, allmod) / Ntot
    for r in (1.35, 1.42, 1.50)
        @test abs(ecdf(r) - radialCDF(bm, r)) <= 0.02
    end
    @test 1.0 <= mean(maxmod) / bm.outer <= 1.08
    @test 0.90 <= mean(minmod) / bm.inner <= 1.02
    @test mean(allmod .< 0.97 * bm.inner) + mean(allmod .> 1.03 * bm.outer) <= 0.002
    @test abs(mean(allang)) <= 0.05 && abs(mean(allang .^ 2)) <= 0.05

    # Ginibre end-to-end (the circular law by simulation).
    Random.seed!(20261114)
    allmod = Float64[]; maxmod = Float64[]
    for rep in 1:10
        G = randn(ComplexF64, n, n) ./ sqrt(n)
        m = abs.(eigvals(G))
        append!(allmod, m); push!(maxmod, maximum(m))
    end
    sort!(allmod)
    ks = 0.0
    for (i, x) in enumerate(allmod)
        F = min(x^2, 1.0)
        ks = max(ks, abs(F - i / Ntot), abs(F - (i - 1) / Ntot))
    end
    @test ks <= 0.06
    @test 0.98 <= mean(maxmod) <= 1.08

    # Bernoulli simulation: the atom is exact in finite matrices
    # (250 eigenvalues at 0), the rest follow the law.
    Random.seed!(20261116)
    bm = brownMeasure([0.0, 1.0], [0.5, 0.5])
    allmod = Float64[]
    for rep in 1:8
        U = randUnitary(n)
        P = Diagonal(vcat(fill(1.0, n ÷ 2), fill(0.0, n - n ÷ 2)))
        append!(allmod, abs.(eigvals(U * P)))
    end
    @test mean(allmod .< 1e-8) ≈ 0.5 atol = 0.005
    nz = filter(x -> x > 1e-6, allmod)
    sort!(nz)
    Nnz = length(nz)
    ks = 0.0
    for (i, x) in enumerate(nz)
        F = (radialCDF(bm, x) - 0.5) / 0.5
        ks = max(ks, abs(F - i / Nnz), abs(F - (i - 1) / Nnz))
    end
    @test ks <= 0.06
end

@testset "RIE finite-size bias (characterized)" begin
    # Seeded characterization of the bias documented in rieEigenvalues:
    # at the default broadening eta = p^(-1/2) the mean cleaned eigenvalue
    # under the null is biased up by ~ c(gamma) p^(-1/2) (c(0.5) ~ 1.3,
    # so ~ 1.09 at p = 200, gamma = 0.5); eta = p^(-2/3) cuts the bias
    # roughly threefold. Bands sit several standard errors around the
    # measured values, tight enough to catch a prescription change.
    Random.seed!(20261027)
    p, n = 200, 400
    γ = p / n
    X = randn(p, n) / sqrt(n)
    ev = eigvals(Symmetric(X * X'))
    ξd = rieEigenvalues(ev, γ)
    @test 1.04 < mean(ξd) < 1.15
    ξ23 = rieEigenvalues(ev, γ; η=p^(-2 / 3))
    @test abs(mean(ξ23) - 1) < abs(mean(ξd) - 1) - 0.02
    @test abs(mean(ξ23) - 1) < 0.07
    # The ASCII spelling `eta` is an alias for the Greek keyword `η`.
    @test rieEigenvalues(ev, γ; eta=0.05) == rieEigenvalues(ev, γ; η=0.05)
    @test rieEigenvalues(ev, γ; eta=p^(-2 / 3)) == ξ23
end

@testset "Variance-profile Wigner law (QVE)" begin
    # Anchors calibrated before the bands below were set
    # (hidden_files/qve_proto.jl + qve_calib1-5.jl): the constant
    # profile reproduces the semicircle (grid second moment to
    # 2.5e-5 at sigma = 1; freeDensity carries its own eps = 0.01
    # smoothing, deviations <= 1.6e-3), the block-diagonal mixture is
    # exact with fraction-weighted radii 2 sqrt(b p) (moments to
    # 1e-4), the two-block law matches formed-matrix simulation
    # (pooled sup CDF distance 0.001 at n = 400, edge 2.156 approached
    # from below), and solver residuals are <= 2e-10 across constant,
    # block, band, and fully inhomogeneous profiles.
    # Constant profile = semicircleLaw.
    for σ in (1.0, 1.7)
        mu = profileWignerLaw(fill(σ^2, 30, 30))
        @test freeMean(mu) ≈ 0.0 atol = 1e-8
        @test freeVar(mu) ≈ σ^2 rtol = 5e-4
        for x in (-1.0, 0.0, 0.7)
            @test freeDensity(mu, [x])[1] ≈ pdf(Semicircle(2σ), x) atol = 0.004
        end
        # Outside the support the density vanishes.
        @test freeDensity(mu, [2.5σ])[1] < 0.005
    end
    # Block-diagonal profile: exact mixture, block b on fraction p
    # contributing a semicircle of radius 2 sqrt(b p) with weight p:
    # 0.6 * SC(sqrt(1.35)) + 0.4 * SC(sqrt(0.256)).
    mu = profileWignerLaw([60, 40], [2.25 0.0; 0.0 0.64])
    @test freeMean(mu) ≈ 0.0 atol = 1e-8
    @test freeVar(mu) ≈ 0.6 * 1.35 + 0.4 * 0.256 atol = 5e-4
    mix(x) = 0.6 * pdf(Semicircle(2 * sqrt(1.35)), x) +
             0.4 * pdf(Semicircle(2 * sqrt(0.256)), x)
    for x in (0.0, 0.5, 2.0)
        @test freeDensity(mu, [x])[1] ≈ mix(x) atol = 0.008
    end
    # Block form and matrix form are the same computation.
    Sb = zeros(20, 20)
    Sb[1:12, 1:12] .= 2.0; Sb[13:20, 13:20] .= 1.0
    Sb[1:12, 13:20] .= 0.3; Sb[13:20, 1:12] .= 0.3
    mb = profileWignerLaw([12, 8], [2.0 0.3; 0.3 1.0])
    @test mb.nodes == profileWignerLaw(Sb).nodes
    @test mb.weights == profileWignerLaw(Sb).weights
    # Two-block profile vs formed-matrix simulation (seeded): pooled
    # moments and CDF against the law, largest eigenvalue below the
    # predicted edge 2.156 at the shallow-edge TW scale.
    Random.seed!(20261113)
    mu2 = profileWignerLaw([150, 150], [2.0 0.5; 0.5 1.0])
    @test freeVar(mu2) ≈ 1.0 atol = 5e-4
    S300 = zeros(300, 300)
    S300[1:150, 1:150] .= 2.0; S300[151:300, 151:300] .= 1.0
    S300[1:150, 151:300] .= 0.5; S300[151:300, 1:150] .= 0.5
    allex = Float64[]
    lmax = Float64[]
    for r in 1:15
        ev = eigvals(randProfileWigner(S300))
        append!(allex, ev)
        push!(lmax, ev[end])
    end
    @test abs(mean(allex .^ 2) - 1.0) < 0.012
    supd = 0.0
    for x in range(-2.3, 2.3; length=47)
        ecdf = count(v -> v <= x, allex) / length(allex)
        lcdf = sum(w for (nd, w) in zip(mu2.nodes, mu2.weights) if nd <= x)
        supd = max(supd, abs(ecdf - lcdf))
    end
    @test supd < 0.01
    @test 2.0 < mean(lmax) < 2.2
    # Band profile: second moment is exactly mean(S); the Anderson
    # solver path (200 groups) lands on it.
    n = 200
    Sband = [abs(i - j) <= 20 ? 1.0 : 0.0 for i in 1:n, j in 1:n]
    @test freeVar(profileWignerLaw(Sband)) ≈ sum(Sband) / n^2 atol = 5e-4
    # Fully inhomogeneous profile (Anderson path): moments and sanity.
    Random.seed!(20261114)
    n = 60
    Sr = 0.5 .+ rand(n, n)
    Sr = (Sr + Sr') / 2
    mr = profileWignerLaw(Sr)
    @test freeMean(mr) ≈ 0.0 atol = 1e-6
    @test freeVar(mr) ≈ sum(Sr) / n^2 atol = 5e-4
    @test all(isfinite, mr.nodes) && all(w -> w >= 0, mr.weights)
    # Zero rows: exact atom at 0, rest of the law untouched.
    Sz = fill(1.0, 30, 30)
    Sz[7, :] .= 0.0
    Sz[:, 7] .= 0.0
    mz = profileWignerLaw(Sz)
    @test freeAtoms(mz) == [0.0 => 1 / 30]
    @test freeVar(mz) ≈ sum(Sz) / 900 atol = 5e-4
    @test profileWignerLaw(zeros(4, 4)).nodes == [0.0]
    # Sampler: types, symmetry, and entry variances (seeded).
    @test randProfileWigner(fill(1.0, 40, 40)) isa Symmetric
    @test randProfileWigner(fill(1.0, 40, 40); complex=true) isa Hermitian
    Random.seed!(20261115)
    S60 = zeros(60, 60)
    S60[1:30, 1:30] .= 2.0; S60[31:60, 31:60] .= 1.0
    S60[1:30, 31:60] .= 0.5; S60[31:60, 1:30] .= 0.5
    acc = 0.0
    for r in 1:400
        acc += randProfileWigner(S60)[1, 31]^2
    end
    @test 0.0055 < acc / 400 < 0.0115
    # Validation.
    @test_throws ArgumentError profileWignerLaw(ones(3, 4))
    @test_throws ArgumentError profileWignerLaw([1.0 -0.5; -0.5 1.0])
    @test_throws ArgumentError profileWignerLaw([1.0 0.9; 0.1 1.0])
    @test_throws ArgumentError profileWignerLaw([1.0 NaN; NaN 1.0])
    @test_throws ArgumentError profileWignerLaw([10, 10], [1.0 0.0 0.0])
    @test_throws ArgumentError profileWignerLaw([0, 10], [1.0 0.0; 0.0 1.0])
    @test_throws ArgumentError profileWignerLaw([10, 10], [1.0 -0.5; -0.5 1.0])
    @test_throws ArgumentError randProfileWigner([1.0 -1.0; -1.0 1.0])
end

@testset "Aqua quality checks" begin
    # Ambiguities, unbound type parameters, undefined exports, stale and
    # compat-bounded dependencies, type piracy, persistent tasks, and a
    # docstring for every exported name. Aqua is a test-only dependency
    # (see [extras]/[targets] in Project.toml), never a runtime dep.
    Aqua.test_all(RandomMatrix)
end

include("test_spectralformfactor.jl")

include("test_jacobitwcorrection.jl")

include("test_lsstest.jl")
