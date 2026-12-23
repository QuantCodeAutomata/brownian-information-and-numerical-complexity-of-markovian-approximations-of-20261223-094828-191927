# Results

A. Tanaka, "Brownian Information and Numerical Complexity of Markovian Approximations of the
Volterra Square-Root Process", arXiv:2612.37253v1 [q-fin.CP], 2026.

The paper reports no numerical experiments. Each verdict compares a computed quantity with the
corresponding theoretical statement: *reproduced* (holds, or within 10% of the predicted value),
*partially reproduced*, or *not reproduced* (difference above 50% or the qualitative statement
does not hold). Constants that the paper leaves unspecified are only checked for boundedness.
All data are simulated Brownian paths.

## Monte Carlo verification of the Brownian information complexity constant (Theorem 2.1, Corollary 2.2, Theorem B.2)

Fine proxy mesh M = 2^15, 8000 path pairs, C_n in {2,3,4,6,8,10}, alpha in {0.25, 0.4}.
Tables `exp1_*.csv`, figures `exp1_information_*.png`.

| Metric | Predicted | Observed | Verdict |
|---|---|---|---|
| -log E_n(N)/z_n | approaches gamma_T (2 to 2.3) | 3.1 to 14.5 | not reproduced |
| E_n(ceil(e^{z C_n})) bounded away from 0, basic model, terminal | positive lower envelope | z=0.5: 0.019 to 0.102; z=1: decreases from about 0.012 to 0.002-0.005 | partially reproduced |
| slope of log E_n(N) in log N at C_n=10 (basic, terminal) | -0.2 (alpha 0.25), -0.23 (alpha 0.4) | -0.65, -0.86 | not reproduced |
| log N_n/(C_n log C_n) for eps_n = C_n^{-r} | nu^2 r/(2 b_partial) | 0.005 to 0.60 times the prediction | not reproduced |
| integrated variance: same constant | gamma_T | slope -0.57 to -0.58 at C_n=10 | not reproduced |
| independence of lambda (slope at C_n=10) | equal | differs by 1-7% | reproduced for the slopes; the constant itself is not |
| shift with x_0 (ratio of slopes at C_n=10, terminal) | 1.11 (alpha 0.25), 1.15 (alpha 0.4) | 1.04, 1.21 | partially reproduced |
| mesh lower bound E_n(N) >= c h^2/(h or eta_n)^{1+2alpha} | c > 0 | smallest ratio over meshes 0.002 or larger | reproduced |
| coarse-mesh slope in h | 1-2 alpha is what the bound permits at most for h >> eta_n | faster decay than 1-2 alpha, approaching it as C_n grows | partially reproduced |

The local-slope study (`exp1_local_slopes.csv`) does not show the slope reaching -gamma_T/C_n at
finer observation grids, also with the drift-implicit proxy. The cause of the gap was not
identified. The proxy bias is visible at the finest observation grids
(`exp1_proxy_refinement.csv`: up to about 40% between M = 2^15 and 2^16 at N = 1024, which is
outside the grids N <= 512 of the main tables).

## Strong convergence rate of signed and positive-part Euler schemes (Theorem 5.3, Proposition 5.2, Lemma 5.1)

4000 paths, C_n in {1.5,2,3,4}, h = 2^-4 to 2^-14, reference mesh 2^-19. Tables `exp2_*.csv`.

| Metric | Predicted | Observed | Verdict |
|---|---|---|---|
| exponent of E\|X_T^n - Y_T\|^2 in h | xi/(1+xi) = 0.33 to 0.60 (upper bound) | 0.91 to 1.11 | not reproduced as an exact slope |
| error <= K h^{xi/(1+xi)} | bounded K | K needed at most 3.04 | reproduced |
| signed and positive-part share the rate | equal | slopes differ by at most 0.03 | reproduced |
| increment norm / K_p scale d_n h + C_n sqrt(h) | bounded | 0.5 to 5.1 | reproduced |
| E\|sigma_0 increment\|^2 / ((d_n + C_n^2) h) | bounded | 0.07 to 0.51 | reproduced |
| moments uniformly bounded in h | bounded | stable across levels; p=2 moment rises with C_n up to 5.6 | reproduced in h |
| max_j \|G_j - k_n(jh)/C_n\| <= 2 d_n h | ratio <= 1 | at most 0.084 | reproduced |

Theorem 5.3 is an upper bound, so a faster observed decay does not contradict it.

## Exponential boundary-window resolution phase transition for positive-part Euler (Theorem 2.3, Lemma 6.3, Corollary 6.5)

40 000 paths, theta = 0.5, C_n in {4,6,8,10}, N = ceil(e^{B C_n}) up to 2^17. Tables `exp3_*.csv`.

| Metric | Predicted | Observed | Verdict |
|---|---|---|---|
| B > theta: window probability common to all B and equal to the reference | equality | B=1: within 2% of the exact value at C_n=4 (alpha 0.25) and 1% at C_n=10 (alpha 0.4); B=0.75 is still 44% below at C_n=10 (alpha 0.4) | partially reproduced |
| B <= theta: window probability tends to 0 | decay | B=0.25: 0.0114 (C_n=4) to 0 (C_n=8), alpha 0.25 | reproduced |
| positive limit p_theta(T) | positive limit in C_n | exact values still decreasing: 0.104, 0.046, 0.022, 0.011 (alpha 0.25) | not reproduced over this C_n range |
| Lemma 6.3 negative-memory bound on the good event | ratio <= 1 | at most 0.979 | reproduced |
| Corollary 6.5 small-ball envelope | bounded ratio | ratio at most 0.145, decreasing in C_n | reproduced |

## Polynomial-step preservation of the boundary law by CIR schemes (Theorems 6.6-6.11, Corollary 6.10)

Scheme laws are computed from their exact Laplace transforms; 20 000 sampled paths check them.
Tables `exp4_*.csv`.

| Metric | Predicted | Observed | Verdict |
|---|---|---|---|
| window probability of both CIR schemes against X_T^n | convergence to the same value | relative differences of a few percent or less (`exp4_window_probabilities.csv`) | reproduced |
| repair criterion with the scheme's own input | recovers the profile | relative differences below 2% in the rows shown in `exp4_repair_criterion.csv` | reproduced |
| deterministic immigration fails | collapse | relative difference reaches -100% for large C_n | reproduced |
| joint coefficients reach their limits (Corollary 6.10) | log S_n / C_n to 0 | -2.25 to -0.58, still far from the limit | not reproduced over this C_n range |
| sampled and transform values agree | equal | within 1.9 standard errors (`exp4_sampling_checks.csv`) | reproduced |

## Gaussian anti-concentration, necessary step counts and Wasserstein obstruction for signed Euler (Lemma 6.1, Corollary 6.2)

40 000 paths, C_n in {3,5,7}. Tables `exp5_*.csv`.

| Metric | Predicted | Observed | Verdict |
|---|---|---|---|
| negative moments below the bound of Lemma 6.1 (j >= 2) | ratio <= 1 | block medians at most 0.95; raw means up to 7.0 at p=0.9 | reproduced with block medians |
| half-argument contraction | ratio <= 1 | at most 0.95 | reproduced |
| step count N_* for positive window mass | N_* >= const C_n^2/a_n | N_*/(C_n^2/a_n) = 0.10 to 0.32 | reproduced |
| sufficient mesh recovers p_theta(T) | equality in the limit | relative differences -26% to +2% | partially reproduced |
| W_p >= const r_n | ratio bounded below | W_p/r_n at least 0.19 | reproduced |

Signed Euler with d_n h > 2 is unstable; those rows of `exp5_wasserstein.csv` have very large W_p.

## Multilevel Monte Carlo level-variance bounds and work lower bounds (Corollaries 2.4, 7.1, 7.3, Theorem 7.2)

100 000 coupled paths, 20 000 bridge pairs, C_n in {1.5,2,2.5}. Tables `exp6_*.csv`.

| Metric | Predicted | Observed | Verdict |
|---|---|---|---|
| no uniform power law K C_n^a h^beta | normalised variance grows in n | grows for 25 of 40 (a, beta, P_0, alpha, scheme) cases | partially reproduced |
| conditional variance of the fine value given the coarse record | positive lower bound | at least 3.6e-4 | partially reproduced (only three C_n values) |
| sum of sqrt(v_l) over the window | bounded below | at least 0.28 | reproduced |
| C_n^2 max v_l | bounded below | at least 0.040 | reproduced |
| work / (eps^-2 e^{A C_n}) | bounded below | 0.43 to 38 | reproduced |

## Terminal splitting-stage obstructions and shrinking-strike variance puts (Theorem 6.12, Proposition 6.13, Section 6.6)

Tables `exp7_*.csv`.

| Metric | Predicted | Observed | Verdict |
|---|---|---|---|
| terminal value above the drift-flow bound | holds | holds in all cases | reproduced |
| drift-terminal put is zero when the bound exceeds the strike | 0 | 0 in the 35 of 64 cases where it does | reproduced |
| pure-diffusion window bound | ratio <= 1 | at most 0.368 | reproduced |
| two-depth bound | holds | holds in all cases | reproduced |
| normalised put / window probability | tends to 1 | 0.49 to 0.78 for C_n <= 12, rising to 0.74-0.87 at C_n = 32 | partially reproduced |
| drift-split scheme negative iff C_n > 4b/nu^2 | exact | exact | reproduced |

## Dimension-uniform CIR/squared-Bessel information estimates (Lemmas 3.1, 3.2, A.1, A.2, Theorem A.3)

Tables `exp8_*.csv`, figure `exp8_local_cir.png`.

| Metric | Predicted | Observed | Verdict |
|---|---|---|---|
| survival probability against the incomplete beta law (kappa = 0) | equal | largest absolute z-score 2.3 | reproduced |
| two-sided order delta (s/t)^{1-delta/2} | bounded ratio | ratio 0.33 to 1.0 | reproduced |
| E\|Z1-Z2\| / delta | between c > 0 and 4 | 0.31 to 1.94 | reproduced |
| L1 grid exponent (lower bound c delta M^{-delta/2}) | slope -delta/2 | -0.035 to -0.043 (delta 0.05), -0.11 (0.2), -0.36 (0.9) against -0.025, -0.1, -0.45 | partially reproduced |
| square-root exponent (1/2+zeta) delta, small delta | slope about -delta/2 | -0.037 to -0.048 (delta 0.05), -0.38 (delta 0.5), -0.71 (delta 0.9) | partially reproduced |
| inequalities (53) | hold | no violations | reproduced |

The theorem covers delta <= delta_zeta only, so the large-delta slopes are outside its range.

## Deviations from the paper

- All data are synthetic; the paper reports no numerical study, so parameter values and Monte Carlo
  sizes that it does not specify are choices recorded in `src/config.py`.
- Kernel: geometric midpoint quadrature of the Gamma integral with log-spacing 0.5 and fixed
  smallest rate 1e-3 (the paper does not give node placements). With a fixed smallest rate, k_n
  does not converge to t^-alpha exactly: k_n(T)/T^-alpha is 0.82 (alpha 0.25) and 0.94 (alpha 0.4)
  (`exp1_kernel_conditions.csv`), so condition (1) of the paper is met only approximately.
- Scheme (31) integrates the deterministic input and the memory term exactly over each cell.
- Conditional variances use two conditionally independent Brownian bridges, as in the proof of
  Lemma 3.1. The antithetic bridge 2G/m - dW of the experiment description is not conditionally
  independent and doubles the estimate for linear functionals.
- Reference laws of X_T^n and of the CIR schemes use the backward Riccati system (Theorem 6.4)
  with Laplace inversion; frozen-memory CIR simulation cross-checks it (`exp3_reference.csv`).
- The drift-implicit square-root proxy in the local-slope study of the first experiment is an
  addition that requires nu^2 C_n <= 4b.
- Step counts are capped (frozen-memory transform 2^18, conditional-mean transform and signed
  Euler 2^15), so some prescribed polynomial counts are truncated (columns `N_prescribed`, `N`).
- The conditional-mean scheme samples its cell transition with sub-stepped exact CIR transitions.
- The full Monte Carlo configuration exceeded the replication's time limit. Executed and full
  sizes, with run times of the executed runs and estimates for the full ones (linear scaling in
  paths times steps), are listed below. `python -m exp.expN --full` runs the full configuration.

| Experiment | Executed | Full | Executed run time | Estimated full run time |
|---|---|---|---|---|
| exp1 | 8000 pairs, M=2^15 | 1e5 pairs, M=2^17 | 1.6 h | about 3 days |
| exp2 | 4000 paths | 1e5 paths | 0.9 h | about 1 day |
| exp3 | 40 000 paths, N <= 2^17 | 2e5 paths, N <= 2^20 | 0.4 h | about 17 h |
| exp4 | 20 000 paths, N <= 2^18 | 2e5 paths, N <= 2^21 | 1.1 h | about 11 h |
| exp5 | 40 000 paths | 1e6 paths | 0.4 h | about 11 h |
| exp6 | 1e5 paths, 2e4 pairs | 4e5 paths, 1e5 pairs | 0.9 h | about 4 h |
| exp7 | 40 000 paths | 1e6 paths | 0.1 h | about 3 h |
| exp8 | 1e5 paths, 2e4 pairs, 2^14 cells | 1e6 paths, 1e6 pairs, 2^16 cells | 2.4 h | about 3 weeks |

## Not reproduced

- The paper has no numerical tables or figures to reproduce.
- Adaptive and chronological observation rules of Theorem 2.1 are not tested; only uniform grids.
- The large-C_n limits (the constant of Theorem 2.1, the positive limit p_theta(T), the limits of
  Corollary 6.10) are not reached over the C_n values that are computationally feasible here.
