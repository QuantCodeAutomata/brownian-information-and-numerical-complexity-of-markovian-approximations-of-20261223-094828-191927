"""Experiment parameters (module-level variables only).

The paper reports no numerical experiments and specifies no Monte Carlo sizes.
``*_FULL`` values are the large configuration selected by ``--full``; ``*_RUN``
values are the reduced configuration executed by default.
"""

import math

# --- Shared model and kernel -------------------------------------------------
ALPHAS = (0.25, 0.40)  # singularity exponent of k(t)=t^-alpha (-); Section 2
HORIZON = 1.0  # maturity T (years); not specified in the paper
NU = 1.0  # vol-of-vol nu (-); eq (2), value not specified in the paper
B_DRIFT = 1.0  # drift level b (-); eq (2), value not specified in the paper
X0_GENERAL = 0.5  # initial state x_0 of the general-parameter variant (-); not specified in the paper
LAMBDA_GENERAL = 1.0  # mean reversion lambda of the general-parameter variant (1/year); not specified in the paper
KERNEL_DELTA = 0.5  # log-spacing of the quadrature rates (-); node placement not specified in the paper
KERNEL_LAMBDA_MIN = 1e-3  # smallest quadrature rate (1/year); node placement not specified in the paper
SEED = 20261223  # base random seed (-); not specified in the paper
N_CHUNKS = 64  # independently seeded Monte Carlo blocks (-); not specified in the paper

# --- Exact reference (Riccati transform and Laplace inversion) ----------------
RICCATI_STEPS = 3000  # steps of the graded Strang solver of the Riccati system (-); Theorem 6.4
RICCATI_S_MIN_FACTOR = 1e-3  # first node relative to 2/(nu^2 C^2 |q|) (-); numerical choice
EULER_INVERSION_A = 18.4  # Abate-Whitt discretisation parameter (-); numerical choice
EULER_INVERSION_N = 30  # plain terms of the Abate-Whitt series (-); numerical choice
EULER_INVERSION_M = 12  # Euler-summation terms (-); numerical choice

# --- Experiment 1: Brownian information ---------------------------------------
E1_C_VALUES = (2.0, 3.0, 4.0, 6.0, 8.0, 10.0)  # kernel values C_n (-); Theorem 2.1
E1_VARIANTS = ((0.0, 0.0), (0.0, 1.0), (0.5, 0.0), (0.5, 1.0))  # (x_0, lambda) (-); eq (2)
E1_PAIRS_FULL = 100_000  # path pairs per configuration (-); not specified in the paper
E1_PAIRS_RUN = 8_000  # path pairs executed (-)
E1_FINE_CELLS_FULL = 2**17  # fine proxy mesh cells M (-); not specified in the paper
E1_FINE_CELLS_RUN = 2**15  # fine proxy mesh cells executed (-)
E1_GRID_LOG2 = tuple(range(0, 10))  # dyadic observation grids N = 2^k (-); not specified in the paper
E1_Z_VALUES = (0.5, 1.0, 2.0)  # z = log N / C_n (-); Theorem 2.1 part 1
E1_Z_MIN_SUBSTEPS = 16  # smallest M / N for a grid N = ceil(e^{z C_n}) (-); numerical choice
E1_R_VALUES = (1.0, 2.0, 3.0)  # accuracy exponent r in eps_n = C_n^{-r} (-); r > 0 in Corollary 2.2, values not specified in the paper
E1_PROXY_CHECK_C = (4.0, 8.0)  # C_n values of the sub-mesh refinement study (-)
E1_PROXY_PAIRS = 4_000  # path pairs of the sub-mesh refinement study (-)
E1_LOCAL_C = (2.0, 3.0)  # C_n values of the local-slope study (-); numerical choice
E1_LOCAL_CELLS = (64, 256, 1024, 4096)  # observation grids of the local-slope study (-); numerical choice
E1_LOCAL_MESH_LOG2 = (16, 18)  # proxy meshes M = 2^k of the local-slope study (-); numerical choice
E1_LOCAL_PAIRS = 2_000  # path pairs of the local-slope study (-)

# --- Experiment 2: strong Euler error ------------------------------------------
E2_C_VALUES = (1.5, 2.0, 3.0, 4.0)  # kernel values C_n (-); Theorem 5.3
E2_LEVELS_LOG2 = tuple(range(4, 15))  # mesh levels h = T 2^-l (-); Theorem 5.3
E2_REF_EXTRA_LEVELS = 5  # reference h_ref = h_min / 2^this (-); numerical choice (>= 32x finer)
E2_PATHS_FULL = 100_000  # paths (-); not specified in the paper
E2_PATHS_RUN = 4_000  # paths executed (-)
E2_MOMENT_ORDERS = (2.0, 4.0, 8.0)  # moment orders p (-); Proposition 5.2
E2_MOMENT_PATHS = 20_000  # paths of the moment diagnostics (-)
E2_MOMENT_LEVELS_LOG2 = (6, 8, 10, 12, 14)  # mesh levels of the moment diagnostics (-)
E2_REF_CHECK_C = (2.0, 4.0)  # C_n values of the reference refinement check (-)
E2_REF_CHECK_PATHS = 2_000  # paths of the reference refinement check (-)

# --- Experiment 3: boundary-window phase transition ------------------------------
E3_C_VALUES = (4.0, 6.0, 8.0, 10.0)  # kernel values C_n (-); Theorem 2.3
E3_THETA = 0.5  # window depth theta (-); Theorem 2.3
E3_B_VALUES = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)  # mesh exponents B, N = ceil(e^{B C_n}) (-); eq (36)
E3_MAX_STEPS_FULL = 2**20  # largest N simulated (-); feasibility cap
E3_MAX_STEPS_RUN = 2**17  # largest N executed (-)
E3_PATHS_FULL = 200_000  # paths (-); not specified in the paper
E3_PATHS_RUN = 40_000  # paths executed (-)
E3_LEMMA_P = (2.0, 4.0)  # exponents P of Lemma 6.3 (-)
E3_LEMMA_K = (0.25, 0.5, 1.0, 2.0)  # scanned constants K_P (-); not specified in the paper
E3_LARGE_STEPS = 2**15  # meshes above this use a quarter of the paths (-); numerical choice
E3_CIR_MAX_STEPS = 2**14  # cap of the frozen-memory reference step count (-); feasibility cap
E3_CIR_PATHS = 40_000  # paths of the frozen-memory reference (-)
E3_WIDTH_FRACTIONS = (0.0625, 0.25, 1.0)  # widths as fractions of b C_n h / 8 (-); Corollary 6.5

# --- Experiment 4: CIR schemes with polynomial step counts -----------------------
E4_C_VALUES = (3.0, 5.0, 8.0, 12.0)  # kernel values C_n (-); Theorem 2.3
E4_THETAS = (0.5, 1.0)  # window depths theta (-); Theorem 2.3
E4_GAMMA = 0.5  # step-count margin gamma (-); Theorem 2.3, value not specified in the paper
E4_MAX_STEPS_FULL = 2**21  # largest N simulated (-); feasibility cap
E4_MAX_STEPS_RUN = 2**18  # largest N of the frozen-memory transform executed (-)
E4_COND_MAX_STEPS = 2**19  # largest N of the conditional-mean transform (-); feasibility cap
E4_EULER_MAX_STEPS = 2**15  # largest N of the sampled Euler comparison (-); feasibility cap
E4_CHECK_C = (3.0, 5.0)  # C_n values of the sampling cross-checks (-)
E4_CHECK_ALPHA = 0.40  # alpha of the sampling cross-checks (-)
E4_CHECK_PATHS = 40_000  # paths of the sampling cross-checks (-)
E4_RESIDUAL_C = (3.0, 5.0, 8.0)  # C_n values of the residual bounds (44)-(45) (-)
E4_RESIDUAL_MAX_STEPS = 2**11  # largest N of the coupled residual runs (-); feasibility cap
E4_RESIDUAL_SUBSTEPS = 4  # sub-mesh cells per scheme cell in the coupled runs (-)
E4_RESIDUAL_PATHS = 4_000  # paths of the coupled residual runs (-)
E4_PATHS_FULL = 200_000  # paths (-); not specified in the paper
E4_PATHS_RUN = 20_000  # paths executed (-)
E4_SUBSTEPS = 2  # CIR sub-steps per cell of the conditional-mean scheme (-); eq (47) approximation
E4_SUBSTEP_STUDY = (1, 2, 4, 8)  # sub-step refinement study (-)
E4_M_STAR = 0.5  # Laplace range q <= e^{M* C_n} (-); Theorem 6.8, eq (44)
E4_Q_POINTS = 12  # points of the q grid (-); numerical choice

# --- Experiment 5: signed Euler anti-concentration ----------------------------
E5_C_VALUES = (3.0, 5.0, 7.0)  # kernel values C_n (-); Corollary 6.2
E5_THETA = 0.5  # window depth theta (-); Corollary 6.2
E5_P_VALUES = (0.25, 0.5, 0.9)  # negative-moment orders p in (0,1) (-); Lemma 6.1
E5_PATHS_FULL = 1_000_000  # paths (-); not specified in the paper
E5_PATHS_RUN = 40_000  # paths executed (-)
E5_MOMENT_STEPS = 1024  # grid of the negative-moment study (-); numerical choice
E5_RATIOS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)  # N / (C_n^2 / a_n) (-); Corollary 6.2
E5_MAX_STEPS = 2**15  # largest N simulated (-); feasibility cap
E5_ZETAS = (0.5, 1.0)  # zeta = lim log(1/h)/C_n of the Wasserstein study (-); eq (35)
E5_W_ORDERS = (1.0, 2.0)  # Wasserstein orders p (-); Corollary 6.2
E5_EPS_STAR = 0.25  # margin eps_* of the sufficient mesh (-); Corollary 6.2
E5_SUFFICIENT_C = (3.0, 4.0, 5.0)  # C_n values with a feasible sufficient mesh (-)
E5_THRESHOLD_FRACTION = 0.5  # window mass, as a fraction of P(X <= a), that defines N_* (-); numerical choice
E5_W_C_VALUES = (3.0, 5.0, 7.0, 9.0)  # kernel values C_n of the Wasserstein study (-)
E5_REFERENCE_STEPS = 2**12  # frozen-memory steps of the reference sample of X_T^n (-)

# --- Experiment 6: multilevel level variances ---------------------------------
E6_C_VALUES = (1.5, 2.0, 2.5)  # kernel values C_n (-); Corollary 2.4
E6_A_B = ((1.0, 3.0), (1.0, 4.0), (2.0, 4.0))  # window exponents A < B (-); Theorem 7.2
E6_PATHS_FULL = 400_000  # coupled paths (-); not specified in the paper
E6_PATHS_RUN = 100_000  # coupled paths executed (-)
E6_EXTRA_LEVELS = 1  # levels beyond the window used for the power-law test (-)
E6_POWER_LAWS = ((0.0, 0.25), (0.0, 0.5), (1.0, 0.5), (2.0, 0.5), (2.0, 1.0))  # candidate (a, beta) of eq (8)
E6_P0_VALUES = (1.0, 2.0)  # exponents P0 of the level range h <= C_n^{-P0} (-); Corollary 2.4
E6_EPS_VALUES = (0.1, 0.01)  # target sampling errors eps (-); eq (51)
E6_BRIDGE_PAIRS_FULL = 100_000  # path pairs of the conditional-variance estimator (-); not specified in the paper
E6_BRIDGE_PAIRS_RUN = 20_000  # path pairs executed (-)

# --- Experiment 7: terminal splitting stages -----------------------------------
E7_C_VALUES = (3.0, 5.0, 8.0, 12.0)  # kernel values C_n (-); Theorem 6.12
E7_PUT_C_VALUES = (12.0, 20.0, 32.0)  # C_n values of the put/window convergence check (-); Proposition 6.13
E7_PUT_THETAS = (0.25, 0.5)  # depths with a numerically stable inversion up to C_n = 32 (-); numerical choice
E7_THETAS = (0.5, 1.0)  # depths theta_1 < theta_2 (-); Theorem 6.12 part 2
E7_STEP_COUNTS = (16, 64, 256, 1024)  # subexponential step counts N (-); Theorem 6.12
E7_PURE_DIFFUSION_DRAWS = 1_000_000  # draws per input of the pure-diffusion check (-)
E7_MC_PATHS = 40_000  # paths of the frozen-memory runs executed (-)
E7_MC_PATHS_FULL = 1_000_000  # paths of the frozen-memory runs (-); not specified in the paper
E7_STRANG_PATHS = 10_000  # paths of the Strang runs executed (-)
E7_STRANG_PATHS_FULL = 100_000  # paths of the Strang runs (-); not specified in the paper
E7_MC_STEPS = 2048  # steps of the frozen-memory reference run (-); polynomial step count

# --- Experiment 8: local CIR / squared-Bessel estimates -----------------------
E8_DELTAS = (0.05, 0.1, 0.2, 0.5, 0.9)  # immigration delta in (0,1) (-); Lemma 3.2
E8_KAPPAS = (0.0, 0.5, 1.0)  # damping kappa in [0, 1] (1/year); Lemma 3.1
E8_KAPPA_BAR = 1.0  # bound on kappa (1/year); Section 3
E8_ST_RATIOS = (0.1, 0.25, 0.5, 0.8)  # s/t <= 4/5 (-); Lemma 3.2
E8_SURVIVAL_PATHS_FULL = 1_000_000  # paths (-); not specified in the paper
E8_SURVIVAL_PATHS_RUN = 100_000  # paths executed (-)
E8_SURVIVAL_SUBSTEPS = (64, 256, 1024)  # exact-transition sub-steps per unit time (-)
E8_ZERO_TOL = 1e-12  # zero-hit tolerance (state units); numerical choice
E8_A0_VALUES = (0.0, 0.5, 1.0)  # common-path length a_0 (time); Lemma 3.1
E8_SEPARATION_STEPS = 1024  # sub-steps per unit time of the separation coupling (-)
E8_SEPARATION_PATHS = 100_000  # paths of the separation coupling (-)
E8_GRID_LOG2 = tuple(range(2, 11))  # observation grids M = 2^k (-); Lemma A.1
E8_FINE_CELLS_FULL = 2**16  # fine mesh cells (-); not specified in the paper
E8_FINE_CELLS_RUN = 2**14  # fine mesh cells executed (-)
E8_GRID_PATHS_FULL = 1_000_000  # path pairs (-); not specified in the paper
E8_GRID_PATHS_RUN = 20_000  # path pairs executed (-)
E8_GRID_KAPPAS = (0.0, 0.5)  # damping of the grid study (1/year); Lemma A.1
E8_VARTHETA = 0.125  # vartheta of Lemma A.2 (-); eq (53)
E8_E_PARAM = 0.125 / 16.0  # e = vartheta/16 (-); Lemma A.2
E8_EPSILON = 0.1  # relative variation eps of the sinusoidal immigration (-); eps_0 not specified in the paper
E8_HITTING_STARTS = (0.1, 1.0, 5.0)  # starting states z of the hitting-time law (-); Lemma 3.2 proof
E8_TRIAL_WIDTHS = (1 / 8, 1 / 32, 1 / 128)  # cell widths h = 1/M of the regeneration trial (-); eq (52)
E8_TRIAL_SUBSTEPS = 256  # sub-steps of one regeneration cell (-); numerical choice


def boundary_step_count(exponent: float, c_n: float) -> int:
    """N = ceil(C_n^exponent), the polynomial step counts of Theorem 2.3."""
    return int(math.ceil(c_n**exponent))
