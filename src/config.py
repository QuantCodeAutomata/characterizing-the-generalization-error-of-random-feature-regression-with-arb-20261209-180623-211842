"""All experiment parameters (module-level variables only).

Each variable carries its meaning, unit and source. `*_FULL` values are the larger Monte-Carlo
configurations selected by `--full`; `*_RUN` values are the configurations executed by default.
"""

# ---------------------------------------------------------------------------------------------
# Shared: synthetic Gaussian random-feature problem (paper Section 4.1, Figures 1-2)
# ---------------------------------------------------------------------------------------------
D_IN = 1000  # covariate dimension d (Section 4.1)
P_FEAT = 700  # student/teacher feature dimension p = p_star (Section 4.1)
SPECTRUM_EXPONENT = 1.0  # Sigma_X eigenvalues k^{-EXPONENT}, k = 1..d (Section 4.1: power law k^{-1})
TEACHER_HIDDEN = [1000, 1000, 1000]  # hidden sizes of phi_star (Section 4.1)
STUDENT_HIDDEN = [500, 500]  # hidden sizes of phi (Section 4.1)
MLP_ACTIVATION = "tanh"  # hidden activation of both MLPs (not specified in the paper)
LABEL_NOISE_VAR = 0.25  # sigma^2, variance of eps; the paper writes eps ~ N(0, 0.5), read as standard deviation 0.5 (Section 4.1)
MASK_KEEP_PROB = 0.2  # P(m_i = 1): coordinate kept, others replaced by noise (Section 4.1 / Appendix Example 2)
AUG_NOISE_VAR = 0.5  # per-coordinate variance of the replacement noise eta (Section 4.1)
SEED_SETUP = 20240601  # seed of Q and of the MLP weights (not specified in the paper)
SEED_POP = 11  # seed of the population Monte-Carlo sample (not specified in the paper)
SEED_TRAIN = 12  # base seed of the training repetitions (not specified in the paper)
N_POP_RUN = 40000  # population Monte-Carlo sample size N_pop (not specified in the paper)
N_POP_FULL = 100000  # larger N_pop selected by --full
M_AUG_RUN = 32  # augmentation draws M per sample for mu_x, Lambda (not specified in the paper)
M_AUG_FULL = 100  # larger M selected by --full
BATCH_SAMPLES = 128  # samples per forward batch (implementation detail; each has M augmented copies)
POP_CACHE_DIR = "/tmp/rfr_da_cache"  # on-disk cache of population moments (kept outside the repository)

# ---------------------------------------------------------------------------------------------
# Experiment 1: deterministic equivalents across (alpha, lambda) (paper Figure 1)
# ---------------------------------------------------------------------------------------------
EXP1_ALPHAS = [0.0, 0.2, 0.5, 0.8]  # augmentation strengths (Figure 1)
EXP1_LAMBDA_TABLE = [1e-2, 1e-1, 1.0, 10.0]  # ridge parameters of the paper's table (Figure 1)
EXP1_LAMBDA_CURVE = [1e-2, 2e-2, 5e-2, 1e-1, 2e-1, 5e-1, 1.0, 2.0, 5.0, 10.0]  # lambda grid of the curves
EXP1_N_TRAIN = 700  # training-set size n (not specified in the paper; n = p chosen)
EXP1_REPS_RUN = 40  # independent training sets R (not specified in the paper)
EXP1_REPS_FULL = 100  # R selected by --full
EXP1_N_TEST = 4000  # held-out samples for the direct test-MSE cross-check of eq. (14)

# ---------------------------------------------------------------------------------------------
# Experiment 2: bias-variance across aspect ratios n/p (paper Figure 2)
# ---------------------------------------------------------------------------------------------
EXP2_ALPHAS = [0.0, 0.2, 0.5, 0.8]  # augmentation strengths (Figure 2)
EXP2_LAMBDA = 0.05  # fixed ridge parameter (Figure 2)
EXP2_ASPECT_RATIOS = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]  # n/p grid (Figure 2)
EXP2_REPS_RUN = 8  # independent training sets R; nested prefixes give every n (not specified in the paper)
EXP2_REPS_FULL = 20  # R selected by --full

# ---------------------------------------------------------------------------------------------
# MNIST inpainting (paper Section 4.2, Figures 4-5)
# ---------------------------------------------------------------------------------------------
MNIST_CACHE_DIR = "/tmp/rfr_da_mnist"  # download cache (kept outside the repository)
PATCH_START = 12  # first row/column (0-based) of the centred 5x5 patch (centre pixel 14; Section 4.2)
PATCH_SIZE = 5  # side of the removed patch (Section 4.2)
MNIST_LAMBDA = 1e-3  # ridge parameter (Section 4.2)
MNIST_ALPHAS = [0.0, 0.25, 0.5, 0.75]  # augmentation strengths (Section 4.2)
AUG_SIGMA = 0.25  # sigma_aug of noise injection / salt-and-pepper (Section 4.2)
AUG_KEEP_Q = 0.85  # keep probability q of masking / salt-and-pepper (Section 4.2)
SCHEMES = ["noise", "mask", "saltpepper"]  # the three label-preserving augmentation schemes (Section 4.2)
SEED_MNIST = 31  # seed of the subsamples (not specified in the paper)

# Experiment 3: identity feature map (Figure 4)
EXP3_ASPECT_RATIOS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.8, 1.0]  # d/n grid (Figure 4)
EXP3_N_MAX = 60000  # number of available training images (caps n)
EXP3_REPS_RUN = 10  # subsample repetitions (not specified in the paper)
EXP3_REPS_FULL = 20  # repetitions selected by --full

# Experiment 4: random nonlinear feature map (Figure 5)
EXP4_ASPECT_RATIOS = [0.1, 1.0, 10.0]  # p/n grid with p = d = 759 (Figure 5 labels it d/n)
EXP4_HIDDEN = [1000]  # hidden sizes of the frozen random feature MLP (not specified in the paper)
EXP4_P = 759  # feature dimension p (not specified in the paper; equal to d)
EXP4_ACTIVATION = "relu"  # activation of the feature MLP (not specified in the paper)
EXP4_M_RUN = 24  # augmentation draws M per image (not specified in the paper)
EXP4_M_FULL = 100  # M selected by --full
EXP4_REPS_RUN = 6  # subsample repetitions (not specified in the paper)
EXP4_REPS_FULL = 12  # repetitions selected by --full
EXP4_SEED_MLP = 41  # seed of the feature MLP (not specified in the paper)

# ---------------------------------------------------------------------------------------------
# Deterministic-equivalent solver
# ---------------------------------------------------------------------------------------------
FP_TOL = 1e-12  # tolerance on max|B_new - B| of the 2x2 fixed point (implementation detail)
FP_MAX_ITER = 500  # maximum fixed-point iterations (implementation detail)
FP_DAMPING = 0.5  # damping factor of the fixed-point update (implementation detail)
