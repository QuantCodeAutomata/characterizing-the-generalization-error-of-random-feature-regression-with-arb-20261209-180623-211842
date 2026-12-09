# Results

Paper: Lucas Morisset, Alain Durmus, Adrien Hardy, *Characterizing the Generalization Error of Random Feature
Regression with Arbitrary Data-Augmentation*, arXiv:2605.10290 (2026).

All numbers below come from the files written by the final runs: `exp1_metrics.csv`, `exp1_summary.json`,
`exp2_metrics.csv`, `exp2_summary.json`, `exp3_metrics.csv`, `exp4_metrics.csv` and the figures
`exp1_figure1.png`, `exp2_figure2.png`, `exp3_figure4.png`, `exp4_figure5.png`. "Emp" is the Monte-Carlo
estimate over independent training sets, "DE" the deterministic equivalent of Theorem 1 / Proposition 1.
No market data is used; the paper's data are synthetic (Section 4.1) and MNIST (Section 4.2).

Executed configuration (reduced Monte-Carlo sizes, selected by default; `--full` runs the larger sizes in
`src/config.py`): exp1 R=40 training sets, n=p=700, N_pop=40000, M=32 augmentation draws; exp2 R=8, same N_pop and M;
exp3 R=10 subsamples (closed-form augmentation statistics); exp4 R=6 subsamples, M=24 draws, p=759.
The paper does not specify R, N_pop, M or n for Figures 1-2. The `--full` configuration was not run.

Verdict rule: "reproduced" = within 10% of the paper's value (or the qualitative statement holds), "partially" =
10-50% off, "not reproduced" = more than 50% off, opposite sign or qualitative statement fails. Paper numbers are
the indicative values read from the paper's figure tables, which the paper renders only approximately.

## Synthetic Gaussian random-feature regression: finite-sample accuracy of deterministic equivalents (Figure 1)

Setup: d=1000, p=700, power-law `Sigma_X`, frozen tanh MLPs, `sigma^2 = 0.25`, salt-and-pepper augmentation,
n=700. Table from `exp1_metrics.csv` (Emp / DE):

| alpha | lambda | G | xi | chi |
|---|---|---|---|---|
| 0 | 0.01 | 0.3634 / 0.3449 | 0.0732 / 0.0742 | 0.1457 / 0.1292 |
| 0 | 0.1 | 0.3178 / 0.3162 | 0.0572 / 0.0571 | 0.0681 / 0.0663 |
| 0 | 1 | 0.3233 / 0.3233 | 0.0317 / 0.0316 | 0.0225 / 0.0223 |
| 0 | 10 | 0.3485 / 0.3485 | 0.0091 / 0.0091 | 0.0025 / 0.0025 |
| 0.2 | 0.01 | 0.3115 / 0.3113 | 0.0465 / 0.0461 | 0.0403 / 0.0393 |
| 0.5 | 0.01 | 0.3231 / 0.3233 | 0.0313 / 0.0310 | 0.0216 / 0.0211 |
| 0.8 | 0.01 | 0.3363 / 0.3365 | 0.0192 / 0.0189 | 0.0105 / 0.0102 |
| 0.8 | 10 | 0.3592 / 0.3592 | 0.0026 / 0.0026 | 0.0002 / 0.0002 |

| Metric | Paper | This run | Verdict |
|---|---|---|---|
| DE tracks Emp for lambda >= 0.1 (max relative gap in G) | uniformly tight | 0.5% (`max_G_reldev_lambda_ge_0.1`) | reproduced |
| DE gap grows as lambda -> 0 | yes | max relative gap in G 5.1% at (alpha=0, lambda=0.01); smaller for alpha>0 | reproduced |
| G at lambda=0.01, alpha=0 (Emp) | 0.3825 | 0.3634 (-5.0%) | reproduced |
| G at lambda=0.01, alpha=0.2 / 0.5 / 0.8 (Emp) | 0.3788 / 0.3725 / 0.3675 | 0.3115 / 0.3231 / 0.3363 (-18% / -13% / -8.5%) | partially reproduced (0.8: reproduced) |
| G at lambda=10 (all alpha) | ~0.366 | 0.3485-0.3592 (-2% to -5%) | reproduced |
| chi at lambda=0.01, alpha=0 / 0.8 | ~0.025 / ~0.012 | 0.1457 / 0.0105 | not reproduced (alpha=0); partially reproduced (alpha=0.8, -12.5%) |
| chi decreases with alpha at lambda=0.01 | yes | 0.1457 -> 0.0105 | reproduced |
| xi at lambda=0.01 | about -0.009 to -0.0105 | +0.0732 ... +0.0192 | not reproduced (opposite sign) |
| Augmentation lowers G versus alpha=0 for all lambda in [0.01, 1] | yes | only at lambda=0.01 (both Emp and DE); at lambda=0.1 and 1 alpha=0 is lowest | partially reproduced |
| Eq. (14) G matches direct test MSE | consistency | max abs gap 0.0026 (`max_abs_G_eq14_minus_direct_test_rep0`) | reproduced |

The paper's printed `xi` values are negative while `xi = theta_star^T Sigma_star theta_hat` is positive in this setup, and the printed tables are not mutually consistent with `G = chi - 2 xi + ...` (Section 4.1); the cause of the `xi` and `chi` differences was not identified.

## Synthetic Gaussian random-feature regression: bias-variance decomposition across aspect ratios (Figure 2)

lambda=0.05, n/p in {0.1,...,100}, alpha in {0, 0.2, 0.5, 0.8}, `sigma^2 = 0.25`. `V` is the remainder
`E[G] - bias^2` and includes `sigma^2` (`V_minus_sigma2_*` columns give it without).

| Metric | Paper | This run | Verdict |
|---|---|---|---|
| V decreases with alpha at every n/p | yes | true at all 10 ratios, Emp and DE (`V_decreasing_in_alpha`) | reproduced |
| V decreases with n/p | yes | true for all four alpha, Emp and DE (`V_decreasing_in_n`) | reproduced |
| bias^2 largely unchanged with alpha | yes | increases with alpha: at n/p=100 from 0.0406 (alpha=0) to 0.0873 (alpha=0.8); max increase 0.047 (`max_bias2_increase_vs_alpha0_per_ratio_emp`) | not reproduced |
| DE tracks Emp curves | yes | max abs gap G 0.043, bias^2 0.017, V 0.027, all at alpha=0 and n/p <= 0.5; for n/p >= 2 gaps are <= 0.002 | partially reproduced |
| G decreases with n/p and with alpha | yes | decreases with n/p for alpha=0 (0.445 -> 0.291); for alpha>0 it is flat or slightly increasing in alpha beyond 0.2 (n/p=100: 0.2909, 0.3081, 0.3234, 0.3373) | partially reproduced |
| G range | 0.36-0.38 | 0.29-0.45 | partially reproduced |
| V without sigma^2 at alpha=0, n/p=0.1 / large n/p | ~0.017 / ~0 | 0.123 / 0.0003 (n/p=100) | not reproduced / reproduced |

## MNIST inpainting with identity feature map (Figure 4)

Identity feature map, p=759, lambda=1e-3, ground truth = population least squares (convention not given in the
paper). `bias^2` below includes the residual noise `sigma^2_j` (the paper's bias values of ~0.064 at large n equal
its total error there, so its bias contains the irreducible part); `V` excludes it. Values at d/n=1 (n=759), mean
over the three schemes for G (`exp3_metrics.csv`; schemes differ by at most 0.013):

| alpha | G Emp | G DE | bias^2 Emp / DE | V Emp / DE |
|---|---|---|---|---|
| 0 | 0.1141 | 0.0945 | 0.0724 / 0.0673 | 0.0416 / 0.0272 |
| 0.25 | 0.0880 | 0.0854 | 0.0727 / 0.0706 | 0.0153 / 0.0148 |
| 0.5 | 0.0869 | 0.0862 | 0.0755 / 0.0738 | 0.0114 / 0.0124 |
| 0.75 | 0.0885 | 0.0886 | 0.0789 / 0.0773 | 0.0096 / 0.0113 |

| Metric | Paper | This run | Verdict |
|---|---|---|---|
| Test error at d/n=1, no augmentation | ~0.108 | 0.1141 (+5.6%) | reproduced |
| Test error at d/n=1, alpha>0 | 0.079-0.090 | 0.0869-0.0885 (mean over schemes); noise scheme 0.081-0.082 | reproduced |
| bias^2 at d/n=1 | 0.064-0.079 | 0.0724-0.0789 | reproduced |
| Variance at d/n=1, alpha=0 | ~0.035 | 0.0416 (+19%) | partially reproduced |
| Variance at d/n=1, alpha>0 | 0.015-0.018 | 0.0096-0.0153 | partially reproduced |
| Error, bias^2 at d/n <= 0.05 | ~0.065 / ~0.064 | G (Emp) 0.0664-0.0749; bias^2 0.0672-0.0766 (all alpha) | reproduced (alpha=0), partially reproduced (alpha=0.75: G +15%) |
| Variance at d/n <= 0.05 | 0.000-0.002 | -0.0022 to 0.0003 (Emp, within noise), DE 0.0001-0.0016 | reproduced |
| DE close to Emp for all d/n | "excellent" | max abs gap in G for alpha>0: 0.0020-0.0028 for d/n <= 0.8, 0.005 at d/n=1; for alpha=0: <= 0.0038 for d/n <= 0.5, 0.0115 at d/n=0.8, 0.0195 (17%) at d/n=1 | partially reproduced |
| Augmentation reduces mainly variance, improves over alpha=0 at large d/n | yes | at d/n=1 variance drops 0.0416 -> 0.0096-0.0153 while bias^2 changes by <= 0.007; at d/n <= 0.05 alpha>0 is worse than alpha=0 (bias^2 grows with alpha) | reproduced |
| Three schemes behave similarly | yes | G at d/n=1 and alpha>0: noise 0.081-0.082, mask 0.093-0.095, saltpepper 0.087-0.089 | partially reproduced |

## MNIST inpainting with a nontrivial (random) feature map (Figure 5)

Frozen ReLU MLP 759 -> 1000 -> 759, p/n in {0.1, 1, 10} (n = 7590, 759, 76; p = 759), lambda=1e-3, population
least squares in feature space as ground truth. Salt-and-pepper at p/n=1, `exp4_metrics.csv` (Emp / DE):

| alpha | G | bias^2 (incl. sigma^2) | V (excl. sigma^2) |
|---|---|---|---|
| 0 | 0.1375 / 0.0937 | 0.0741 / 0.0608 | 0.0635 / 0.0330 |
| 0.25 | 0.0892 / 0.0823 | 0.0682 / 0.0637 | 0.0211 / 0.0186 |
| 0.5 | 0.0841 / 0.0812 | 0.0694 / 0.0663 | 0.0147 / 0.0149 |
| 0.75 | 0.0832 / 0.0819 | 0.0713 / 0.0688 | 0.0119 / 0.0131 |

| Metric | Paper | This run | Verdict |
|---|---|---|---|
| Error at ratio 1, no augmentation (mean over schemes) | ~0.101 | 0.1358 (+34%) | partially reproduced |
| Error at ratio 1, alpha>0 | 0.072-0.079 | 0.0851-0.0890 (mean over schemes) | partially reproduced |
| Variance at ratio 1 without / with augmentation (sigma^2 excluded) | ~0.038 / 0.011-0.018 | 0.0620 / 0.0118-0.0201 | not reproduced / partially reproduced |
| DE vs Emp | accurate, larger discrepancy near the peak | max abs gap in G 0.0011 (ratio 0.1), 0.011 (ratio 1, alpha>0), 0.0226 (ratio 10, alpha>0); at alpha=0 up to 0.0438 (ratio 1) and 0.0295 (ratio 10); relative gap up to 32% | partially reproduced |
| Augmentation improves over alpha=0 at large ratio, mostly via variance | yes | at p/n=10 noise scheme 0.137-0.139 vs 0.157; mask 0.152-0.155 vs 0.156; saltpepper 0.146-0.149 vs 0.159 | reproduced |

The feature map, its dimension, the aspect-ratio definition (p/n with p=759) and the ground-truth convention are not
given in the paper, so the numbers are not expected to match exactly.

## Deviations from the paper

- Data: paper data are synthetic (Section 4.1) and MNIST (Section 4.2); MNIST is downloaded from the public
  `ossci-datasets` mirror; no market data is involved.
- Label noise: the paper writes `eps ~ N(0, 0.5)`; this is read as standard deviation 0.5 (`sigma^2 = 0.25`). With variance 0.5 the generalization error could never fall below 0.5, whereas the paper's printed values are about 0.36-0.38.
- Mask: `Bernoulli(0.2)` is read as the keep probability, with replacement noise of per-coordinate variance 0.5.
- MLP activation and initialization (tanh, He-type Gaussian weights; ReLU for the Figure 5 map), seeds, n=700 for Figure 1, the Monte-Carlo sizes R, N_pop, M, and the Figure 5 feature map (one hidden layer of 1000 units, p=759) are not specified in the paper and were chosen here.
- Reduced Monte-Carlo sizes (listed above) were used in the executed runs; the larger `--full` configuration was not run. The effect of the sizes on the gaps to the paper was not tested.
- Figure 2: the sweep is n/p with p=700; every n is a nested prefix of the same R training sets.
- Figures 4-5: the ground truth is `phi_star = phi` (identity for Figure 4), `theta_star` = population least squares, `sigma^2_j` = its residual variance; the centred 5x5 patch is rows/columns 12-16. For d/n=0.01 the 60,000 images give n=60000 (achieved ratio 0.0126), and the cap is binding only at 0.01.
- Figure 5 population moments `mu_x`, `Lambda` are Monte-Carlo estimates (M=24 draws per image), which adds noise to the DE; Figure 4 uses closed forms.
- Gaps to the paper's printed numbers (xi sign and size, chi at alpha=0, bias in Figure 2, Figure 5 errors): the cause was not identified. The paper's printed tables are partially inconsistent with `G = bias^2 + V` and with sigma^2, so exact numeric matching is not expected.
- Near the interpolation threshold with tiny lambda (Figures 4-5, alpha=0), the DE is visibly off the empirical value; this agrees with the paper's bound degrading as lambda -> 0, but was not isolated by a separate run.

## Not reproduced

- Exact numbers of the figure tables for xi (Figure 1) and for the bias columns (Figure 2): see the verdicts above.
- Runs with the `--full` Monte-Carlo sizes; their runtime was not spent.
