# Replication: Characterizing the Generalization Error of Random Feature Regression with Arbitrary Data-Augmentation

Paper: Lucas Morisset, Alain Durmus, Adrien Hardy, *Characterizing the Generalization Error of Random Feature
Regression with Arbitrary Data-Augmentation*, arXiv:2605.10290 (2026).

The paper gives deterministic equivalents (Theorem 1, Proposition 1) for the test error, the bias and the variance of
the augmented ridge estimator trained on the last layer of a frozen feature map. This repository implements the
estimator, the deterministic equivalents (2x2 fixed point for `B_{alpha,lambda}`), and four experiments:

| Script | Paper item | Content |
|---|---|---|
| `python -m exp.exp1` | Figure 1 | Synthetic Gaussian random-feature regression: `G`, `xi`, `chi` versus `lambda` for `alpha in {0, .2, .5, .8}` |
| `python -m exp.exp2` | Figure 2 | Bias/variance versus `n/p` at `lambda = 0.05` |
| `python -m exp.exp3` | Figure 4 | MNIST inpainting, identity feature map, three augmentation schemes |
| `python -m exp.exp4` | Figure 5 | MNIST inpainting, frozen random MLP feature map |

## Layout
- `src/`: estimator, deterministic equivalents, population moments, augmentation statistics, MLP feature maps, `config.py` (all parameters).
- `data/generate_synthetic.py`: synthetic problem of Section 4.1. `data/data_loader.py`: MNIST inpainting data of Section 4.2 (no market data is used, so no API keys are needed).
- `exp/`: experiment scripts. `tests/`: pytest suite. `results/`: metric tables (`.csv`, `.json`), static figures (`.png`) and `RESULTS.md`.

## Usage
```
pip install -r requirements.txt
python -m pytest -m "not market_data"
python -m exp.exp1            # reduced Monte-Carlo configuration (default)
python -m exp.exp1 --full     # larger configuration (the *_FULL values in src/config.py)
./reproduce.sh                # tests + the four experiments
```
The `--full` flag exists for `exp1` to `exp4`. Population-moment caches and the MNIST download are written under `/tmp`. The default configuration takes tens of minutes per experiment on 4 CPUs. Findings, deviations and items not reproduced are in `results/RESULTS.md`.
