# AGENTS.md

Replication of *Characterizing the Generalization Error of Random Feature Regression with Arbitrary
Data-Augmentation* (Morisset, Durmus, Hardy; arXiv:2605.10290): augmented ridge estimator on frozen random features,
its deterministic equivalents (Theorem 1, Proposition 1), and the experiments of Figures 1, 2, 4 and 5.

## Layout
- `src/`: flat library modules (`estimator`, `deterministic_equivalent`, `population`, `augmentation`, `mlp`, `inpainting`, `bias_variance`, `synthetic_pipeline`) and `config.py` (all parameters as module-level variables; `*_RUN` values are the default, `*_FULL` values are selected by `--full`).
- `data/`: `generate_synthetic.py` (Section 4.1 problem) and `data_loader.py` (MNIST inpainting data). No market data and no API keys are used.
- `exp/`: `exp1` (Figure 1), `exp2` (Figure 2), `exp3` (Figure 4), `exp4` (Figure 5).
- `tests/`: pytest suite for `src/` and the experiment workflows.
- `results/`: aggregate metric tables, summary JSON, static PNG figures and `RESULTS.md`.

## Commands
```
pip install -r requirements.txt
python -m pytest -m "not market_data"
python -m exp.exp1 [--full]      # likewise exp2, exp3, exp4
./reproduce.sh
```

## Conventions
- Parameters live only in `src/config.py`; data is produced only through `data/`.
- Caches (population moments, MNIST files) go under `/tmp`, never into the repository; only aggregate tables and PNG figures are saved in `results/`.
- A rerun of an experiment overwrites its files in `results/`. The numbers and verdicts in `results/RESULTS.md` must then be checked against the new files and updated by hand.
