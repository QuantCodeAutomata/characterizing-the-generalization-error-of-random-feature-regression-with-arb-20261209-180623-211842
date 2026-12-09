#!/usr/bin/env bash
set -euo pipefail
python -m pytest -m "not market_data"
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
