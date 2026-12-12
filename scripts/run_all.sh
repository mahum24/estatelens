#!/usr/bin/env bash
# Everything, from a clean checkout.
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m venv .venv
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -e '.[dev,deep]'

.venv/bin/estatelens fetch
.venv/bin/python -m pytest -q
.venv/bin/estatelens run
.venv/bin/python scripts/make_charts.py
.venv/bin/python scripts/make_readme.py
