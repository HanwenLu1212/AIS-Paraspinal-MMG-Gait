#!/usr/bin/env bash
set -euo pipefail
python mmg_nested_cv_youden.py --data-dir data --information information_processed.xlsx --output-dir outputs
