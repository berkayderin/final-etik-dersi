#!/usr/bin/env bash
# Tüm hattı tek komutla çalıştırır. Kullanım: ./run_all.sh [sonuç_klasörü]
set -euo pipefail
cd "$(dirname "$0")"

export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONWARNINGS=ignore
export RESULTS_DIR="${1:-results}"
PY="${PYTHON:-.venv/bin/python}"

for s in s0_download s1_train_select s2_validation_analysis s3_test_eval \
         s4_synthetic_audit s5_test_peeking_demo s6_figures_summary; do
  echo "== $s"
  "$PY" "$s.py"
done
