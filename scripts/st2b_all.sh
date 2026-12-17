#!/bin/sh
for f in corpus/external/stabletext2brick/train-*.parquet; do
  echo "== $f"; .venv/bin/python -I scripts/st2b_gate.py "$f" 2>&1 | tail -10
done
