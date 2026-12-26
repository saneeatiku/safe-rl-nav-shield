#!/usr/bin/env bash
# Reproduce everything: tests -> train -> evaluate -> falsify (about 20 min on one CPU core).
set -euo pipefail
python -m unittest discover -s tests
python -m safenav.train --generations 150 --out models/policy.npz
python -m safenav.evaluate --policy models/policy.npz --episodes 200 --out results
python -m safenav.falsify --policy models/policy.npz --budget 400 --out results/falsification
