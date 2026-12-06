#!/bin/bash
# Creates one shared venv for all Python versions (numpy, numpy-naive, numba, ...)
# in the project root. Usage: ./create_venv.sh, then: source venv/bin/activate

set -e
cd "$(dirname "$0")"
python3 -m venv --system-site-packages venv

source venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
