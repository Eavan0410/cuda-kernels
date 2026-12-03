#!/bin/bash
set -e

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../ext"

python setup.py build_ext --inplace
exec python test_sgemm.py "$@"
