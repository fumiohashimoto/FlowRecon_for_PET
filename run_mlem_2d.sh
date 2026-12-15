#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"

python main_simu.py --method mlem "$@"
