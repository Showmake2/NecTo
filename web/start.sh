#!/usr/bin/env sh
set -eu
cd -- "$(dirname -- "$0")/.."
exec "${NECTO_PYTHON:-python3}" web/NecTo_web.py --device cpu "$@"
