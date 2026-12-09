#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-runtime.txt
.venv/bin/python -m compileall -q device dispatch controllers
printf '%s\n' 'Installed only. No service started; no PLC access. Review deploy/README.md.'
