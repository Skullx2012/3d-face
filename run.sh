#!/usr/bin/env bash
# Mac / Linux launcher: sets everything up on the first run, then starts the app.
set -e
cd "$(dirname "$0")"

PY=python3
command -v python3 >/dev/null 2>&1 || PY=python
if ! command -v "$PY" >/dev/null 2>&1; then
    echo "Python 3 was not found. Install it from https://www.python.org/downloads/"
    exit 1
fi

if [ ! -x .venv/bin/python ]; then
    echo "First run: setting things up. This takes a minute or two and only happens once."
    "$PY" -m venv .venv
fi

if ! cmp -s requirements.txt .venv/installed.txt; then
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt
    cp requirements.txt .venv/installed.txt
fi

exec .venv/bin/python avatar_cam.py "$@"
