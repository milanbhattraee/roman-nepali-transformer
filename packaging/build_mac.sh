#!/bin/sh
# Builds "dist/Nepali Typing.app". Needs Python 3.12 or newer.
set -e
cd "$(dirname "$0")/.."
[ -d .venv ] || python3 -m venv .venv
.venv/bin/python -m pip --version >/dev/null 2>&1 || .venv/bin/python -m ensurepip
.venv/bin/python -m pip install -q -r requirements.txt pyinstaller
.venv/bin/python -m PyInstaller packaging/app.spec --noconfirm --log-level WARN
echo 'Done: dist/Nepali Typing.app'
