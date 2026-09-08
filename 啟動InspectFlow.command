#!/bin/zsh
cd -- "$(dirname -- "$0")" || exit 1
if [[ -x .venv312/bin/python ]]; then
  .venv312/bin/python scripts/launch.py
elif [[ -x .venv/bin/python ]]; then
  .venv/bin/python scripts/launch.py
else
  print '請先依 README.md 安裝 Python 3.12 與專案依賴。'
fi
