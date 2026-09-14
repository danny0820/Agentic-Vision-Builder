#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -x "$project_dir/.venv312/bin/python" ]]; then
  echo '找不到 .venv312，請先依 README.md 安裝 Python 環境。' >&2
  exit 1
fi
source "$project_dir/.venv312/bin/activate"
cd -- "$project_dir"
if ! python -c 'import psutil' 2>/dev/null; then
  echo '請先執行：source .venv312/bin/activate && python -m pip install -r requirements-deploy.txt' >&2
  exit 1
fi
exec python scripts/service.py "$@"
