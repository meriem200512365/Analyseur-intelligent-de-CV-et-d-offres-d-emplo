#!/usr/bin/env bash
# Lancement local : ./run.sh   (puis http://localhost:8000 ; administration : http://localhost:8000/admin)
set -euo pipefail
cd "$(dirname "$0")"
: "${CVA_ADMIN_TOKEN:=}"   # définissez-le pour activer la page d'administration
exec python3 -m uvicorn app.main:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}"
