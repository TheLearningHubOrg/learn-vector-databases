#!/usr/bin/env bash
# Runs every SQL script in order against $DATABASE_URL (default: local pgvector container).
set -euo pipefail
cd "$(dirname "$0")"
url="${DATABASE_URL:-postgresql://postgres:postgres@localhost:5432/postgres}"
for f in 0*.sql; do
  echo "== $f"
  psql "$url" -v ON_ERROR_STOP=1 -q -f "$f"
done
echo "All SQL scripts passed."
