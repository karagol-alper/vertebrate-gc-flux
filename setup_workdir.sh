#!/usr/bin/env bash
# Prepare a working folder laid out as the scripts expect, unpack the included data
# and write the counting configurations with local paths.
# Usage: bash setup_workdir.sh [WORKDIR]      (default: ./work)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${1:-$REPO/work}"
mkdir -p "$TARGET"
WORKDIR="$(cd "$TARGET" && pwd)"
mkdir -p "$WORKDIR/.cache" "$WORKDIR/results"
ln -sfn "$REPO/code" "$WORKDIR/results/code"

for a in "$REPO"/data/*.tar.gz; do
  echo "unpacking $(basename "$a")"
  tar -xzf "$a" -C "$WORKDIR/.cache"
done

MATRIX="${MATRIX:-${CONDA_PREFIX:-}/dat/jones.dat}"
if [ ! -f "$MATRIX" ]; then
  echo "JTT matrix file not found at '$MATRIX'. Install PAML (see environment.yml) or set MATRIX=/path/to/jones.dat" >&2
  exit 1
fi
for f in "$REPO"/configs/*.json; do
  sed -e "s#{WORKDIR}#$WORKDIR#g" -e "s#{MATRIX}#$MATRIX#g" "$f" > "$WORKDIR/.cache/$(basename "$f")"
done

echo "Done. Before running any step:  export CS_WORKDIR=$WORKDIR"
