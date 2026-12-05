#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 ]]; then
    echo "Usage: $0 X.Y.Z" >&2
    exit 1
fi
exec python3 "$(dirname "$0")/release.py" --bump "$1"
