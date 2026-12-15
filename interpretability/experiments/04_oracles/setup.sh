#!/usr/bin/env bash
# Build the Activation Oracle checkout: upstream at the pinned commit, our patch,
# then our overlay files. Sets up $AO_ROOT for the cluster/ wrappers.
#
#   bash experiments/04_oracles/setup.sh   # from interpretability/
#   export AO_ROOT=$PWD/experiments/04_oracles/activation_oracles
#   cd $AO_ROOT && uv sync --frozen        # its own env (.python-version, uv.lock)
#
# The checkout runs copies of overlay/, so rerun this after updating this repo: the patch step
# sees the patch is already applied and the overlay is copied again.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="$HERE/activation_oracles"
PIN=9816813552346b519f7e5c924a3e3204d5b723c6

[ -d "$DEST/.git" ] || git clone https://github.com/adamkarvonen/activation_oracles "$DEST"
git -C "$DEST" checkout -q "$PIN"
if git -C "$DEST" apply --check "$HERE/upstream.patch" 2>/dev/null; then
  git -C "$DEST" apply "$HERE/upstream.patch"
elif git -C "$DEST" apply --check -R "$HERE/upstream.patch" 2>/dev/null; then
  echo "upstream.patch already applied"
else
  echo "upstream.patch neither applies nor is applied in $DEST; reset it to $PIN" >&2
  exit 1
fi
cp -R "$HERE/overlay/." "$DEST/"
mkdir -p "$DEST/cluster/logs"
echo "ready: export AO_ROOT=$DEST"
