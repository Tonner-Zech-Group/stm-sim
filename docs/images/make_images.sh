#!/usr/bin/env bash
# Regenerate the README example images.
# Usage: bash docs/images/make_images.sh /path/to/PARCHG
# The Ge(001) PARCHG is not shipped with the repo; the graphene cube is.
set -euo pipefail
PARCHG=${1:?usage: make_images.sh /path/to/PARCHG}
HERE="$(cd "$(dirname "$0")" && pwd)"
CUBE="$HERE/../../tests/test_data/LDOS.cube"
run() { out=$1; shift; stm-sim "$@" --dpi 90 -o "$HERE/$out"; }

run ge_constant_current.png  "$PARCHG" --overlay-depth auto
run ge_repeat.png            "$PARCHG" -r 22 --overlay-repeat 11 --overlay-depth auto
run ge_tip_point.png         "$PARCHG" --no-atoms --radius 0
run ge_tip_1.4.png           "$PARCHG" --no-atoms
run ge_constant_height_s.png "$PARCHG" --no-atoms -m constant_height -H 6
run ge_constant_height_pz.png "$PARCHG" --no-atoms -m constant_height -H 6 --tip-orbital pz
run graphene_constant_height.png "$CUBE" --radius 0 -m constant_height -H 2.5
