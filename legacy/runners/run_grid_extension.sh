#!/bin/sh
# Extend the (theta, d) grid past the edges where in-fold selection landed (9 Nov 2026).
# acowoo picked theta 0.25 at 2d; pilwoo picked theta 2 at d/4.
R=~/Data/ecoscape/extracted/data/US-Conform
D=~/Data/ecoscape/derived
for t in 0.0625 0.125 0.25 0.5; do for s in 1 2 4; do
  uv run python -u exp_arm_b.py $R $D --species acowoo --theta $t --scale $s --skip-existing; done; done
for t in 0.5 1 2 4; do for s in 0.0625 0.125; do
  uv run python -u exp_arm_b.py $R $D --species pilwoo --theta $t --scale $s --skip-existing; done; done
