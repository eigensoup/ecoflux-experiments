#!/bin/sh
# theta = 0: p = 1 everywhere (0**0 = 1), so the walk only smooths habitat over the dispersal
# scale: the habitat-amount control (9 Nov 2026).
R=~/Data/ecoscape/extracted/data/US-Conform
D=~/Data/ecoscape/derived
for s in 0.25 1 2 4; do uv run python -u exp_arm_b.py $R $D --species acowoo --theta 0 --scale $s --skip-existing; done
for s in 0.0625 0.125 0.25 1; do uv run python -u exp_arm_b.py $R $D --species pilwoo --theta 0 --scale $s --skip-existing; done
for s in 0.25 0.5 1; do uv run python -u exp_arm_b.py $R $D --species stejay --theta 0 --scale $s --skip-existing; done
