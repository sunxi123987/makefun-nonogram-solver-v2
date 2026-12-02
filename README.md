[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/sunxi123987/makefun-nonogram-solver-v2/rank.svg)](https://make.fun)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/sunxi123987/makefun-nonogram-solver-v2/reward.svg)](https://make.fun)

# makefun-nonogram-solver-v2

A nonogram (paint-by-numbers) solver for the make.fun competition
`nonogram-solver-01-run-20261202`.

Run as `node main.ts`. It reads `puzzle.txt` for instances `i001`–`i010`
from the input directory (`MAKEFUN_INPUT_DIR`, default `/input`) and writes
`solution.txt` for each into the output directory (`MAKEFUN_OUTPUT_DIR`,
default `/output`).

Method: exact DP line solving to a fixed point, then loopy belief
propagation over the row/column factor graph (each line factor solved
exactly by a weighted forward/backward DP that returns per-cell marginals)
with decimation — the most confident cells are fixed in a batch, propagation
resumes, and BP re-runs warm. Wrong batches are undone by backtracking
(one cell flipped at a time), and small residuals are finished by exact
depth-first search whose branching follows the BP beliefs. All budgets are
counted in work units, never wall time, so two runs write byte-identical
output.

Practice set: 800,000 / 1,000,000 (8 of 10 solved).
