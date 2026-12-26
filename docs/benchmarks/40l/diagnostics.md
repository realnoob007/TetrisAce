# Supplementary diagnostics for the 40-line study

These post hoc checks examine feature ambiguity, input scheduling and the sensitivity of transfer estimates to game duration. They reuse the existing validation and evaluation samples. The [audited output](diagnostics.json) contains the exact counters, both 20-row example boards and the paired rate estimates.

## Can the six features identify the teacher score?

We replayed all 24 [validation trajectories](network.md) and grouped candidate placements **within each position** by exact equality of the six integer features. For each group we computed the range of the raw teacher scores before affine calibration. A range greater than 10⁻⁸ defines a conflict. A conflict involves a best move if the group maximum is within 10⁻⁸ of the position maximum. We count each position at most once per position-level statistic.

| Diagnostic | Numerator | Denominator | Share |
| --- | ---: | ---: | ---: |
| Positions containing a conflict | 2,292 | 2,471 | 92.76% |
| Positions containing a conflict involving a best move | 282 | 2,471 | 11.41% |
| Conflicting groups, pooled over positions | 8,387 | 43,189 | 19.42% |
| Candidates in conflicting groups | 21,091 | 57,186 | 36.88% |

The denominators weight positions, groups and candidates differently. Positions along a trajectory share game history. These are descriptive proportions of the teacher validation sample.

### A reproducible counterexample

The first validation decision, seed 619000, starts on an empty board with T followed by J and Z. Among roots with the same features as the unique teacher optimum, we selected the first strictly worse root in the enumeration order. Both T placements use the spawn orientation. The top 18 rows are empty. Columns count from one.

| Measurement | Columns 4–6 | Columns 2–4 |
| --- | ---: | ---: |
| Row 19 | `....#.....` | `..#.......` |
| Row 20 | `...###....` | `.###......` |
| Teacher, raw | −59.29608046 | −62.59456501 |
| Teacher, calibrated | −21.26207541 | −22.70146491 |
| Neural network | −25.84621410 | −25.84621410 |
| Fitted linear model | −19.15376326 | −19.15376326 |

The common vector (0, 0, −4, −4, −2, 3) records lines, negative holes, negative total height, negative surface variation, negative maximum height and bottom-row occupancy. Every deterministic function of this vector alone assigns equal scores to these roots. The teacher also evaluates future opportunities for J and Z. The three-step controller can still distinguish the paths after expansion, or resolve ties by enumeration order. Consequently the conflict proportion does not estimate the controller's error rate or bound sprint time.

## Does input scheduling preserve the selected boards?

We paired each clean serial D3 run with parallel movement on the same seed. For each pair, the check compares the complete post-lock board digest, all four delivered key-down counters (total, shifts, rotations, hard drops) and piece count. It also tests whether the reduction in ticks equals the number of parallel ticks with multiple new key presses. An aggregate equality could hide opposite errors on different seeds.

| Sample | Pairs | Same board sequence | Same counts | Exact per-pair timing identity | Total ticks saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Main](motion.csv) against [D3](depth.csv) | 100 | 100 | 100 | 100 | 5,351 |
| [Fresh seeds](holdout.csv) | 100 | 100 | 100 | 100 | 5,441 |

In the [random input-loss experiment](stress.csv), we compared the parallel controller under each perturbation with the same controller on clean input. Both loss levels reproduced all 100 clean board sequences and delivered counts. Retries incurred 1,113 additional ticks at 1% loss and 3,411 at 3% loss. Each loss rate used the same 100 seeds. These results apply to independent suppression of attempted shifts and rotations, with reliable hard drops. Matching board sequences and counts do not require identical inputs at identical times.

## How does weighting by game duration affect transfer estimates?

In the [two-player experiment](transfer.md), a game ends at the first top-out or the 120-second cap. Its duration can depend on both policies. The primary rates give longer games more weight. An alternative gives each of the 64 starting seeds equal weight. Both estimates use all [128 games](transfer.csv), including the timeout pair.

Let $D_s$ denote the count for D3 minus that for D1, summed across both seat assignments of seed $s$. Let $T_s$ be the total simulated **minutes** for those two games. The duration-weighted estimate divides the total count difference by total time. The equal-seed estimate averages each seed's rate difference.

$$
\widehat{\Delta}_{\mathrm{time}}=\frac{\sum_s D_s}{\sum_s T_s},
\qquad
\widehat{\Delta}_{\mathrm{seed}}=\frac{1}{64}\sum_s\frac{D_s}{T_s}.
$$

**D3 minus D1 per simulated minute, with paired 95% bootstrap intervals.** The last column measures the change in the contrast when each starting seed receives equal weight.

| Outcome | Duration weighted | Equal seed weight | Equal minus duration weighted |
| --- | ---: | ---: | ---: |
| Lines cleared | +15.74 [13.98, 17.65] | +17.72 [15.64, 19.84] | +1.98 [1.02, 2.93] |
| Gross attack | −0.44 [−2.24, 1.41] | +0.89 [−1.50, 3.09] | +1.33 [0.16, 2.28] |
| Rows sent to the opposing queue | −0.62 [−2.50, 1.35] | +0.67 [−1.87, 2.97] | +1.29 [0.06, 2.27] |

For each of 10,000 replicates we sampled 64 seeds with replacement, retaining both players and both seat assignments together. We recomputed both estimates and their difference on the same draw, using NumPy's default generator initialized with 640. Intervals are the 2.5th and 97.5th percentiles, without multiplicity adjustment. The duration-weighted results reproduce the [primary estimates](results.json).

D3 cleared more lines under both definitions. The two attack point estimates changed sign, and both attack intervals included zero under either definition. The final column describes sensitivity to the choice of weights. It cannot establish a causal effect of extending a game or an attack advantage for either policy.

## Reproduction

From the repository root, run the following commands with NumPy and pytest installed.

```sh
python -m tetris_ai.sprint_diagnostics
python -m pytest -q tests/test_sprint_diagnostics.py
```

The [analysis code](../../../tetris_ai/sprint_diagnostics.py) reconstructs labels directly from the teacher and checks the controller pairs using the published CSVs. The optional `--freeze` flag replaces the reviewed JSON and is reserved for intentional updates. The standard check does not rewrite it.
