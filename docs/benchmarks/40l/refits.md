# Training-seed sensitivity of the distilled evaluator

## Design

We repeated the [same training procedure](network.md) with five consecutive PyTorch seeds, 618000–618004. The seed controls both weight initialization and minibatch order. Each model received the same 238,631 training candidates, the same 20 epochs, and the same standardized six-feature inputs. The teacher, affine calibration, ordinary least squares (OLS) coefficients and 2,471 validation positions remained fixed. The validation positions come from 24 piece streams and are correlated within each stream.

We ran the five models separately on all 100 [previously evaluated streams](holdout.csv), 630000–630099, using the same depth-three planner and serial controller. The [500 rows](refits.csv) contain a direct replay of 100 existing trials for seed 618000 and 400 additional policy–stream combinations. We verified that the first refit reproduced every parameter, reported validation metric and field of all 100 archived neural trials, including their trajectory hashes. Only the 400 additional trials increase the total study count. The number of distinct streams remains 100.

## Per-fit results

All models completed all 100 sprints with no failed occupancy checks. The last two columns compare simulated seconds within the same stream against the published OLS control. Negative values favor the neural model. These are descriptive, post hoc comparisons.

| Training seed | Parameters SHA-256 prefix | Validation RMSE | Teacher-best hits | Mean regret | Median paired seconds | 95% interval |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 618000 | `41be7942ddc5` | 8.198 | 1,879 | 1.896 | −0.083 | [−0.233, +0.100] |
| 618001 | `5527cbab1d28` | 8.112 | 1,882 | 1.864 | −0.133 | [−0.300, −0.033] |
| 618002 | `60b02943e069` | 8.502 | 1,868 | 1.912 | −0.183 | [−0.333, −0.033] |
| 618003 | `2cbc3436e9d8` | 8.082 | 1,879 | 1.838 | −0.233 | [−0.300, −0.083] |
| 618004 | `d20c808c2340` | 8.145 | 1,874 | 1.866 | −0.267 | [−0.350, −0.167] |

The largest median speed gain occurred for seed 618004. Seed 618003 had the smallest validation RMSE. Even seed 618002, whose RMSE exceeded the OLS value of 8.482, had a negative median time difference. These five observations motivate studying the relationship between ranking quality and control cost. They do not establish a population correlation.

## Conditional summary

For each stream, we averaged the five elapsed times and subtracted the OLS time, assigning 90 seconds to an unfinished run. We took the median of the resulting 100 differences. This estimates a contrast for a uniform mixture of five separately executed policies. No game used ensemble predictions. We resampled 100 complete streams with replacement 10,000 times using NumPy seed 407, retaining every fit and both references together. The nominal percentile intervals quantify variation over streams conditional on these five fits. They do not capture uncertainty over training datasets, training seeds or simulator implementations.

The median per-stream mean difference was **−0.183 s** against OLS, with a 95% interval of [−0.260, −0.073] s. Against the historical linear D3 controller, the corresponding difference was **−0.123 s** [−0.253, +0.060]. All five fits beat OLS on 27 streams and lost to it on 10. On 62 streams, at least one fit was faster and at least one slower. The remaining stream included a tie. The choice of reference and the specific piece stream materially affect interpretation.

This analysis followed inspection of the original holdout. The [subsequent replication](replication.md) fixed the evaluation protocol for 200 separate streams. Its [estimates](replication.json) differ from the exploratory results above. The median difference against OLS shrank to −0.053 s [−0.140, +0.033]. Both replication intervals span zero. Neither evaluation establishes a general speed advantage or practical equivalence.

## Reproduction and fingerprints

The [result file](refits.json) stores the five sets of layers, validation scores, full parameter digests, source hashes and paired summaries. Normalization and OLS coefficients are shared with [network.json](network.json). A parameter digest covers the shared feature means, feature scales, and then each layer's weight array followed by its bias vector, in forward order. Each array uses row-major little-endian float64 bytes. CSV columns follow the [trial dictionary](README.md), with one extra field, `training_seed`.

From the repository root, use the [reference environment](README.md) with single-threaded numerical libraries. The first command recalculates the summaries and verifies fingerprints. The second rebuilds validation data and replays all 500 frozen trials without PyTorch. The third trains new copies with the original PyTorch CPU configuration and writes generated artifacts outside the release tree.

```powershell
python -m tetris_ai.sprint_repeats
python -m tetris_ai.sprint_repeats --replay --workers 8
python -m tetris_ai.sprint_repeats --train --workers 8
```

The refit routine requires seed 618000 to reproduce the reference parameters exactly. A different numerical library or hardware environment can change floating-point results. Use the frozen artifacts for comparisons when exact training reproduction is unavailable.
