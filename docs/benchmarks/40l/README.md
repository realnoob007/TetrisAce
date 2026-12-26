# Learning and Planning for High-Speed Tetris

*An Empirical Study of Neural Evaluation, Search, and Real-Time Control*

**realnoob007** · Reproduction guide for the 40-line study

[English PDF](40L-Study.pdf) · [Manuscript](study.typ) · [References](references.bib) · [Offline explorer](explorer.html)

The benchmark measures planning, scoring and input scheduling in a local simulator. It requires no browser, desktop capture, keyboard injection or native build. The [original estimates](results.json) cover five experiments. The supplementary analyses test how sensitive the findings are to model fitting and evaluation streams.

## Experiment map

**5,597 solo trials across 616 distinct evaluation seeds.** Of these trials, 5,595 finished and two topped out. The total combines 3,797 original trials, 400 additional refit trials and 1,400 replication trials. The first 100 rows of `refits.csv` replay the original holdout network and count only once. The separate transfer study contributes 128 games on 64 seeds with seats reversed.

Seed ranges are inclusive. The 616 solo seeds comprise four sets of 100 (main, holdout, practice and stress), 16 timing seeds and 200 replication seeds. Training and validation are excluded. The [analysis](../../../tetris_ai/sprint_results.py) joins the first three files as `main`, with the shared `d3` reference stored in [depth.csv](depth.csv). All 13 profile seeds recur in the paced sample.

| Question | File | Seeds | Stored rows | Conditions |
| --- | --- | --- | ---: | --- |
| 1. Planning depth | [depth.csv](depth.csv) | 620000–620099 | 800 | `d1`, `d3`, `exact5/7/14`, `sample5/7/14` |
| 2. Candidate scoring | [scoring.csv](scoring.csv) | 620000–620099 | 300 | `ols`, `net`, `mix` |
| 3. Key scheduling | [motion.csv](motion.csv) | 620000–620099 | 700 | `parallel`, `batch`, all three `noisy-` variants, `blind-batch`, `loss-batch` |
| 3. Random input loss | [stress.csv](stress.csv) | 660000–660099 | 600 | `parallel`, `batch`, each repeated with `p1-` and `p3-` |
| 4. Component latency | [profile.csv](profile.csv) | 650000–650012 | 169 | All eight depth and three scoring conditions plus `parallel` and `batch` |
| 4. Paced execution | [realtime.csv](realtime.csv) | 650000–650015 | 128 | `d3`, `parallel`, `batch`, their `noisy-` variants, `sample7`, `sample14` |
| 5. New piece streams | [holdout.csv](holdout.csv) | 630000–630099 | 800 | `d1`, `d3`, `ols`, `net`, `mix`, `sample7`, `parallel`, `batch` |
| 5. Changed starting terrain | [practice.csv](practice.csv) | 631000–631099 | 300 | `d1`, `d3`, `batch` |
| 5. Local transfer | [transfer.csv](transfer.csv) | 640000–640063 | 128 | `d3` versus `d1` with seats reversed for each seed |
| Training-seed sensitivity | [refits.csv](refits.csv) | 630000–630099 | 500 | Five neural fits including the 100 replays |
| Independent replication | [replication.csv](replication.csv) | 670000–670199 | 1,400 | Historical D3, OLS and the five frozen fits |

The [solo runner](../../../tetris_ai/sprint_trials.py) starts with an empty well except in `practice`, where the bottom one to three rows have a central gap one to four cells wide. The objective is to clear at least 40 lines within 2,700 ticks. In [transfer](transfer.md) the objective changes to survival against a second frozen policy, with a 120-second cap and no line target.

## Supplementary analyses

- [Diagnostics](diagnostics.md) reconstruct teacher-score conflicts among placements with identical features and check board sequences, input counts and ticks saved for each paired stream. [Audited counters](diagnostics.json) include an example board.
- [Exploratory inference](inference.json) reports interquartile means of paired time differences and the risk of at least one failed occupancy check per run. The [analysis code](../../../tetris_ai/sprint_inference.py) applies Holm correction across eight two-sided exact sign tests on untied completed pairs and three exact McNemar tests on discordant outcomes.
- [Training-seed sensitivity](refits.md) varies initialization and minibatch order with seeds 618000–618004 on fixed training data. The [five fitted networks](refits.json) reuse the original 100 holdout streams. This analysis followed inspection of the holdout.
- [Replication](replication.md) uses 200 new streams. Within each stream, take the mean completion time across five separately played neural policies and subtract the OLS time (primary) or historical D3 time (secondary). Failures cost 90 seconds. The [estimates](replication.json) report the median of these differences, 95% intervals from 10,000 paired bootstrap draws with seed 670, and two exact sign tests with a separate Holm correction. The local protocol digest was recorded before simulation without an external registration timestamp.

Both five-fit analyses resample streams with all policies together. Their intervals are conditional on the five fixed fits. No controller combines neural predictions during play.

## What varies

**Information.** The [RGB reader and search](../../../tetris_ai/landing_policy.py) use a 20 × 10 visible well and two preview patches for tracking. A depth includes the active piece. `d1` scores only the active piece and `d3` scores all three known pieces. The planner enumerates straight drops, keeps the best five paths after each step, discounts each additional step by 0.75 and executes only the first placement. All conditions disable HOLD.

- `exact5`, `exact7` and `exact14` copy the simulator queue and random generator state for privileged comparisons. The extra pieces are unavailable to the RGB controller.
- `sample5`, `sample7` and `sample14` draw one plausible tail per decision from the remaining seven-bag pieces. A deterministic shuffle keyed by the visible piece history and two previews gives shared prefixes across horizons. This measures one sampled continuation per decision. It does not average over possible futures.
- Longer horizons expand more nodes. This comparison fixes beam width and discount, leaving computation free to vary. The timing experiments measure that cost separately.

**Scoring.** The [historical six-weight profile](../../../profiles/classic/landing.json) is frozen at update 4. The public profile retains the weights, update number and training objective. Its full training history and original seed ledger are unavailable in this release. Disjointness applies to the new training, validation and evaluation schedules only. A reader can reproduce the baseline's decisions from the weights.

The [distillation run](network.md) uses training seeds 610000–610095, validation seeds 619000–619023 and initialization seed 618000. The teacher evaluates three-step continuations using the historical score. The [export](network.json) stores feature scaling, an ordinary least-squares fit with intercept (`ols`) and a 6 → 24 → 12 → 1 ReLU network (`net`). Both fits use the same candidate labels and six inputs. `mix` averages the historical and network scores equally. All three replace candidate scoring at every step of depth-three search. The `net` versus `ols` comparison controls for training labels. The validation metrics measure fit to a teacher, while the solo trials measure performance after repeated choices.

**Controls.** The reference issues rotation, horizontal taps and hard drop serially. [Parallel scheduling](../../../tetris_ai/sprint_control.py) can combine a tap and a turn, then checks alignment before dropping. `batch` can add the hard drop on the final move when the upper four rows are clear. This relies on [Arena's](../../../tetris_ai/arena.py) within-tick order of horizontal movement, rotation and hard drop.

| Prefix | Perturbation |
| --- | --- |
| `blind-` | Replace the RGB frame with zeros on every 37th simulation tick. |
| `loss-` | Strip horizontal keys on every 31st attempted horizontal input. |
| `noisy-` | Apply both periodic faults. |
| `p1-`, `p3-` | Independently suppress horizontal and rotation commands with probability 1% or 3% per attempted command type. Separate random streams are keyed by seed and command type. Hard drops remain enabled. |

Different schedules can attempt commands at different times. Even with shared seeds, the same fault index may affect a different piece.

## Clocks and measurements

All solo trials run at a nominal 30 Hz. In the original solo experiments, condition order rotates by seed. Rows are restored to schedule order after execution.

- **Simulation** uses `ticks / 30`. Rendering, perception and planning cost no game ticks.
- **Profile** also uses simulated completion time. One worker first runs each condition for up to 16 ticks on warm-up seed 649999. High-resolution elapsed intervals separate local rendering plus parsing, a new decision including first key selection, and control on subsequent observations. The component sum excludes simulator stepping, lock audits, initialization and sleeping. It measures elapsed work on this host.
- **Realtime** uses the elapsed wall clock from the start of the local control loop through the final tick deadline. It includes waits, observation, planning, stepping and auditing. A missed slot advances the game with all keys released. If a piece locks in that gap, the pending command is discarded. Sixteen concurrent workers share the host. These measurements include scheduling effects and exclude browser rendering, display capture and OS key delivery.

### Solo data dictionary

| Fields | Unit and interpretation |
| --- | --- |
| `seed`, `condition`, `outcome` | Pairing key, treatment and terminal status (`finish`, `topout` or `timeout`). |
| `training_seed`, `arm` | Additional policy identifier in `refits.csv` and `replication.csv`, respectively. |
| `ticks`, `lines`, `pieces` | Simulation steps, lines cleared including any final overshoot, and locked pieces. |
| `presses`, `shifts`, `turns`, `drops` | Delivered key-down edges. The last three counts sum to the first. A half-turn counts as one press. |
| `combined`, `plans` | Ticks containing multiple new key-downs and number of newly planned targets. |
| `unparsed`, `blackouts` | Observations rejected by the pose reader and injected blank frames. The latter are included in the former. |
| `lost_shifts`, `lost_turns` | Suppressed commands before dispatch. Only the stress file includes lost turns. |
| `errors`, `natural` | Locks with no valid matching target occupancy, and locks without a hard-drop edge. These counts can overlap. See the [failure reconstruction](failure.md). |
| `trajectory` | SHA-256 of consecutive post-lock full board byte arrays, including tile IDs and hidden rows. Equal hashes identify the same recorded board sequence, even when timing differs. |
| `wall_ns`, `missed` | Elapsed nanoseconds and missed tick slots in realtime. Both are zero in profile. |
| `reads_ns`, `plans_ns`, `controls_ns` | Per-game sums of the three measured component intervals. |
| `plan_p95_ns`, `plan_max_ns` | Within-game 95th percentile and maximum decision latency. The aggregate reports the median of game percentiles. |

The last three rows apply only to the timing files. Each [transfer row](transfer.md) instead records the D3 seat, elapsed ticks, death flags, clear and attack counters, and a 10-second diagnostic snapshot for each player.

### Paired estimates

[results.json](results.json) records input hashes, per-condition aggregates, paired contrasts, transfer estimates and the lock traces for seed 660073 under 1% command loss. A contrast A − B uses the median of within-seed time differences for pairs where both finish. Negative values favor A. `capped_delta` includes every pair by assigning each unfinished trial 90 seconds. The count of identical trajectories covers every pair. Totals include failures, while the time, piece and press medians use finishers.

Percentile intervals use 10,000 bootstrap draws with replacement over seeds, keeping paired observations together. Solo comparisons use random seed 407. For nonzero error counts, each draw recomputes errors divided by total locks. Transfer uses seed 640 and resamples both seats as one unit. The intervals describe individual comparisons without multiplicity adjustment. Neither individual pieces nor repeated seat assignments are independent trials.

## Reproduction from the repository root

The hidden layer in the 24-to-12 projection uses an explicit reduction order for the last four outputs and pads odd-sized batches. This preserves the reference scores when different CPU kernels process the same input differently at the last bit. A tiny score change can break a tie and alter every later placement. For other numerical stacks, verify the first streams with the regression tests before comparing full trajectories.

The reference host ran Windows x64 on an AMD Ryzen 9 9955HX with Python 3.12.10, NumPy 2.5.5 and PyTorch 2.9.1+cu128. Network fitting ran on CPU. NumPy performs all frozen inference. Run the PowerShell blocks in order in the same shell. The paths assume a source checkout or extracted release.

### 1. Check the published data

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
& $py -m pip install "numpy==2.5.5" "pytest>=8"
& $py -m tetris_ai.sprint_results
& $py -m tetris_ai.sprint_diagnostics
& $py -m tetris_ai.sprint_inference
& $py -m tetris_ai.sprint_repeats
& $py -m tetris_ai.sprint_replication
& $py -m tetris_ai.sprint_transfer --verify
& $py -m tetris_ai.sprint_net --verify --workers 6
& $py tools/sprint_explorer.py --check
$cases = (Get-ChildItem -LiteralPath tests -Filter "test_sprint*.py").FullName
& $py -m pytest -q @cases
```

These checks recompute the published summaries, validate input hashes and replay both failure traces without modifying the release. The network check regenerates the teacher labels and the OLS control. The explorer check covers only depth, scoring, motion, holdout and practice. Open the HTML locally to compare two conditions. GitHub may display its source.

### 2. Regenerate deterministic trials

```powershell
$study = "docs/benchmarks/40l"
$out = "runs/study/40l"
foreach ($group in "depth", "scoring", "motion", "stress", "holdout", "practice") {
    & $py -m tetris_ai.sprint_trials $group --workers 12 --out $out
    if ($LASTEXITCODE -ne 0) { throw "Trial failed for $group" }
}
& $py -m tetris_ai.sprint_transfer --workers 8 --output "$out/transfer.csv"
if ($LASTEXITCODE -ne 0) { throw "Transfer run failed" }
& $py -m tetris_ai.sprint_repeats --replay --workers 8
if ($LASTEXITCODE -ne 0) { throw "Refit replay failed" }
& $py -m tetris_ai.sprint_replication --run --workers 8 --output $out
if ($LASTEXITCODE -ne 0) { throw "Replication failed" }
$files = "depth.csv", "scoring.csv", "motion.csv", "stress.csv", "holdout.csv",
         "practice.csv", "transfer.csv", "replication.csv", "replication.json"
foreach ($file in $files) {
    $expected = (Get-FileHash -LiteralPath "$study/$file").Hash
    $actual = (Get-FileHash -LiteralPath "$out/$file").Hash
    if ($expected -ne $actual) { throw "File differs for $file" }
}
```

The refit replay checks validation scores and all 500 rows in memory. On a different numerical stack, near-ties can change a search decision. If a hash differs, compare the first differing seed, condition, counts and trajectory before interpreting changes in the aggregate.

### 3. Measure latency on the local machine

```powershell
& $py -m tetris_ai.sprint_trials profile --workers 1 --out $out
& $py -m tetris_ai.sprint_trials realtime --workers 16 --out $out
@'
from pathlib import Path
from tetris_ai.sprint_results import load_group, metrics
for group in ("profile", "realtime"):
    data = load_group(Path("runs/study/40l") / f"{group}.csv", group)
    for name, rows in data.items():
        print(group, name, metrics(rows))
'@ | & $py -
```

Run these two measurements sequentially and record background load. Nanosecond timings vary across runs, and missed slots can change a paced trajectory. Compare these statistics separately from file hashes.

### 4. Optionally retrain the evaluators

```powershell
& $py -m pip install "torch==2.9.1"
& $py -m tetris_ai.sprint_net --workers 6 --output runs/study/network.json
& $py -m tetris_ai.sprint_repeats --train --workers 8 --output runs/study/refits
```

The first run refits the original network. The second trains all five models and requires seed 618000 to reproduce the reference parameters exactly. Both write outside the release tree. Trial generation continues to use the published weights.

### 5. Verify the manuscript

```powershell
& $py -m pip install "typst==0.14.2"
& $py tools/sprint_paper.py --check
```

The [builder](../../../tools/sprint_paper.py) compiles the [English manuscript](study.typ) and [figures](figures.typ) offline and compares the PDF byte for byte. Omit `--check` to rebuild the PDF.
