# Independent piece-stream replication protocol

This protocol fixes the analysis for a further replication following the [training-seed sensitivity study](refits.md). The protocol digest is written to the output JSON before the first simulation. A local digest identifies this document and offers no external timestamp or public preregistration. The [result file](replication.json) contains the estimates and input fingerprints. The [trial table](replication.csv) retains all scheduled runs.

## Scope and sampling

Use every integer from 670000 through 670199 as an Arena seed. These 200 streams are disjoint from the recorded schedules for the current 40L study. The full training ledger for the historical linear profile is unavailable. There will be no selection of favorable runs, substitution of seeds, early stopping of the experiment or further fitting.

Each stream receives seven policies, using the same empty start, seven-bag generator, 30 Hz logical clock, RGB decoder, serial input controller, no HOLD, width-five depth-three search, 0.75 discount, straight drops and 90-second cap. The first two policies are the historical linear evaluator (D3) and the matched-label ordinary least squares evaluator (OLS). The other policies use five frozen ReLU fits (training seeds 618000 through 618004) from [refits.json](refits.json). The [main protocol](README.md) describes the simulator and endpoints.

The sample includes 1,400 scheduled runs and 200 independent piece streams. The five neural evaluations are separate games. The average of their elapsed times characterizes these five fixed policies with uniform weights. It does not describe a controller that combines actions or predictions. There is no tuning on this set.

## Estimands and uncertainty

Score a completed game at its first tick reaching at least 40 cleared lines divided by 30. Assign every top-out or timeout 90 seconds. For each stream compute the mean of the five neural times. Subtract (1) the OLS time as the principal contrast and (2) the historical linear time as the secondary contrast. Negative differences favor the neural policies. Report the median paired difference in seconds per contrast. Also report the five individual fits' descriptive median paired differences against each comparator and completion counts for all seven policies.

Use NumPy's default random generator with seed 670 to draw 10,000 bootstrap samples of 200 streams with replacement. Use the same index matrix for both contrasts. Each draw keeps the seven policies together. The interval endpoints are the 2.5th and 97.5th percentiles of resampled medians, with linear interpolation. Intervals describe piece-stream variation conditional on the fixed fits. Report nominal 95% intervals without adjustment.

For each contrast calculate a two-sided sign test of equal probabilities of positive and negative differences conditional on non-ties. Compare the sum of neural ticks with five times reference ticks to identify ties exactly. Double the smaller binomial tail at probability 0.5, cap at one and set the all-tie result to one. Apply Holm's step-down correction to these two tests as a separate family at 0.05, independent of the exploratory eleven-comparison analysis. The sign test addresses direction of non-tied outcomes rather than the magnitude of the median effect. Individual fits receive no significance tests.

## Reproduction

Run from the repository root with the environment described in the [main protocol](README.md). These commands validate the released data and independently reproduce the schedule, respectively.

```powershell
python -m tetris_ai.sprint_replication
python -m tetris_ai.sprint_replication --run --workers 8
```

The second command writes to `runs/study/replication`. Compare the CSV and JSON files with their published counterparts. The JSON includes the protocol digest, input digests, trial-table digest, paired statistics and per-arm summaries.
