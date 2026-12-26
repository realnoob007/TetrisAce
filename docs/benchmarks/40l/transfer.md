# Does sprint lookahead help a policy survive incoming garbage?

The depth-three sprint policy won 59 of 64 distinct local games. It cleared
15.74 more lines per simulated minute than the depth-one policy. Its estimated
attack rate was slightly lower, with an interval spanning zero. An early board
snapshot suggests a possible explanation for the win advantage. The deeper
policy had both a lower stack and fewer covered holes on 41 of the 64 seeds
at 10 seconds.

## Protocol

We used the same [linear weights](../../../profiles/classic/landing.json),
beam width of five, discount of 0.75 and
[keyboard controller](../../../tetris_ai/landing_policy.py) for both policies.
The search scores the current piece alone at depth one (D1) and includes the
next two visible pieces at depth three (D3). Both trackers use the same two
preview patches to identify a change of piece. Neither policy uses HOLD.

The [runner](../../../tetris_ai/sprint_transfer.py) renders a separate RGB
view for each seat, crops it to the leftmost 64 columns and requests both
actions before advancing [Arena](../../../tetris_ai/arena.py) by one tick.
The crop retains the player's well and HUD and excludes the opposing well.
The policies do not use the garbage bar. The evaluator uses internal counters
and board snapshots for measurement only. Computation time does not advance
the 30 Hz simulation.

Each seed from 640000 through 640063 starts two empty wells. A game ends at
the first top-out or after 3,600 ticks (120 seconds). A simultaneous top-out
or surviving the cap together scores half a point for each policy. There is
no 40-line finish condition. We froze the sprint policies and ran a second
game with the policies in opposite seats for every seed.

The two seats have identical piece and garbage random streams. All 64 reversed
games reproduced every recorded metric exactly. This checks seat symmetry and
leaves **64 independent seed pairs** for inference. The 128 rows in the
[published CSV](transfer.csv) retain both orientations.

## Results

D3 recorded 118 wins, eight losses and two timeout draws across both seats.
The median duration was 43.4 seconds. There were no simultaneous top-outs.
D3 won 92.19% of games (95% interval 84.38% to 98.44%) and earned 92.97%
of available points (85.94% to 98.44%). Four distinct seeds favored D1.
For example, at seed 640002, both cleared 111 lines but D1 sent 28 rows
and D3 sent 15. D3 topped out after 1,460 ticks.

| Per simulated minute | D3 | D1 | D3 − D1 | 95% paired interval |
| --- | ---: | ---: | ---: | ---: |
| Lines cleared | 137.75 | 122.01 | +15.74 | +13.98 to +17.65 |
| Gross attack | 20.49 | 20.93 | −0.44 | −2.24 to +1.41 |
| Rows sent to opponent queue | 18.68 | 19.30 | −0.62 | −2.50 to +1.35 |

Rates divide total counts by total simulated minutes. The bootstrap draws
64 seeds with replacement 10,000 times using NumPy's default generator with
seed 640. Each draw keeps both players and both seat assignments together
and recomputes the rate or proportion. Intervals use the 2.5th and 97.5th
percentiles. They measure variation across seeds for these fixed policies.

### Exploratory check at 10 seconds

After reviewing the match outcomes, we reran the same seeds to measure the
locked board immediately after tick 300. Every game reached this checkpoint.
The original counters matched exactly. A column's height runs from the floor
through its highest filled cell. A hole is an empty cell below a filled cell
in its column. The measurement includes garbage and excludes the moving piece.

| Mean at 10 s | D3 | D1 | D3 − D1 | 95% paired interval |
| --- | ---: | ---: | ---: | ---: |
| Maximum column height | 3.45 | 6.17 | −2.72 | −3.48 to −1.98 |
| Covered empty cells | 0.98 | 3.27 | −2.28 | −3.06 to −1.55 |
| Garbage rows already raised | 1.83 | 1.64 | +0.19 | −0.22 to +0.61 |

The stack differences are already present before any game ends. D3 received
slightly more garbage on average by that point. Because garbage depends on
both policies, this post hoc observation cannot isolate a causal mechanism.
The experiment tests one pairing under local rules. It leaves performance
against other strategies, human players and real-time latency open.

## Data checks and reproduction

Run these commands from the repository root with the project dependencies
installed. The first checks the published pairings and summarizes their
metrics. The second regenerates all games in a separate output directory.

```powershell
python -m tetris_ai.sprint_transfer --verify
python -m tetris_ai.sprint_transfer --workers 8
python -c "from pathlib import Path; from tetris_ai.sprint_transfer import read_rows; assert read_rows() == read_rows(Path('runs/study/transfer.csv'))"
```

Each row identifies the seed, D3 seat and ticks elapsed. The `d3_` and
`d1_` columns report each policy's death flag, cleared lines, locked pieces,
attack accounting and early snapshot. Each player's `produced` total must
equal `cancelled + clashed + sent`. Arena first cancels the existing incoming
queue, then offsets simultaneous attacks. Each player's `sent` total must
equal the opponent's `cancelled + risen + pending`. This distinguishes
queue entries from garbage that physically entered the opponent's well.
The `height10`, `holes10` and `risen10` columns use −1 for an unavailable
snapshot. No snapshot is missing from this release.
