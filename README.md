# TetrisAce

**How fast can an agent clear 40 lines with visual observations and keyboard controls?** TetrisAce combines visual tracking, beam search and learned placement scores. The experiments isolate how much time an agent saves by choosing better landings and by executing the same moves more efficiently.

[**Play TetrisAce**](https://realnoob007.github.io/TetrisAce/) · [Offline duel SDK](#offline-duel-sdk) · [Read the paper](docs/benchmarks/40l/40L-Study.pdf) · [Reproduce the experiments](docs/benchmarks/40l/README.md) · [Run locally](#check-the-results-locally) · [Explore the models](profiles/README.md)

## Browser demo

[Watch a 40L run](https://realnoob007.github.io/TetrisAce/), [play a local duel](https://realnoob007.github.io/TetrisAce/?mode=duel) or [challenge Flex online](https://realnoob007.github.io/TetrisAce/?mode=duel&level=flex). The sprint and local duel run in a browser worker. They need no account, GPU or game server.

- **40L sprint** starts on seed 620000. Choose a new seed, change the viewing speed or restart to compare the same stream. The clock advances in simulation ticks. Slow devices may take longer in wall time.
- **Play vs AI** puts you on the left. Both players draw from identical seven-bag streams. Easy considers one piece and waits 18 ticks between drops. Normal considers three pieces and waits seven ticks. Expert uses the three-piece policy at full speed. A surviving player wins on top-out. Two survivors after 120 seconds draw.
- **Challenge Flex** lets you play against a server-hosted AI in the project's own demo. Its target speed defaults to **3.0 pieces per second**. Adjust it between 1.0 and 5.0 during a match. AI PPS shows the average achieved over the match. Starting a duel sends game controls, the seed and the selected speed to a temporary server. The server returns both boards. Availability depends on the host. The browser never downloads the Flex engine or its weights.
- Move with the arrow keys, rotate with Z and X, turn 180° with A, hold with C and hard drop with Space. Down soft drops. P pauses. Touch controls appear on small screens.

The [local controller](tetris_ai/browser_session.py) acts on RGB observations and uses linear scoring. The user interface reads the simulator separately to draw the boards. The neural network is an experimental comparison in the paper. The online opponent is separate from the published 40L experiments.

## Offline duel SDK

[**Download the Windows x64 SDK**](https://github.com/realnoob007/TetrisAce/releases/download/sdk-v1.0.0/TetrisAce-SDK-1.0.0-win-x64.zip) · [Release notes and SHA-256](https://github.com/realnoob007/TetrisAce/releases/tag/sdk-v1.0.0)

> [!WARNING]
> **Offline use only. The SDK and its models must not be used in online matches.** This includes ranked, casual, tournament and private online games. Do not connect the SDK to an online game client or use it to automate moves, recommend placements or assist a player during a live online match.

The SDK lets you play against two opponents, run reproducible AI duels or request a single placement from Python. Both agents plan up to seven placements ahead using the current piece, five visible previews and HOLD. They reconsider the plan at each spawn as the stack, combo, back-to-back chain and incoming garbage change. Future pieces beyond the visible queue are uncertain.

| Opponent | What to look for |
| --- | --- |
| **Flex 132** (`flex132`, default) | Considers alternative ways to build the opening and follow up after the same first placement. Watch how it preserves room for another scoring sequence while deciding when to cancel incoming garbage. |
| **Relay 126** (`relay126`) | Evaluates the board left after an attack. Watch how keeping a well or a spin setup affects the transition from one burst to the next. |

The closed-source native engine runs locally on the CPU. It returns a piece, target cells and a sequence of key masks. The ZIP includes a Python interface, a playable desktop duel, a headless benchmark and a snapshot of the public Arena. It includes no standalone weight files or private engine source.

### Try it locally

Extract the ZIP and open PowerShell in the folder containing `quickstart.py`. Use 64-bit Python 3.12 on Windows. The first two commands require only the standard library. The duel and benchmark require NumPy, and the desktop window also uses Tkinter.

```powershell
python verify.py
python quickstart.py
python play.py --model flex132 --pps 3
python benchmark.py --seed 640016 --pps 3 --seconds 60
```

Press **Enter** to play. Use **−** and **+** to adjust the target from 1.0 to 5.0 PPS. For an existing checkout, copy `ace_sdk/` and the example scripts next to `tetris_ai/`. The adapter picks up the public Arena automatically.

In the example benchmark, both opponents placed **91 pieces in 910 ticks** (3.0 PPS each). Flex generated 76 attack rows and Relay generated 67 before cancellation. The match ended after 30.33 simulated seconds. This single seed checks reproducibility. It does not establish a win rate or predict performance against people. The public Arena and hosted demo use different scoring and garbage rules.

## Local gameplay

<p align="center">
  <a href="assets/demos/sprint.mp4"><img src="assets/demos/sprint.gif" width="32%" alt="TetrisAce clears 40 lines on the local board in 107 placements"></a>
  <a href="assets/demos/duel.mp4"><img src="assets/demos/duel.gif" width="64%" alt="Final ten seconds of two local AI policies exchanging garbage and attacking"></a>
</p>

| Run | What to watch | Full video |
| --- | --- | --- |
| **40-line sprint** | The controller combines movement and rotation, then checks alignment before dropping. It cleared 40 lines in **18.267 s**, with all 107 placements verified. | [Sprint MP4](assets/demos/sprint.mp4) |
| **AI vs. AI** | The left agent evaluates the current piece and two previews. The right scores only the active piece. In the last seconds the left agent clears garbage and turns a 5–10 attack deficit into a 21–10 lead. | [Duel MP4 · 24.567 s](assets/demos/duel.mp4) |

Both runs use the [local simulation](tetris_ai/arena.py) and play at the simulation clock of 30 ticks per second. The GIFs show the complete sprint and the last ten seconds of the duel. The videos capture game states directly. They exclude desktop capture and operating-system input latency.

The sprint reproduces the [parallel trial on seed 620000](docs/benchmarks/40l/motion.csv). The duel reproduces [seed 640016, D3 in the left seat](docs/benchmarks/40l/transfer.csv). Both are examples from the experiments below.

## Research

**Learning and Planning for High-Speed Tetris**

*An Empirical Study of Neural Evaluation, Search, and Real-Time Control*

Independent technical report · Not peer reviewed

[English PDF](docs/benchmarks/40l/40L-Study.pdf) · [Typst source](docs/benchmarks/40l/study.typ) · [Trial data](docs/benchmarks/40l/README.md) · [Interactive results](https://realnoob007.github.io/TetrisAce/explorer.html) · [Citation](CITATION.cff)

We compare controllers on identical piece streams under a 30 Hz input schedule. Each sees a rendered RGB image. After each lock, we compare the resulting board with the planned placement.

## Main results

The study covers **5,597 solo trials on 616 distinct evaluation streams** and a separate 64-seed seat-swapped duel comparison. Two interventions carried over to held-out piece streams. The planner benefited from two visible previews. Scheduling movement and rotation together saved more time while preserving the target sequence. The most aggressive schedule was vulnerable to dropped inputs.

| Comparison | Paired median change | 95% interval | What changed |
| --- | ---: | ---: | --- |
| Three pieces vs current only | −1.200 s | [−1.400, −0.833] | 99 pairs finished both conditions. D1 topped out once. |
| Sampled 14 vs sampled 7 | 0.000 s | [0.000, 0.000] | 79 of 100 board sequences matched exactly. |
| Neural vs matched linear fit | −0.033 s | [−0.200, +0.083] | Both learned from the same 238,631 teacher labels. |
| Parallel movement vs serial | −1.800 s | [−1.833, −1.767] | Same 41,549 key presses across 100 seeds. |
| Batched drop vs serial | −3.467 s | [−3.500, −3.433] | Under periodic faults, 229 of 10,580 locks failed verification. |

The table reports the original main sample with paired bootstrap intervals. Negative differences favor the first condition. These comparisons use simulated time. The [paced measurements](docs/benchmarks/40l/realtime.csv) include local rendering, RGB decoding, planning and execution. Browser capture and system keyboard delivery are outside this experiment. The search uses straight drops without HOLD. Exact-future arms in the report are privileged controls. The sampled arms use only the visible history.

**Does the neural gain replicate?** On the original holdout, the mean completion time of [five separately trained networks](docs/benchmarks/40l/refits.md) improved on matched linear regression by a paired median of 0.183 s. In [1,400 additional trials on 200 fresh streams](docs/benchmarks/40l/replication.md), the estimate fell to 0.053 s (signed difference −0.053 s, 95% interval −0.140 to +0.033). The new data leave the direction uncertain. A [feature diagnostic](docs/benchmarks/40l/diagnostics.md) shows why distinct moves can receive identical single-step estimates.

Our working baseline for further research is **three-piece search with parallel movement and a visual check before hard drop**. The interactive sprint uses that baseline. The duel uses serial input scheduling, as in the [transfer study](docs/benchmarks/40l/transfer.md).

### Check the results locally

Use Python 3.12. The analysis commands below run locally without a game client. Open the downloaded `explorer.html` locally to compare paired seeds, inspect errors and find the failed run. GitHub may show the HTML source.

```sh
git clone https://github.com/realnoob007/TetrisAce.git
cd TetrisAce
python -m pip install numpy
python -m tetris_ai.sprint_results
python -m tetris_ai.sprint_inference
python -m tetris_ai.sprint_diagnostics
python -m tetris_ai.sprint_repeats
python -m tetris_ai.sprint_replication
python tools/sprint_explorer.py --check
python -m tetris_ai.sprint_trials depth --workers 6 --count 2
```

The first verification checks input hashes, schedules, paired estimates and the stress-case traces. The short run writes a separate CSV to `runs/study/40l/`. Follow the [replication protocol](docs/benchmarks/40l/README.md) for model fitting, all five experiments, hardware timing and the publication build.

### Research references

To cite this work, use the [citation metadata](CITATION.cff) and include the software revision used for your results.

The [bibliography](docs/benchmarks/40l/references.bib) includes the planning and statistical literature. Four open-source projects informed how we report the experiments. All estimates here come from the local implementation.

| Project | Application in this study |
| --- | --- |
| [CleanRL](https://github.com/vwxyzjn/cleanrl) | [Explicit training seeds and a runnable model fitting script](tetris_ai/sprint_repeats.py) |
| [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) | [A shared evaluation interface](tetris_ai/sprint_trials.py) with matched controls and tests |
| [Detectron2 Model Zoo](https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md) | [Hardware, warm-up, and timing boundaries](docs/benchmarks/40l/README.md) recorded alongside measurements |
| [rliable](https://github.com/google-research/rliable) | [Interval estimates and a sensitivity analysis](tetris_ai/sprint_inference.py) using trimmed paired differences for one task |

## Host your own copy

The [site](https://realnoob007.github.io/TetrisAce/) ships as static files. From a fresh checkout with Python 3.12, run the following commands.

```sh
python tools/build_demo.py
python -m http.server 8000 --bind 127.0.0.1 --directory dist/site
```

Open [localhost:8000](http://localhost:8000). The first build fetches about 17 MB of pinned runtime files and checks their SHA-256 digests. Subsequent builds reuse the verified cache. Upload just `dist/site/` to any static host. To deploy a fork, select **Settings → Pages → GitHub Actions** and run [Deploy website](.github/workflows/demo.yml) from its main branch. The workflow tests both modes in a browser before deployment.

## Development

For model training and tests, install the editable package in a virtual environment. The [full protocol](docs/benchmarks/40l/README.md) gives the pinned experimental environment.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python -m tetris_ai.sprint_transfer --verify
python tools/release.py
```

| Area | Entry points |
| --- | --- |
| Simulation and input | [Arena](tetris_ai/arena.py), [input scheduling](tetris_ai/sprint_control.py) |
| Visual planning | [RGB decoding and beam search](tetris_ai/landing_policy.py), [placement features](tetris_ai/opening_course.py) |
| Learning | [Distilled evaluators](tetris_ai/sprint_net.py), [recurrent PPO](tetris_ai/ppo.py) |
| Evaluation | [Matched trials](tetris_ai/sprint_trials.py), [duel transfer](tetris_ai/sprint_transfer.py), [uncertainty estimates](tetris_ai/sprint_inference.py) |
| Website | [Session](tetris_ai/browser_session.py), [worker](web/worker.js), [site builder](tools/build_demo.py) |

## License

The [MIT License](LICENSE) covers the original software, model files and experimental data in this source tree. You can use, modify and redistribute them commercially. Include the copyright and permission notice with copies or substantial portions.

The separately distributed **Offline Duel SDK** and its embedded Flex 132 and Relay 126 models have their own offline evaluation terms in `SDK-TERMS.txt` inside the ZIP. The public Arena included with the SDK retains its MIT license.

The paper and demo recordings are outside this grant. See [scope and third-party notices](NOTICE.md) for details. If you use TetrisAce in research, please [cite the project](CITATION.cff).

Maintained by [realnoob007](https://github.com/realnoob007) · [Release checks](docs/RELEASE.md)
