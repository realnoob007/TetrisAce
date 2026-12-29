# TetrisAce

**How fast can an agent clear 40 lines with visual observations and keyboard controls?** TetrisAce combines visual tracking, beam search and learned placement scores. The experiments isolate how much time an agent saves by choosing better landings and by executing the same moves more efficiently.

[**Play TetrisAce**](https://realnoob007.github.io/TetrisAce/) · [Read the paper](docs/benchmarks/40l/40L-Study.pdf) · [Reproduce the experiments](docs/benchmarks/40l/README.md) · [Run locally](#check-the-results-locally) · [Explore the models](profiles/README.md)

## Browser demo

[Watch a 40L run](https://realnoob007.github.io/TetrisAce/), [play a local duel](https://realnoob007.github.io/TetrisAce/?mode=duel) or [challenge Flex online](https://realnoob007.github.io/TetrisAce/?mode=duel&level=flex). The sprint and local duel run in a browser worker. They need no account, GPU or game server.

- **40L sprint** starts on seed 620000. Choose a new seed, change the viewing speed or restart to compare the same stream. The clock advances in simulation ticks. Slow devices may take longer in wall time.
- **Play vs AI** puts you on the left. Both players draw from identical seven-bag streams. Easy considers one piece and waits 18 ticks between drops. Normal considers three pieces and waits seven ticks. Expert uses the three-piece policy at full speed. A surviving player wins on top-out. Two survivors after 120 seconds draw.
- **Challenge Flex** connects to a separately hosted competitive opponent. Its target speed defaults to **3.0 pieces per second**. Adjust it between 1.0 and 5.0 during a match. AI PPS shows the average achieved over the match. Starting a duel sends game controls, the seed and the selected speed to a temporary server. The server returns both boards. Availability depends on the host, and the private opponent and its weights are excluded from the release.
- Move with the arrow keys, rotate with Z and X, turn 180° with A, hold with C and hard drop with Space. Down soft drops. P pauses. Touch controls appear on small screens.

The [local controller](tetris_ai/browser_session.py) acts on RGB observations and uses linear scoring. The user interface reads the simulator separately to draw the boards. The neural network is an experimental comparison in the paper. The online opponent is separate from the published 40L experiments.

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

The [MIT License](LICENSE) covers the original software, published model weights and experimental data. You can use, modify and redistribute them commercially. Include the copyright and permission notice with copies or substantial portions.

The paper and demo recordings are outside this grant. See [scope and third-party notices](NOTICE.md) for details. If you use TetrisAce in research, please [cite the project](CITATION.cff).

Maintained by [realnoob007](https://github.com/realnoob007) · [Release checks](docs/RELEASE.md)
