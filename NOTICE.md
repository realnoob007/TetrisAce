# Research and attribution

TetrisAce is an independent project maintained by [realnoob007](https://github.com/realnoob007). Tetris refers to the subject of study. No affiliation or endorsement is implied. A project-wide license has not been selected. The notices for dependencies apply to their respective components.

The recurrent training implementation draws on [CleanRL PPO-LSTM](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari_lstm.py). The simulator's rotation conventions draw on [rust-tetris](https://github.com/nktkt/rust-tetris). See the [bibliography](docs/benchmarks/40l/references.bib) for the research literature.

## Provenance

The [40L report](docs/benchmarks/40l/40L-Study.pdf) describes local simulation experiments. It has not undergone peer review. The [profile manifest](profiles/manifest.json) covers the model exports and configurations. The two silent examples in `assets/demos/` each have a GIF preview and a full MP4. Desktop recordings, raw replays, input logs and personal calibration are excluded. Some regression tests skip when private inputs are absent.

The browser build downloads unmodified [Pyodide](https://github.com/pyodide/pyodide/tree/0.27.7), [CPython](https://github.com/python/cpython/tree/v3.12.7) runtime components and [NumPy](https://github.com/numpy/numpy/tree/v2.0.2) compiled for WebAssembly. The deployed site includes their license notices under `runtime/`. The source archive does not bundle these dependencies.
