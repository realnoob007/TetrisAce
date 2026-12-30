# TetrisAce licensing and attribution

Copyright (c) 2026 realnoob007

## Scope

The [MIT License](LICENSE) applies to TetrisAce's original software, model parameters and experimental data in this source tree. This includes the website and build tools, the checkpoints and profiles under `profiles/`, the fitted weights in `network.json` and `refits.json`, and the published benchmark tables and numerical results.

The separately distributed Offline Duel SDK, including the closed-source engine and its embedded Flex 132 and Relay 126 models, is outside this grant. The SDK is for offline evaluation only and must not be used to play or assist in online matches. See `SDK-TERMS.txt` in the SDK archive. The bundled public Arena retains its MIT license.

The paper (PDF, manuscript source and figures) and the GIF and MP4 recordings in `assets/demos/` are excluded from this grant. Their respective rights holders retain their rights. Third-party software and artwork remain subject to their own terms. No trademark rights are granted. TetrisAce is an independent research project with no implied affiliation or endorsement.

## Implementation references

- The recurrent training implementation draws on [CleanRL PPO-LSTM](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari_lstm.py). Copyright (c) 2019 CleanRL developers. [Upstream notices](https://github.com/vwxyzjn/cleanrl/blob/master/LICENSE).
- The simulator's rotation conventions draw on [rust-tetris](https://github.com/nktkt/rust-tetris). Copyright (c) 2026 nktkt. [Upstream MIT License](https://github.com/nktkt/rust-tetris/blob/main/LICENSE).

See the [bibliography](docs/benchmarks/40l/references.bib) for the research literature.

## Provenance

The [40L report](docs/benchmarks/40l/40L-Study.pdf) describes local simulation experiments. It has not undergone peer review. The [profile manifest](profiles/manifest.json) covers the model exports and configurations. The two silent examples in `assets/demos/` each have a GIF preview and a full MP4. Desktop recordings, raw replays, input logs and personal calibration are excluded. Some regression tests skip when private inputs are absent.

The browser build downloads unmodified [Pyodide](https://github.com/pyodide/pyodide/tree/0.27.7), [CPython](https://github.com/python/cpython/tree/v3.12.7) runtime components and [NumPy](https://github.com/numpy/numpy/tree/v2.0.2) compiled for WebAssembly. The deployed site includes their license notices under `runtime/`. The source archive does not bundle these dependencies.
