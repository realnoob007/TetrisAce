# Evaluators and checkpoints

The browser sprint and the AI opponent use the same six linear weights. The browser runs the planner on each new observation and gets no access to the seed or hidden bag.

| File | Role |
| --- | --- |
| [classic/landing.json](classic/landing.json) | Frozen linear model at update 4 used by the reference policy in the 40-line study. Its earlier training streams are unknown. |
| [classic/stable.json](classic/stable.json) | Alternative six-weight profile for local experiments. |
| [network.json](../docs/benchmarks/40l/network.json) | The matched least-squares and 6 → 24 → 12 → 1 neural evaluators. The [five refits](../docs/benchmarks/40l/refits.json) measure sensitivity to initialization. |
| [solo/opening.pt](solo/opening.pt) | Independent recurrent PPO baseline from update 1775. Three convolutional layers feed a GRU and policy and value heads. |

The [profile manifest](manifest.json) identifies the three exports in this directory. The [measurement hashes](../docs/benchmarks/40l/results.json) cover the reference and learned evaluators. For fitting and evaluation, follow the [study protocol](../docs/benchmarks/40l/README.md).
