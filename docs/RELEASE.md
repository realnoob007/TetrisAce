# Publishing TetrisAce

## Source archive

Use Python 3.12 in a clean checkout. The [release manifest](../release-files.txt) is the complete public tree, including the English report, trial data, evaluators and local simulator demos. Keep development outputs, client integrations, raw captures and account data outside it.

1. Follow the [study protocol](benchmarks/40l/README.md) to recompute results and check the English PDF and paired trial explorer. Preserve LF endings for the benchmark tables and their hashed inputs.
2. Install the development dependencies with `python -m pip install -e ".[dev]"`. Run `ruff check tetris_ai tests tools docs/benchmarks`, `ruff format --check tetris_ai tests tools docs/benchmarks` and `python -m pytest -q`.
3. Run `python tools/release.py`. It checks profile hashes and writes the reviewed files to `dist/TetrisAce-source.zip` with a SHA-256 sidecar. Extract to an empty directory, run the tests there and verify a second build has the same digest.
4. Check the staged paths against the manifest and review the changes. Confirm the [license](../LICENSE), [scope and attribution](../NOTICE.md), software version and repository destination. Build any Python packages from the extracted release tree to avoid including private development modules.

## Website

The [site workflow](../.github/workflows/demo.yml) builds and tests the static site. Only `dist/site/` is published. To check a local build, run `python tools/build_demo.py`, install Playwright with `python -m pip install playwright` and `python -m playwright install chromium`, then run `python tools/check_demo.py`. The test starts an ephemeral loopback server. Pass an HTTPS URL to test the deployed copy instead.

The browser build includes the seven allowlisted engine inputs, runtime dependencies with verified hashes, their license notices, the paper and the offline data explorer. The site publishes `license.txt` and `notices.txt`. The engine archive carries the same documents as `LICENSE` and `NOTICE.md`. A change to the engine, model or input schedule requires checking the default stream against the [motion table](benchmarks/40l/motion.csv). The public server processes no player input.
