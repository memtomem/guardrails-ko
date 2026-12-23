# Contributing

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy && pytest
```

## Changing detection

1. Add the missed text, or the false alarm, to the tests first. Use invented personal data only.
2. For every phrase that should be caught, add an innocent one that uses the same words.
3. Run `python -m benchmarks.run && python -m benchmarks.report` and include the changed numbers in the pull request, including the ones that got worse.

Do not tune on the evaluation sets. The runner prints aggregates only for that reason. Use the training and validation splits named in `benchmarks/datasets.py`.

Patterns must stay linear on hostile input: bound every repeat that can start at any position. `tests/test_robustness.py` checks this; add the new pattern's characters to its list.

A detector marked `streamable` promises that no finding spans more than 120 letters and digits across spaces. Keep new patterns within that, or `StreamGuard` will release text too early.

Retraining (`pip install -e ".[train]"`, then `python -m training.train_injection`) changes `injection.bin`. `python -m benchmarks.run` keeps the last transformer results unless `--transformer PATH` is given. A test fails until the bundled model has been measured again. Keep the model in a commit of its own together with new benchmark results. Training data must allow redistribution of derived weights under Apache-2.0; credit it in `NOTICE`.
