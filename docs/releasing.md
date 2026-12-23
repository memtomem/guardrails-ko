# Releasing

## Once

- PyPI and TestPyPI: add a trusted publisher for `pandas-studio/guardrails-ko`, workflow `release.yml`, environments `pypi` and `testpypi`.
- GitHub: create both environments and require a reviewer for `pypi`.
- GitHub: enable private vulnerability reporting, then open the Security tab signed out of the organisation to see that the button is there. `SECURITY.md` offers no other channel.

## Each release

1. Run the Release workflow by hand. It builds a `.dev` version, tests the wheel, uploads it to TestPyPI and installs it from there.
2. If the weights changed, measure them, which also records their hashes and updates the model card. Then publish them and set `HUB_REPO` and `HUB_REVISION` in `integrations/transformer.py` to the commit it prints, and point both READMEs and the guide at `InjectionTransformer.from_hub()`.

   ```bash
   python -m benchmarks.run --transformer models/injection-ko && python -m benchmarks.report
   python -m training.publish_transformer models/injection-ko                 # look first
   python -m training.publish_transformer models/injection-ko --upload --repo OWNER/NAME
   python -m training.publish_transformer --verify OWNER/NAME@COMMIT
   ```

3. Commit every change to the code. Then measure that commit, again if step 2 did, and commit the results on top. This comes last because the release is refused if `src`, `benchmarks` or `training` changed after the measurement.

   ```bash
   python -m benchmarks.run --transformer models/injection-ko && python -m benchmarks.report
   python -m benchmarks.report --check --release   # after committing the results
   ```

4. Put the date in the changelog heading, `## 1.0.0 (2026-01-31)`. Push, start CI by hand (`gh workflow run ci.yml --ref main`) and wait for it to pass on that commit; it does not start by itself, and the release is refused without it.
5. Publish a GitHub release with the tag `v1.0.0` on the same commit. Approve the `pypi` environment once `verify` and `gate` have passed.
6. In a clean environment: `pip install guardrails-ko`, `guardrails-ko check "안녕하세요"`, and, if weights are pinned, `InjectionTransformer.from_hub()` with the `hf` extra.

## When something goes wrong

- Before the upload: delete the GitHub release and its tag, fix, and start again. The version is still free.
- After the upload: PyPI never accepts the same file name again. Yank the release if it is harmful, fix, and release the next patch version.
