# Agent guide

## Fast iteration
PREFER `python -m unittest discover -s tests`. AVOID real case inputs.

## Full verification
ALWAYS run `shasum -a 256 -c SHA256SUMS` and the tests. NEVER upload training examples.

## Layout
Tests import infer.py. Runtime reads config.json and models/. Keep training/ and benchmarks/ independent of runtime.

## Invariants
1. Verify digests before loading.
2. Preserve input normalization and output ordering.
3. Report the evaluation population and limitations.

## Hygiene
Exclude secrets, personal paths, labels, images, logs and optimizer state. Review staged files and inspect matches from `git diff --cached | grep -nE '/Users/|Bearer |ghp_|hf_[[:alnum:]]{20}'`.
